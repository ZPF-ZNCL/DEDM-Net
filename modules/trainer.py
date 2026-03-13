import glob
import math
import os
from pathlib import Path
import torch
from accelerate import Accelerator
from datasets.get_dataset import dataset
from ema_pytorch import EMA
from torch.optim import Adam
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision import utils
from tqdm.auto import tqdm
from utils.torch_utils import has_int_squareroot, cycle, exists, time_synchronized
from utils.Imetrics import SigmoidMetric, SamplewiseSigmoidMetric
from utils.Pmetric import ROCMetric, PD_FA
from thop import profile, clever_format

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        folder,
        *,
        train_batch_size=16,
        gradient_accumulate_every=1,
        augment_flip=True,
        train_lr=1e-4,
        train_num_steps=100000,
        ema_update_every=10,
        ema_decay=0.995,
        adam_betas=(0.9, 0.99),
        save_and_sample_every=1000,
        num_samples=25,
        results_folder='./results/sample',
        results_mask_folder='./results/mask_sample',
        amp=False,
        fp16=False,
        split_batches=True,
        convert_image_to=None,
        condition=False,
        sub_dir=False,
        equalizeHist=False,
        crop_patch=False,
        generation=False,
        preprocessing=True
    ):
        super().__init__()

        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision='fp16' if fp16 else 'no'
        )
        self.sub_dir = sub_dir
        self.crop_patch = crop_patch

        self.accelerator.native_amp = amp

        self.model = diffusion_model

        self.MSE = F.mse_loss

        if preprocessing:
            path = Path('checkpoints/preprocessing_NUAA.pkl')
            # path = Path('checkpoints/DNA.pkl')

            if path.exists():
                data = torch.load(
                    str(path), map_location=self.accelerator.device)

                # self.model.DNA.load_state_dict(data)
                self.model.miniDNA.load_state_dict(data)

        assert has_int_squareroot(
            num_samples), 'number of samples must have an integer square root'
        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size
        self.condition = condition

        if self.condition:
            self.condition_type = 2
            # test_gt+test_input
            ds = dataset(folder[3:6], self.image_size,
                         augment_flip=False, convert_image_to=convert_image_to, condition=1, equalizeHist=equalizeHist,
                         crop_patch=crop_patch, sample=True, generation=generation)
            trian_folder = folder[0:3]

            self.sample_dataset = ds
            self.sample_loader = cycle(
                self.accelerator.prepare(DataLoader(self.sample_dataset, batch_size=num_samples, shuffle=False,
                                                    pin_memory=True, num_workers=0)))  # cpu_count()

            ds = dataset(trian_folder, self.image_size, augment_flip=augment_flip,
                         convert_image_to=convert_image_to, condition=1, equalizeHist=equalizeHist,
                         crop_patch=crop_patch, sample=False, generation=generation)
            self.dl = cycle(self.accelerator.prepare(DataLoader(ds, batch_size=train_batch_size,
                                                                shuffle=False, pin_memory=True, num_workers=0)))
        else:
            self.condition_type = 0
            trian_folder = folder

            ds = dataset(trian_folder, self.image_size, augment_flip=augment_flip,
                         convert_image_to=convert_image_to, condition=0, equalizeHist=equalizeHist, crop_patch=crop_patch, generation=generation)
            self.dl = cycle(self.accelerator.prepare(DataLoader(ds, batch_size=train_batch_size,
                            shuffle=True, pin_memory=True, num_workers=4)))

        # optimizer

        self.opt = Adam(diffusion_model.parameters(),
                        lr=train_lr, betas=adam_betas)

        # for logging results in a folder periodically

        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta=ema_decay,
                           update_every=ema_update_every)

            self.set_results_folder(results_folder, results_mask_folder)

        # step counter state

        self.step = 0

        # prepare model, dataloader, optimizer with accelerator

        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)
        device = self.accelerator.device
        self.device = device
        self.model.device = device

    def save(self, milestone):
        if not self.accelerator.is_local_main_process:
            return

        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.model),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None
        }

        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        # path = Path(self.results_folder / f'model-{milestone}.pt')
        # # path = Path('checkpoints/model-600-b11.pt')
        # path = Path('checkpoints/diffusion_IRSTD-1k.pt')
        # path = Path('checkpoints/diffusion.pt')
        path = Path('results_NUAA/sample/model-600.pt')

        if path.exists():
            data = torch.load(
                str(path), map_location=self.device)

            model = self.accelerator.unwrap_model(self.model)

            model_dict = model.state_dict()
            # 筛选出键名匹配且形状一致的权重
            filtered_dict = {k: v for k, v in data['model'].items() if
                             k in model_dict and v.shape == model_dict[k].shape}
            # 更新模型权重
            model_dict.update(filtered_dict)
            model.load_state_dict(model_dict)
            # model.load_state_dict(data['model'], strict=False)

            self.step = data['step']
            self.opt.load_state_dict(data['opt'])
            self.ema.load_state_dict(data['ema'])

            if exists(self.accelerator.scaler) and exists(data['scaler']):
                self.accelerator.scaler.load_state_dict(data['scaler'])

            print("load model - "+str(path))

        self.ema.to(self.device)
        self.model.to(self.device)

    def train(self):
        accelerator = self.accelerator


        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:

            while self.step < self.train_num_steps:

                total_loss = 0.

                for _ in range(self.gradient_accumulate_every):
                    if self.condition:
                        data = next(self.dl)
                        data = [item.to(self.device) for item in data]
                    else:
                        data = next(self.dl)
                        data = data[0] if isinstance(data, list) else data
                        data = data.to(self.device)

                    with self.accelerator.autocast():
                        loss = self.model(data)
                        loss = loss / self.gradient_accumulate_every
                        total_loss = total_loss + loss.item()

                    self.accelerator.backward(loss)

                accelerator.clip_grad_norm_(self.model.parameters(), 1.0)

                accelerator.wait_for_everyone()

                self.opt.step()
                self.opt.zero_grad()

                accelerator.wait_for_everyone()

                self.step += 1
                if accelerator.is_main_process:
                    self.ema.to(self.device)
                    self.ema.update()

                    if self.step != 0 and self.step % self.save_and_sample_every == 0:
                        milestone = self.step // self.save_and_sample_every
                        self.sample(milestone, loss=total_loss)

                        if self.step != 0 and self.step % (self.save_and_sample_every*100) == 0:
                            self.save(milestone)

                pbar.set_description(f'loss: {total_loss:.4f}')
                pbar.update(1)

        accelerator.print('training complete')

    def sample(self, milestone, last=True, FID=False, loss=0):
        self.ema.ema_model.eval()

        with torch.no_grad():
            batches = self.num_samples

            x_input_sample = next(self.sample_loader)
            x_input_sample = [item.to(self.device)
                              for item in x_input_sample]
            show_x_input_sample = x_input_sample[0:2]
            show_mask_input_sample = x_input_sample[2:]
            # x_input_sample = x_input_sample[1:2]
            x_input_sample = x_input_sample[0:2]

            all_images_list, all_masks_list = list(self.ema.ema_model.sample(
                    x_input_sample, batch_size=batches, last=last, eval=False))

            all_images_list = show_x_input_sample + all_images_list
            all_masks_list = show_mask_input_sample + all_masks_list

            all_images = torch.cat(all_images_list, dim=0)
            all_masks = torch.cat(all_masks_list, dim=0)

            if last:
                nrow = int(math.sqrt(self.num_samples))
                nrow_mask = all_masks.shape[0]
            else:
                nrow = all_images.shape[0]
                nrow_mask = all_masks.shape[0]

            if FID:
                for i in range(batches):
                    file_name = f'sample-{milestone}-{loss:.2f}.png'
                    utils.save_image(
                        all_images_list[0][i].unsqueeze(0), os.path.join(self.results_folder, file_name), nrow=1)
                    milestone += 1
                    if milestone>=self.total_n_samples:
                        break
            else:
                file_name = f'sample-{milestone}-{loss:.2f}.png'
                utils.save_image(all_images, str(
                    self.results_folder / file_name), nrow=nrow)
                utils.save_image(all_masks, str(
                    self.results_mask_folder / file_name), nrow=nrow_mask)
            print("sampe-save "+file_name)
        return milestone

    def test(self, sample=False, last=True, FID=False):
        print("test start")
        self.model = self.model.to(self.device)
        if self.condition:
            self.ema.ema_model.eval()
            loader = DataLoader(
                dataset=self.sample_dataset,
                batch_size=1)
            i = 0
            j = 0
            Whole_time = 0.0
            MSE = 0.0
            for items in loader:
                if self.condition:
                    file_name = self.sample_dataset.load_name(
                        i, sub_dir=self.sub_dir)
                else:
                    file_name = f'{i}.png'
                i += 1

                with torch.no_grad():
                    batches = self.num_samples

                    x_input_sample = [item.to(self.device)
                                      for item in items]
                    show_x_input_sample = x_input_sample
                    # x_input_sample = x_input_sample[1:2]
                    x_input_sample = x_input_sample[0:2]
                    Gt = x_input_sample[0]

                    # macs, params = profile(self.model, inputs=(show_x_input_sample,))
                    # macs, params = clever_format([macs, params], "%.3f")

                    if sample:
                        all_images_list = show_x_input_sample + \
                            list(self.ema.ema_model.sample(
                                x_input_sample, batch_size=batches))
                        # all_images_list = show_x_input_sample + \
                        #     list(self.model.sample(
                        #         x_input_sample, batch_size=batches))
                    else:
                        t = time_synchronized()
                        all_images_list, all_masks_list = list(self.ema.ema_model.sample(
                            x_input_sample, batch_size=batches, last=last))
                        # all_images_list, all_masks_list = list(self.model.sample(
                        #     x_input_sample, batch_size=batches, last=last))
                        t0 = time_synchronized() - t
                        Whole_time += t0
                        all_images_list = [all_images_list[-1]]
                        all_masks_list = [all_masks_list[-1]]
                        if self.crop_patch:
                            k = 0
                            km = 0
                            for img in all_images_list:
                                pad_size = self.sample_dataset.get_pad_size(i)
                                _, _, h, w = img.shape
                                img = img[:, :, 0:h -
                                          pad_size[0], 0:w-pad_size[1]]
                                all_images_list[k] = img
                                k += 1

                            for img in all_masks_list:
                                pad_size = self.sample_dataset.get_pad_size(i)
                                _, _, h, w = img.shape
                                img = img[:, :, 0:h -
                                          pad_size[0], 0:w-pad_size[1]]
                                all_masks_list[km] = img
                                km += 1

                all_images = torch.cat(all_images_list, dim=0)
                all_masks = torch.cat(all_masks_list, dim=0)

                if last:
                    nrow = int(math.sqrt(self.num_samples))
                else:
                    nrow = all_images.shape[0]

                res = self.MSE(Gt*255, all_images*255, reduction='mean')
                if res < 500:

                    MSE += res
                    j+=1

                utils.save_image(all_images, str(
                    self.results_folder / file_name), nrow=nrow)
                utils.save_image(all_masks, str(
                    self.results_mask_folder / file_name), nrow=nrow)
                print("test-save "+file_name)
        else:
            if FID:
                self.total_n_samples = 50000
                img_id = len(glob.glob(f"{self.results_folder}/*"))
                n_rounds = (self.total_n_samples - img_id) // self.num_samples+1
            else:
                n_rounds = 100
            for i in range(n_rounds):
                if FID:
                    i = img_id
                img_id = self.sample(i, last=last, FID=FID)
        Single_time = Whole_time / i
        MSE = MSE / j
        print("test end")
        print("Runtime:\t" + str(Single_time))
        print("MSE:\t" + str(MSE))

    def set_results_folder(self, path, path_mask):
        self.results_folder = Path(path)
        if not self.results_folder.exists():
            os.makedirs(self.results_folder)

        self.results_mask_folder = Path(path_mask)
        if not self.results_mask_folder.exists():
            os.makedirs(self.results_mask_folder)
