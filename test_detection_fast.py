import os
import torch
# import wandb
import argparse
from tqdm import tqdm
import os.path as ops
from pathlib import Path
from datetime import datetime
from datasets.Dataset_fast import GetDataset
from torch.utils.data import DataLoader
from utils.DefineNet import define_DFEnet, define_GDMnet
from utils.torch_utils import set_device, SoftIoULoss
from utils.lossfunc import lossfunc
from torch.optim import lr_scheduler
from utils.Imetrics import SigmoidMetric, SamplewiseSigmoidMetric
from utils.Pmetric import ROCMetric, PD_FA
from utils.torch_utils import set_seed
from torchvision.utils import save_image

set_seed(10)
def main(args):
    wdir = Path(args.save_path)
    wdir.mkdir(parents=True, exist_ok=True)  # make dir
    results_file = wdir / 'results.txt'

    path_mask = args.save_path + '/' + 'mask'
    results_mask_folder = Path(path_mask)
    if not results_mask_folder.exists():
        os.makedirs(results_mask_folder)



    device = torch.device('cuda')

    val_set = GetDataset(args.root, 'val', if_transform=False, base_size=args.img_size)
    print("---------------finished loading dataset---------------")
    print('val data number:', len(val_set))

    val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False, persistent_workers=True, pin_memory=True, num_workers=args.num_worker)
    print("---------------finished loading dataloader---------------")

    net = set_device(define_GDMnet(args), device)
    checkpoint_path = args.checkpoint_path
    data = torch.load(
        checkpoint_path, map_location=device)
    net.load_state_dict(data)
    for param in net.parameters():
        param.requires_grad = False
    net.eval()

    loss_func = lossfunc().to(device)
    eval_iou = SigmoidMetric()
    eval_niou = SamplewiseSigmoidMetric(1, score_thresh=0.5)
    eval_ROC = ROCMetric(1, 10)
    eval_PD_FA = PD_FA(1, 10)
    print("---------------finished loading GDM model---------------")

    print("---------------validation---------------")
    val_tbar = tqdm(val_loader)
    eval_iou.reset()
    eval_niou.reset()
    eval_PD_FA.reset()
    eval_ROC.reset()
    eval_loss = 0.0
    net.eval()
    num = 0
    for _, val_data in enumerate(val_tbar):
        val_img = val_data['img']
        pred_img = val_data['diff_img']
        pred_mask = val_data['diff_mask']
        val_img = set_device(val_img, device)
        pred_img = set_device(pred_img, device)
        pred_mask = set_device(pred_mask, device)
        with torch.no_grad():
            # pred_img = val_img
            # pred_mask = torch.zeros_like(val_img)
            val_pred = net(val_img, pred_img, pred_mask)
            # val_pred = net(val_img)
            val_label = val_data['label']
            val_label = set_device(val_label, device)
            val_label = val_label[:, 0:1, :, :]
            val_label = val_label.cpu()
            val_pred = val_pred.cpu()
            val_pred = torch.where(val_pred > 0.5, torch.tensor(1.), torch.tensor(0.))
            eval_iou.update(val_pred, val_label)
            eval_niou.update(val_pred, val_label)
            eval_ROC.update(val_pred, val_label)
            eval_PD_FA.update(val_pred, val_label)
            num += 1
            file_name = f'{num:06}.png'
            save_image(val_pred, str(
                results_mask_folder / file_name))
    FA, PD = eval_PD_FA.get(len(val_loader))
    _, IoU = eval_iou.get()
    _, nIoU = eval_niou.get()
    _, _, _, _, F1_score = eval_ROC.get()
    FA = FA[5] * 1000000
    PD = PD[5] * 100
    F1_score = F1_score[5]
    with open(results_file, 'a') as f:
        f.write('test loss %.4f, IoU %.4f, nIoU %.4f, PD %.4f, FA %.4f, F1_score %.4f \n'
                % (eval_loss/len(val_loader), IoU, nIoU, PD, FA, F1_score))  # append metrics, val_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='D:/Datasets/NUDT-SIRST/new', help='choose datasets')
    parser.add_argument('--checkpoint_path', type=str, default='checkpoints_GDM_fin/best-Epoch-185_IoU-0.9334_nIoU-0.9387.pkl', help='DFE checkpoint path')
    parser.add_argument('--GDM_checkpoint_path', type=str, default='.pth', help='trained GDM checkpoint path')
    parser.add_argument('--img_size', type=int, default=256, help='img_size')
    parser.add_argument('--batch_size', type=int, default=4, help='train_batch_size')
    parser.add_argument('--val_batch_size', type=int, default=1, help='val_batch_size')
    parser.add_argument('--in_channels', type=int, default=3, help='in_channels')
    parser.add_argument('--num_worker', type=int, default=8, help='num_workers')
    parser.add_argument('--n_epoch', type=int, default=200, help='iter number')
    parser.add_argument('--phase', type=str, default='train', help='train or test')
    parser.add_argument('--val_freq', type=int, default=5, help='validation frequent')
    parser.add_argument('--results_mask', type=str, default='GDM_results', help='mask result fold')
    parser.add_argument('--save_path', type=str, default='checkpoints_GDM', help='checkpoint fold')
    args = parser.parse_args()
    # os.environ["WANDB_API_KEY"] = "142d2c8cb553163d59a518a9dd88dc6bdf34b2ca"
    # wandb.login()
    # nowtime = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    # wandb.init(project='GDM', config=args.__dict__, name='NUDT' + nowtime, save_code=False)

    main(args)