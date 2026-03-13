import os
import sys

from modules.residual_diffusion_dualpath import ResidualDiffusion
from modules.Unet  import UnetRes, UnetRes_Mask
from modules.trainer import Trainer
from utils.torch_utils import set_seed


# init
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(e) for e in [0])
sys.stdout.flush()
set_seed(10)
debug = False
if debug:
    save_and_sample_every = 2
    sampling_timesteps = 10
    sampling_timesteps_original_ddim_ddpm = 10
    train_num_steps = 200
else:
    save_and_sample_every = 100
    if len(sys.argv) > 1:
        sampling_timesteps = int(sys.argv[1])
    else:
        sampling_timesteps = 5
    sampling_timesteps_original_ddim_ddpm = 250
    train_num_steps = 60000
    # train_num_steps = 12000

condition = True
input_condition = False
input_condition_mask = False

# folder = ["D:/Datasets/NUDT-SIRST/new/Gt_images/train",
#           "D:/Datasets/NUDT-SIRST/new/images/train",
#           "D:/Datasets/NUDT-SIRST/new/masks/train",
#           "D:/Datasets/NUDT-SIRST/new/Gt_images/train",
#           "D:/Datasets/NUDT-SIRST/new/images/train",
#           "D:/Datasets/NUDT-SIRST/new/masks/train"]

folder = ["D:/Datasets/Detection/sirst-master/256/Gt_images/train",
          "D:/Datasets/Detection/sirst-master/256/images/train",
          "D:/Datasets/Detection/sirst-master/256/masks/train",
          "D:/Datasets/Detection/sirst-master/256/Gt_images/test",
          "D:/Datasets/Detection/sirst-master/256/images/test",
          "D:/Datasets/Detection/sirst-master/256/masks/test"]


# folder = ["D:/Datasets/IRSTD-1k/512/Gt_images/train",
#           "D:/Datasets/IRSTD-1k/512/images/train",
#           "D:/Datasets/IRSTD-1k/512/masks/train",
#           "D:/Datasets/IRSTD-1k/512/Gt_images/train",
#           "D:/Datasets/IRSTD-1k/512/images/train",
#           "D:/Datasets/IRSTD-1k/512/masks/train"]

# folder = ["D:/Datasets/NUDT-SIRST/new/Gt_images/train",
#           "D:/Datasets/NUDT-SIRST/new/images/train",
#           "D:/Datasets/NUDT-SIRST/new/masks/train",
#           "D:/Datasets/NUDT-SIRST/new/Gt_images/test",
#           "D:/Datasets/NUDT-SIRST/new/images/test",
#           "D:/Datasets/NUDT-SIRST/new/masks/test"]

# folder = ["D:/Datasets/NUDT-SIRST/new_sim/Gt_images/train",
#           "D:/Datasets/NUDT-SIRST/new_sim/images/train",
#           "D:/Datasets/NUDT-SIRST/new_sim/masks/train",
#           "D:/Datasets/NUDT-SIRST/new_sim/Gt_images/test",
#           "D:/Datasets/NUDT-SIRST/new_sim/images/test",
#           "D:/Datasets/NUDT-SIRST/new_sim/masks/test"]

# folder = ["D:/Datasets/IRDST_real/256/Gt_images/train",
#           "D:/Datasets/IRDST_real/256_ori/images/train",
#           "D:/Datasets/IRDST_real/256_ori/masks/train",
#           "D:/Datasets/IRDST_real/256/Gt_images/test",
#           "D:/Datasets/IRDST_real/256_ori/images/test",
#           "D:/Datasets/IRDST_real/256_ori/masks/test"]

train_batch_size = 1
num_samples = 1
sum_scale = 1
image_size = 256

model = UnetRes(
    dim=64,
    dim_mults=(1, 2, 4, 8),
    share_encoder=0,
    condition=condition,
    input_condition=input_condition
)

diffusion = ResidualDiffusion(
    model,
    image_size=image_size,
    timesteps=1000,  # number of steps
    # number of sampling timesteps (using ddim for faster inference [see citation for ddim paper])
    sampling_timesteps=sampling_timesteps,
    objective='pred_res_noise',
    loss_type='l1',  # L1 or L2
    condition=condition,
    sum_scale=sum_scale,
    input_condition=input_condition,
    input_condition_mask=input_condition_mask
)

trainer = Trainer(
    diffusion,
    folder,
    train_batch_size=train_batch_size,
    num_samples=num_samples,
    results_folder='./results_test/sample',
    train_lr=8e-5,
    train_num_steps=train_num_steps,  # total training steps
    gradient_accumulate_every=2,  # gradient accumulation steps
    ema_decay=0.995,  # exponential moving average decay
    amp=False,  # turn on mixed precision
    convert_image_to="RGB",
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    equalizeHist=False,
    crop_patch=False,
    generation=False
)

trainer.load(trainer.train_num_steps // save_and_sample_every)
trainer.set_results_folder('./results_test/test_timestep_' + str(sampling_timesteps),
                           './results_test/mask_timestep_' + str(sampling_timesteps))
# trainer.set_results_folder('./results/test_mask_timestep_' + str(sampling_timesteps))
trainer.test(last=True)