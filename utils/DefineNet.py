import torch
from torch.nn import init
from modules.residual_diffusion_onepath import ResidualDiffusion
from modules.Unet  import UnetRes, UnetRes_Mask
from modules.model_GuidedDenseMamba import GDMnet
from modules.model_DNANet import DNANet, DNANet_test3


def define_DFEnet(args):
    condition = True
    input_condition = False
    input_condition_mask = False
    sampling_timesteps = 5
    sum_scale = 1

    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        share_encoder=0,
        condition=condition,
        input_condition=input_condition
    )
    model_mask = UnetRes_Mask(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        share_encoder=0,
        condition=condition,
        input_condition=input_condition
    )
    DFE_net = ResidualDiffusion(
        model,
        model_mask,
        image_size=args.img_size,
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

    assert torch.cuda.is_available()
    return DFE_net


def define_GDMnet(args):
    num_blocks = [2, 2, 2, 2]
    nb_filter = [16, 32, 64, 128, 256]
    GDM_net = GDMnet(num_classes=1, input_channels=args.in_channels, num_blocks=num_blocks,
                  nb_filter=nb_filter)
    # GDM_net = DNANet(num_classes=1, input_channels=args.in_channels, num_blocks=num_blocks,
    #               nb_filter=nb_filter)
    assert torch.cuda.is_available()
    return GDM_net

