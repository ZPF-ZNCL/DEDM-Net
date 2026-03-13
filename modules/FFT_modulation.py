import torch
from torch import einsum, nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms


def low_pass_filter(x_input, cutoff_freq, scale_factor=0.5):
    B, C, H, W = x_input.shape
    x_input = F.interpolate(x_input, scale_factor=scale_factor)
    x_pad = F.pad(x_input, (10, 10, 10, 10), 'reflect')

    _, _, Hp, Wp = x_pad.shape

    img_FFT = torch.fft.fftn(x_pad, dim=(-2, -1))
    img_FFT = torch.fft.fftshift(img_FFT, dim=(-2, -1))

    crow, ccol = Hp // 2, Wp // 2
    x, y = torch.meshgrid(torch.arange(Hp), torch.arange(Wp))
    dist = torch.sqrt((x - crow) ** 2 + (y - ccol) ** 2)
    if torch.cuda.is_available():
        dist = dist.cuda()
    gaussian_filter = torch.exp(-(dist ** 2) / (2 * (cutoff_freq ** 2)))
    # gaussian_filter = dist >= cutoff_freq

    gaussian_filter = gaussian_filter.unsqueeze(0)
    gaussian_filter = gaussian_filter.unsqueeze(0)
    gaussian_filter = gaussian_filter.repeat(B, C, 1, 1)

    img_G = img_FFT * gaussian_filter

    img_IFFT = torch.fft.ifftshift(img_G, dim=(-2, -1))
    img_IFFT = torch.fft.ifftn(img_IFFT, dim=(-2, -1)).real

    img_IFFT = img_IFFT[:, :, 10:(Hp - 10), 10:(Wp - 10)]
    img_IFFT = F.interpolate(img_IFFT, scale_factor=1//scale_factor)
    img_IFFT = img_IFFT.clamp(-1., 1.)

    return img_IFFT


def low_pass_filter_set(x_ori, cutoff_freq_num=8, cutoff_freq_num_step=4, scale_factor=0.5):
    B, C, H, W = x_ori.shape
    x_input = F.interpolate(x_ori, scale_factor=scale_factor)
    x_pad = F.pad(x_input, (10, 10, 10, 10), 'reflect')

    _, _, Hp, Wp = x_pad.shape

    img_FFT = torch.fft.fftn(x_pad, dim=(-2, -1))
    img_FFT = torch.fft.fftshift(img_FFT, dim=(-2, -1))


    crow, ccol = Hp // 2, Wp // 2
    x, y = torch.meshgrid(torch.arange(Hp), torch.arange(Wp))
    dist = torch.sqrt((x - crow) ** 2 + (y - ccol) ** 2)
    if torch.cuda.is_available():
        dist = dist.cuda()

    results = []

    for freq in range(cutoff_freq_num):
        cutoff_freq = cutoff_freq_num_step * (freq+1)

        gaussian_filter = torch.exp(-(dist ** 2) / (2 * (cutoff_freq ** 2)))
        gaussian_filter = gaussian_filter.unsqueeze(0)
        gaussian_filter = gaussian_filter.unsqueeze(0)
        gaussian_filter = gaussian_filter.repeat(B, C, 1, 1)

        img_G = img_FFT * gaussian_filter

        img_IFFT = torch.fft.ifftshift(img_G, dim=(-2, -1))
        img_IFFT = torch.fft.ifftn(img_IFFT, dim=(-2, -1)).real

        img_IFFT = img_IFFT[:, :, 10:(Hp - 10), 10:(Wp - 10)]
        img_IFFT = F.interpolate(img_IFFT, scale_factor=1//scale_factor)
        img_IFFT = img_IFFT.clamp(-1., 1.)

        results.append(img_IFFT)

    results = torch.cat(results, dim=1)

    return results

def main():
    img_path = 'D:/Datasets/NUDT-SIRST/sim_images/000007.png'
    cutoff_freq = 8

    img = Image.open(img_path).convert('RGB')
    img_t0 = TF.to_tensor(img).float()
    img_t = img_t0.unsqueeze(0)

    f_img = low_pass_filter(img_t, cutoff_freq)
    f_img0 = f_img.squeeze(0)

    img_Gauss = transforms.ToPILImage()(f_img0)

    plt.figure(figsize=(10, 10))
    plt.subplot(121), plt.imshow(img)
    plt.subplot(122), plt.imshow(img_Gauss)
    plt.show()


if __name__ == "__main__":
    main()
