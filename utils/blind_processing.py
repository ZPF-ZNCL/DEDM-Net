import torch
import torch.nn.functional as F
import torch.nn as nn
from utils.torch_utils import Conv, C2f


def moveloc(img, k_size=7):
    b, c, h, w = img.shape

    half = (k_size - 1) // 2
    img_pad = F.pad(img, [half, half, half, half], mode='reflect')

    if k_size == 7:
        out = torch.zeros([b, 40, h, w], requires_grad=True).cuda()
        count = 0

        for i in range(k_size):
            for j in range(k_size):
                if i < 2 or i > 4 or j < 2 or j > 4:
                    out[:, count:count+1, :, :] = img_pad[:, :, i:i + h, j:j + w]
                    count += 1

    elif k_size == 11:

        out = torch.zeros([b, 96, h, w], requires_grad=True).cuda()
        count = 0

        for i in range(k_size):
            for j in range(k_size):
                if i < 3 or i > 7 or j < 3 or j > 7:
                    out[:, count:count+1, :, :] = img_pad[:, :, i:i + h, j:j + w]
                    count += 1
    else:
        print('Wrong K_size')

    return out


class blind_processing(nn.Module):
    def __init__(self, ch=3, kernel_size=7):
        super(blind_processing, self).__init__()
        self.ch = ch
        self.kernel_size = kernel_size

        if kernel_size == 7:
            self.b_chout = 40
        else:
            self.b_chout = 96

        self.bl = nn.Sequential(
            C2f(ch, ch * 4, 6, True),
            nn.ReLU(inplace=True),
            Conv(ch * 4, self.b_chout, 3, 1),
        )

        self.Softmax = nn.Softmax(dim=1)

    def forward(self, feature):
        B, C, H, W = feature.shape
        out_feature = torch.zeros_like(feature)

        kernel = self.bl(feature)
        kernel = self.Softmax(kernel)

        for i in range(C):
            block = moveloc(feature[:, i:i+1, :, :], self.kernel_size)
            block = torch.mul(block, kernel)
            out_feature[:, i:i+1, :, :] = torch.sum(block, dim=1, keepdim=True)

        return out_feature
