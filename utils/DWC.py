import torch
import torch.nn.functional as F
import torch.nn as nn
from utils.torch_utils import Conv, C2f


def moveloc(img, k_size):
    b, c, h, w = img.shape
    half = (k_size - 1) // 2
    img_pad = F.pad(img, [half, half, half, half], mode='reflect')

    out = torch.zeros([b, k_size*k_size, h, w], requires_grad=True).cuda()
    count = 0

    for i in range(k_size):
        for j in range(k_size):
            out[:, count:count+1, :, :] = img_pad[:, :, i:i + h, j:j + w]
            count += 1

    return out


class DWC(nn.Module):
    def __init__(self, ch=3, kernel_size=3):
        super(DWC, self).__init__()
        self.kernel_size = kernel_size

        self.b_chout = kernel_size*kernel_size

        self.bl = nn.Sequential(
            C2f(ch, ch * 2, 6, True),
            nn.ReLU(inplace=True),
            Conv(ch * 2, self.b_chout, 3, 1),
        )

        self.Softmax = nn.Softmax(dim=1)

    def forward(self, feature):
        B, C, H, W = feature.shape
        kernel = self.bl(feature)
        kernel = self.Softmax(kernel)
        weight = feature / torch.sum(feature, dim=1, keepdim=True)

        block = moveloc(torch.sum(feature, dim=1, keepdim=True), self.kernel_size)
        block = torch.mul(block, kernel)
        out_feature = torch.sum(block, dim=1, keepdim=True) * weight

        return out_feature
