import os
import random
from pathlib import Path

import Augmentor
import cv2
import numpy as np
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


def convert_image_to_fn(img_type, image):
    if image.mode != img_type:
        return image.convert(img_type)
    return image

class Dataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        exts=['jpg', 'jpeg', 'png', 'tiff'],
        augment_flip=False,
        convert_image_to=None,
        condition=0,
        equalizeHist=False,
        crop_patch=True,
        sample=False
    ):
        super().__init__()
        self.equalizeHist = equalizeHist
        self.exts = exts
        self.augment_flip = augment_flip
        self.condition = condition
        self.crop_patch = crop_patch
        self.sample = sample

        if self.sample:
            # condition
            self.gt = self.load_flist(folder[0])
            self.input = self.load_flist(folder[1])
            self.mask = self.load_flist(folder[2])
        else:
            self.gt = self.load_flist(folder[0])
            self.input = self.load_flist(folder[1])
            self.mask = self.load_flist(folder[2])

        self.image_size = image_size
        self.convert_image_to = convert_image_to

    def __len__(self):
        if self.condition:
            return len(self.input)
        else:
            return len(self.paths)

    def __getitem__(self, index):
        img0 = Image.open(self.gt[index])
        img1 = Image.open(self.input[index])
        mask = Image.open(self.mask[index])
        w, h = img0.size
        img0 = convert_image_to_fn(
            self.convert_image_to, img0) if self.convert_image_to else img0
        img1 = convert_image_to_fn(
            self.convert_image_to, img1) if self.convert_image_to else img1
        mask = convert_image_to_fn(
            self.convert_image_to, mask) if self.convert_image_to else mask

        img0, img1, mask = self.pad_img([img0, img1, mask], self.image_size)

        if self.crop_patch and not self.sample:
            img0, img1, mask = self.get_patch([img0, img1, mask], self.image_size)

        img1 = self.cv2equalizeHist(img1) if self.equalizeHist else img1

        images = [[img0, img1, mask]]
        p = Augmentor.DataPipeline(images)
        if self.augment_flip:
            p.flip_left_right(1)
        if not self.crop_patch:
            p.resize(1, self.image_size, self.image_size)
        g = p.generator(batch_size=1)
        augmented_images = next(g)
        img0 = cv2.cvtColor(augmented_images[0][0], cv2.COLOR_BGR2RGB)
        img1 = cv2.cvtColor(augmented_images[0][1], cv2.COLOR_BGR2RGB)
        mask = cv2.cvtColor(augmented_images[0][2], cv2.COLOR_BGR2RGB)

        return [self.to_tensor(img0), self.to_tensor(img1), self.to_tensor(mask)]

    def load_flist(self, flist):
        if isinstance(flist, list):
            return flist

        # flist: image file path, image directory path, text file flist path
        if isinstance(flist, str):
            if os.path.isdir(flist):
                return [p for ext in self.exts for p in Path(f'{flist}').glob(f'**/*.{ext}')]

            if os.path.isfile(flist):
                try:
                    return np.genfromtxt(flist, dtype=np.str, encoding='utf-8')
                except:
                    return [flist]

        return []

    def cv2equalizeHist(self, img):
        (b, g, r) = cv2.split(img)
        b = cv2.equalizeHist(b)
        g = cv2.equalizeHist(g)
        r = cv2.equalizeHist(r)
        img = cv2.merge((b, g, r))
        return img

    def to_tensor(self, img):
        img = Image.fromarray(img)  # returns an image object.
        img_t = TF.to_tensor(img).float()
        return img_t

    def load_name(self, index, sub_dir=False):
        if self.condition:
            # condition
            name = self.input[index]
            if sub_dir == 0:
                return os.path.basename(name)
            elif sub_dir == 1:
                path = os.path.dirname(name)
                sub_dir = (path.split("/"))[-1]
                return sub_dir+"_"+os.path.basename(name)

    def get_patch(self, image_list, patch_size):
        i = 0
        h, w = image_list[0].shape[:2]
        rr = random.randint(0, h-patch_size)
        cc = random.randint(0, w-patch_size)
        for img in image_list:
            image_list[i] = img[rr:rr+patch_size, cc:cc+patch_size, :]
            i += 1
        return image_list

    def pad_img(self, img_list, patch_size, block_size=8):
        i = 0
        for img in img_list:
            img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            h, w = img.shape[:2]
            bottom = 0
            right = 0
            if h < patch_size:
                bottom = patch_size-h
                h = patch_size
            if w < patch_size:
                right = patch_size-w
                w = patch_size
            bottom = bottom + (h // block_size) * block_size + \
                (block_size if h % block_size != 0 else 0) - h
            right = right + (w // block_size) * block_size + \
                (block_size if w % block_size != 0 else 0) - w
            img_list[i] = cv2.copyMakeBorder(
                img, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            i += 1
        return img_list

    def get_pad_size(self, index, block_size=8):
        img = Image.open(self.input[index])
        patch_size = self.image_size
        img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        bottom = 0
        right = 0
        if h < patch_size:
            bottom = patch_size-h
            h = patch_size
        if w < patch_size:
            right = patch_size-w
            w = patch_size
        bottom = bottom + (h // block_size) * block_size + \
            (block_size if h % block_size != 0 else 0) - h
        right = right + (w // block_size) * block_size + \
            (block_size if w % block_size != 0 else 0) - w
        return [bottom, right]
