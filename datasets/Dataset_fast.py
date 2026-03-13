import os
import glob
import random
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image, ImageOps, ImageFilter


def extract_number(filename):
    filename = filename.replace('\\', '/')
    parts = filename.split('/')
    number_str = parts[-1].split('.')[0]
    return int(number_str)


class GetDataset(Dataset):
    def __init__(self, root, mode, if_transform, base_size, crop_size=480):
        self.mode = mode
        self.if_transform = if_transform
        self.base_size = base_size
        # self.crop_size = crop_size
        self.crop_size = base_size

        if self.mode == 'train':
            self.imgs = sorted(glob.glob(os.path.join(root, 'images', 'train', "*.png")),key=extract_number)
            self.labels = sorted(glob.glob(os.path.join(root, 'masks', 'train', "*.png")),key=extract_number)
            self.diff_imgs = sorted(glob.glob(os.path.join(root, 'diff_img', 'train', "*.png")),key=extract_number)
            self.diff_masks = sorted(glob.glob(os.path.join(root, 'diff_mask', 'train', "*.png")),key=extract_number)
        if self.mode == 'val':
            self.imgs = sorted(glob.glob(os.path.join(root, 'images', 'test', "*.png")),key=extract_number)
            self.labels = sorted(glob.glob(os.path.join(root, 'masks', 'test', "*.png")),key=extract_number)
            self.diff_imgs = sorted(glob.glob(os.path.join(root, 'diff_img', 'test', "*.png")), key=extract_number)
            self.diff_masks = sorted(glob.glob(os.path.join(root, 'diff_mask', 'test', "*.png")), key=extract_number)
        self.dataset_len = len(self.imgs)

        # self.transform = transforms.Compose([ transforms.ToTensor(), transforms.Normalize([-0.1246], [1.0923])]) # transforms.ToTensor(),
        self.transform = transforms.Compose([transforms.ToTensor()])  # transforms.ToTensor(),

    def __len__(self):
        return self.dataset_len

    def _sync_transform(self, img, mask, diff_img, diff_mask):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            diff_img = diff_img.transpose(Image.FLIP_LEFT_RIGHT)
            diff_mask = diff_mask.transpose(Image.FLIP_LEFT_RIGHT)
        crop_size = self.crop_size
        long_size = random.randint(int(self.base_size * 0.5), int(self.base_size * 2.0))
        w, h = img.size
        if h > w:
            oh = long_size
            ow = int(1.0 * w * long_size / h + 0.5)
            short_size = ow
        else:
            ow = long_size
            oh = int(1.0 * h * long_size / w + 0.5)
            short_size = oh
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)
        diff_img = diff_img.resize((ow, oh), Image.BILINEAR)
        diff_mask = diff_mask.resize((ow, oh), Image.NEAREST)
        if short_size < crop_size:
            padh = crop_size - oh if oh < crop_size else 0
            padw = crop_size - ow if ow < crop_size else 0
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=0)
            diff_img = ImageOps.expand(diff_img, border=(0, 0, padw, padh), fill=0)
            diff_mask = ImageOps.expand(diff_mask, border=(0, 0, padw, padh), fill=0)
        w, h = img.size
        x1 = random.randint(0, w - crop_size)
        y1 = random.randint(0, h - crop_size)
        img = img.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        mask = mask.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        diff_img = diff_img.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        diff_mask = diff_mask.crop((x1, y1, x1 + crop_size, y1 + crop_size))
        if random.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.random()))
            diff_img = diff_img.filter(ImageFilter.GaussianBlur(radius=random.random()))
        img, mask,  = np.array(img), np.array(mask, dtype=np.float32)
        diff_img, diff_mask = np.array(diff_img), np.array(diff_mask, dtype=np.float32)
        return img, mask, diff_img, diff_mask
    
    def _testval_sync_transform(self, img, mask, diff_img, diff_mask):
        base_size = self.base_size
        img  = img.resize ((base_size, base_size), Image.BILINEAR)
        mask = mask.resize((base_size, base_size), Image.NEAREST)
        diff_img  = diff_img.resize ((base_size, base_size), Image.BILINEAR)
        diff_mask = diff_mask.resize((base_size, base_size), Image.NEAREST)
        img, mask = np.array(img), np.array(mask, dtype=np.float32)
        diff_img, diff_mask = np.array(diff_img), np.array(diff_mask, dtype=np.float32)
        return img, mask, diff_img, diff_mask

    def __getitem__(self, index):
        img = Image.open(self.imgs[index]).convert("RGB")
        label = Image.open(self.labels[index]).convert("RGB")
        diff_img = Image.open(self.diff_imgs[index]).convert("RGB")
        diff_mask = Image.open(self.diff_masks[index]).convert("RGB")
        out_name = self.imgs[index].split("/")[-1]

    
        if self.if_transform == True:
            if self.mode == 'train':
                img, label, diff_img, diff_mask = self._sync_transform(img,label, diff_img, diff_mask)
                img, label = self.transform(img), transforms.ToTensor()(label)
                diff_img, diff_mask = self.transform(diff_img), transforms.ToTensor()(diff_mask)
                if random.random() < 0.5:
                    img = img.flip(-1)
                    label = label.flip(-1)
                    diff_img = diff_img.flip(-1)
                    diff_mask = diff_mask.flip(-1)
                return {'img': img, 'label': label, 'diff_img': diff_img, 'diff_mask': diff_mask}
            
            elif self.mode == 'val':
                width = img.width
                height = img.height
                img, label, diff_img, diff_mask = self._testval_sync_transform(img,label, diff_img, diff_mask)
                img, label = self.transform(img), transforms.ToTensor()(label)
                diff_img, diff_mask = self.transform(diff_img), transforms.ToTensor()(diff_mask)
                return {'img': img, 'label': label, 'diff_img': diff_img, 'diff_mask': diff_mask, 'name': out_name,
                        'width': width, 'height': height}
        
        else:
            if self.mode == 'train':
                img = img.resize((self.base_size, self.base_size))
                label = label.resize((self.base_size, self.base_size))
                diff_img = diff_img.resize((self.base_size, self.base_size))
                diff_mask = diff_mask.resize((self.base_size, self.base_size))
                img, label = self.transform(img), transforms.ToTensor()(label)
                diff_img, diff_mask = self.transform(diff_img), transforms.ToTensor()(diff_mask)
                if random.random() < 0.5:
                    img = img.flip(-1)
                    label = label.flip(-1)
                    diff_img = diff_img.flip(-1)
                    diff_mask = diff_mask.flip(-1)
                return {'img': img, 'label': label, 'diff_img': diff_img, 'diff_mask': diff_mask}
            
            elif self.mode == 'val':
                width = img.width
                height = img.height
                img, label = self.transform(img), transforms.ToTensor()(label)
                diff_img, diff_mask = self.transform(diff_img), transforms.ToTensor()(diff_mask)
                return {'img': img, 'label': label, 'diff_img': diff_img, 'diff_mask': diff_mask, 'name': out_name,
                        'width': width, 'height': height}




