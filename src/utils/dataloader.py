# dataloader.py (patched)
# JHU-based.
from __future__ import print_function, division
import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from skimage import transform
from sklearn.model_selection import train_test_split
import cv2

from .preprocessing import (alb_transform_train, alb_transform_test)

# paths (keep as-is, configurable via config.data_path in dataset functions)
train_images_path = f"./data/train/"
val_images_path = f"./data/val/"
test_images_path = f"./data/test/"
phone_labels_path = f"./data/phone/"

# class/genus parsing (keeps original behaviour but robust to empty folders)
class_names = sorted(glob.glob(train_images_path + '*')) if os.path.isdir(train_images_path) else []
class_names = [' '.join(c.split(os.sep)[-1].split('_')[:-1]) for c in class_names]
genus_names = [i.split(' ')[0] for i in class_names] if class_names else []
genus_names = sorted(list(set(genus_names)))
genus_map = {genus_names[i]: i for i in range(len(genus_names))}
classID_to_genusID_map = {i: genus_map.get(class_names[i].split(' ')[0], 0)
                                for i in range(len(class_names))} if class_names else {}

# pad image lazy load (do not raise at import time)
_pad_im = None
try:
    _pad_im = cv2.imread('./data/pad.jpg')
    if _pad_im is not None:
        _pad_im = cv2.cvtColor(_pad_im, cv2.COLOR_BGR2RGB)
except Exception:
    _pad_im = None

def _compute_edge_pads(img, pad_h=80):
    """
    Compute top and bottom padding strips for an image.
    If pad.jpg exists (640x480), we use its average top/bottom colors as templates.
    Otherwise, derive pad colors from the current image edges.
    """
    if _pad_im is not None:
        # pad.jpg loaded, shape (H=480, W=640, 3)
        h_pad, w_pad = _pad_im.shape[:2]
        # Use the mean color from the top and bottom few rows of pad.jpg
        top_strip = _pad_im[:5, :, :].mean(axis=0, keepdims=True)   # (1, W, 3)
        bottom_strip = _pad_im[-5:, :, :].mean(axis=0, keepdims=True)
        # Repeat along height to desired pad_h
        top_pad = np.repeat(top_strip, pad_h, axis=0).astype('uint8')    # (pad_h, W, 3)
        bottom_pad = np.repeat(bottom_strip, pad_h, axis=0).astype('uint8')
    else:
        # fallback: derive pad colors from the actual image
        top = img[:5, :, :].mean(axis=(0, 1), keepdims=True)
        bottom = img[-5:, :, :].mean(axis=(0, 1), keepdims=True)
        top_pad = np.repeat(top.reshape(1, 1, 3), pad_h, axis=0).astype('uint8')
        bottom_pad = np.repeat(bottom.reshape(1, 1, 3), pad_h, axis=0).astype('uint8')

    return top_pad, bottom_pad


def to_one_hot_label(label, num_classes, out_type='torch'):
    """Return one-hot label either as torch.FloatTensor or numpy float32 array."""
    if out_type in ('torch', 'torch32'):
        t = torch.zeros(num_classes, dtype=torch.float32)
        t[label] = 1.0
        return t
    else:
        a = np.zeros((num_classes,), dtype=np.float32)
        a[int(label)] = 1.0
        return a

def load_image(impath, pil=False):
    """Load image as HWC RGB numpy array (uint8)."""
    if pil:
        image = Image.open(impath).convert('RGB')
        return np.asarray(image)
    else:
        image = cv2.imread(impath, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Image not found at {impath}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

def make_square(img):
    """
    Pads an image to make it square. Works for both landscape and portrait.
    If pad.jpg (640x480) is loaded, it uses its color strips as background padding.
    """
    h, w = img.shape[:2]
    if h == w:
        return img

    size = max(h, w)
    dh, dw = size - h, size - w

    if h < w:
        # need to pad vertically (add rows)
        top_pad_len = dh // 2
        bottom_pad_len = dh - top_pad_len
        top_pad, bottom_pad = _compute_edge_pads(img, pad_h=1)

        # Case 1: pad.jpg present → pads already have width dimension
        if top_pad.shape[1] > 1:
            top_pad_tile = np.repeat(top_pad, top_pad_len, axis=0)
            bottom_pad_tile = np.repeat(bottom_pad, bottom_pad_len, axis=0)
        else:
            # Fallback (no pad.jpg)
            top_pad_tile = np.repeat(top_pad, top_pad_len, axis=0)
            bottom_pad_tile = np.repeat(bottom_pad, bottom_pad_len, axis=0)
            top_pad_tile = np.repeat(top_pad_tile, w, axis=1)
            bottom_pad_tile = np.repeat(bottom_pad_tile, w, axis=1)

        img_square = np.concatenate((top_pad_tile, img, bottom_pad_tile), axis=0)

    else:
        # need to pad horizontally (add columns)
        left_pad_len = dw // 2
        right_pad_len = dw - left_pad_len
        # Use average of side edges for padding colors
        left_col = img[:, :5, :].mean(axis=1, keepdims=True).astype('uint8')
        right_col = img[:, -5:, :].mean(axis=1, keepdims=True).astype('uint8')
        left_pad = np.repeat(left_col, left_pad_len, axis=1)
        right_pad = np.repeat(right_col, right_pad_len, axis=1)
        img_square = np.concatenate((left_pad, img, right_pad), axis=1)

    return img_square


def mixup_loader(idx, df):
    """Simple mixup sampler that expects df to contain 'Id' (path) and 'label' (numeric or one-hot)."""
    mixid_row = df.sample(n=1).iloc[0]
    ratio = float(np.random.rand())

    targets1 = df.loc[idx, 'label']
    targets2 = mixid_row['label']
    targets = ratio * np.array(targets1, dtype=np.float32) + (1.0 - ratio) * np.array(targets2, dtype=np.float32)

    image1 = load_image(df.loc[idx, 'Id'])
    image2 = load_image(mixid_row['Id'])
    # ensure both images are same shape before arithmetic; resize to the first one's size if needed
    if image1.shape != image2.shape:
        image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]), interpolation=cv2.INTER_AREA)

    image = (ratio * image1.astype('float32') + (1.0 - ratio) * image2.astype('float32')).round().astype('uint8')
    return image, targets

class MosDataset(Dataset):
    def __init__(self, config, data_df, transformer=None, one_hot_label=False):
        super().__init__()
        self.config = config
        self.transformer = transformer
        self.mixup = getattr(config, "mixup", False)
        self.images_df = data_df.reset_index(drop=True)
        self.one_hot_label = one_hot_label

        # Resolve number of species/genuses (config may contain list)
        try:
            self.num_species = int(np.array(config.num_species).sum())
        except Exception:
            self.num_species = int(config.num_species)

        if getattr(config, "genus", False):
            try:
                self.num_genuses = int(np.array(config.num_genuses).sum())
            except Exception:
                self.num_genuses = int(config.num_genuses)

        # prepare one-hot columns only if needed
        if 'SpeciesOneHot' not in self.images_df.columns:
            self.images_df['SpeciesOneHot'] = [to_one_hot_label(int(r), self.num_species, out_type='torch') 
                                              for r in self.images_df['Species'].astype(int)]
        if getattr(config, "genus", False) and 'GenusOneHot' not in self.images_df.columns:
            self.images_df['GenusOneHot'] = [to_one_hot_label(int(r), self.num_genuses, out_type='torch') 
                                             for r in self.images_df['Genus'].astype(int)]

        # optional preload
        if getattr(self.config, "preload_data", False):
            print('Preloading images.')
            self.imarray = np.zeros((len(self.images_df), self.config.imsize, self.config.imsize, 3), dtype='uint8')
            for idx, impath in enumerate(tqdm(self.images_df['Id'])):
                img = load_image(impath)
                img = cv2.resize(img, (self.config.imsize, self.config.imsize), interpolation=cv2.INTER_AREA)
                self.imarray[idx, :, :, :] = img

    def __len__(self):
        return len(self.images_df)

    def __getitem__(self, idx):
        if self.config.preload_data:
            image = self.imarray[idx]
        else:
            imagename = self.images_df.loc[idx, 'Id']
            image = load_image(imagename)

        # square & resize
        image = make_square(image)
        if self.transformer:
            out = self.transformer(image=image)
            # albumentations pipeline may return dict {'image': ...} or a tensor/ndarray directly
            image = out['image'] if isinstance(out, dict) else out
            if isinstance(image, np.ndarray):
                img = image.astype('float32')
                # only scale if values are in 0..255 (uint8 or large max)
                if image.dtype == np.uint8 or img.max() > 1.5:
                    img = img / 255.0
                image = torch.from_numpy(img).permute(2, 0, 1)
            elif isinstance(image, torch.Tensor):
                # ensure float tensor and channel-first
                image = image.float()
                if image.ndim == 3 and image.shape[0] != 3:
                    # assume HWC -> CHW if necessary (rare when alb returns tensor)
                    image = image.permute(2, 0, 1)
                # if alb returned 0..255 range tensor, scale it
                if image.max() > 1.5:
                    image = image / 255.0
        else:
            image = transform.resize(image, (self.config.imsize, self.config.imsize), preserve_range=True)
            image = image.astype('float32') / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1)

        # label
        if self.one_hot_label:
            label = self.images_df.loc[idx, 'SpeciesOneHot']
            if getattr(self.config, "genus", False):
                label = (label, self.images_df.loc[idx, 'GenusOneHot'])
        else:
            label = int(self.images_df.loc[idx, 'Species'])
            if getattr(self.config, "genus", False):
                label = (label, int(self.images_df.loc[idx, 'Genus']))

        return image, label

    def getimage(self, idx):
        image, targets = self.__getitem__(idx)
        image = image.permute(1,2,0).numpy()
        imagename = self.images_df.loc[idx, 'Id']
        return image, targets, imagename

    def cmix(self, idx):
        # return a mixup image and target (uses global mixup_loader)
        return mixup_loader(idx, self.images_df)

def get_data_loaders(config, eval_mode=False, get_dataset=False, one_hot_labels=False, train_df=None,
                     valid_df=None, DatasetClass=MosDataset):
    '''sets up the torch data loaders for training'''
    if train_df is None:
        data_df = pd.read_csv(config.DATA_CSV_PATH)
        data_df['Id'] = data_df['Id'].apply(lambda x: os.path.join(config.data_path, x))
        data_df = data_df.sample(frac=1).reset_index(drop=True)
        train_df = data_df[data_df['Split'] == 'Train'].reset_index(drop=True)
        valid_df = data_df[data_df['Split'] == 'Valid'].reset_index(drop=True)

        if getattr(config, "known_only", False):
            train_df = train_df[train_df['Species'].apply(lambda x: x not in config.unknown_classes)].reset_index(drop=True)
            valid_df = valid_df[valid_df['Species'].apply(lambda x: x not in config.unknown_classes)].reset_index(drop=True)

    if getattr(config, "debug", False) and getattr(config, "reduce_dataset", False):
        train_df = train_df.loc[:200]

    if eval_mode:
        train_tf = alb_transform_test(config.imsize)
    else:
        train_tf = alb_transform_train(config.imsize, p=getattr(config, "augment_prob", 0.5))
    valid_tf = alb_transform_test(config.imsize)

    train_dataset = DatasetClass(config=config, data_df=train_df, transformer=train_tf, one_hot_label=one_hot_labels)
    valid_dataset = DatasetClass(config=config, data_df=valid_df, transformer=valid_tf, one_hot_label=one_hot_labels)

    if get_dataset:
        return train_dataset, valid_dataset

    train_sampler = SubsetRandomSampler(range(len(train_dataset)))
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False, sampler=train_sampler,
                              num_workers=getattr(config, "num_workers", 4), pin_memory=True, drop_last=False)

    valid_loader = DataLoader(valid_dataset, batch_size=config.batch_size, shuffle=False,
                              num_workers=getattr(config, "num_workers", 4), pin_memory=True, drop_last=False)

    return train_loader, valid_loader

def get_test_loader(config, test_df=None, DatasetClass=None, open_set=True):
    if test_df is None:
        data_df = pd.read_csv(config.DATA_CSV_PATH)
        data_df['Id'] = data_df['Id'].apply(lambda x: os.path.join(config.data_path, x))
        data_df = data_df.sample(frac=1).reset_index(drop=True)
        mask = (data_df['Split'] == 'ExtendedTest') | (data_df['Split'] == 'Test') 
        test_df = data_df[mask].reset_index(drop=True)
        # if getattr(config, "known_only", False):
        #     test_df = test_df[test_df['Species'].apply(lambda x: x not in config.unknown_classes)].reset_index(drop=True)

    # FIX: for inconsistent labeling in the new data partitioning.
    mask = test_df['Species'] == 20
    test_df.loc[mask, 'Species'] = 16

    test_tf = alb_transform_test(config.imsize)
    if DatasetClass is None:
        DatasetClass = MosDataset
    if open_set:
        # copy of config
        import copy
        config_t = copy.deepcopy(config)
        config_t.num_species = int(np.array(config_t.num_species).sum()) + 1  # add unknown class
        print(config_t.num_species)
        test_dataset = DatasetClass(config=config_t, data_df=test_df, transformer=test_tf)
    else:
        test_dataset = DatasetClass(config=config, data_df=test_df, transformer=test_tf)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False,
                             num_workers=getattr(config, "num_workers", 4), pin_memory=True, drop_last=False)
    return test_loader

def encode_label(genus, species, splen=31):
    return splen*genus + species

def decode_label(comblabel, splen=31):
    return (comblabel//splen, comblabel % splen)


#-------------------------------------------------------------------
# Karim dataset 
#-------------------------------------------------------------------
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class MosquitoCSVSet(Dataset):
    """Dataset reading images and labels from a CSV with Id, Split, Species_Name columns."""

    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

        # Map string labels to integers
        unique_labels = sorted(self.df['Species_Name'].unique())
        self.label2idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx2label = {v: k for k, v in self.label2idx.items()}

        # Replace label names with indices
        self.df['label'] = self.df['Species_Name'].map(self.label2idx)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, 'Id']
        label = self.df.loc[idx, 'label']

        # Load and preprocess image
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label).long()


def get_data_loaders_from_csv(df, config, img_height=224, img_width=224):
    """Create train, val, and test DataLoaders from a CSV split file."""

    # Define transforms (similar to your Keras ImageDataGenerator)
    train_tf = transforms.Compose([
        transforms.RandomRotation(20),
        transforms.RandomResizedCrop((img_height, img_width), scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                     std=(0.26862954, 0.26130258, 0.27577711))

    ])
    test_tf = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.CenterCrop((img_height, img_width)),
        transforms.ToTensor(),
       transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                     std=(0.26862954, 0.26130258, 0.27577711))

    ])

    # Split datasets by the "Split" column
    train_df = df[df['Split'].str.lower().str.contains('train', na=False)]
    val_df = df[df['Split'].str.lower().str.contains('val', na=False)]
    test_df = df[df['Split'].str.lower().str.contains('test', na=False)]

    loaders = {}

    if len(train_df) > 0:
        train_dataset = MosquitoCSVSet(train_df, transform=train_tf)
        val_dataset = MosquitoCSVSet(val_df, transform=test_tf) if len(val_df) > 0 else None

        loaders['train'] = DataLoader(train_dataset, batch_size=config.batch_size,
                                      shuffle=True, num_workers=config.num_workers, pin_memory=True)
        if val_dataset:
            loaders['val'] = DataLoader(val_dataset, batch_size=config.batch_size,
                                        shuffle=False, num_workers=config.num_workers, pin_memory=True)
    if len(test_df) > 0:
        test_dataset = MosquitoCSVSet(test_df, transform=test_tf)
        loaders['test'] = DataLoader(test_dataset, batch_size=config.batch_size,
                                     shuffle=False, num_workers=config.num_workers, pin_memory=True)

    return loaders

