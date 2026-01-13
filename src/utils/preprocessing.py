# Owned by Johns Hopkins University, created prior to 5/28/2020
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from albumentations import ( ShiftScaleRotate,  RandomRotate90,
    Transpose, ShiftScaleRotate, Compose, Normalize, Resize,
    HorizontalFlip, VerticalFlip, OneOf
)
from albumentations.pytorch import ToTensorV2
from .misc import label_gen_np, SaltAndPepper, Presize

# from fastai.vision import (RandTransform, TfmCrop, TfmAffine, TfmLighting, TfmCoord, crop_pad,
#     dihedral_affine, symmetric_warp, rotate, zoom, brightness, contrast)

# https://pytorch.org/docs/master/torchvision/models.html
# torchvision_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                             std=[0.229, 0.224, 0.225])

# Use CLIP normalization values so both pipelines are consistent
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

torchvision_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

def train_transformer(imsize = 256):
    train_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((imsize, imsize)),
        transforms.RandomRotation(40.0),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),            # yields 0..1
        torchvision_normalize            # now uses CLIP mean/std
        ]) 
    return train_tf

def test_transformer(imsize = 256):
    test_tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((imsize, imsize)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        torchvision_normalize
        ]) 
    return test_tf

def alb_transform_train(imsize = 256, p=0.2):
    ''' Albumentations image transformations for training data 
    Methods used:
    Presize: zoom in randomly up to 2x, then resize to imsize x imsize
    Resize: resize to imsize x imsize
    RandomRotate90: rotate by 90 degrees randomly
    Flip: horizontal and vertical flip
    Transpose: transpose the image
    ShiftScaleRotate: random affine transformations
    Normalize: normalize to mean=0.5, std=0.5
    '''
    tf = OneOf([
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.5)
    ], p=1.0)

    albumentations_transform = Compose([
        Presize(zoom_limit=2.),
        Resize(imsize, imsize), 
        RandomRotate90(),
        tf,
        Transpose(),
        ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
        # Normalize(mean=CLIP_MEAN, std=CLIP_STD),   # alb normalizes (divides by 255 then applies mean/std)
        ToTensorV2()                                # return torch tensor CHW, float
    ], p=1)
    return albumentations_transform

def alb_transform_test(imsize = 256, p=1):
    albumentations_transform = Compose([
        Resize(imsize, imsize),
        # Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ToTensorV2()
    ], p=1)
    return albumentations_transform


def custom_over_sampler(df, factor=5, num_classes=10):
    worst_classes = [20, 27, 16, 26, 18, 17, 22,  6, 13, 12, 21, 19, 15, 25,
                        5, 11,  3, 24,  8,  4,  2,  7, 23,  9,  0, 14,  1, 10]
    cto = worst_classes[:num_classes]
    np_df = df['Target'].apply(label_gen_np)
    c = []
    for i in range(len(df)):
        if(np.any(np_df[i][cto] == 1)):
            c.append(i)
    df = df.append([df.iloc[c]]*(factor-1),ignore_index=True)
    return df

