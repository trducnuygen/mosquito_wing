import numpy as np
from configs.wing_config import config
import torch
from torchvision.transforms import v2 as T
import os
import albumentations as A
from torch.utils.data import Dataset, DataLoader
import skimage as ski
from PIL import Image
from sklearn.utils import compute_sample_weight

# Data Loading Parameters
image_height, image_width = 192, 384
imsize = config.imsize
batch_size = config.batch_size
print('prep FOLD:', config.fold)

# Augmentation Parameters
brightness = 0.25
contrast = 0.25
saturation = 0.25
hue = 0.25
sharpness_factor = 1.25
zoom_factor = 1.2
degree_factor = 5

from pathlib import Path
import cv2
from tqdm import tqdm
from src.utils.imaging import pad_and_resize, pad_and_resize2

max_dim = max(image_height, image_width)
class CustomDataset(Dataset):
    def __init__(self, data_df, label_list,
                input_transforms,
                color_transforms=None,
                geo_transforms=None):

        # Initialize the list of files and labels
        self.data_df = data_df
        self.input_transforms = input_transforms
        self.color_transforms = color_transforms
        self.geo_transforms = geo_transforms
        self.label_list = label_list


    def __len__(self):
        return len(self.label_list)

    def CLAHE_transform(self, image):
            # redice dimension
            image = torch.mean(image, dim=0).numpy()
            # apply CLAHE
            equalized_img = ski.exposure.equalize_adapthist(image, clip_limit=.5, nbins=32) # prevous was clip=.6, nbins=48
            # Use mediean filter to reduce noise
            equalized_img = ski.filters.median(equalized_img, ski.morphology.disk(2))

            return torch.tensor(equalized_img, dtype=torch.float32)

    def pad_to_square(self, img, target_dim):
        """
        Pad image to square while preserving aspect ratio.
        Centers the image with black padding.
        For 192x384 image, adds 96px padding top and bottom to make 384x384.
        """
        h, w = img.shape[:2]
        
        # Create square canvas with black background
        padded = np.zeros((target_dim, target_dim, 3), dtype='uint8')
        padded = torch.tensor(padded, dtype=torch.float32)
        
        # Calculate padding offsets to center the image
        y_offset = (target_dim - h) // 2  # (384-192)//2 = 96
        x_offset = (target_dim - w) // 2  # (384-384)//2 = 0
        
        # Place original image in center
        padded[y_offset:y_offset+h, x_offset:x_offset+w] = img
        
        return padded
    
    def __getitem__(self, idx):
        # Background Removal, Color Augmentation, Greyscale, CLAHE
        impath = self.data_df['Id'].iloc[idx]

        impath = impath.replace('small_wing', 'Culicidae')
        img = np.asarray(Image.open(impath)) # 3 channel RGB
        # print(img.shape)
        mask = np.any(img != 0, axis=-1)
        # print(mask.shape)

        # input = self.imarray[idx,:,:,:3].astype('float32') / 255
        # mask = self.imarray[idx,:,:,3] > 0

        input = img / 255
        # input = self.pad_to_square(torch.tensor(input), max_dim)
        # input = pad_and_resize2(torch.tensor(input, dtype=torch.float32), imsize)

        output = self.label_list[idx]

        if self.color_transforms is not None:
            input = self.color_transforms(image=input.astype('float32'))["image"]

        input = self.input_transforms(input)
        mask = self.input_transforms(mask)
        
        input = self.CLAHE_transform(input)
        # print(input.shape)
        
        
        # # for batch processing
        input[~mask.squeeze(0)] = 0
        input = input.unsqueeze(0)
        # input = input.unsqueeze(0).repeat(3, 1, 1)

        if self.geo_transforms is not None:
            input = self.geo_transforms(input)

        return input, output
    
# Define the transformations
import torchvision.transforms as transforms
input_trans = transforms.Compose([transforms.ToTensor(), transforms.Resize((image_height, image_width))])
# input_trans = transforms.Compose([transforms.ToTensor(), transforms.Resize((image_height, image_width))])  # --- IGNORE ---

# Updated transforms pipeline
color_trans = A.Compose([
    # Image Capture Variance
    # A.Resize(image_height, image_width, p=1),
    A.Resize(image_height, image_width, p=1),
    A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=.5),
    A.PlanckianJitter(p=.5),
    A.ImageCompression(quality_range=(75, 100), p=.25),
    A.Defocus(radius=(1, 3), p=.25),
    A.RandomGamma(gamma_limit=(80, 120), p=.25),
    A.MotionBlur(blur_limit=(3, 3), p=.25),
    A.Downscale(scale_range=(0.75, 1.0), p=.25),
    # Color Changes
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2, p=.5),
    A.ChannelDropout(channel_drop_range=(1, 1), p=.25),
    # Noise
    A.MultiplicativeNoise(multiplier=(0.9, 1.1), per_channel=True, p=.25),
])

geo_trans = transforms.Compose([T.RandomZoomOut(fill=0, side_range=(1, 1.1), p=0.75),
                                transforms.Resize((image_height, image_width)),
                                # transforms.Resize((image_height, image_width)),  # --- IGNORE ---
                                T.RandomHorizontalFlip(p=0.5),
                                T.RandomRotation(degrees=4),])

def get_dataloaders(train_df, val_df, test_df, batch_size, return_dict=False):
    # extract labels
    # 1. Define known classes explicitly and stably
    train_species = sorted(train_df['Species_Name'].unique())

    # 2. Build mapping
    species_to_idx = {s: i for i, s in enumerate(train_species)}
    K = len(train_species)

    # 3. Encode training labels (closed-set)
    train_label_list = train_df['Species_Name'].map(species_to_idx).to_numpy()

    # 4. Encode test labels (open-set)
    test_label_list = test_df['Species_Name'].map(
        lambda s: species_to_idx.get(s, K)
    ).to_numpy()

    # Create datasets
    train_dataset = CustomDataset(train_df, train_label_list, input_trans, color_trans, geo_trans)
    test_dataset = CustomDataset(test_df, test_label_list, input_trans)

    # Compute Sample Weights
    sample_weights = compute_sample_weight('balanced', train_label_list)
    sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(train_label_list), replacement=True)
    
    # Dataloaders
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, pin_memory=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    if val_df is not None:
        # 4.5. Optional val set encoding for the sake of it
        val_label_list = val_df['Species_Name'].map(
            lambda s: species_to_idx.get(s, K)
        ).to_numpy()
        val_dataset = CustomDataset(val_df, val_label_list, input_trans)
        val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
        if return_dict:
            return train_dataloader, val_dataloader, test_dataloader, species_to_idx
        else:
            return train_dataloader, val_dataloader, test_dataloader
    else:
        if return_dict:
            return train_dataloader, None, test_dataloader, species_to_idx
        else:
            return train_dataloader, None, test_dataloader