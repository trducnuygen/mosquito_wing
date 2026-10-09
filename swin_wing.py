import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import argparse
# from src.model.xception_pl import XceptionLightningModule
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

import torch
from torchvision.transforms import v2 as T
import os
import albumentations as A
from torch.utils.data import Dataset, DataLoader
import skimage as ski
from PIL import Image
from pytorch_lightning import seed_everything
from sklearn.utils import compute_sample_weight
import torchvision.transforms as transforms
from pathlib import Path
import cv2
from tqdm import tqdm


from src.utils.imaging import pad_and_resize, pad_and_resize2
from src.model.swin_b_pl import SWINLightningModule
from configs.wing_config import config

parser = argparse.ArgumentParser(description='Train SWIN model on the mosquito wing dataset.')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
parser.add_argument('--fold', type=int, default=0, help='Fold number to train on.')

args = parser.parse_args()

seed_everything(args.seed, workers=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_path = './wing/'
FOLD = args.fold
config.model_name = 'swin_b'
print(FOLD)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

## data
csv_path = 'wings_annotation.csv'
df = pd.read_csv(csv_path)
data_df = df.copy()


data_df['Id'] = data_df['Id'].apply(lambda x: os.path.join(data_path, x))
data_df.drop(columns=['Specimen_Id', 'Genus_Name', 'Subspecies_Name', 'Block'], inplace=True)

data_df = data_df.sample(frac=1).reset_index(drop=True)

data_fold = data_df[data_df['Fold'] == FOLD].reset_index(drop=True)


train_df = data_fold[data_fold['Split'] == 'train'].reset_index(drop=True)
val_df = data_fold[data_fold['Split'] == 'val'].reset_index(drop=True)

print("Value counts of Split column in data_fold:")
print(data_fold.Split.value_counts())

print(f"sample train ID: {train_df['Id'].iloc[0]}")

train_species = train_df['Species_Name'].unique().tolist()
val_species = val_df['Species_Name'].unique().tolist()
tune_species = data_fold[data_fold['Split'] == 'tune']['Species_Name'].unique().tolist()

# intersect species between train and val
common_species = list(set(train_species).intersection(set(val_species)))

# print(f"Common species: {common_species}")
print(f"Number of common species: {len(common_species)}")

print(f"Number of species in train: {len(train_species)}")
print(f"Number of species in val: {len(val_species)}")
print(f"Number of species in tune: {len(tune_species)}")

# assert that number of common species is equal to the number of species in train and val
assert len(common_species) == len(train_species) == len(val_species), "Number of common species is not equal to the number of species in train and val"

# process labels
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False)
train_label_list = ohe.fit_transform(train_df['Species_Name'].values.reshape(-1,1)).astype(np.uint8)
val_label_list = ohe.transform(val_df['Species_Name'].values.reshape(-1,1)).astype(np.uint8)

# Data Loading Parameters
image_height, image_width = 192, 384
imsize = config.imsize

# Augmentation Parameters
brightness = 0.25
contrast = 0.25
saturation = 0.25
hue = 0.25
sharpness_factor = 1.25
zoom_factor = 1.2
degree_factor = 5

# Training Parameters
epochs = config.epochs
batch_size = config.batch_size
learning_rate = config.lr
warmup_epochs = 3
warmup_factor = .1
label_smoothing = .1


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
        # if path has "\\" replace with "/"
        impath = impath.replace("\\", "/")

        impath = impath.replace('small_wing', 'Culicidae')
        img = np.asarray(Image.open(impath))

        # input = self.imarray[idx,:,:,:3].astype('float32') / 255
        # mask = self.imarray[idx,:,:,3] > 0

        input = img / 255
        # input = self.pad_to_square(torch.tensor(input), max_dim)
        input = pad_and_resize2(torch.tensor(input, dtype=torch.float32), imsize)

        output = self.label_list[idx]

        if self.color_transforms is not None:
            input = self.color_transforms(image=input.astype('float32'))["image"]

        input = self.input_transforms(input)
        # mask = self.input_transforms(mask)
        
        input = self.CLAHE_transform(input)
        # print(input.shape)        
        
        # # for batch processing
        # # input[~mask.squeeze(0)] = 0
        input = input.unsqueeze(0).repeat(3, 1, 1)

        if self.geo_transforms is not None:
            input = self.geo_transforms(input)
        # normalization goes at the end
        input = T.functional.normalize(input, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        return input, output


# Compute Sample Weights
sample_weights = compute_sample_weight('balanced', train_label_list)
sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(train_label_list), replacement=True)
# print(ohe.categories_)

# Define the transformations

input_trans = transforms.Compose([transforms.ToTensor(), transforms.Resize((imsize, imsize))])
# input_trans = transforms.Compose([transforms.ToTensor(), transforms.Resize((image_height, image_width))])  # --- IGNORE ---

# Updated transforms pipeline
color_trans = A.Compose([
    # Image Capture Variance
    # A.Resize(image_height, image_width, p=1),
    A.Resize(imsize, imsize, p=1),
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
                                transforms.Resize((imsize, imsize)),
                                # transforms.Resize((image_height, image_width)),  # --- IGNORE ---
                                T.RandomHorizontalFlip(p=0.5),
                                T.RandomRotation(degrees=4),])


# Create an instance of the CustomDataset
train_dataset = CustomDataset(train_df, train_label_list, input_trans, color_trans, geo_trans)
val_dataset = CustomDataset(val_df, val_label_list, input_trans)

# Create a DataLoader for the dataset
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size)


im = train_dataset[0][0]
print(im.shape)
plt.imshow(im.permute(1, 2, 0).numpy())
# plt.imshow(im)
plt.savefig('./test_preprocess_pipeline_img.png')

print(f"{len(ohe.categories_[0])} species in train dataset")

from pytorch_lightning.callbacks import EarlyStopping

# num_classes = int(np.array(config.num_species).sum())
config.num_species = len(ohe.categories_[0])
# model = XceptionLightningModule(config)
model = SWINLightningModule(config)
# model_name = 'xception'
model_name = 'swin_b'
ckpt_dir= './checkpoints'

def callbacks():
    checkpoint_callback = ModelCheckpoint(
        monitor='val_f1',                    # now val_f1 is correctly logged
        dirpath=os.path.join(ckpt_dir, f'{model_name}_wing_fold{FOLD}'),
        filename= model_name + '-{epoch:02d}-{val_f1:.4f}',  # more precision helps ranking
        save_top_k=2,                        # keep best 2 checkpoints
        mode='max',                          # higher F1 = better
        save_last=True,                      # also keep the final epoch
        auto_insert_metric_name=False,       # cleaner filenames
        every_n_epochs=1,                    # evaluate each epoch
        verbose=True
    )

    early_stopping = EarlyStopping(
        monitor='val_f1',                    
        patience=30,                         
        mode='max',
        verbose=True
    )

    # return [checkpoint_callback, early_stopping]
    return [checkpoint_callback]

for X, y in train_dataloader:
    print(X.shape)
    print(y.shape) # OHE
    break

trainer = pl.Trainer(
    accelerator="gpu",
    precision="16-mixed",
    max_epochs=config.epochs,
    logger=True,
    deterministic=True, 
    callbacks=callbacks(),
    # gradient_clip_val=1.0,           # clip by global norm (set value you prefer)
    # gradient_clip_algorithm="norm",  # "norm" or "value"
)

trainer.fit(
    model=model,
    train_dataloaders=train_dataloader,
    val_dataloaders=val_dataloader,
    # ckpt_path="D:\\a_duc_nt\\mosquito_wing\\checkpoints\\swin_b_wing_fold1\\last.ckpt"
)

print("Training completed.")