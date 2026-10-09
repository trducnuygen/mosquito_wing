import matplotlib.pyplot as plt
import pandas as pd
import argparse
from src.model.xception_pl import XceptionLightningModule
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
import os
from pytorch_lightning import seed_everything

from pytorch_lightning.callbacks import EarlyStopping
from configs.wing_config import config
import src.utils.data_prep as dp

parser = argparse.ArgumentParser(description='Train Xception model on the mosquito wing dataset.')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
parser.add_argument('--fold', type=int, default=0, help='Fold number to train on.')

args = parser.parse_args()

seed_everything(args.seed, workers=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_path = './wing/'
FOLD = args.fold
config.model_name = 'xception'
print(FOLD)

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
c_test_df = data_fold[data_fold['Split'] == 'test'].reset_index(drop=True)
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

train_loader, val_loader, test_loader = dp.get_dataloaders(train_df=train_df, 
                                              val_df=val_df, 
                                              test_df=c_test_df, 
                                              batch_size=config.batch_size)

im = train_loader.dataset[0][0]
print(im.shape)
plt.imshow(im.permute(1, 2, 0).numpy())
# plt.imshow(im)
plt.savefig('./test_preprocess_pipeline_img.png')

# print(f"{len(ohe.categories_[0])} species in train dataset")


# num_classes = int(np.array(config.num_species).sum())
config.num_species = len(train_species)
# model = XceptionLightningModule(config)
model = XceptionLightningModule(config)
ckpt_dir= './checkpoints'

def callbacks():
    checkpoint_callback = ModelCheckpoint(
        monitor='val_f1',                    # now val_f1 is correctly logged
        dirpath=os.path.join(ckpt_dir, f'{config.model_name}_wing_fold{FOLD}'),
        filename= config.model_name + '-{epoch:02d}-{val_f1:.4f}',  # more precision helps ranking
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

for X, y in train_loader:
    print(X.shape)
    print(y.shape) # OHE
    break

trainer = pl.Trainer(
    accelerator="gpu",
    precision="16-mixed",
    max_epochs=config.epochs,
    logger=True,
    deterministic=True,  # maybe we should add this
    callbacks=callbacks(),
    # gradient_clip_val=1.0,           # clip by global norm (set value you prefer)
    # gradient_clip_algorithm="norm",  # "norm" or "value"
)

trainer.fit(
    model=model,
    train_dataloaders=train_loader,
    val_dataloaders=val_loader,
    # ckpt_path="D:\\a_duc_nt\\mosquito_wing\\checkpoints\\xception_wing_fold{args.fold}\\last.ckpt"
)

print("Training completed.")