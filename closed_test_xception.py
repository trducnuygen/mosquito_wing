import pandas as pd
import argparse

from tqdm import tqdm
from src.model.xception_pl import XceptionLightningModule
import torch
import os
from pytorch_lightning import seed_everything
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

from configs.wing_config import config
import src.utils.data_prep as dp

parser = argparse.ArgumentParser(description='Train Xception model on the mosquito wing dataset.')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
parser.add_argument('--fold', type=int, default=0, help='Fold number to train on.')


args = parser.parse_args()

### Input ckpt.
xception_path = "checkpoints\\xception_wing_fold0\\xception-41-0.9481.ckpt"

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

config.num_species = len(train_species)
model = XceptionLightningModule.load_from_checkpoint(
    xception_path,
    config=config,
    map_location=DEVICE
)

y_trues = []
y_preds = []
model.eval()
with torch.no_grad():
    for batch, (X, y) in enumerate(tqdm(test_loader)):
        X, y = X.to(DEVICE), y.to(DEVICE)
        outputs = model(X)
        _, predicted = torch.max(outputs, 1)
        y_trues.extend(y.cpu().numpy())
        y_preds.extend(predicted.cpu().numpy())

acc = accuracy_score(y_trues, y_preds)
f1 = f1_score(y_trues, y_preds, average='macro')
prec = precision_score(y_trues, y_preds, average='macro')
rec = recall_score(y_trues, y_preds, average='macro')

print(f'Accuracy: {acc:.4f}')
print(f'F1 Score: {f1:.4f}')
print(f'Precision: {prec:.4f}')
print(f'Recall: {rec:.4f}')
print(classification_report(y_trues, y_preds, target_names=train_species))
save_path = f'./xception_wing_fold{FOLD}_test_results.csv'

results_df = pd.DataFrame({
    'Accuracy': [acc],
    'F1_Score': [f1],
    'Precision': [prec],
    'Recall': [rec]
})
results_df.to_csv(save_path, index=False)