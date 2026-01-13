"""
Quick structural test for the patched Xception + MosDataset + FocalLoss Lightning pipeline.
No real data is needed.  Run:
    python test_pipeline.py
"""

import torch
import pandas as pd
from types import SimpleNamespace

# ---------------------------------------------------------------------
# Import your modules (adjust package paths if they live in a folder)
# ---------------------------------------------------------------------
from xception_pl import XceptionLightningModule
from dataloader import MosDataset
from losses import FocalLoss

# ---------------------------------------------------------------------
# 1. Fake config object
# ---------------------------------------------------------------------
config = SimpleNamespace(
    num_species=[5],          # 5 classes
    num_genuses=[2],
    imsize=224,
    batch_size=4,
    data_path="./data/",
    mixup=False,
    genus=False,
    preload_data=False,
    mom=0.9,
    alpha=0.999,
    eps=1e-8
)

# ---------------------------------------------------------------------
# 2. Dummy dataframe simulating dataset entries
# ---------------------------------------------------------------------
num_samples = 12
df = pd.DataFrame({
    "Id": [f"fake_path_{i}.jpg" for i in range(num_samples)],
    "Species": [i % 5 for i in range(num_samples)],
    "Genus": [i % 2 for i in range(num_samples)]
})

# ---------------------------------------------------------------------
# 3. Monkey-patch the load_image in MosDataset to skip actual I/O
# ---------------------------------------------------------------------
import dataloader
def fake_load_image(impath, pil=False):
    # Return synthetic 3-channel RGB image (HWC)
    return (torch.rand(224, 224, 3) * 255).byte().numpy()
dataloader.load_image = fake_load_image

# ---------------------------------------------------------------------
# 4. Instantiate dataset and dataloader
# ---------------------------------------------------------------------
dataset = MosDataset(config=config, data_df=df, transformer=None, one_hot_label=False)
sample_img, sample_label = dataset[0]
print("✓ Dataset item shapes:", sample_img.shape, type(sample_label), sample_label)

loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size)
batch = next(iter(loader))
print("✓ Batch image tensor:", batch[0].shape, "labels:", batch[1].shape if isinstance(batch[1], torch.Tensor) else type(batch[1]))

# ---------------------------------------------------------------------
# 5. Test FocalLoss separately
# ---------------------------------------------------------------------
loss_fn = FocalLoss()
logits = torch.randn(8, 5)          # 8 samples, 5 classes
targets = torch.randint(0, 5, (8,)) # class indices
loss_val = loss_fn(logits, targets)
print("✓ FocalLoss computed:", float(loss_val))

# ---------------------------------------------------------------------
# 6. Test LightningModule forward and training_step
# ---------------------------------------------------------------------
model = XceptionLightningModule(config)
fake_inputs = torch.randn(config.batch_size, 3, config.imsize, config.imsize)
fake_labels = torch.randint(0, 5, (config.batch_size,))

with torch.no_grad():
    outputs = model(fake_inputs)
print("✓ Model forward output:", outputs.shape)

batch = (fake_inputs, fake_labels)
loss = model.training_step(batch, 0)
print("✓ training_step loss:", float(loss))

print("\nAll structural tests passed ✔️")
