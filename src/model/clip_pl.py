from torchmetrics.classification import MulticlassF1Score
import warnings
import numpy as np
import torch
from torch import nn
import pytorch_lightning as pl
from .clip import CLIPClassifier
from ..utils.losses import MosLoss
from ..utils.ranger import Ranger
from transformers import get_linear_schedule_with_warmup

class CLIPLightningModule(pl.LightningModule):
    def __init__(self, config, 
                 dataset: str = "datacomp_xl_s13b_b90k",
                 model_name: str = "ViT-L-14",
                 head_version: int = 7,
                 hd_lr: float = 3e-4,
                 hd_wd: float = 1e-5,
                 loss_func: str = 'ce',
                 warm_up_steps: int = 2000,
                 max_steps: int = 12400,
                 ):
        super().__init__()
        self.save_hyperparameters()
        try:
            num_classes = int(np.array(config.num_species).sum())
        except Exception:
            num_classes = int(config.num_species)

        self.model = CLIPClassifier(n_classes=num_classes,
                                    model_name=model_name,
                                    data=dataset,
                                    head_version=head_version,
                                    hd_lr=hd_lr,
                                    hd_wd=hd_wd)
        self.num_classes = num_classes
        self.config = config
        if loss_func == 'mosloss':
            self.criterion = MosLoss(self.config) # gamma can be an issue.
        elif loss_func == 'ce':
            self.criterion = nn.CrossEntropyLoss()
        
        if max_steps is not None:
            self.max_steps = max_steps
        
        self.warm_up_steps = warm_up_steps

        # F1 metrics
        self.train_f1 = MulticlassF1Score(num_classes=self.num_classes, average='macro')
        self.val_f1 = MulticlassF1Score(num_classes=self.num_classes, average='macro')

        # placeholders for epoch-level stats
        self._train_loss_epoch = None
        self._val_loss_epoch = None
        self._train_f1_epoch = None
        self._val_f1_epoch = None

    def forward(self, x):
        return self.model(x)

    # ---------------- TRAINING ----------------
    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)

        if labels.dim() > 1 and labels.shape[1] > 1:
            labels = labels.argmax(dim=1)

        loss = self.criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        self.train_f1.update(preds, labels)
        self.log("train_loss_step", loss, on_step=True, prog_bar=True, logger=False)

        return loss

    def on_train_epoch_end(self):
        self._train_f1_epoch = self.train_f1.compute()
        self.train_f1.reset()

        loss_mean = self.trainer.callback_metrics.get("train_loss_step", None)
        if loss_mean is not None:
            self._train_loss_epoch = float(loss_mean.detach().cpu())

    # ---------------- VALIDATION ----------------
    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)
        if labels.dim() > 1 and labels.shape[1] > 1:
            labels = labels.argmax(dim=1)

        loss = self.criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        self.val_f1.update(preds, labels)
        self.log("val_loss_step", loss, on_step=False, prog_bar=True, logger=False)
        self.log("val_f1", self.val_f1(preds, labels), on_step=False, prog_bar=True, logger=False) # will see if still error.
        return loss

    def on_validation_epoch_end(self):
        self._val_f1_epoch = self.val_f1.compute()
        self.val_f1.reset()

        loss_mean = self.trainer.callback_metrics.get("val_loss_step", None)
        if loss_mean is not None:
            self._val_loss_epoch = float(loss_mean.detach().cpu())

        
        # ---- unified epoch logging ----
        if all(v is not None for v in [
            self._train_loss_epoch, self._val_loss_epoch,
            self._train_f1_epoch, self._val_f1_epoch
        ]):
            self.log_dict({
                "train_loss": self._train_loss_epoch,
                "val_loss": self._val_loss_epoch,
                "train_f1": self._train_f1_epoch,
                "val_f1": self._val_f1_epoch
            }, prog_bar=True, logger=True)
        else:
            warnings.warn("Epoch-end metrics incomplete — skipped unified log entry.")


    # Configs
    def configure_optimizers(self):
        # LLRD
        optimizer = torch.optim.AdamW(build_llrd_params(
            self.model,
            base_lr=self.config.lr,
            layer_decay=0.75), weight_decay=0.01)
        # scheduler for transformers
            # Scheduler for transformers (linear warmup + decay)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warm_up_steps,
            num_training_steps=self.max_steps
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",        # step the scheduler every training step
                "frequency": 1,            # how often to update
                "name": "linear_warmup",   # optional: for logging
            },
        }


    def on_epoch_end(self):
        opt = self.optimizers(use_pl_optimizer=True)
        self.log("lr", opt.param_groups[0]["lr"])

    def on_before_optimizer_step(self, optimizer):
        # Compute norm before clipping (for logging)
        parameters = [p for p in self.parameters() if p.grad is not None]
        grad_norm = torch.norm(torch.stack([
            torch.norm(p.grad.detach(), 2) for p in parameters
        ]), 2)
        self.log("grad_norm", grad_norm, on_step=True, prog_bar=False, logger=True)

        # Then clip gradients if needed
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)

def get_vit_layer_id(name: str, num_blocks: int = 24) -> int:
    if "transformer.resblocks" in name:
        return int(name.split("transformer.resblocks.")[1].split(".")[0]) + 1
    elif "ln_post" in name:
        return num_blocks + 1
    else:
        return 0

def no_weight_decay(name: str, param) -> bool:
    if param.ndim == 1:
        return True
    if name.endswith(".bias"):
        return True
    if "ln" in name.lower():
        return True
    return False


def build_llrd_params(
    model,
    base_lr=5e-5,
    layer_decay=0.75,
    head_lr=3e-4,
    weight_decay=0.01,
    head_weight_decay=1e-4,
):
    param_groups = []
    num_blocks = 24
    max_layer_id = num_blocks + 1

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Head
        if name.startswith("label"):
            param_groups.append({
                "params": param,
                "lr": head_lr,
                "weight_decay": 0.0 if no_weight_decay(name, param) else head_weight_decay,
            })
            continue

        # Backbone
        layer_id = get_vit_layer_id(name, num_blocks)
        scale = layer_decay ** (max_layer_id - layer_id)
        lr = base_lr * scale

        param_groups.append({
            "params": param,
            "lr": lr,
            "weight_decay": 0.0 if no_weight_decay(name, param) else weight_decay,
        })

    return param_groups

