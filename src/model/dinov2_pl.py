from torchmetrics.classification import MulticlassF1Score
import warnings
import numpy as np
import torch
from torch import nn
import pytorch_lightning as pl
from transformers import AutoModel
from ..utils.losses import MosLoss
from ..utils.ranger import Ranger
from transformers import get_cosine_schedule_with_warmup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# freeze backbone parameters except last N transformer blocks
# partial fine-tuning strategy inspired by https://arxiv.org/abs/2211.13227 (DINOv2 paper) 
def freeze_backbone(model, unfreeze_last_n=2):
    for p in model.backbone.parameters():
        p.requires_grad = False

    # unfreeze last N transformer blocks
    layers = model.backbone.encoder.layer
    for layer in layers[-unfreeze_last_n:]:
        for p in layer.parameters():
            p.requires_grad = True


class DinoClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-base")
        hidden_dim = self.backbone.config.hidden_size

        self.head = nn.Linear(hidden_dim, num_classes)
        self.head_2 = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, x):
        out = self.backbone(x)
        # feat = out.last_hidden_state[:, 0]  # CLS token
        # feat = out.last_hidden_state[:, 1:].mean(dim=1) # GAP over patch tokens
        cls = out.last_hidden_state[:, 0]  # CLS token
        patch_mean = out.last_hidden_state[:, 1:].mean(dim=1) # GAP
        feat = torch.cat([cls, patch_mean], dim=1) # pseudo-code for CLS+GAP head 
        return self.head_2(feat) 
        # return self.head(feat)


class DINOv2LightningModule(pl.LightningModule):
    def __init__(self, config, 
                 loss_func: str = 'ce',
                 ):
        super().__init__()
        self.save_hyperparameters()
        try:
            num_classes = int(np.array(config.num_species).sum())
        except Exception:
            num_classes = int(config.num_species)
        self.model = DinoClassifier(num_classes=num_classes)
        # freeze_backbone(self.model, unfreeze_last_n=6) # 2, 4, 6 or how about not freezing at all?

        self.num_classes = num_classes
        self.config = config
        if loss_func == 'mosloss':
            self.criterion = MosLoss(self.config) # gamma can be an issue.
        elif loss_func == 'ce':
            self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    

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

        # If labels are one-hot encoded, convert to indices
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

        # If labels are one-hot encoded, convert to indices
        if labels.dim() > 1 and labels.shape[1] > 1:
            labels = labels.argmax(dim=1)

        loss = self.criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        self.val_f1.update(preds, labels)
        self.log("val_loss_step", loss, on_step=False, prog_bar=True, logger=False)
        self.log("val_f1", self.val_f1.compute(), on_step=False, prog_bar=True, logger=False) # will see if still error.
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
        optimizer = torch.optim.AdamW([
            {"params": self.model.backbone.parameters(), "lr": self.config.lr_backbone},
            {"params": self.model.head.parameters(), "lr": self.config.lr_head},
        ], weight_decay=self.config.weight_decay)

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(self.config.warmup_ratio * total_steps)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            }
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


#----------------------------
