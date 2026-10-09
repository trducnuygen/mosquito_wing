from torchmetrics.classification import MulticlassF1Score
import warnings
import numpy as np
import torch
import pytorch_lightning as pl
# from .xception import Xception
from .xception_3ch import xception2 as Xception
from ..utils.losses import MosLoss
from ..utils.ranger import Ranger

class XceptionLightningModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        try:
            num_classes = int(np.array(config.num_species).sum())
        except Exception:
            num_classes = int(config.num_species)
        self.model = Xception(num_classes=num_classes, pretrained=True)
        self.num_classes = num_classes
        self.config = config
        self.criterion = MosLoss(self.config) # gamma can be an issue.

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

    # ---------------- OPTIMIZATION ----------------
    def configure_optimizers(self):
        mom = getattr(self.config, "mom", 0.9)
        alpha = getattr(self.config, "alpha", 0.999)
        eps = getattr(self.config, "eps", 1e-7)
        # optimizer = torch.optim.Adam(self.parameters(), betas=(mom, alpha), eps=eps)
        # optimizer = Ranger(self.parameters(), betas=(mom, alpha), eps=eps)
        optimizer = torch.optim.AdamW(self.parameters(), 
                                      betas=(mom, alpha), eps=eps, 
                                      weight_decay=getattr(self.config, 
                                                           "weight_decay", 5e-4))
        self.optimizer = optimizer
        return optimizer

    # def on_fit_start(self):
    #     """Set up OneCycleLR after Trainer and dataloaders are fully initialized."""
    #     if not hasattr(self, "optimizer"):
    #         self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    #     steps_per_epoch = None
    #     try:
    #         if hasattr(self.trainer, "train_dataloader") and callable(self.trainer.train_dataloader):
    #             dl = self.trainer.train_dataloader()
    #             steps_per_epoch = len(dl)
    #         elif hasattr(self.trainer, "fit_loop") and hasattr(self.trainer.fit_loop, "_data_source"):
    #             ds = getattr(self.trainer.fit_loop._data_source, "dataloader", None)
    #             if ds is not None:
    #                 steps_per_epoch = len(ds())
    #         elif hasattr(self.trainer, "num_training_batches") and self.trainer.num_training_batches != float("inf"):
    #             steps_per_epoch = int(self.trainer.num_training_batches)

    #         if steps_per_epoch is None or steps_per_epoch == float("inf") or steps_per_epoch <= 0:
    #             raise ValueError(f"Invalid steps_per_epoch: {steps_per_epoch}")

    #         self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #             self.optimizer,
    #             max_lr=getattr(self.config, "max_lr", 0.01),
    #             epochs=self.trainer.max_epochs,
    #             steps_per_epoch=steps_per_epoch
    #         )
    #         print(f"✓ OneCycleLR activated: {self.trainer.max_epochs} epochs × {steps_per_epoch} steps per epoch")
    #     except Exception as e:
    #         self.scheduler = None
    #         print(f"⚠️ OneCycleLR could not be created: {e}")

    # def on_train_batch_end(self, outputs, batch, batch_idx):
    #     if hasattr(self, "scheduler") and self.scheduler is not None:
    #         self.scheduler.step()


def on_fit_start(self):
    """Set up CosineAnnealingLR after Trainer and dataloaders are fully initialized."""
    if not hasattr(self, "optimizer"):
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=getattr(self.config, "lr", 1e-3),
            weight_decay=getattr(self.config, "weight_decay", 5e-4),
        )

    try:
        max_epochs = self.trainer.max_epochs

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max_epochs,     # full cosine over all epochs
            eta_min=getattr(self.config, "min_lr", 1e-6),
        )

        print(f"✓ CosineAnnealingLR activated for {max_epochs} epochs")

    except Exception as e:
        self.scheduler = None
        print(f"⚠️ CosineAnnealingLR could not be created: {e}")


def on_train_epoch_end(self):
    if hasattr(self, "scheduler") and self.scheduler is not None:
        self.scheduler.step()
