from torchmetrics.classification import MulticlassF1Score
import warnings
import numpy as np
import torch
from torch import nn
import pytorch_lightning as pl
from timm import create_model
from ..utils.losses import MosLoss
from ..utils.ranger import Ranger
from transformers import get_linear_schedule_with_warmup
from timm.scheduler.cosine_lr import CosineLRScheduler
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SWINLightningModule(pl.LightningModule):
    def __init__(self, config, 
                 loss_func: str = 'ce',
                 ):
        super().__init__()
        self.save_hyperparameters()
        try:
            num_classes = int(np.array(config.num_species).sum())
        except Exception:
            num_classes = int(config.num_species)

        self.model = create_model('swin_base_patch4_window7_224', 
                                  num_classes=num_classes, 
                                  pretrained=True).to(device)
        self.num_classes = num_classes
        self.config = config
        if loss_func == 'mosloss':
            self.criterion = MosLoss(self.config) # gamma can be an issue.
        elif loss_func == 'ce':
            self.criterion = nn.CrossEntropyLoss()
    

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
        # Optimizer
        skip = {}
        skip_keywords = {}
        if hasattr(self.model, 'no_weight_decay'):
            skip = self.model.no_weight_decay()
        if hasattr(self.model, 'no_weight_decay_keywords'):
            skip_keywords = self.model.no_weight_decay_keywords()
        parameters = set_weight_decay(self.model, skip, skip_keywords)

        optimizer = torch.optim.AdamW(parameters, 
                                      betas=self.config.betas,
                                      eps=self.config.eps,
                                      lr=self.config.lr,
                                      weight_decay=self.config.weight_decay
                                      )
        
        # LR scheduler
        num_steps = int(self.config.n_iters_per_epoch * self.config.epochs)
        warmup_steps = int(self.config.n_iters_per_epoch * self.config.warmup_epochs)
        lr_scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_steps,
            cycle_mul=1.,
            lr_min=self.config.min_lr,
            warmup_lr_init=self.config.warmup_lr,
            warmup_t=warmup_steps,
            cycle_limit=1,
            t_in_epochs=False,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",        # step the scheduler every training step
                "frequency": 1,            # how often to update
                },
        }
    
    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step_update(self.trainer.global_step)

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
def set_weight_decay(model, skip_list=(), skip_keywords=()):
    has_decay = []
    no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or (name in skip_list) or \
                check_keywords_in_name(name, skip_keywords):
            no_decay.append(param)
            # print(f"{name} has no weight decay")
        else:
            has_decay.append(param)
    return [{'params': has_decay},
            {'params': no_decay, 'weight_decay': 0.}]

def check_keywords_in_name(name, keywords=()):
    isin = False
    for keyword in keywords:
        if keyword in name:
            isin = True
    return isin