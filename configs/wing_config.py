# Owned by Johns Hopkins University, created prior to 5/28/2020
import numpy as np
import os
import cv2
from easydict import EasyDict
config = EasyDict()
# FOLD=4
FOLD=0
# FOLD=1
# FOLD=2
# FOLD=3
config.fold = FOLD
config.model_name = "xception"  # xception / swin_b / clip # placeholder for efficientnet
# config.model_name = "swin_b"  # xception / swin_b / clip
# config.model_name = "clip"  # xception / swin_b / clip
# config.model_name = "dinov2"  # xception / swin_b / clip / dinov2
# config.exp_name = f'wing/{config.model_name}/fold{FOLD}'
config.desc = "closed classification"
config.pretrained = True
config.preload_data = False	
config.fp16 = False
# config.num_workers = 4
config.fastai_data = False
config.one_hot_labels = False
if config.fastai_data:
	config.one_hot_labels = False
config.debug = False
# config.debug = True     ; config.reduce_dataset = False

config.data_path = '.\\wing\\'  # <-- add this to the front of each image path in the csv



config.loss_dict = {"FocalLoss": {'weight': 1.0, 'mag_scale': 1.0, 'gamma': 0}}

if config.model_name == 'xception':
    config.optimizer = "AdamW"
    config.lr = 1e-3
    config.lr_finetune = 1e-4
    config.weight_decay = 5e-4
    config.alpha = 0.99
    config.mom = 0.9 # Momentum
    config.eps = 1e-6
    config.sched_type = "one_cycle" # LR schedule type (one_cycle/flat_and_anneal)
    config.batch_size = 32
    config.epochs = 60
    config.imsize = 299

elif config.model_name == 'swin_b':
    config.imsize = 224

    config.optimizer = "adamw"
    config.mom = 0.9
    config.eps = 1e-8
    config.betas = (0.9, 0.999)

    config.lr = 5e-4
    config.warmup_lr = 5e-7
    config.weight_decay = 0.05
    config.sched_type = "cosine"
    config.batch_size = 32
    config.epochs = 100
    config.warmup_epochs = 20
    config.min_lr = 5e-6
    config.n_iters_per_epoch = 9722 / config.batch_size # number of training samples / batch size

elif config.model_name == 'dinov2':
    config.imsize = 224 

    config.optimizer = "adamw"
    config.mom = 0.9
    config.eps = 1e-8
    config.betas = (0.9, 0.999)

    config.lr_backbone = 1e-5 # 5e-4 is too aggressive for unfrozen dino, maybe 1e-4 or 5e-5?
    config.lr_head = 1e-3
    config.weight_decay = 0.05
    config.sched_type = "cosine"
    config.batch_size = 32
    config.epochs = 100
    config.warmup_ratio = 0.1
    

# config.augment_prob = 0.9
config.blend_params = {
    'size': .15,            # range(0.-1.) You can indicate the size of the patched area/s
    'alpha': 1.,           # This is used to define a proba distribution
    'fixed_proba': 0,      # This overrides alpha proba distribution. Will fix the % of the image that is modified
    'grid': True,          # Determine if patches may overlap or not. With True they do not overlap
    'blend_type': 'cut',   # Options: 'zero', 'noise', 'mix', 'cut', 'random'
    'same_size': False,     # All patches may have the same size or not
    'same_crop': False,    # Cropping patches are from the same subregion as input patches (only with 'mix' and 'cut')
    'same_image': False,   # Cropping patches will be from the same or different images (only with 'mix' and 'cut')
}

config.swa = False
config.cosine_annealing = False
config.drop_rate = 0


config.genus = False
# config.genus_weight = 0
# config.species_on = 100

config.phone_additions = False
config.False_additions = False
config.mixup = 0.4
config.ricap = 0    # 0.3
config.ann_start = 0.7 # Annealing start

config.lrfinder = False # Run learning rate finder
config.dump = 0 # Print model; don't train"
# config.log_file = "./logs/{}".format(config.exp_name) # Log file name

if config.debug:
    config.wandb = False
