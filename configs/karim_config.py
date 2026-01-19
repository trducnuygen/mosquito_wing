# Owned by Johns Hopkins University, created prior to 5/28/2020
import numpy as np
import os
import cv2
from easydict import EasyDict
config = EasyDict()
FOLD=1

config.exp_name = f'karim/{config.model_name}/fold{FOLD}'
config.model_name = "swin_b"
config.desc = "closed classification"
config.pretrained = True
config.preload_data = False
config.wandb = True		# "Vectech Classification - Network of Experts"
config.gpu = None
config.fp16 = False
config.num_workers = 4
config.fastai_data = False
config.one_hot_labels = False
if config.fastai_data:
	config.one_hot_labels = False
config.debug = False
# config.debug = True     ; config.reduce_dataset = False


# config.DATA_CSV_PATH = 'data/reduced_training/reduced_split_fold1.csv'
config.DATA_CSV_PATH = '.\\data\\annotations_karim.csv' # <--paper datasplit location
config.data_path = '.\\data\\'  # <-- add this to the front of each image path in the csv
config.class_map = ['Aedes Aegypti', 
                    'Aedes Albopictus', 
                    'Anopheles Albimanus', 
                    'Anopheles Arabiensis', 
                    'Anopheles Atroparvus', 
                    'Anopheles Coluzzi', 
                    'Anopheles Farauti', 
                    'Anopheles Freeborni', 
                    'Anopheles Stephensi', 
                    'Culex Quinquefasciatus',
                    'Unknown']

# config.class_map = ['aedes','anopheles', 'culex', 'psorophora', 'mosquito']
config.class_map = [(i, config.class_map[i]) for i in range(len(config.class_map))]
config.unknown_classes = [10]
config.known_only = True

# config.num_genuses = 6
config.num_species = np.array([10 if config.known_only else 11]) # one-hot vector
# config.sphead_scaling = 1
# config.nofe_head_design = "combined" # separate or combined

config.loss_dict = {"FocalLoss": {'weight': 1.0, 'mag_scale': 1.0, 'gamma': 0}}

if config.model_name == 'xception':
    config.optimizer = "ranger"
    config.lr = 1e-2
    config.lr_finetune = 1e-4
    config.weight_decay = 1e-2
    config.alpha = 0.99
    config.mom = 0.9 # Momentum
    config.eps = 1e-6
    config.sched_type = "one_cycle" # LR schedule type (one_cycle/flat_and_anneal)
    config.batch_size = 4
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
    config.batch_size = 8
    config.epochs = 150
    config.warmup_epochs = 20
    config.min_lr = 5e-6
    config.n_iters_per_epoch = 7627 # number of training samples / batch size

elif config.model_name == 'clip':
    config.imsize = 224
    config.optimizer = "ranger"
    config.lr = 1e-2
    config.lr_finetune = 1e-4
    config.weight_decay = 1e-2
    config.alpha = 0.99
    config.mom = 0.9 # Momentum
    config.eps = 1e-6
    # config.sched_type = "one_cycle" 
    config.batch_size = 4
    config.epochs = 15 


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


config.augment_prob = 0.001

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
config.log_file = "./logs/{}".format(config.exp_name) # Log file name

if config.debug:
    config.wandb = False
