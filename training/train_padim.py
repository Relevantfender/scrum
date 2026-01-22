# training/train_padim.py

import torch
from pathlib import Path
from torchvision.transforms.v2 import Compose, Resize

# Imports for anomalib 2.3.0.dev0
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Padim

# ===============================
# CONFIGURATION
# ===============================

DATA_ROOT = Path("../data")
NORMAL_DIR = "good"        # Only good images
IMAGE_SIZE = 256
BATCH_SIZE = 16
OUTPUT_DIR = Path("../trained_model")

# ===============================
# CREATE DATAMODULE
# ===============================

# Define augmentations for image resizing
augmentations = Compose([
    Resize((IMAGE_SIZE, IMAGE_SIZE)),
])

# Direct keyword arguments for anomalib v2.3.0dev
datamodule = Folder(
    name="scrum_parts",
    root=DATA_ROOT,
    normal_dir=NORMAL_DIR,
    abnormal_dir=None,  # No abnormal images in this one-class setup
    mask_dir=None,      # No masks for classification task
    augmentations=augmentations,  # Apply resizing transform
    train_batch_size=BATCH_SIZE,
    eval_batch_size=BATCH_SIZE,
    num_workers=0,
)

datamodule.setup()

# ===============================
# CREATE MODEL
# ===============================

model = Padim(
    backbone="resnet18",
    layers=["layer1", "layer2", "layer3"],
    pre_trained=True,
)

# ===============================
# TRAINING ENGINE
# ===============================

engine = Engine(
    default_root_dir=OUTPUT_DIR,
    accelerator="cpu",
    devices=1,
)

# ===============================
# TRAIN
# ===============================

print("Starting training with anomalib v2.3.0dev...")
engine.fit(model=model, datamodule=datamodule)

print("Training complete!")
