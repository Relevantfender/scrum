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
NORMAL_DIR = "good"        # Good/normal images for training
ABNORMAL_DIR = "bad"       # Bad/anomalous images for validation (optional)
IMAGE_SIZE = 512           # Increased from 256 for better detail preservation
BATCH_SIZE = 8             # Reduced due to larger image size and backbone
OUTPUT_DIR = Path("../trained_model")

# ===============================
# CHECK FOR BAD IMAGES
# ===============================

# Check if bad folder exists and has images
bad_folder = DATA_ROOT / ABNORMAL_DIR
if bad_folder.exists() and any(bad_folder.glob("*.[jJpP][pPnN][gG]")):
    abnormal_dir = ABNORMAL_DIR
    print(f"Found bad images in {bad_folder} - will use for threshold calibration")
else:
    abnormal_dir = None
    print(f"No bad images found in {bad_folder} - training without calibration")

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
    abnormal_dir=abnormal_dir,  # Bad images for validation/calibration
    mask_dir=None,              # No masks for classification task
    augmentations=augmentations,
    train_batch_size=BATCH_SIZE,
    eval_batch_size=BATCH_SIZE,
    num_workers=0,
)

datamodule.setup()

# ===============================
# CREATE MODEL
# ===============================

# Using wide_resnet50_2 for better feature extraction on high-res images
# layer2 and layer3 capture mid-to-high level features best for anomaly detection
model = Padim(
    backbone="wide_resnet50_2",
    layers=["layer2", "layer3"],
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
print(f"  Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"  Backbone: wide_resnet50_2")
print(f"  Layers: layer2, layer3")
print(f"  Batch size: {BATCH_SIZE}")
engine.fit(model=model, datamodule=datamodule)

print("Training complete!")
