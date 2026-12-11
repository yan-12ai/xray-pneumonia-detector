"""Central place for paths and hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "chest_xray"      # contains train/ val/ test/
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

CLASSES = ["NORMAL", "PNEUMONIA"]            # folder names; index 1 = positive class
IMG_SIZE = 224                               # ResNet input size
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
VAL_SPLIT = 0.15                             # the dataset's own val/ folder has only 16 images
SEED = 42

# ImageNet statistics, because the backbone was pretrained on ImageNet
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
