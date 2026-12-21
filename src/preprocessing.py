"""Shared preprocessing for EuroSAT RGB.
Imported by the notebooks AND the app, so new images are processed exactly like the training data.
"""
import json
from pathlib import Path
from torchvision import transforms


# Mean and std of each colour channel (R, G, B) computed on the TRAINING set in notebook 01
NORM_FILE = Path(__file__).resolve().parents[1] / "models" / "normalization.json"
with open(NORM_FILE) as f:
    stats = json.load(f)
MEAN = stats["mean"]
STD = stats["std"]

# Training set only resize + random flips and 90° rotations (data augmentation) + normalise
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    # rotate by exactly 90 degrees half the time
    transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Validation, test and the app: resize + normalise, no randomness
eval_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
