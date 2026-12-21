"""Shared preprocessing for EuroSAT RGB.
Imported by the notebooks AND the app, so new images are processed exactly like the training data.
"""
from torchvision import transforms

IMG_SIZE = 64  # EuroSAT images are 64x64

# Standard ImageNet colour statistics (also what pretrained models like ResNet expect)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Training set only: resize + random flips and 90° rotations (data augmentation) + normalise
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    # rotate by exactly 90 degrees half the time (no black corners, unlike random angles)
    transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Validation, test and the app: resize + normalise, no randomness
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
