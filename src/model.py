"""The CNN architecture. Imported by notebook 02 (training), notebook 03 (evaluation) and the app,
so the saved weights (models/eurosat_cnn.pt) can always be loaded back into the same network.
"""
import torch.nn as nn


class EuroSATCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),    # (3, 64, 64)  -> (32, 64, 64)
            nn.ReLU(),
            nn.MaxPool2d(2),                               #              -> (32, 32, 32)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),   #              -> (64, 32, 32)
            nn.ReLU(),
            nn.MaxPool2d(2),                               #              -> (64, 16, 16)

            nn.Conv2d(64, 128, kernel_size=3, padding=1),  #              -> (128, 16, 16)
            nn.ReLU(),
            nn.MaxPool2d(2),                               #              -> (128, 8, 8)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                  # (128, 8, 8) -> 8192 numbers
            nn.Dropout(0.5),               # Sets half the numbers to 0 during training to curb overfitting
            nn.Linear(128 * 8 * 8, 10),    # 10 class scores
        )

    def forward(self, x):
        return self.classifier(self.features(x))
