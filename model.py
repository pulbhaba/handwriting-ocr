"""A small CNN for 28x28 character images (~0.5M parameters, <1 ms per image on CPU)."""
import torch.nn as nn

from common import NUM_CLASSES


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CharCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 32),    # 28 -> 14
            block(32, 64),   # 14 -> 7
            block(64, 128),  # 7  -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):  # x: (N,1,28,28), values 0..1
        return self.classifier(self.features(x))
