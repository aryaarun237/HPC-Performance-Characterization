"""
ResNet50 model adapted for CIFAR-10.
"""

import torch.nn as nn
from torchvision.models import resnet50


def build_model(num_classes: int = 10) -> nn.Module:
    """
    Build ResNet50 adapted for 32x32 CIFAR-10 images.
    """

    model = resnet50(weights=None)

    # Adapt the first convolution for small images.
    model.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )

    # Remove initial max pooling.
    model.maxpool = nn.Identity()

    # Replace 1000 ImageNet classes with 10 CIFAR-10 classes.
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model
