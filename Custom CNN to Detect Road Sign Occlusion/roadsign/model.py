"""A small CNN with one shared backbone and two output heads."""
import torch
from torch import nn

from .dataset import NUM_CLASSES


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions, then halve the image size."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class OcclusionAwareCNN(nn.Module):
    """Shared feature extractor -> (sign logits, occlusion logit)."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
        )
        self.sign_head = nn.Linear(128, num_classes)  # which sign is it?
        self.occlusion_head = nn.Linear(128, 1)       # is it occluded?

    def forward(self, images):
        features = self.backbone(images)
        return self.sign_head(features), self.occlusion_head(features).squeeze(1)
