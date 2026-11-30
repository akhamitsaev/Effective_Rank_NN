"""CIFAR-style ResNet-20 used as the baseline for effective-rank experiments."""

import torch
from torch import nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 hidden_channels: int | None = None):
        super().__init__()
        hidden_channels = hidden_channels or out_channels
        self.conv1 = nn.Conv2d(
            in_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            hidden_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ResNet20(nn.Module):
    """20-layer ResNet for 32x32 images (three residual blocks per stage)."""

    def __init__(self, num_classes: int = 10,
                 hidden_channels: list[int] | None = None):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = [16] * 3 + [32] * 3 + [64] * 3
        if len(hidden_channels) != 9 or any(width < 1 for width in hidden_channels):
            raise ValueError("hidden_channels must contain 9 positive integers")
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(16, hidden_channels[:3], stride=1)
        self.layer2 = self._make_layer(32, hidden_channels[3:6], stride=2)
        self.layer3 = self._make_layer(64, hidden_channels[6:], stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _make_layer(self, out_channels: int, widths: list[int], stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, out_channels, stride,
                             hidden_channels=widths[0])]
        self.in_channels = out_channels
        layers.extend(BasicBlock(out_channels, out_channels, hidden_channels=width)
                      for width in widths[1:])
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def resnet20(num_classes: int = 10,
             hidden_channels: list[int] | None = None) -> ResNet20:
    return ResNet20(num_classes=num_classes, hidden_channels=hidden_channels)
