"""Architectures CNN pour la classification des déchets (sorties logits)."""
from __future__ import annotations
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, *, pool: bool = True,
                 dropout: float = 0.0):
        layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                  nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(2))
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        super().__init__(*layers)


class WasteCNN(nn.Module):
    """CNN de référence avec tête dense (entrée RGB 240x240 par défaut)."""
    def __init__(self, num_classes: int = 5, input_size: int = 240, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout=0.05),
            ConvBlock(32, 64, dropout=0.10),
            ConvBlock(64, 128, dropout=0.15),
            ConvBlock(128, 128, dropout=0.20),
            ConvBlock(128, 132, dropout=0.20),
        )
        with torch.no_grad():
            n = self.features(torch.zeros(1, 3, input_size, input_size)).flatten(1).shape[1]
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(n, 512), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Linear(128, num_classes))

    def forward(self, x):
        self._check_input(x)
        return self.classifier(self.features(x))

    @staticmethod
    def _check_input(x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Entrée attendue NCHW avec 3 canaux, reçu {tuple(x.shape)}")


class WasteCNNGAP(nn.Module):
    """Variante compacte : global average pooling et tête linéaire."""
    def __init__(self, num_classes: int = 5, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout=0.05),
            ConvBlock(32, 64, dropout=0.10),
            ConvBlock(64, 128, dropout=0.15),
            ConvBlock(128, 160, dropout=0.20),
            ConvBlock(160, 192, dropout=0.20),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(192, num_classes))

    def forward(self, x):
        WasteCNN._check_input(x)
        return self.classifier(self.pool(self.features(x)))


class WasteCNNLocalHead(nn.Module):
    """Tête locale sur un backbone CNN, avec gel optionnel du backbone."""
    def __init__(self, backbone: nn.Module, num_classes: int = 5,
                 feature_dim: int = 192, freeze_backbone: bool = True):
        super().__init__()
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class MobileNetV3Waste(nn.Module):
    """MobileNetV3-Large pré-entraîné (torchvision requis)."""
    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()
        try:
            from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
        except Exception as exc:
            raise ImportError("MobileNetV3 nécessite une installation compatible de torchvision.") from exc
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.model = mobilenet_v3_large(weights=weights)
        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
