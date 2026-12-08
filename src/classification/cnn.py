"""Architectures CNN PyTorch correspondant au notebook 01_classification_cnn."""
from __future__ import annotations
import torch
from torch import nn

class WasteCNN(nn.Module):
    """CNN 240x240, 5 classes; sorties logits (CrossEntropyLoss)."""
    def __init__(self, num_classes: int = 5, input_size: int = 240):
        super().__init__()
        channels = [3, 32, 64, 128, 128, 132]
        blocks = []
        for i, (cin, cout, kernel) in enumerate(zip(channels[:-1], channels[1:], [3,3,3,3,2])):
            blocks += [nn.Conv2d(cin, cout, kernel, padding="same"), nn.ReLU(inplace=True),
                       nn.BatchNorm2d(cout), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks)
        with torch.no_grad():
            n = self.features(torch.zeros(1,3,input_size,input_size)).flatten(1).shape[1]
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(n,512), nn.ReLU(inplace=True),
            nn.Linear(512,256), nn.ReLU(inplace=True), nn.Linear(256,128), nn.ReLU(inplace=True),
            nn.Linear(128,num_classes))
    def forward(self, x):
        if x.ndim != 4: raise ValueError(f"Entrée attendue NCHW, reçu {tuple(x.shape)}")
        return self.classifier(self.features(x))

class WasteCNNLocalHead(nn.Module):
    """Tête locale 5 classes sur les caractéristiques du CNN pré-entraîné."""
    def __init__(self, backbone: WasteCNN, num_classes: int = 5, freeze_backbone: bool = True):
        super().__init__()
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        if freeze_backbone:
            for p in self.features.parameters(): p.requires_grad = False
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(132,100), nn.ReLU(inplace=True),
            nn.Linear(100,64), nn.ReLU(inplace=True), nn.Linear(64,num_classes))
    def forward(self,x): return self.classifier(self.pool(self.features(x)))
