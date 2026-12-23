"""
Architectures de classification des déchets : CNN_Flatten, CNN_GAP et ResNet50.

Reproduction des deux variantes CNN du mémoire :
- entrée RGB : [B, 3, 240, 240] ;
- blocs : Conv2D (ReLU) -> BatchNorm -> MaxPooling2D ;
- filtres : 32, 64, 128, 128, 132 ;
- noyaux : 3, 3, 3, 3, 2 ;
- padding Keras "same" ;
- régularisation L2 = 0.001 sur les noyaux convolutifs et les couches Dense cachées ;
- tête Dense : 512 -> 256 -> 128 -> 100 -> 64 -> 5 ;
- aucune couche Dropout active.

CNN_Flatten et CNN_GAP partagent exactement le même extracteur convolutif.
La seule différence architecturale entre les deux variantes est l'opération
appliquée à la sortie convolutive : Flatten ou GlobalAveragePooling2D.

Les CNN renvoient des logits (pas de Softmax) pour être utilisés avec
torch.nn.CrossEntropyLoss. ResNet50 renvoie également des logits.

Dépendances :
    pip install torch torchvision

Pour ResNet50 préentraîné, torchvision doit pouvoir télécharger les poids
ImageNet lors de la première initialisation (sauf si ceux-ci sont déjà en cache).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


L2_COEFFICIENT = 1e-3
NUM_CLASSES = 5
INPUT_SIZE = (240, 240)


class KerasSameConv2d(nn.Module):
    """Conv2d reproduisant le padding='same' de Keras, y compris noyau pair."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            bias=bias,  # Conv2D Keras utilise bias=True par défaut.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_h, input_w = x.shape[-2:]
        output_h, output_w = input_h, input_w

        total_pad_h = max(
            (output_h - 1) + self.kernel_size - input_h, 0
        )
        total_pad_w = max(
            (output_w - 1) + self.kernel_size - input_w, 0
        )

        pad_top = total_pad_h // 2
        pad_bottom = total_pad_h - pad_top
        pad_left = total_pad_w // 2
        pad_right = total_pad_w - pad_left

        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
        return self.conv(x)


class KerasConvBlock(nn.Module):
    """Ordre exact du code Keras fourni : Conv2D(ReLU) -> BN -> MaxPooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.conv = KerasSameConv2d(
            in_channels, out_channels, kernel_size, bias=True
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keras : Conv2D(..., activation="relu") puis BatchNormalization.
        x = F.relu(self.conv(x), inplace=False)
        x = self.bn(x)
        x = self.pool(x)
        return x


class WasteCNNBase(nn.Module):
    """Extracteur convolutif et tête Dense communs aux deux variantes CNN."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.features = nn.Sequential(
            KerasConvBlock(3, 32, 3),
            KerasConvBlock(32, 64, 3),
            KerasConvBlock(64, 128, 3),
            KerasConvBlock(128, 128, 3),
            KerasConvBlock(128, 132, 2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=False),
            nn.Linear(512, 256),
            nn.ReLU(inplace=False),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Linear(128, 100),
            nn.ReLU(inplace=False),
            nn.Linear(100, 64),
            nn.ReLU(inplace=False),
            nn.Linear(64, num_classes),
        )

    @property
    def feature_dim(self) -> int:
        raise NotImplementedError

    def pool_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                "Entrée attendue au format [B, 3, H, W] avec 3 canaux RGB ; "
                f"forme reçue : {tuple(x.shape)}"
            )
        x = self.features(x)
        x = self.pool_features(x)
        return self.classifier(x)

    def l2_penalty(self) -> torch.Tensor:
        """
        Somme des carrés des poids des noyaux Conv2D et des Dense cachées.
        Les biais et la Dense de sortie ne sont pas régularisés, comme dans
        le code Keras fourni (kernel_regularizer sur les couches cachées).
        """
        penalty = next(self.parameters()).new_zeros(())
        for module in self.modules():
            if isinstance(module, KerasSameConv2d):
                penalty = penalty + module.conv.weight.pow(2).sum()
            elif isinstance(module, nn.Linear) and module.out_features != self.num_classes:
                penalty = penalty + module.weight.pow(2).sum()
        return penalty

    def regularized_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        coefficient: float = L2_COEFFICIENT,
    ) -> torch.Tensor:
        return F.cross_entropy(logits, targets) + coefficient * self.l2_penalty()


class CNNFlatten(WasteCNNBase):
    """CNN du mémoire utilisant Flatten avant les couches Dense."""

    @property
    def feature_dim(self) -> int:
        # 240 -> 120 -> 60 -> 30 -> 15 -> 7 ; 132 * 7 * 7 = 6468.
        return 132 * 7 * 7

    def pool_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (7, 7):
            raise RuntimeError(
                "CNN_Flatten attend une entrée 240x240 ; "
                f"la carte finale obtenue est {tuple(x.shape[-2:])}."
            )
        return torch.flatten(x, start_dim=1)


class CNNGAP(WasteCNNBase):
    """Variante CNN utilisant GlobalAveragePooling2D avant les couches Dense."""

    @property
    def feature_dim(self) -> int:
        return 132

    def pool_features(self, x: torch.Tensor) -> torch.Tensor:
        # Équivalent de layers.GlobalAveragePooling2D() de Keras.
        return F.adaptive_avg_pool2d(x, output_size=1).flatten(start_dim=1)


# Alias de compatibilité avec le premier fichier cnn.py.
WasteCNN = CNNFlatten


class ResNet50Waste(nn.Module):
    """
    ResNet50 pour 5 classes.

    Entrée attendue : RGB flottant dans [0, 1], forme [B, 3, H, W].
    Si pretrained=True, normalisation ImageNet appliquée ici.
    Si pretrained=False, aucune normalisation interne n'est appliquée.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        try:
            from torchvision.models import ResNet50_Weights, resnet50
        except Exception as exc:
            raise ImportError(
                "ResNet50 nécessite une installation compatible de torch et "
                "torchvision. Vérifiez leurs versions."
            ) from exc

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.model = resnet50(weights=weights)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        self.pretrained = pretrained
        self.num_classes = num_classes

        if freeze_backbone:
            for name, parameter in self.model.named_parameters():
                if not name.startswith("fc."):
                    parameter.requires_grad = False

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("imagenet_mean", mean, persistent=False)
        self.register_buffer("imagenet_std", std, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("ResNet50Waste attend une entrée [B, 3, H, W].")
        if self.pretrained:
            x = (x - self.imagenet_mean) / self.imagenet_std
        return self.model(x)

    def l2_penalty(self) -> torch.Tensor:
        # Pas de pénalité L2 spécifique imposée ici : l'optimiseur ResNet
        # peut être configuré séparément pour la comparaison expérimentale.
        return next(self.parameters()).new_zeros(())


def count_parameters(
    model: nn.Module,
    trainable_only: bool = False,
) -> int:
    """Compte les paramètres entraînables ou tous les paramètres."""
    return sum(
        p.numel()
        for p in model.parameters()
        if (p.requires_grad or not trainable_only)
    )


def count_batchnorm_buffers(model: nn.Module) -> int:
    """Compte les running_mean et running_var des BatchNorm (buffers PyTorch)."""
    total = 0
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            total += module.running_mean.numel()
            total += module.running_var.numel()
        elif isinstance(module, nn.BatchNorm1d):
            total += module.running_mean.numel()
            total += module.running_var.numel()
    return total


def model_report(model: nn.Module) -> Dict[str, int]:
    return {
        "parameters_total": count_parameters(model),
        "parameters_trainable": count_parameters(model, trainable_only=True),
        "batchnorm_running_statistics": count_batchnorm_buffers(model),
    }


def build_comparison_models(
    num_classes: int = NUM_CLASSES,
    resnet_pretrained: bool = True,
    resnet_freeze_backbone: bool = False,
    include_resnet: bool = True,
) -> Dict[str, nn.Module]:
    """Construit les architectures séparément, sans partager leurs poids."""
    models: Dict[str, nn.Module] = {
        "CNN_Flatten": CNNFlatten(num_classes=num_classes),
        "CNN_GAP": CNNGAP(num_classes=num_classes),
    }
    if include_resnet:
        models["ResNet50"] = ResNet50Waste(
            num_classes=num_classes,
            pretrained=resnet_pretrained,
            freeze_backbone=resnet_freeze_backbone,
        )
    return models


def print_model_report(models: Dict[str, nn.Module]) -> None:
    print("=" * 76)
    print("RAPPORT DES ARCHITECTURES")
    print("=" * 76)
    for name, model in models.items():
        report = model_report(model)
        print(f"\n{name}")
        print(f"  Paramètres totaux       : {report['parameters_total']:,}")
        print(f"  Paramètres entraînables : {report['parameters_trainable']:,}")
        if report["batchnorm_running_statistics"]:
            print(
                "  Buffers BN (moyennes/variances) : "
                f"{report['batchnorm_running_statistics']:,}"
            )
            print(
                "  Total comparable Keras (params + buffers BN) : "
                f"{report['parameters_total'] + report['batchnorm_running_statistics']:,}"
            )


