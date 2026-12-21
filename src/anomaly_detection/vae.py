"""VAE à encodeur ResNet pré-entraîné pour détection d'anomalies.

Entrée RGB [B,3,240,240] dans [0,1].
Entraîner prioritairement sur les images normales. Le score est élevé
lorsqu'une image s'écarte de la distribution normale apprise.

Loss = SmoothL1 pixel + poids_feature * L1 perceptuelle ResNet + beta * KL.
Le score combine erreur de reconstruction pixel et erreur de caractéristiques.
"""
from __future__ import annotations
from typing import Optional, Tuple
import torch
from torch import nn
import torch.nn.functional as F


def _make_resnet(name="resnet50", pretrained=True):
    try:
        from torchvision.models import (
            resnet18, resnet50, ResNet18_Weights, ResNet50_Weights
        )
    except Exception as exc:
        raise ImportError(
            "torchvision doit être installé dans une version compatible avec PyTorch."
        ) from exc
    if name == "resnet18":
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    elif name == "resnet50":
        net = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    else:
        raise ValueError("backbone doit être 'resnet18' ou 'resnet50'.")
    return net


class PretrainedResNetEncoder(nn.Module):
    def __init__(self, latent_dim=256, backbone="resnet50",
                 pretrained=True, freeze_backbone=True):
        super().__init__()
        net = _make_resnet(backbone, pretrained)
        self.conv1, self.bn1, self.relu, self.maxpool = (
            net.conv1, net.bn1, net.relu, net.maxpool
        )
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        channels = 512 if backbone == "resnet18" else 2048
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.to_mean = nn.Linear(channels, latent_dim)
        self.to_logvar = nn.Linear(channels, latent_dim)
        self.freeze_backbone = False
        self.register_buffer("mean_rgb", torch.tensor(
            [0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std_rgb", torch.tensor(
            [0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.set_backbone_trainable(not freeze_backbone)

    def set_backbone_trainable(self, trainable):
        modules = (self.conv1, self.bn1, self.layer1, self.layer2,
                   self.layer3, self.layer4)
        for module in modules:
            for p in module.parameters():
                p.requires_grad = trainable
        self.freeze_backbone = not trainable
        if self.freeze_backbone:
            for module in (self.bn1, self.layer1, self.layer2,
                           self.layer3, self.layer4):
                module.eval()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_backbone:
            for module in (self.bn1, self.layer1, self.layer2,
                           self.layer3, self.layer4):
                module.eval()
        return self

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Entrée attendue [B,3,H,W], RGB.")
        x = (x - self.mean_rgb) / self.std_rgb
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        h = self.pool(f4).flatten(1)
        mu = self.to_mean(h)
        logvar = self.to_logvar(h).clamp(-12, 8)
        return mu, logvar, (f1, f2, f3, f4)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Identity() if cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        h = F.silu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.silu(h + self.skip(x))


class UpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = ResidualBlock(cin, cout)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                          align_corners=False)
        return self.block(x)


class ConvDecoder(nn.Module):
    def __init__(self, latent_dim=256, base=64, output_size=240):
        super().__init__()
        self.output_size = output_size
        self.fc = nn.Linear(latent_dim, base * 8 * 8 * 8)
        self.start = ResidualBlock(base * 8, base * 8)
        self.up1 = UpBlock(base * 8, base * 4)
        self.up2 = UpBlock(base * 4, base * 2)
        self.up3 = UpBlock(base * 2, base)
        self.up4 = UpBlock(base, base // 2)
        self.up5 = UpBlock(base // 2, base // 4)
        self.refine = ResidualBlock(base // 4, base // 4)
        self.out = nn.Conv2d(base // 4, 3, 3, padding=1)

    def forward(self, z):
        x = F.silu(self.fc(z)).view(z.shape[0], -1, 8, 8)
        x = self.start(x)
        for block in (self.up1, self.up2, self.up3, self.up4, self.up5):
            x = block(x)
        x = F.interpolate(x, size=(self.output_size, self.output_size),
                          mode="bilinear", align_corners=False)
        return self.out(self.refine(x))


class PretrainedResidualVAE(nn.Module):
    def __init__(self, input_size=240, latent_dim=256, backbone="resnet50",
                 pretrained=True, freeze_backbone=True, beta=1e-4,
                 feature_weight=0.5, pixel_weight=1.0,
                 add_training_noise=False, noise_std=0.03,
                 decoder_base=64, feature_layers=("layer2", "layer3", "layer4")):
        super().__init__()
        self.encoder = PretrainedResNetEncoder(
            latent_dim, backbone, pretrained, freeze_backbone)
        self.decoder = ConvDecoder(latent_dim, decoder_base, input_size)
        self.beta = beta
        self.feature_weight = feature_weight
        self.pixel_weight = pixel_weight
        self.add_training_noise = add_training_noise
        self.noise_std = noise_std
        self.feature_layers = tuple(feature_layers)

    @staticmethod
    def reparameterize(mu, logvar, sample=True):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu

    def encode(self, x, sample=True):
        mu, logvar, features = self.encoder(x)
        return mu, logvar, self.reparameterize(mu, logvar, sample), features

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, sample: Optional[bool] = None):
        if sample is None:
            sample = self.training
        mu, logvar, z, features = self.encode(x, sample)
        return self.decode(z), mu, logvar, z, features

    def _features(self, x):
        return self.encoder(x)[2]

    def loss_function(self, x, logits, mu, logvar):
        recon = torch.sigmoid(logits)
        pixel = F.smooth_l1_loss(recon, x)
        with torch.no_grad():
            target_features = self._features(x)
        recon_features = self._features(recon)
        names = ("layer1", "layer2", "layer3", "layer4")
        weights = {"layer1": .1, "layer2": .2, "layer3": .3, "layer4": .4}
        feature = x.new_zeros(())
        weight_sum = 0.0
        for name, target, output in zip(names, target_features, recon_features):
            if name in self.feature_layers:
                w = weights[name]
                feature = feature + w * F.l1_loss(output, target)
                weight_sum += w
        if weight_sum:
            feature = feature / weight_sum
        kl = -.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()
        total = self.pixel_weight * pixel + self.feature_weight * feature + self.beta * kl
        return total, pixel.detach(), feature.detach(), kl.detach()

    def training_step(self, x):
        encoder_input = x
        if self.add_training_noise:
            encoder_input = (x + torch.randn_like(x) * self.noise_std).clamp(0, 1)
        logits, mu, logvar, _, _ = self(encoder_input, sample=True)
        return self.loss_function(x, logits, mu, logvar)

    @torch.no_grad()
    def anomaly_components(self, x):
        self.eval()
        logits, mu, logvar, _, target_features = self(x, sample=False)
        recon = torch.sigmoid(logits)
        pixel = (x - recon).abs().flatten(1).mean(1)
        recon_features = self._features(recon)
        names = ("layer1", "layer2", "layer3", "layer4")
        weights = {"layer1": .1, "layer2": .2, "layer3": .3, "layer4": .4}
        feature = x.new_zeros(x.shape[0])
        weight_sum = 0.0
        for name, target, output in zip(names, target_features, recon_features):
            if name in self.feature_layers:
                w = weights[name]
                feature += w * (target - output).abs().flatten(1).mean(1)
                weight_sum += w
        if weight_sum:
            feature /= weight_sum
        kl = -.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
        return {"pixel_error": pixel, "feature_error": feature,
                "latent_kl": kl, "latent_mean_norm": mu.norm(dim=1)}

    @torch.no_grad()
    def anomaly_score(self, x, pixel_scale=1.0, feature_scale=1.0,
                      pixel_weight=.5, feature_weight=.5):
        c = self.anomaly_components(x)
        p = c["pixel_error"] / max(float(pixel_scale), 1e-8)
        f = c["feature_error"] / max(float(feature_scale), 1e-8)
        return pixel_weight * p + feature_weight * f

    def set_backbone_trainable(self, trainable=True):
        self.encoder.set_backbone_trainable(trainable)


# Ancien nom conservé pour limiter les modifications des notebooks existants.
ResidualVAE = PretrainedResidualVAE


def build_vae(input_shape=(240, 240, 3), latent_dim=256, base=64,
              beta=1e-4, backbone="resnet50", pretrained=True,
              freeze_backbone=True, **kwargs):
    h, w, c = input_shape
    if c != 3 or h != w:
        raise ValueError("Entrée attendue : images RGB carrées, par ex. (240,240,3).")
    return PretrainedResidualVAE(
        input_size=h, latent_dim=latent_dim, backbone=backbone,
        pretrained=pretrained, freeze_backbone=freeze_backbone,
        beta=beta, decoder_base=base, **kwargs)


@torch.no_grad()
def estimate_normal_score_scales(model, loader, device=None):
    """Échelles P95 estimées sur la validation normale uniquement."""
    device = device or next(model.parameters()).device
    pixels, features = [], []
    model.eval()
    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        c = model.anomaly_components(x.to(device))
        pixels.append(c["pixel_error"].cpu())
        features.append(c["feature_error"].cpu())
    if not pixels:
        raise ValueError("Loader de validation normale vide.")
    return {
        "pixel_scale": float(torch.quantile(torch.cat(pixels), .95).clamp_min(1e-8)),
        "feature_scale": float(torch.quantile(torch.cat(features), .95).clamp_min(1e-8)),
    }
