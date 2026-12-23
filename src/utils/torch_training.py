"""Boucles d'entraînement PyTorch pour la classification, I-JEPA et le VAE.

La fonction train_classifier conserve l'API du fichier précédent, avec un protocole
par défaut rapproché de celui du manuscrit Keras :
- RMSprop, learning rate = 1e-4 ;
- augmentation géométrique et photométrique inspirée d'ImageDataGenerator ;
- sélection du checkpoint sur la précision de validation ;
- ReduceLROnPlateau et early stopping ;
- AMP facultatif sur GPU CUDA.

Les images sont attendues en NHWC ou NCHW, avec 1 ou 3 canaux. Les images
uint8 / float dans [0,255] sont ramenées dans [0,1].
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


# ---------------------------------------------------------------------------
# Reproductibilité et préparation des données
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fixe les graines Python, NumPy et PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Déterminisme pour faciliter les comparaisons expérimentales.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _images_tensor(images: Any) -> torch.Tensor:
    """Convertit un tableau d'images en tenseur float32 NCHW dans [0,1]."""
    if isinstance(images, torch.Tensor):
        x = images.detach().to(dtype=torch.float32).cpu()
    else:
        x = torch.as_tensor(np.asarray(images), dtype=torch.float32)

    if x.ndim != 4:
        raise ValueError(
            f"Images attendues en 4 dimensions (NHWC ou NCHW), reçu {tuple(x.shape)}"
        )

    # Détection NHWC : dernière dimension correspondant aux canaux.
    if x.shape[-1] in (1, 3, 4) and x.shape[1] not in (1, 3, 4):
        x = x.permute(0, 3, 1, 2)
    elif x.shape[1] in (1, 3):
        pass
    elif x.shape[-1] in (1, 3, 4):
        x = x.permute(0, 3, 1, 2)
    else:
        raise ValueError(
            "Impossible de déterminer la dimension des canaux. "
            f"Forme reçue : {tuple(x.shape)}"
        )

    # Le modèle CNN du projet attend trois canaux.
    if x.shape[1] == 4:
        x = x[:, :3]

    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)

    if not torch.isfinite(x).all():
        raise ValueError("Les images contiennent NaN ou Inf.")

    if x.max().item() > 1.0:
        x = x / 255.0

    return x.clamp(0.0, 1.0).contiguous()


# ---------------------------------------------------------------------------
# Augmentation inspirée de Keras ImageDataGenerator
# ---------------------------------------------------------------------------

class KerasLikeAugmentation:
    """Augmentation en tenseur, paramétrée d'après ImageDataGenerator.

    Paramètres repris :
      rotation_range=35,
      width_shift_range=0.2,
      height_shift_range=0.2,
      shear_range=0.2,
      zoom_range=0.3,
      horizontal_flip=True,
      vertical_flip=True,
      brightness_range=(0.6, 1.4),
      channel_shift_range=30,
      fill_mode='nearest'.

    Le cisaillement 0.2 de Keras est interprété ici comme environ 0.2 radian.
    La transformation affine utilise grid_sample avec padding_mode='border',
    ce qui approche le fill_mode='nearest' de Keras.
    """

    def __init__(
        self,
        rotation_range: float = 35.0,
        width_shift_range: float = 0.2,
        height_shift_range: float = 0.2,
        shear_range: float = 0.2,
        zoom_range: float = 0.3,
        horizontal_flip: bool = True,
        vertical_flip: bool = True,
        brightness_range: tuple[float, float] = (0.6, 1.4),
        channel_shift_range: float = 30.0,
    ) -> None:
        self.rotation_range = float(rotation_range)
        self.width_shift_range = float(width_shift_range)
        self.height_shift_range = float(height_shift_range)
        self.shear_range = float(shear_range)
        self.zoom_range = float(zoom_range)
        self.horizontal_flip = bool(horizontal_flip)
        self.vertical_flip = bool(vertical_flip)
        self.brightness_range = brightness_range
        self.channel_shift_range = float(channel_shift_range)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Transforme une image CHW float dans [0,1]."""
        if image.ndim != 3:
            raise ValueError(f"Image CHW attendue, reçu {tuple(image.shape)}")

        _, height, width = image.shape
        device, dtype = image.device, image.dtype

        angle = math.radians(
            random.uniform(-self.rotation_range, self.rotation_range)
        )
        shear_x = random.uniform(-self.shear_range, self.shear_range)
        shear_y = random.uniform(-self.shear_range, self.shear_range)
        scale = random.uniform(1.0 - self.zoom_range, 1.0 + self.zoom_range)

        tx = random.uniform(-self.width_shift_range, self.width_shift_range)
        ty = random.uniform(-self.height_shift_range, self.height_shift_range)

        flip_x = -1.0 if self.horizontal_flip and random.random() < 0.5 else 1.0
        flip_y = -1.0 if self.vertical_flip and random.random() < 0.5 else 1.0

        cos_a, sin_a = math.cos(angle), math.sin(angle)

        # Matrice affine 2x3 dans les coordonnées normalisées de grid_sample.
        # Les translations sont exprimées en fractions de largeur/hauteur.
        a00 = scale * flip_x * (cos_a - sin_a * shear_y)
        a01 = scale * flip_y * (-sin_a + cos_a * shear_x)
        a10 = scale * flip_x * (sin_a + cos_a * shear_y)
        a11 = scale * flip_y * (cos_a + sin_a * shear_x)

        theta = torch.tensor(
            [[
                [a00, a01, tx * 2.0],
                [a10, a11, ty * 2.0],
            ]],
            dtype=dtype,
            device=device,
        )

        batch = image.unsqueeze(0)
        grid = F.affine_grid(theta, size=batch.shape, align_corners=False)
        image = F.grid_sample(
            batch,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(0)

        # Variation de luminosité.
        brightness = random.uniform(*self.brightness_range)
        image = image * brightness

        # Keras applique un décalage de canal tiré dans [-30,30] niveaux
        # de pixel, puis écrête les valeurs dans la plage d'origine.
        if self.channel_shift_range > 0:
            shift = random.uniform(
                -self.channel_shift_range / 255.0,
                self.channel_shift_range / 255.0,
            )
            image = image + shift

        return image.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def train_classifier(
    model: nn.Module,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    *,
    epochs: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    optimizer_name: str = "rmsprop",
    class_weights: Any = None,
    patience: int = 30,
    checkpoint_path: str | Path = "model.pth",
    device: str | torch.device | None = None,
    num_workers: int = 0,
    augment: bool = True,
    weight_decay: float = 0.0,
    seed: int = 42,
    use_amp: bool = True,
    verbose: bool = True,
    scheduler_patience: int = 15,
    scheduler_factor: float = 0.2,
    monitor: str = "val_accuracy",
):
    """Entraîne un classifieur et restaure le meilleur checkpoint.

    Args:
        model: réseau produisant des logits de forme [batch, nombre_classes].
        X_train, y_train: données d'entraînement.
        X_val, y_val: données de validation indépendantes.
        optimizer_name: 'rmsprop', 'adamw' ou 'sgd'.
        augment: active l'augmentation KerasLikeAugmentation sur le train seulement.
        monitor: 'val_accuracy' (recommandé pour reproduire le checkpoint Keras)
                 ou 'val_loss'.

    Returns:
        (model, history), avec les poids du meilleur checkpoint restaurés.
    """
    set_seed(seed)

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(device)

    train_x = _images_tensor(X_train)
    val_x = _images_tensor(X_val)
    train_y = torch.as_tensor(y_train, dtype=torch.long).reshape(-1)
    val_y = torch.as_tensor(y_val, dtype=torch.long).reshape(-1)

    if len(train_x) != len(train_y) or len(val_x) != len(val_y):
        raise ValueError("Nombre d'images et de labels incohérent.")
    if len(train_x) == 0 or len(val_x) == 0:
        raise ValueError("Les ensembles train et validation ne doivent pas être vides.")
    if train_y.min() < 0 or val_y.min() < 0:
        raise ValueError("Les labels doivent être des entiers positifs commençant à 0.")

    n_classes = int(max(train_y.max().item(), val_y.max().item())) + 1
    if set(train_y.tolist()) - set(val_y.tolist()):
        raise ValueError(
            "La validation doit contenir toutes les classes présentes dans le train."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    pin_memory = device.type == "cuda"
    train_dl = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        persistent_workers=(num_workers > 0),
    )
    val_dl = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Aucun paramètre entraînable dans le modèle.")

    name = optimizer_name.lower()
    if name == "rmsprop":
        # Valeurs proches des paramètres usuels de Keras RMSprop.
        optimizer = torch.optim.RMSprop(
            params,
            lr=learning_rate,
            alpha=0.9,
            eps=1e-7,
            momentum=0.0,
            centered=False,
            weight_decay=weight_decay,
        )
    elif name == "adamw":
        optimizer = torch.optim.AdamW(
            params, lr=learning_rate, weight_decay=weight_decay
        )
    elif name == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    else:
        raise ValueError(
            f"Optimiseur inconnu : {optimizer_name}. "
            "Choisir 'rmsprop', 'adamw' ou 'sgd'."
        )

    weights = None
    if class_weights is not None:
        if isinstance(class_weights, dict):
            try:
                weights = torch.tensor(
                    [class_weights[i] for i in range(n_classes)],
                    dtype=torch.float32,
                    device=device,
                )
            except KeyError as exc:
                raise ValueError(
                    "Le dictionnaire class_weights doit contenir les clés "
                    f"0 à {n_classes - 1}."
                ) from exc
        else:
            weights = torch.as_tensor(
                class_weights, dtype=torch.float32, device=device
            )
        if weights.numel() != n_classes:
            raise ValueError(
                f"Il faut {n_classes} poids de classes, reçu {weights.numel()}."
            )

    criterion = nn.CrossEntropyLoss(weight=weights)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max" if monitor == "val_accuracy" else "min",
        factor=scheduler_factor,
        patience=scheduler_patience,
    )

    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    augmentation = KerasLikeAugmentation() if augment else None

    history = {
        key: []
        for key in (
            "loss",
            "accuracy",
            "val_loss",
            "val_accuracy",
            "lr",
        )
    }

    if monitor not in {"val_accuracy", "val_loss"}:
        raise ValueError("monitor doit être 'val_accuracy' ou 'val_loss'.")

    best_score = -float("inf") if monitor == "val_accuracy" else float("inf")
    stale_epochs = 0

    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n[Périphérique] {device}")
        print(
            f"[Données] train={len(train_x):,} | validation={len(val_x):,} "
            f"| classes={n_classes} | batch_size={batch_size}"
        )
        print(
            f"[Configuration] optimiseur={name} | lr={learning_rate:.2e} "
            f"| augmentation={'activée' if augment else 'désactivée'} "
            f"| AMP={'activé' if amp_enabled else 'désactivé'}"
        )
        if device.type == "cuda":
            print(f"[GPU] {torch.cuda.get_device_name(device)}")
            torch.cuda.reset_peak_memory_stats(device)

    epoch_bar = tqdm(
        range(epochs),
        desc="CNN | Époques",
        unit="epoch",
        disable=not verbose,
        dynamic_ncols=True,
    )

    for epoch in epoch_bar:
        # -------------------------- Entraînement --------------------------
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0

        train_bar = tqdm(
            train_dl,
            desc=f"Époque {epoch + 1}/{epochs} | Train",
            unit="batch",
            leave=False,
            disable=not verbose,
            dynamic_ncols=True,
        )

        for batch_idx, (xb, yb) in enumerate(train_bar, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            if augmentation is not None:
                xb = torch.stack([augmentation(image) for image in xb], dim=0)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                logits = model(xb)
                loss = criterion(logits, yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_count = yb.size(0)
            train_loss_sum += loss.detach().item() * batch_count
            train_correct += (logits.detach().argmax(dim=1) == yb).sum().item()
            train_count += batch_count

            running_loss = train_loss_sum / max(train_count, 1)
            running_acc = train_correct / max(train_count, 1)
            train_bar.set_postfix(
                loss=f"{running_loss:.4f}",
                acc=f"{running_acc:.4f}",
            )

        train_loss = train_loss_sum / max(train_count, 1)
        train_accuracy = train_correct / max(train_count, 1)

        # --------------------------- Validation --------------------------
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0

        val_bar = tqdm(
            val_dl,
            desc=f"Époque {epoch + 1}/{epochs} | Validation",
            unit="batch",
            leave=False,
            disable=not verbose,
            dynamic_ncols=True,
        )

        with torch.inference_mode():
            for xb, yb in val_bar:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                with torch.autocast(
                    device_type=device.type,
                    enabled=amp_enabled,
                ):
                    logits = model(xb)
                    loss = criterion(logits, yb)

                batch_count = yb.size(0)
                val_loss_sum += loss.item() * batch_count
                val_correct += (logits.argmax(dim=1) == yb).sum().item()
                val_count += batch_count

                running_val_loss = val_loss_sum / max(val_count, 1)
                running_val_acc = val_correct / max(val_count, 1)
                val_bar.set_postfix(
                    val_loss=f"{running_val_loss:.4f}",
                    val_acc=f"{running_val_acc:.4f}",
                )

        val_loss = val_loss_sum / max(val_count, 1)
        val_accuracy = val_correct / max(val_count, 1)
        current_lr = optimizer.param_groups[0]["lr"]

        values = {
            "loss": train_loss,
            "accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "lr": current_lr,
        }
        for key, value in values.items():
            history[key].append(float(value))

        monitored_value = (
            val_accuracy if monitor == "val_accuracy" else val_loss
        )
        scheduler.step(monitored_value)

        improved = (
            monitored_value > best_score + 1e-7
            if monitor == "val_accuracy"
            else monitored_value < best_score - 1e-7
        )

        if improved:
            best_score = float(monitored_value)
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_accuracy": float(val_accuracy),
                    "best_val_loss": float(val_loss),
                    "monitor": monitor,
                    "best_score": best_score,
                    "seed": seed,
                },
                checkpoint,
            )
            checkpoint_status = "nouveau meilleur modèle"
        else:
            stale_epochs += 1
            checkpoint_status = f"patience {stale_epochs}/{patience}"

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            train_acc=f"{train_accuracy:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_accuracy:.4f}",
            lr=f"{current_lr:.2e}",
            best=f"{best_score:.4f}",
        )

        if verbose:
            tqdm.write(
                f"[CNN] Époque {epoch + 1:03d}/{epochs} | "
                f"train_loss={train_loss:.4f} | train_acc={train_accuracy:.4f} | "
                f"val_loss={val_loss:.4f} | val_acc={val_accuracy:.4f} | "
                f"lr={current_lr:.2e} | {checkpoint_status}"
            )

        if stale_epochs >= patience:
            if verbose:
                tqdm.write(
                    f"[Early stopping] Arrêt à l'époque {epoch + 1}. "
                    f"Aucune amélioration depuis {patience} époques."
                )
            break

    if verbose and device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"[GPU] Mémoire CUDA maximale utilisée : {peak_gb:.2f} Go")

    if not checkpoint.exists():
        raise RuntimeError(
            f"Aucun checkpoint n'a été enregistré : {checkpoint}"
        )

    saved = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(saved["model_state_dict"])
    history["best_epoch"] = [int(saved["epoch"])]
    history["best_val_accuracy"] = [float(saved["best_val_accuracy"])]
    history["best_val_loss"] = [float(saved["best_val_loss"])]

    if verbose:
        print(
            f"Meilleur checkpoint : époque {saved['epoch']} | "
            f"val_accuracy={saved['best_val_accuracy']:.4f} | "
            f"val_loss={saved['best_val_loss']:.4f}"
        )

    return model, history


# ---------------------------------------------------------------------------
# Entraînement I-JEPA — API conservée
# ---------------------------------------------------------------------------

def train_ijepa(
    model: nn.Module,
    generator: Any,
    *,
    epochs: int = 100,
    learning_rate: float = 1e-4,
    checkpoint_path: str | Path = "ijepa.pth",
    device: str | torch.device | None = None,
    verbose: bool = True,
):
    """Entraîne le modèle I-JEPA avec suivi tqdm par époque et batch."""
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Aucun paramètre entraînable dans le modèle I-JEPA.")

    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = {
        key: []
        for key in ("loss", "cls_loss", "jepa_loss", "accuracy")
    }

    best = float("inf")
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[I-JEPA] Périphérique : {device}")
        if device.type == "cuda":
            print(f"[I-JEPA] GPU : {torch.cuda.get_device_name(device)}")

    epoch_bar = tqdm(
        range(epochs),
        desc="I-JEPA | Époques",
        unit="epoch",
        disable=not verbose,
        dynamic_ncols=True,
    )

    for epoch in epoch_bar:
        model.train()
        totals = np.zeros(4, dtype=float)
        n = 0
        batch_bar = tqdm(
            range(len(generator)),
            desc=f"Époque {epoch + 1}/{epochs} | Batches",
            unit="batch",
            leave=False,
            disable=not verbose,
            dynamic_ncols=True,
        )

        for i in batch_bar:
            (images, target_data), labels = generator[i]
            images = images.to(device)
            target_data = tuple(t.to(device) for t in target_data)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, jepa_loss = model(
                images,
                target_data,
                compute_jepa=True,
            )
            cls_loss = criterion(logits, labels)
            total = cls_loss + model.lambda_jepa * jepa_loss

            total.backward()
            optimizer.step()
            model.update_target_encoder()

            count = len(labels)
            batch_values = np.array(
                [
                    total.item(),
                    cls_loss.item(),
                    jepa_loss.item(),
                    (logits.argmax(1) == labels).float().mean().item(),
                ]
            )
            totals += batch_values * count
            n += count

            running = totals / max(n, 1)
            batch_bar.set_postfix(
                loss=f"{running[0]:.4f}",
                cls=f"{running[1]:.4f}",
                jepa=f"{running[2]:.4f}",
                acc=f"{running[3]:.4f}",
            )

        vals = totals / max(n, 1)
        for key, value in zip(history, vals):
            history[key].append(float(value))

        if vals[0] < best:
            best = float(vals[0])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "loss": best,
                },
                path,
            )
            status = "meilleur checkpoint sauvegardé"
        else:
            status = "checkpoint conservé"

        epoch_bar.set_postfix(
            loss=f"{vals[0]:.4f}",
            cls=f"{vals[1]:.4f}",
            jepa=f"{vals[2]:.4f}",
            acc=f"{vals[3]:.4f}",
            best=f"{best:.4f}",
        )

        if verbose:
            tqdm.write(
                f"[I-JEPA] Époque {epoch + 1}/{epochs} | "
                f"loss={vals[0]:.4f} | cls={vals[1]:.4f} | "
                f"jepa={vals[2]:.4f} | acc={vals[3]:.4f} | {status}"
            )

        if hasattr(generator, "on_epoch_end"):
            generator.on_epoch_end()

    saved = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    history["best_epoch"] = [int(saved["epoch"])]
    return model, history


# ---------------------------------------------------------------------------
# Entraînement VAE — API conservée
# ---------------------------------------------------------------------------

def train_vae(
    model: nn.Module,
    X_train: Any,
    X_val: Any = None,
    *,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    checkpoint_path: str | Path = "vae.pth",
    device: str | torch.device | None = None,
    patience: int = 20,
    num_workers: int = 0,
    verbose: bool = True,
):
    """Entraîne le VAE avec barres tqdm train/validation et early stopping."""
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model.to(device)

    train = _images_tensor(X_train)
    val = _images_tensor(X_val if X_val is not None else X_train)

    train_dl = DataLoader(
        TensorDataset(train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_dl = DataLoader(
        TensorDataset(val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.2,
        patience=5,
    )

    history = {
        key: []
        for key in (
            "loss",
            "recon_loss",
            "kl_loss",
            "val_loss",
            "val_recon_loss",
            "val_kl_loss",
            "lr",
        )
    }

    best = float("inf")
    stale = 0
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[VAE] Périphérique : {device}")
        print(
            f"[VAE] Images train={len(train):,} | validation={len(val):,} "
            f"| batch_size={batch_size}"
        )
        if device.type == "cuda":
            print(f"[VAE] GPU : {torch.cuda.get_device_name(device)}")

    epoch_bar = tqdm(
        range(epochs),
        desc="VAE | Époques",
        unit="epoch",
        disable=not verbose,
        dynamic_ncols=True,
    )

    for epoch in epoch_bar:
        model.train()
        sums = np.zeros(3, dtype=float)
        count = 0

        train_bar = tqdm(
            train_dl,
            desc=f"Époque {epoch + 1}/{epochs} | Train",
            unit="batch",
            leave=False,
            disable=not verbose,
            dynamic_ncols=True,
        )

        for (x,) in train_bar:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            loss, recon, kl = model.training_step(x)
            loss.backward()
            optimizer.step()

            batch_n = len(x)
            sums += np.array(
                [loss.item(), recon.item(), kl.item()]
            ) * batch_n
            count += batch_n

            running = sums / max(count, 1)
            train_bar.set_postfix(
                loss=f"{running[0]:.4f}",
                recon=f"{running[1]:.4f}",
                kl=f"{running[2]:.4f}",
            )

        train_values = sums / max(count, 1)

        model.eval()
        sums = np.zeros(3, dtype=float)
        count = 0

        val_bar = tqdm(
            val_dl,
            desc=f"Époque {epoch + 1}/{epochs} | Validation",
            unit="batch",
            leave=False,
            disable=not verbose,
            dynamic_ncols=True,
        )

        with torch.inference_mode():
            for (x,) in val_bar:
                x = x.to(device, non_blocking=True)
                logits, mu, logvar, _ = model(x)
                values = model.loss_function(x, logits, mu, logvar)

                batch_n = len(x)
                sums += np.array([v.item() for v in values]) * batch_n
                count += batch_n

                running = sums / max(count, 1)
                val_bar.set_postfix(
                    val_loss=f"{running[0]:.4f}",
                    recon=f"{running[1]:.4f}",
                    kl=f"{running[2]:.4f}",
                )

        val_values = sums / max(count, 1)
        scheduler.step(val_values[0])
        current_lr = optimizer.param_groups[0]["lr"]

        for key, value in zip(
            ("loss", "recon_loss", "kl_loss"),
            train_values,
        ):
            history[key].append(float(value))

        for key, value in zip(
            ("val_loss", "val_recon_loss", "val_kl_loss"),
            val_values,
        ):
            history[key].append(float(value))

        history["lr"].append(float(current_lr))

        if val_values[0] < best - 1e-7:
            best = float(val_values[0])
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best,
                },
                path,
            )
            status = "meilleur checkpoint sauvegardé"
        else:
            stale += 1
            status = f"patience {stale}/{patience}"

        epoch_bar.set_postfix(
            train=f"{train_values[0]:.4f}",
            val=f"{val_values[0]:.4f}",
            recon=f"{val_values[1]:.4f}",
            kl=f"{val_values[2]:.4f}",
            lr=f"{current_lr:.2e}",
            best=f"{best:.4f}",
        )

        if verbose:
            tqdm.write(
                f"[VAE] Époque {epoch + 1}/{epochs} | "
                f"train={train_values[0]:.4f} | "
                f"val={val_values[0]:.4f} | "
                f"val_recon={val_values[1]:.4f} | "
                f"val_KL={val_values[2]:.4f} | "
                f"lr={current_lr:.2e} | {status}"
            )

        if stale >= patience:
            if verbose:
                tqdm.write(
                    f"[VAE] Early stopping à l'époque {epoch + 1} "
                    f"(patience={patience})."
                )
            break

    if not path.exists():
        raise RuntimeError(f"Aucun checkpoint VAE enregistré : {path}")

    saved = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    history["best_epoch"] = [int(saved["epoch"])]

    if verbose:
        print(
            f"[VAE] Meilleur checkpoint : époque {saved['epoch']} "
            f"| val_loss={saved['best_val_loss']:.5f}"
        )

    return model, history

