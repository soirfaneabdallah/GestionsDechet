"""Boucles d'entraînement PyTorch avec validation indépendante et AMP optionnel."""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _images_tensor(images):
    x = np.asarray(images, dtype=np.float32)
    if x.ndim != 4: raise ValueError(f"Images attendues en 4D, reçu {x.shape}")
    if x.shape[-1] in (1, 3, 4): x = np.transpose(x[..., :3], (0, 3, 1, 2))
    if x.max(initial=0) > 1.0: x = x / 255.0
    return torch.from_numpy(np.ascontiguousarray(x))


def train_classifier(model, X_train, y_train, X_val, y_val, *, epochs=100, batch_size=32,
                     learning_rate=1e-4, optimizer_name="adam", class_weights=None,
                     patience=20, checkpoint_path="model.pth", device=None, num_workers=0,
                     augment=False, weight_decay=1e-4, seed=42, use_amp=True, verbose=True):
    """Entraîne sur train, sélectionne sur validation et restaure le meilleur checkpoint."""
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    train_x, val_x = _images_tensor(X_train), _images_tensor(X_val)
    train_y = torch.as_tensor(y_train, dtype=torch.long).reshape(-1)
    val_y = torch.as_tensor(y_val, dtype=torch.long).reshape(-1)
    if len(train_x) != len(train_y) or len(val_x) != len(val_y):
        raise ValueError("Nombre d'images et de labels incohérent.")
    if set(train_y.tolist()) - set(val_y.tolist()):
        raise ValueError("La validation doit contenir toutes les classes du train.")
    generator = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=device.type == "cuda", generator=generator)
    val_dl = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params: raise ValueError("Aucun paramètre entraînable dans le modèle.")
    name = optimizer_name.lower()
    if name == "rmsprop": optimizer = torch.optim.RMSprop(params, lr=learning_rate, weight_decay=weight_decay)
    elif name == "sgd": optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=.9, weight_decay=weight_decay)
    else: optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    weights = None
    if class_weights is not None:
        if isinstance(class_weights, dict):
            weights = torch.tensor([class_weights[k] for k in sorted(class_weights)], dtype=torch.float32, device=device)
        else: weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.2, patience=max(2, patience // 3))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    augmentation = None
    if augment:
        from torchvision import transforms
        augmentation = transforms.Compose([
            transforms.RandomAffine(degrees=25, translate=(.10, .10), scale=(.85, 1.15), shear=8,
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=.5),
            transforms.ColorJitter(brightness=.25, contrast=.15, saturation=.15, hue=.02),
        ])
    history = {k: [] for k in ("loss", "accuracy", "val_loss", "val_accuracy", "lr")}
    best, stale = float("inf"), 0
    checkpoint = Path(checkpoint_path); checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train(); tr_loss = tr_correct = tr_count = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if augmentation is not None: xb = torch.stack([augmentation(im) for im in xb])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
                logits = model(xb); loss = criterion(logits, yb)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            tr_loss += loss.item() * len(yb); tr_correct += (logits.argmax(1) == yb).sum().item(); tr_count += len(yb)
        model.eval(); va_loss = va_correct = va_count = 0
        with torch.inference_mode():
            for xb, yb in val_dl:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
                    logits = model(xb); loss = criterion(logits, yb)
                va_loss += loss.item() * len(yb); va_correct += (logits.argmax(1) == yb).sum().item(); va_count += len(yb)
        tr_loss /= max(tr_count, 1); va_loss /= max(va_count, 1)
        tr_acc = tr_correct / max(tr_count, 1); va_acc = va_correct / max(va_count, 1)
        lr = optimizer.param_groups[0]["lr"]
        for k, v in (("loss", tr_loss), ("accuracy", tr_acc), ("val_loss", va_loss), ("val_accuracy", va_acc), ("lr", lr)):
            history[k].append(float(v))
        scheduler.step(va_loss)
        if verbose: print(f"Epoch {epoch+1:03d}/{epochs} | loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f} | lr={lr:.2e}")
        if va_loss < best - 1e-7:
            best, stale = va_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch + 1,
                        "best_val_loss": best, "seed": seed}, checkpoint)
        else:
            stale += 1
            if stale >= patience:
                if verbose: print(f"Early stopping à l'époque {epoch+1}.")
                break
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    history["best_epoch"] = [int(saved["epoch"])]
    return model, history

# Les fonctions I-JEPA et VAE existantes sont conservées dans le projet original.


def train_ijepa(model, generator, *, epochs=100, learning_rate=1e-4,
                checkpoint_path="ijepa.pth", device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    criterion = nn.CrossEntropyLoss(); history = {k: [] for k in ("loss", "cls_loss", "jepa_loss", "accuracy")}
    best = float("inf"); path = Path(checkpoint_path); path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train(); totals = np.zeros(4, dtype=float); n = 0
        for i in range(len(generator)):
            (images, target_data), labels = generator[i]
            images = images.to(device); target_data = tuple(t.to(device) for t in target_data); labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True); logits, jepa_loss = model(images, target_data, compute_jepa=True)
            cls_loss = criterion(logits, labels); total = cls_loss + model.lambda_jepa * jepa_loss
            total.backward(); optimizer.step(); model.update_target_encoder()
            count = len(labels); totals += np.array([total.item(), cls_loss.item(), jepa_loss.item(),
                (logits.argmax(1) == labels).float().mean().item()]) * count; n += count
        vals = totals / max(n,  1)
        for k, v in zip(history, vals): history[k].append(float(v))
        print(f"Époque {epoch+1}/{epochs} — total {vals[0]:.4f} — cls {vals[1]:.4f} — JEPA {vals[2]:.4f} — acc {vals[3]:.4f}")
        if vals[0] < best:
            best = float(vals[0]); torch.save({"model_state_dict": model.state_dict(), "epoch": epoch+1, "loss": best}, path)
        generator.on_epoch_end()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model_state_dict"])
    return model, history


def train_vae(model, X_train, X_val=None, *, epochs=100, batch_size=16,
              learning_rate=1e-4, checkpoint_path="vae.pth", device=None, patience=20):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); model.to(device)
    train = _images_tensor(X_train); val = _images_tensor(X_val if X_val is not None else X_train)
    train_dl = DataLoader(TensorDataset(train), batch_size=batch_size, shuffle=True, pin_memory=device.type == "cuda")
    val_dl = DataLoader(TensorDataset(val), batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda")
    optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.2, patience=5)
    history = {k: [] for k in ("loss", "recon_loss", "kl_loss", "val_loss", "val_recon_loss", "val_kl_loss")}
    best = float("inf"); stale = 0; path = Path(checkpoint_path); path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train(); sums = np.zeros(3); count = 0
        for (x,) in train_dl:
            x = x.to(device); optimizer.zero_grad(set_to_none=True); loss, recon, kl = model.training_step(x)
            loss.backward(); optimizer.step(); sums += np.array([loss.item(), recon.item(), kl.item()]) * len(x); count += len(x)
        tr = sums / max(count, 1); model.eval(); sums = np.zeros(3); count = 0
        with torch.no_grad():
            for (x,) in val_dl:
                x = x.to(device); logits, mu, lv, _ = model(x); vals = model.loss_function(x, logits, mu, lv)
                sums += np.array([v.item() for v in vals]) * len(x); count += len(x)
        va = sums / max(count, 1); scheduler.step(va[0])
        for k, v in zip(("loss", "recon_loss", "kl_loss"), tr): history[k].append(float(v))
        for k, v in zip(("val_loss", "val_recon_loss", "val_kl_loss"), va): history[k].append(float(v))
        print(f"Époque {epoch+1}/{epochs} — loss {tr[0]:.3f} — recon {tr[1]:.3f} — KL {tr[2]:.3f} — val {va[0]:.3f}")
        if va[0] < best:
            best = float(va[0]); stale = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch+1, "best_val_loss": best}, path)
        else:
            stale += 1
            if stale >= patience: print(f"Arrêt anticipé à l'époque {epoch+1}"); break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model_state_dict"])
    return model, history
