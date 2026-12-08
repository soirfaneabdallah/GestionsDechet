"""Inférence d'images avec des modèles PyTorch (format NCHW)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_image(img_path, target_size):
    """Charge une image RGB, la redimensionne et renvoie (tensor NCHW, PIL)."""
    img = Image.open(img_path).convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR)
    array = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor, img


def _probabilities(model, tensor):
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Le modèle doit être un torch.nn.Module. Les anciens modèles issus de l’ancien framework ne sont pas compatibles.")
    device = _model_device(model)
    model.eval()
    with torch.inference_mode():
        output = model(tensor.to(device))
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.ndim == 1:
            output = output.unsqueeze(1)
        if output.shape[1] == 1:
            return torch.sigmoid(output).cpu().numpy()
        return torch.softmax(output, dim=1).cpu().numpy()


def predict(img_path, discriminateur, classificateur, target_size=225, list_name=None, threshold=0.5):
    """Détecte si l'image est connue puis la classe; retourne un résultat structuré."""
    img_tensor, img = prepare_image(img_path, target_size)
    disc = _probabilities(discriminateur, img_tensor)
    known_score = float(disc[0, 0])  # classe 0 = connue pour un discriminateur à deux sorties
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img)
    if known_score >= threshold:
        probs = _probabilities(classificateur, img_tensor)[0]
        class_id = int(np.argmax(probs)); confidence = float(probs[class_id])
        class_name = list_name[class_id] if list_name is not None else str(class_id)
        ax.set_title(f"{class_name} — confiance {confidence:.1%}")
        result = {"known": True, "class_id": class_id, "class_name": class_name,
                  "confidence": confidence, "known_score": known_score}
    else:
        ax.set_title(f"Classe inconnue — score {known_score:.1%}")
        result = {"known": False, "class_id": None, "class_name": None,
                  "confidence": known_score, "known_score": known_score}
    ax.axis("off"); plt.tight_layout(); plt.show()
    return result
