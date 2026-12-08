"""Évaluation d'un détecteur d'inconnus par seuillage de la confiance du modèle.

Convention des étiquettes : ``0`` = connu, ``1`` = inconnu (anomalie).
Un échantillon est déclaré inconnu lorsque la confiance du modèle est
strictement inférieure au seuil.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score


def eval_with_thresholds(model: Any, X_test: np.ndarray, y_test: np.ndarray,
                         thresholds: Sequence[float]) -> Dict[float, Dict[str, float]]:
    """Évalue la détection d'inconnus pour chaque seuil de confiance.

    Args:
        model: modèle PyTorch (logits multi-classes ou score binaire).
        X_test: images normalisées.
        y_test: étiquettes (0 = connu, 1 = inconnu).
        thresholds: seuils de confiance à tester.

    Returns:
        Dictionnaire ``seuil -> {connus_detectes, inconnus_detectes, accuracy}``.
    """
    import torch
    if isinstance(model, torch.nn.Module):
        arr = np.asarray(X_test, dtype=np.float32)
        if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
            arr = np.transpose(arr[..., :3], (0, 3, 1, 2))
        if arr.max(initial=0) > 1.0: arr = arr / 255.0
        device = next(model.parameters(), torch.empty(0)).device
        model.eval(); chunks = []
        with torch.inference_mode():
            for start in range(0, len(arr), 64):
                out = model(torch.from_numpy(np.ascontiguousarray(arr[start:start+64])).to(device))
                if isinstance(out, (tuple, list)): out = out[0]
                chunks.append(torch.softmax(out, dim=1).cpu().numpy())
        probs = np.concatenate(chunks, axis=0)
    elif hasattr(model, "predict"):
        probs = model.predict(X_test)
    else:
        raise TypeError("model doit être un modèle PyTorch.")
    conf = np.max(probs, axis=1) if probs.ndim > 1 else probs

    results: Dict[float, Dict[str, float]] = {}
    for t in thresholds:
        y_pred = (conf < t).astype(int)
        results[t] = {
            "connus_detectes": int(np.sum((y_test == 0) & (y_pred == 0))),
            "inconnus_detectes": int(np.sum((y_test == 1) & (y_pred == 1))),
            "accuracy": accuracy_score(y_test, y_pred),
        }
    return results


def plot_threshold_results(results: Dict[float, Dict[str, float]]) -> float:
    """Trace les détections selon le seuil et renvoie le seuil de meilleure accuracy."""
    seuils = list(results.keys())
    connus = [r["connus_detectes"] for r in results.values()]
    inconnus = [r["inconnus_detectes"] for r in results.values()]
    accs = [r["accuracy"] for r in results.values()]

    _, ax = plt.subplots(figsize=(10, 6))
    ax.plot(seuils, connus, label="Connus détectés", marker="o")
    ax.plot(seuils, inconnus, label="Inconnus détectés", marker="s")
    ax.set_xlabel("Seuil de confiance")
    ax.set_ylabel("Nombre d'images détectées")
    ax.grid(True)
    ax.legend(loc="best")
    plt.title("Évolution des détections selon le seuil")
    plt.show()

    best_seuil = seuils[int(np.argmax(accs))]
    print(f"Meilleur seuil : {best_seuil:.3f} (accuracy = {max(accs):.4f})")
    return best_seuil
