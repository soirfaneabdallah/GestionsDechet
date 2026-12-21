"""Projet GestionsDechet : classification et détection d'anomalies de déchets.

Façade d'accès rapide avec imports résolus à la demande. Les modèles
d'apprentissage profond sont implémentés avec PyTorch.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "Load_data": "src.preprocessing.data_loader",
    "select_data": "src.preprocessing.sampling",
    "concat_datasets": "src.preprocessing.sampling",
    "evaluation": "src.utils.model_eval",
    "plot_result": "src.utils.model_eval",
    "compare_models": "src.utils.model_eval",
    "compare_models_full": "src.utils.model_eval",
    "prepare_image": "src.utils.inference",
    "predict": "src.utils.inference",
    "JEPAMaskingConfig": "src.classification.ijepa",
    "JEPAMaskGenerator": "src.classification.ijepa",
    "IJEPADataGenerator": "src.classification.ijepa",
    "WasteCNN": "src.classification.cnn",
    "WasteCNNLocalHead": "src.classification.cnn",
    "WasteCNNGAP": "src.classification.cnn",
    "MobileNetV3Waste": "src.classification.cnn",
    "set_seed": "src.utils.torch_training",
    "IJEPAModel": "src.classification.ijepa_model",
    "ResidualVAE": "src.anomaly_detection.vae",
    "build_vae": "src.anomaly_detection.vae",
    "build_memory_bank": "src.anomaly_detection.feature_bank",
    "compute_anomaly_score": "src.anomaly_detection.feature_bank",
    "compute_scores": "src.anomaly_detection.feature_bank",
    "extract_patch_features": "src.anomaly_detection.feature_bank",
    "extract_global_features": "src.anomaly_detection.feature_bank",
    "fit_feature_detector": "src.anomaly_detection.feature_bank",
    "score_feature_detector": "src.anomaly_detection.feature_bank",
    "train_classifier": "src.utils.torch_training",
    "train_ijepa": "src.utils.torch_training",
    "train_vae": "src.utils.torch_training",
    "eval_with_thresholds": "src.anomaly_detection.thresholds",
    "plot_threshold_results": "src.anomaly_detection.thresholds",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'src' has no attribute {name!r}")
