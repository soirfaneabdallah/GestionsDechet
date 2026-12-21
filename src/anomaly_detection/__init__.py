"""Détection d'anomalies et VAE résiduel PyTorch."""

from .thresholds import eval_with_thresholds, plot_threshold_results

from .vae import (
    ResidualVAE,
    build_vae,
    PretrainedResidualVAE,
    PretrainedResNetEncoder,
    estimate_normal_score_scales,
)

from .feature_bank import (
    extract_patch_features,
    build_memory_bank,
    compute_anomaly_score,
    compute_scores,
    extract_global_features,
    fit_feature_detector,
    score_feature_detector,
)

__all__ = [
    "eval_with_thresholds",
    "plot_threshold_results",
    "ResidualVAE",
    "PretrainedResidualVAE",
    "PretrainedResNetEncoder",
    "build_vae",
    "estimate_normal_score_scales",
    "extract_patch_features",
    "build_memory_bank",
    "compute_anomaly_score",
    "compute_scores",
    "extract_global_features",
    "fit_feature_detector",
    "score_feature_detector",
]