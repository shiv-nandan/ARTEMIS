"""
models/deep_learning/__init__.py
--------------------------------
Deep Learning models package for ARTEMIS v2.
Exposes time-series, vision, NLP, and multimodal fusion architectures.
"""

from .cnn_candlestick import (
    CandlestickImageDataset,
    CNNCandlestick,
    generate_candlestick_chart,
    generate_chart_dataset,
    train_cnn,
    predict_cnn,
    get_cnn_embeddings,
    compute_gradcam,
)

from .vit_model import (
    ViTCandlestick,
    train_vit,
    predict_vit,
    get_vit_embeddings,
    compare_cnn_vit,
    compute_attention_rollout,
)

__all__ = [
    "CandlestickImageDataset",
    "CNNCandlestick",
    "generate_candlestick_chart",
    "generate_chart_dataset",
    "train_cnn",
    "predict_cnn",
    "get_cnn_embeddings",
    "compute_gradcam",
    "ViTCandlestick",
    "train_vit",
    "predict_vit",
    "get_vit_embeddings",
    "compare_cnn_vit",
    "compute_attention_rollout",
]
