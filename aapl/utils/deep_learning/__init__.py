"""
utils/deep_learning/__init__.py
-------------------------------
Deep Learning infrastructure and utilities for ARTEMIS v2.

Modules:
    - preprocessing : TimeSeriesPreprocessor, chronological_split, make_sequences,
                      create_regime_transition_labels
    - datasets      : FinancialSequenceDataset, CandlestickImageDataset,
                      MultimodalDataset, get_dataloaders, get_image_transforms
    - training      : EarlyStopping, train_epoch, validate_epoch, train_model,
                      checkpointing, optimizers, schedulers, loss criteria
    - evaluation    : Classification and regression metrics, ROC/PR curves,
                      confusion matrix plotting, model comparison, walk-forward CV
    - explainability: SHAP for deep learning, Grad-CAM for CNNs,
                      attention heatmap visualisations
"""

from utils.deep_learning import preprocessing
from utils.deep_learning import datasets
from utils.deep_learning import training
from utils.deep_learning import evaluation
from utils.deep_learning import explainability

__all__ = [
    "preprocessing",
    "datasets",
    "training",
    "evaluation",
    "explainability",
]
