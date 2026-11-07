"""
utils/deep_learning/evaluation.py
---------------------------------
Evaluation metrics, visualisations, model comparison benchmarks,
and walk-forward cross-validation for ARTEMIS v2 deep learning models.
"""

from __future__ import annotations
import os
import sys
import copy
import logging
from typing import Dict, List, Optional, Union, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    average_precision_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit

# Add project root to path for config access
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from utils.deep_learning.preprocessing import TimeSeriesPreprocessor, make_sequences
    from utils.deep_learning.datasets import FinancialSequenceDataset
    from utils.deep_learning.training import train_epoch, validate_epoch
except ImportError:
    torch = None

try:
    import config_dl
except ImportError:
    config_dl = None

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Metric Computations & Calibration
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - Threshold Calibration:
# In stock markets, price often drifts upward over time. A naive model might predict
# "UP" 100% of the time to get high raw accuracy (predict-all-up bias).
# find_optimal_threshold tests cutoff thresholds (e.g. from 0.35 to 0.65) on validation data
# to find the cutoff that maximizes Balanced Accuracy or Macro F1 score, preventing this bias.
def find_optimal_threshold(
    y_true: Union[np.ndarray, List, Any],
    y_proba: Union[np.ndarray, List, Any],
    method: str = "macro_f1",
    min_threshold: Optional[float] = None,
    max_threshold: Optional[float] = None,
    num_grid: int = 100,
) -> float:
    """
    Calibrate the classification decision threshold on validation data to prevent 100% recall
    collapse (where models predict 'All Up' due to secular bull market drift).

    Parameters
    ----------
    y_true : 1D array of ground truth labels (0 or 1)
    y_proba : 1D or 2D array of class 1 probabilities
    method : 'macro_f1', 'balanced_accuracy', or 'youden'
    min_threshold : optional lower bound cutoff
    max_threshold : optional upper bound cutoff
    num_grid : number of grid points

    Returns
    -------
    best_th : float, calibrated optimal threshold
    """
    if torch is not None and torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch is not None and torch.is_tensor(y_proba):
        y_proba = y_proba.detach().cpu().numpy()

    y_true_arr = np.asarray(y_true).ravel()
    y_p = np.asarray(y_proba)
    if y_p.ndim == 2 and y_p.shape[1] == 2:
        p1 = y_p[:, 1]
    else:
        p1 = y_p.ravel()

    if len(np.unique(y_true_arr)) < 2 or len(p1) == 0:
        return 0.50

    p_lo = float(np.percentile(p1, 5))
    p_hi = float(np.percentile(p1, 95))
    lo = max(float(min_threshold), p_lo) if min_threshold is not None else p_lo
    hi = min(float(max_threshold), p_hi) if max_threshold is not None else p_hi
    if hi <= lo:
        return float(np.median(p1))

    candidates = np.linspace(lo, hi, num_grid)
    best_score = -1.0
    best_th = float(np.median(p1))

    for th in candidates:
        preds = (p1 >= th).astype(int)
        if method == "macro_f1":
            score = float(f1_score(y_true_arr, preds, average="macro", zero_division=0))
        elif method == "balanced_accuracy":
            score = float(balanced_accuracy_score(y_true_arr, preds))
        elif method == "youden":
            rec = float(recall_score(y_true_arr, preds, zero_division=0))
            spec = float(recall_score(y_true_arr == 0, preds == 0, zero_division=0))
            score = rec + spec - 1.0
        else:
            score = float(f1_score(y_true_arr, preds, average="macro", zero_division=0))

        if score > best_score:
            best_score = score
            best_th = float(th)

    return float(best_th)

# EXPLANATION - evaluate_classifier:
# Evaluates Directional / Classification models (UP vs DOWN).
# Computes:
# - Accuracy: Total correct predictions / total predictions.
# - Precision: When model signals 'BUY/UP', what % actually went UP? (avoids bad trades).
# - Recall: Out of all real UP days, what % did the model catch? (avoids missing profit).
# - F1 Score: Harmonic mean of precision and recall (good balance metric).
# - ROC-AUC: Probability that model ranks a random UP day higher than a DOWN day.
# - PR-AUC: Area under Precision-Recall curve (ideal for imbalanced markets).
# - Brier Score: Mean squared error of probabilities (0.0 = perfect, lower is better).
# - Confusion Matrix: Grid of [True Negatives, False Positives; False Negatives, True Positives].
def evaluate_classifier(
    y_true: Union[np.ndarray, List, torch.Tensor],
    y_pred: Union[np.ndarray, List, torch.Tensor],
    y_proba: Optional[Union[np.ndarray, List, torch.Tensor]] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics:
    accuracy, precision, recall, f1, roc_auc, pr_auc, brier_score, confusion_matrix.

    Supports binary and multi-class classification.
    """
    if torch is not None and torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch is not None and torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()
    if torch is not None and torch.is_tensor(y_proba):
        y_proba = y_proba.detach().cpu().numpy()

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    num_classes = len(unique_classes)
    is_binary = num_classes <= 2

    avg_method = "binary" if is_binary else "weighted"

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=avg_method, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg_method, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg_method, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    brier: Optional[float] = None

    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        try:
            if is_binary:
                if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                    p = y_proba[:, 1]
                else:
                    p = y_proba.ravel()

                roc_auc = float(roc_auc_score(y_true, p))
                precision_pts, recall_pts, _ = precision_recall_curve(y_true, p)
                pr_auc = float(auc(recall_pts, precision_pts))
                brier = float(brier_score_loss(y_true, p))
            else:
                roc_auc = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
                from sklearn.preprocessing import label_binarize
                y_bin = label_binarize(y_true, classes=unique_classes)
                pr_auc = float(average_precision_score(y_bin, y_proba, average="weighted"))
                # Multiclass Brier score: mean squared error between one-hot truth and probabilities
                brier = float(np.mean(np.sum((y_bin - y_proba) ** 2, axis=1)))
        except Exception as e:
            log.warning("Could not calculate probability-based metrics: %s", e)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "confusion_matrix": cm,
    }


# EXPLANATION - evaluate_regressor:
# Evaluates Return / Continuous Price Forecast models.
# Computes:
# - MAE (Mean Absolute Error): Average absolute difference between predicted and actual return.
# - RMSE (Root Mean Squared Error): Penalizes larger prediction blunders heavily.
# - Directional Accuracy: What % of days did the predicted sign (+/-) match the real direction?
# - R2 Score: Proportion of variance explained (1.0 = perfect prediction, 0.0 = naive mean).
def evaluate_regressor(
    y_true: Union[np.ndarray, List, torch.Tensor],
    y_pred: Union[np.ndarray, List, torch.Tensor],
) -> Dict[str, float]:
    """
    Compute regression metrics: MAE, RMSE, Directional Accuracy, and R2 score.
    """
    if torch is not None and torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch is not None and torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    # Directional accuracy: sign match of returns / predictions
    dir_acc = float(np.mean((np.sign(y_pred) == np.sign(y_true)).astype(float)))

    return {
        "mae": mae,
        "rmse": rmse,
        "directional_accuracy": dir_acc,
        "r2": r2,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot formatted confusion matrix with counts and percentages.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(cm))]

    cm_sum = np.sum(cm, axis=1, keepdims=True)
    cm_perc = np.divide(cm, cm_sum, out=np.zeros_like(cm, dtype=float), where=cm_sum != 0) * 100

    annot = np.empty_like(cm).astype(str)
    for i in range(len(cm)):
        for j in range(len(cm)):
            annot[i, j] = f"{cm[i, j]}\n({cm_perc[i, j]:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        log.info("Confusion matrix saved to %s", save_path)
        plt.close(fig)

    return fig


def plot_roc_curve(
    y_true: Union[np.ndarray, List],
    y_proba: Union[np.ndarray, List],
    title: str = "ROC Curve",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot Receiver Operating Characteristic (ROC) curve.
    """
    y_true = np.asarray(y_true).ravel()
    y_proba = np.asarray(y_proba)

    fig, ax = plt.subplots(figsize=(7, 6))

    if y_proba.ndim == 2 and y_proba.shape[1] > 2:
        # Multiclass ROC curves
        from sklearn.preprocessing import label_binarize
        classes = np.unique(y_true)
        y_bin = label_binarize(y_true, classes=classes)
        for i, c in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"Class {c} (AUC = {roc_auc_val:.3f})", linewidth=1.8)
    else:
        if y_proba.ndim == 2 and y_proba.shape[1] == 2:
            p = y_proba[:, 1]
        else:
            p = y_proba.ravel()

        fpr, tpr, _ = roc_curve(y_true, p)
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color="#2b5c8f", lw=2.2, label=f"Model ROC (AUC = {roc_auc_val:.3f})")

    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1.5, label="Random Guess")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        log.info("ROC curve plot saved to %s", save_path)
        plt.close(fig)

    return fig


def plot_pr_curve(
    y_true: Union[np.ndarray, List],
    y_proba: Union[np.ndarray, List],
    title: str = "Precision-Recall Curve",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot Precision-Recall curve.
    """
    y_true = np.asarray(y_true).ravel()
    y_proba = np.asarray(y_proba)

    if y_proba.ndim == 2 and y_proba.shape[1] == 2:
        p = y_proba[:, 1]
    else:
        p = y_proba.ravel()

    precision_pts, recall_pts, _ = precision_recall_curve(y_true, p)
    pr_auc_val = auc(recall_pts, precision_pts)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall_pts, precision_pts, color="#107c41", lw=2.2, label=f"PR Curve (AUC = {pr_auc_val:.3f})")

    baseline = np.mean(y_true)
    ax.axhline(y=baseline, color="grey", linestyle="--", lw=1.5, label=f"Baseline ({baseline:.3f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        log.info("PR curve plot saved to %s", save_path)
        plt.close(fig)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model Comparison
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - compare_models:
# Collects evaluation metrics across all trained deep learning architectures
# (e.g. Transformer, TFT, CNN, SimpleFusion, RegimeFusion) and sorts them into
# a clean leaderboard table ranked by your target metric (e.g. highest F1 or lowest RMSE).
def compare_models(
    results_dict: Dict[str, Dict[str, Any]],
    metric: str = "f1",
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Creates a benchmark comparison DataFrame from {model_name: metrics_dict}.
    Filters out non-scalar fields (e.g. confusion_matrix) and sorts models by the specified metric.

    Args:
        results_dict: Dict mapping model names to their metric evaluation dictionaries.
        metric: Column name to sort by (default: 'f1').
        save_path: Optional CSV output path.

    Returns:
        pd.DataFrame: Comparison table.
    """
    rows = {}
    for model_name, metrics in results_dict.items():
        scalar_metrics = {
            k: v for k, v in metrics.items()
            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)
        }
        rows[model_name] = scalar_metrics

    df = pd.DataFrame.from_dict(rows, orient="index")

    # Sort descending for score metrics, ascending for error metrics
    if metric in df.columns:
        ascending = metric.lower() in ("mae", "rmse", "brier_score", "loss")
        df.sort_values(by=metric, ascending=ascending, inplace=True)

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        df.to_csv(save_path)
        log.info("Model comparison table saved to %s", save_path)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Prediction Table Generator
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - generate_prediction_table:
# Creates a clean day-by-day CSV table aligning timestamps with:
# - Actual target (Did AAPL go Up or Down?)
# - Model prediction (What did the model guess?)
# - Prediction confidence (Softmax probability)
# - Regime probabilities (e.g. % Bull, % Bear, % High-Volatility from HMM)
# This table is directly used for trade analysis, auditing, and backtesting.
def generate_prediction_table(
    timestamps: Union[pd.Index, pd.Series, List],
    y_true: Union[np.ndarray, List, torch.Tensor],
    y_pred: Union[np.ndarray, List, torch.Tensor],
    y_proba: Optional[Union[np.ndarray, List, torch.Tensor]] = None,
    regime_probas: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    model_name: str = "model",
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generates a structured prediction table containing timestamps, actuals,
    predictions, confidence scores, and regime probabilities.

    Saves to CSV if save_path is provided.
    """
    if torch is not None and torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch is not None and torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()
    if torch is not None and torch.is_tensor(y_proba):
        y_proba = y_proba.detach().cpu().numpy()

    y_true_arr = np.asarray(y_true).ravel()
    y_pred_arr = np.asarray(y_pred).ravel()

    # Compute prediction confidence
    if y_proba is not None:
        y_p = np.asarray(y_proba)
        if y_p.ndim == 2:
            confidence = np.max(y_p, axis=1)
        elif y_p.ndim == 1:
            confidence = np.where(y_pred_arr == 1, y_p, 1.0 - y_p)
        else:
            confidence = np.ones(len(y_true_arr), dtype=float)
    else:
        confidence = np.ones(len(y_true_arr), dtype=float)

    table = pd.DataFrame({
        "timestamp": list(timestamps),
        "actual": y_true_arr,
        "predicted": y_pred_arr,
        "confidence": confidence,
    })

    # Regime posterior probabilities
    if regime_probas is not None:
        if isinstance(regime_probas, pd.DataFrame):
            table["regime_bear_prob"] = regime_probas.get("Bear", np.nan).values
            table["regime_hv_prob"] = regime_probas.get("High-Volatility", np.nan).values
            table["regime_bull_prob"] = regime_probas.get("Bull", np.nan).values
        elif isinstance(regime_probas, np.ndarray) and regime_probas.shape[1] >= 3:
            table["regime_bear_prob"] = regime_probas[:, 0]
            table["regime_hv_prob"] = regime_probas[:, 1]
            table["regime_bull_prob"] = regime_probas[:, 2]

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        table.to_csv(save_path, index=False)
        log.info("[%s] Prediction table saved to %s", model_name, save_path)

    return table


# ─────────────────────────────────────────────────────────────────────────────
# 5. Walk-Forward Cross Validation
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - walk_forward_evaluate:
# Standard k-fold cross validation leaks future data into the past, which is fatal in trading.
# Walk-forward cross validation trains strictly on past windows, tests on the immediate
# unseen future window, then rolls the window forward across 5 time splits.
# This gives the truest, leak-free estimate of real-world trading performance.
def walk_forward_evaluate(
    model: nn.Module,
    feature_df: pd.DataFrame,
    seq_len: int = 60,
    device: Union[str, torch.device] = "cpu",
    n_splits: int = 5,
    task: str = "classification",
    target_col: str = "Target",
    epochs_per_fold: int = 5,
    batch_size: int = 64,
) -> List[Dict[str, Any]]:
    """
    Conducts walk-forward cross-validation for time-series forecasting.
    Expands the training window forward in time and evaluates on unseen out-of-fold intervals.

    Returns:
        list of dict: Metrics dictionary for each validation fold.
    """
    if torch is None:
        raise ImportError("PyTorch is required for walk_forward_evaluate.")

    # Drop non-feature columns
    drop_cols = [
        target_col, "Future_Return", "Regime", "Regime_Code",
        "Open", "High", "Low", "Close", "Volume"
    ]
    feat_cols = [c for c in feature_df.columns if c not in drop_cols]

    X_all = feature_df[feat_cols].to_numpy(dtype=np.float32)
    y_all = feature_df[target_col].to_numpy()

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results: List[Dict[str, Any]] = []

    # Store initial model state for clean reset per fold
    initial_state = copy.deepcopy(model.state_dict())

    log.info("Starting %d-fold walk-forward cross-validation...", n_splits)

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X_all), start=1):
        if len(train_idx) < seq_len + 10 or len(test_idx) < seq_len + 5:
            log.warning("Fold %d skipped due to insufficient sample count.", fold)
            continue

        # Split features
        X_train_raw, y_train_raw = X_all[train_idx], y_all[train_idx]
        X_test_raw, y_test_raw = X_all[test_idx], y_all[test_idx]

        # Fit preprocessor on training fold ONLY
        preprocessor = TimeSeriesPreprocessor(scaler_type="standard")
        X_train_scaled = preprocessor.fit_transform(X_train_raw)
        X_test_scaled = preprocessor.transform(X_test_raw)

        # Build sliding windows
        X_train_seq, y_train_seq = make_sequences(X_train_scaled, y_train_raw, seq_len=seq_len)
        X_test_seq, y_test_seq = make_sequences(X_test_scaled, y_test_raw, seq_len=seq_len)

        train_ds = FinancialSequenceDataset(X_train_seq, y_train_seq)
        test_ds = FinancialSequenceDataset(X_test_seq, y_test_seq)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        # Reset model weights
        model_fold = copy.deepcopy(model)
        model_fold.load_state_dict(initial_state)
        model_fold.to(device)

        optimizer = torch.optim.AdamW(model_fold.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()

        for _ in range(epochs_per_fold):
            train_epoch(model_fold, train_loader, optimizer, criterion, device)

        # Inference on out-of-fold test set
        model_fold.eval()
        preds_list, probas_list = [], []

        with torch.no_grad():
            for bx, _ in test_loader:
                bx = bx.to(device)
                out = model_fold(bx)
                if task == "classification":
                    prob = torch.softmax(out, dim=-1)
                    pred = torch.argmax(prob, dim=-1)
                    preds_list.extend(pred.cpu().numpy())
                    probas_list.extend(prob.cpu().numpy())
                else:
                    preds_list.extend(out.squeeze(-1).cpu().numpy())

        preds_arr = np.asarray(preds_list)
        if task == "classification":
            fold_metrics = evaluate_classifier(
                y_true=y_test_seq,
                y_pred=preds_arr,
                y_proba=np.asarray(probas_list),
            )
        else:
            fold_metrics = evaluate_regressor(
                y_true=y_test_seq,
                y_pred=preds_arr,
            )

        fold_metrics["fold"] = fold
        fold_results.append(fold_metrics)
        log.info(
            "Fold %d/%d completed | F1 / DirAcc: %.4f",
            fold, n_splits,
            fold_metrics.get("f1", fold_metrics.get("directional_accuracy", 0.0))
        )

    return fold_results
