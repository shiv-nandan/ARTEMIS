"""
models/deep_learning/prediction_heads.py
----------------------------------------
Specialized prediction heads and confidence calibration modules for ARTEMIS v2:
- StockMovementHead: Binary direction classification (price up vs down/flat)
- RegimeClassificationHead: 3-class market regime (Bull, Bear, High-Volatility)
- RegimeTransitionHead: Multi-task future regime & transition event prediction
- MultiHorizonHead: Multi-horizon regime forecasting wrapper (5, 10, 20 days)
- TemperatureScaling: Post-hoc probabilistic calibration
- Confidence thresholding & quantile prediction interval utilities
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Dict, List, Tuple, Union, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config_dl

log = logging.getLogger(__name__)


class StockMovementHead(nn.Module):
    """
    Binary prediction head: price up (1) or down/flat (0).
    """

    def __init__(self, input_dim: int, dropout: float = 0.1):
        super().__init__()
        hidden_dim = max(32, input_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns binary logits of shape [B, 2]."""
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns probability of upward movement [B]."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)[:, 1]


class RegimeClassificationHead(nn.Module):
    """
    3-class classification head: Bear (0), High-Volatility (1), Bull (2).
    """

    def __init__(self, input_dim: int, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        hidden_dim = max(32, input_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns regime logits of shape [B, num_classes]."""
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns regime probabilities of shape [B, num_classes]."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


class RegimeTransitionHead(nn.Module):
    """
    Predicts regime transition at a given horizon h:
    - 3-class future regime: Bull / Bear / High-Volatility
    - Binary transition event: will regime change from current state?
    - Transition probability vector (3 classes)
    """

    def __init__(self, input_dim: int, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        hidden_dim = max(32, input_dim // 2)

        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.future_regime_head = nn.Linear(hidden_dim, num_classes)
        self.transition_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Returns dict containing:
          'future_regime_logits': [B, num_classes]
          'transition_logit': [B, 1]
          'regime_proba': [B, num_classes]
        """
        shared_repr = self.shared(x)
        future_regime_logits = self.future_regime_head(shared_repr)
        transition_logit = self.transition_head(shared_repr)
        regime_proba = torch.softmax(future_regime_logits, dim=-1)

        return {
            "future_regime_logits": future_regime_logits,
            "transition_logit": transition_logit,
            "regime_proba": regime_proba,
        }


class MultiHorizonHead(nn.Module):
    """
    Wraps one RegimeTransitionHead per forecast horizon [5, 10, 20].
    """

    def __init__(
        self,
        input_dim: int,
        horizons: Optional[List[int]] = None,
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizons = horizons or getattr(config_dl, "FORECAST_HORIZONS", [5, 10, 20])
        self.heads = nn.ModuleDict({
            str(h): RegimeTransitionHead(input_dim, num_classes=num_classes, dropout=dropout)
            for h in self.horizons
        })

    def forward(self, x: torch.Tensor) -> Dict[int, Dict[str, torch.Tensor]]:
        """Returns predictions keyed by horizon integer."""
        return {h: self.heads[str(h)](x) for h in self.horizons}


class TemperatureScaling(nn.Module):
    """
    Post-hoc calibration using a single learned temperature parameter T > 0.
    Call .calibrate(val_logits, val_labels) before inference.
    """

    def __init__(self, init_temperature: float = 1.5):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * float(init_temperature))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature."""
        temp = torch.clamp(self.temperature, min=1e-3, max=100.0)
        return logits / temp

    def calibrate(
        self,
        logits: Union[torch.Tensor, np.ndarray],
        labels: Union[torch.Tensor, np.ndarray],
        lr: float = 0.01,
        max_iter: int = 100,
    ) -> float:
        """
        Optimize temperature on validation predictions via negative log-likelihood.
        """
        if isinstance(logits, np.ndarray):
            logits = torch.from_numpy(logits).float()
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels).long()

        device = self.temperature.device
        logits = logits.to(device)
        labels = labels.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_step():
            optimizer.zero_grad()
            scaled_logits = self.forward(logits)
            loss = criterion(scaled_logits, labels)
            loss.backward()
            return loss

        try:
            optimizer.step(eval_step)
        except Exception:
            # Fallback to Adam if L-BFGS line-search fails
            adam_opt = torch.optim.Adam([self.temperature], lr=lr)
            for _ in range(max_iter):
                adam_opt.zero_grad()
                scaled_logits = self.forward(logits)
                loss = criterion(scaled_logits, labels)
                loss.backward()
                adam_opt.step()

        with torch.no_grad():
            self.temperature.clamp_(min=1e-3, max=100.0)

        log.info("Temperature scaling calibrated: T = %.4f", self.temperature.item())
        return float(self.temperature.item())


def apply_confidence_threshold(
    probas: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.60,
    label_below: str = "LOW_CONFIDENCE",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply confidence thresholding to model probabilities.
    Samples with max probability < threshold are assigned label_below.

    Args:
        probas: [N, C] class probabilities or [N] binary probabilities
        threshold: minimum probability required for confident prediction
        label_below: label assigned to unconfident predictions

    Returns:
        (final_labels, is_confident_mask)
    """
    if isinstance(probas, torch.Tensor):
        probas = probas.detach().cpu().numpy()

    if probas.ndim == 1:
        # Binary probability p -> [1-p, p]
        p_up = probas
        p_down = 1.0 - p_up
        probas = np.column_stack([p_down, p_up])

    max_p = np.max(probas, axis=-1)
    argmax_preds = np.argmax(probas, axis=-1)

    is_confident = max_p >= threshold
    final_labels = np.empty(len(argmax_preds), dtype=object)

    for i in range(len(argmax_preds)):
        if is_confident[i]:
            final_labels[i] = int(argmax_preds[i])
        else:
            final_labels[i] = label_below

    return final_labels, is_confident


def compute_prediction_intervals(
    quantile_preds: Dict[Union[float, str], Union[np.ndarray, pd.Series, List[float]]],
) -> pd.DataFrame:
    """
    Convert quantile predictions to a prediction interval DataFrame.

    Args:
        quantile_preds: dict mapping quantile floats (e.g. 0.1, 0.5, 0.9) to 1D arrays
    Returns:
        pd.DataFrame with columns:
        ['lower_bound', 'median', 'upper_bound', 'interval_width']
    """
    parsed: Dict[float, np.ndarray] = {}
    for k, v in quantile_preds.items():
        q_float = float(k)
        if isinstance(v, (pd.Series, pd.DataFrame)):
            arr = v.values.flatten()
        elif isinstance(v, np.ndarray):
            arr = v.flatten()
        else:
            arr = np.array(v, dtype=np.float32).flatten()
        parsed[q_float] = arr

    sorted_quantiles = sorted(parsed.keys())
    if len(sorted_quantiles) < 2:
        raise ValueError("compute_prediction_intervals requires at least 2 quantiles (lower and upper)")

    lower_q = sorted_quantiles[0]
    upper_q = sorted_quantiles[-1]
    median_q = 0.5 if 0.5 in parsed else sorted_quantiles[len(sorted_quantiles) // 2]

    lower = parsed[lower_q]
    upper = parsed[upper_q]
    median = parsed[median_q]

    interval_width = upper - lower

    return pd.DataFrame({
        "lower_bound": lower,
        "median": median,
        "upper_bound": upper,
        "interval_width": interval_width,
    })
