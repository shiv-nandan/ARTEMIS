"""
utils/deep_learning/preprocessing.py
------------------------------------
Time-series preprocessing utilities for deep learning models in ARTEMIS v2.
Includes:
    - TimeSeriesPreprocessor: Leak-free feature scaling (fitted on train only)
    - chronological_split: Strict temporal splitting without look-ahead
    - make_sequences: Sliding window sequence generator for recurrent/transformer models
    - create_regime_transition_labels: Forward-looking regime transition ground truth
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Tuple, List, Union, Optional
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# Add project root to path for config access
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    import config_dl
except ImportError:
    config_dl = None

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. TimeSeriesPreprocessor
# ─────────────────────────────────────────────────────────────────────────────

class TimeSeriesPreprocessor:
    """
    Fits scalers on training data only; transforms validation and test sets.
    Supports StandardScaler, MinMaxScaler, and RobustScaler across 2D (N, D)
    and 3D (N, seq_len, D) time-series tensor shapes.
    """

    def __init__(self, scaler_type: str = "standard"):
        """
        Initialize the preprocessor.

        Args:
            scaler_type (str): Type of scaler ('standard', 'minmax', or 'robust').
        """
        self.scaler_type = scaler_type.lower()
        if self.scaler_type == "standard":
            self.scaler = StandardScaler()
        elif self.scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        elif self.scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(
                f"Unknown scaler_type '{scaler_type}'. Choose from 'standard', 'minmax', or 'robust'."
            )

        self.is_fitted: bool = False
        self.n_features_in_: Optional[int] = None
        self.feature_names_: Optional[List[str]] = None

    def _prepare_array(self, X: Union[np.ndarray, pd.DataFrame, pd.Series]) -> np.ndarray:
        """Convert input to a float32 numpy array and track feature names if applicable."""
        if isinstance(X, pd.DataFrame):
            if not self.is_fitted or self.feature_names_ is None:
                self.feature_names_ = list(X.columns)
            return X.to_numpy(dtype=np.float32)
        elif isinstance(X, pd.Series):
            if not self.is_fitted or self.feature_names_ is None:
                self.feature_names_ = [str(X.name or "feature_0")]
            return X.to_numpy(dtype=np.float32).reshape(-1, 1)
        elif isinstance(X, np.ndarray):
            return X.astype(np.float32)
        else:
            return np.asarray(X, dtype=np.float32)

    def fit(self, X_train: Union[np.ndarray, pd.DataFrame, pd.Series]) -> "TimeSeriesPreprocessor":
        """
        Fit scaler using training features only.

        Args:
            X_train: Training data array of shape (N, D), (N, seq_len, D), or (N,).

        Returns:
            self: The fitted preprocessor instance.
        """
        arr = self._prepare_array(X_train)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
            self.n_features_in_ = 1
            self.scaler.fit(arr)
        elif arr.ndim == 2:
            self.n_features_in_ = arr.shape[1]
            self.scaler.fit(arr)
        elif arr.ndim == 3:
            N, seq_len, D = arr.shape
            self.n_features_in_ = D
            # Flatten sequence dimension to fit statistics per feature
            arr_flat = arr.reshape(-1, D)
            self.scaler.fit(arr_flat)
        else:
            raise ValueError(f"Input X_train has unsupported dimension: {arr.ndim}")

        self.is_fitted = True
        return self

    def transform(self, X: Union[np.ndarray, pd.DataFrame, pd.Series]) -> np.ndarray:
        """
        Transform data using the fitted scaler.

        Args:
            X: Data array to scale.

        Returns:
            np.ndarray: Scaled array matching input shape.
        """
        if not self.is_fitted:
            raise RuntimeError("TimeSeriesPreprocessor is not fitted. Call fit() before transform().")

        arr = self._prepare_array(X)
        if arr.ndim == 1:
            arr_2d = arr.reshape(-1, 1)
            scaled = self.scaler.transform(arr_2d)
            return scaled.ravel().astype(np.float32)
        elif arr.ndim == 2:
            scaled = self.scaler.transform(arr)
            return scaled.astype(np.float32)
        elif arr.ndim == 3:
            N, seq_len, D = arr.shape
            arr_flat = arr.reshape(-1, D)
            scaled_flat = self.scaler.transform(arr_flat)
            scaled = scaled_flat.reshape(N, seq_len, D)
            return scaled.astype(np.float32)
        else:
            raise ValueError(f"Input X has unsupported dimension: {arr.ndim}")

    def fit_transform(self, X_train: Union[np.ndarray, pd.DataFrame, pd.Series]) -> np.ndarray:
        """
        Fit to training data, then transform it.

        Args:
            X_train: Training data array.

        Returns:
            np.ndarray: Scaled array.
        """
        return self.fit(X_train).transform(X_train)

    def inverse_transform(self, X: Union[np.ndarray, pd.DataFrame, pd.Series]) -> np.ndarray:
        """
        Scale back the data to the original representation.

        Args:
            X: Scaled data array.

        Returns:
            np.ndarray: Original-scale array.
        """
        if not self.is_fitted:
            raise RuntimeError("TimeSeriesPreprocessor is not fitted.")

        arr = self._prepare_array(X)
        if arr.ndim == 1:
            arr_2d = arr.reshape(-1, 1)
            unscaled = self.scaler.inverse_transform(arr_2d)
            return unscaled.ravel().astype(np.float32)
        elif arr.ndim == 2:
            unscaled = self.scaler.inverse_transform(arr)
            return unscaled.astype(np.float32)
        elif arr.ndim == 3:
            N, seq_len, D = arr.shape
            arr_flat = arr.reshape(-1, D)
            unscaled_flat = self.scaler.inverse_transform(arr_flat)
            unscaled = unscaled_flat.reshape(N, seq_len, D)
            return unscaled.astype(np.float32)
        else:
            raise ValueError(f"Input X has unsupported dimension: {arr.ndim}")

    def save(self, path: str) -> None:
        """
        Persist the preprocessor to disk using joblib.

        Args:
            path (str): File path for serialization.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        log.info("TimeSeriesPreprocessor saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "TimeSeriesPreprocessor":
        """
        Load a saved preprocessor from disk.

        Args:
            path (str): File path to load.

        Returns:
            TimeSeriesPreprocessor: Restored preprocessor.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Preprocessor file not found at: {path}")
        preprocessor = joblib.load(path)
        log.info("TimeSeriesPreprocessor loaded from %s", path)
        return preprocessor


# ─────────────────────────────────────────────────────────────────────────────
# 2. Chronological Split
# ─────────────────────────────────────────────────────────────────────────────

def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_years: int | None = None,
    validation_months: int = 12,
    gap: int = 0,
    test_context_rows: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits a DataFrame chronologically into train, validation, and test subsets.
    Guarantees strict chronological ordering with zero overlap to prevent look-ahead bias.

    Args:
        df (pd.DataFrame): Time-indexed or chronologically ordered DataFrame.
        train_ratio (float): Proportion of data for training (default: 0.70).
        val_ratio (float): Proportion of data for validation (default: 0.15).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (train_df, val_df, test_df)
    """
    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError("train_ratio and val_ratio must be strictly positive.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"train_ratio ({train_ratio}) + val_ratio ({val_ratio}) must sum to strictly less than 1.0"
        )

    n = len(df)
    if n < 3:
        raise ValueError(f"DataFrame with {n} rows is too small to split into 3 subsets.")

    if test_years is not None:
        try:
            dates = pd.DatetimeIndex(df.index)
            holdout_start = int(dates.searchsorted(dates.max() - pd.DateOffset(years=int(test_years)), side="left"))
        except (TypeError, ValueError):
            holdout_start = int(n * (1 - (1 - train_ratio - val_ratio)))
        test_start = max(1, holdout_start - max(0, int(test_context_rows)))
        try:
            val_start_date = dates[holdout_start] - pd.DateOffset(months=int(validation_months))
            val_start = int(dates.searchsorted(val_start_date, side="left"))
        except (TypeError, ValueError, UnboundLocalError, IndexError):
            val_start = max(1, test_start - int(n * val_ratio))
        train_end = max(1, val_start - max(0, int(gap)))
        # Validation ends just before the actual forecast window. The context
        # rows at the beginning of test_df may overlap validation dates; they
        # are used only as historical inputs, never as test labels.
        val_end = max(val_start, holdout_start - max(0, int(gap)))
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[val_start:val_end].copy()
        test_df = df.iloc[test_start:].copy()
    else:
        n_train = int(n * train_ratio)
        n_val = int(n * (train_ratio + val_ratio))
        train_df = df.iloc[:n_train].copy()
        val_df = df.iloc[n_train:n_val].copy()
        test_df = df.iloc[n_val:].copy()

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("Chronological split produced an empty train, validation, or test partition.")

    log.info(
        "Chronological split completed: Train=%d (%.1f%%), Val=%d (%.1f%%), Test=%d (%.1f%%)",
        len(train_df), len(train_df) / n * 100,
        len(val_df), len(val_df) / n * 100,
        len(test_df), len(test_df) / n * 100,
    )
    return train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Sequence Generator
# ─────────────────────────────────────────────────────────────────────────────

def make_sequences(
    features: Union[np.ndarray, pd.DataFrame],
    targets: Optional[Union[np.ndarray, pd.Series]] = None,
    seq_len: int = 60,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Slide a rolling look-back window of seq_len over time-series features.
    Guarantees no future data leaks into any window.

    For sequence i, the features span time indices [i : i + seq_len], and the
    associated target corresponds to timestamp (i + seq_len - 1).

    Args:
        features: 2D array or DataFrame of shape (N_samples, N_features).
        targets: 1D array or Series of length N_samples, or None.
        seq_len (int): Look-back sequence length (e.g. 60 trading days).

    Returns:
        tuple: (X, y)
            X: np.ndarray of shape (N_sequences, seq_len, N_features)
            y: np.ndarray of shape (N_sequences,) or None if targets was None
    """
    if isinstance(features, (pd.DataFrame, pd.Series)):
        features_arr = features.to_numpy(dtype=np.float32)
    else:
        features_arr = np.asarray(features, dtype=np.float32)

    if features_arr.ndim == 1:
        features_arr = features_arr.reshape(-1, 1)

    n_samples, n_features = features_arr.shape
    if n_samples < seq_len:
        raise ValueError(
            f"Feature sample count ({n_samples}) must be greater than or equal to seq_len ({seq_len})."
        )

    num_seq = n_samples - seq_len + 1

    # Allocate contiguous 3D array for features
    X = np.empty((num_seq, seq_len, n_features), dtype=np.float32)
    for i in range(num_seq):
        X[i] = features_arr[i : i + seq_len]

    if targets is not None:
        if isinstance(targets, (pd.DataFrame, pd.Series)):
            targets_arr = targets.to_numpy()
        else:
            targets_arr = np.asarray(targets)

        if len(targets_arr) != n_samples:
            raise ValueError(
                f"Length of targets ({len(targets_arr)}) does not match length of features ({n_samples})."
            )

        # Target aligned with the last timestamp in the window
        y = np.array([targets_arr[i + seq_len - 1] for i in range(num_seq)])
    else:
        y = None

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 4. Regime Transition Labels
# ─────────────────────────────────────────────────────────────────────────────

def create_regime_transition_labels(
    regimes: pd.Series,
    horizons: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    For each forecast horizon h in horizons:
      - future_regime_h: the regime label h trading days ahead
      - transition_h: 1 if regime at t+h != regime at t, else 0

    Returns a DataFrame with these columns, aligned to regimes.index.
    Uses only information available at each timestamp.

    Args:
        regimes (pd.Series): Series containing regime states or labels.
        horizons (list of int, optional): Horizons in trading days (default: [5, 10, 20]).

    Returns:
        pd.DataFrame: Aligned DataFrame with columns [future_regime_h, transition_h, ...].
    """
    if horizons is None:
        horizons = getattr(config_dl, "FORECAST_HORIZONS", [5, 10, 20])

    df_out = pd.DataFrame(index=regimes.index)

    for h in horizons:
        col_future = f"future_regime_{h}"
        col_trans = f"transition_{h}"

        future_reg = regimes.shift(-h)
        df_out[col_future] = future_reg

        # Transition flag: 1 if different, 0 if identical, NaN if future is out of bounds
        trans_series = pd.Series(index=regimes.index, dtype=float)
        valid_mask = future_reg.notna() & regimes.notna()

        trans_series.loc[valid_mask] = (
            regimes.loc[valid_mask] != future_reg.loc[valid_mask]
        ).astype(float)
        trans_series.loc[~valid_mask] = np.nan

        df_out[col_trans] = trans_series

    return df_out
