"""
models/prediction_models.py
----------------------------
Train, evaluate and persist the three classical ML classifiers:
    - Random Forest
    - Gradient Boosting (XGBoost)
    - Logistic Regression

Also includes time-series-aware train/test splitting and SHAP explainability.
"""

from __future__ import annotations
import os, logging, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    ConfusionMatrixDisplay, mean_absolute_error,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
import xgboost as xgb
import shap

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Train / Test split (time-series safe)
# ─────────────────────────────────────────────────────────────────────────────

def time_series_split(
    df: pd.DataFrame,
    target_col: str = "Target",
    test_size:  float = config.TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Chronological split — NO shuffling to prevent look-ahead bias.
    Drops non-feature columns before returning X.
    """
    drop_cols = [
        target_col, "Future_Return", "Regime_Code", "Regime", "Date",
        "Open", "High", "Low", "Close", "Volume",
        "Gold_Close", "Silver_Close", "SP500_Close", "Forex_Close", "EURUSD", "USDINR", "VIX_Close", "OBV",
        "BB_Upper_20", "BB_Mid_20", "BB_Lower_20",
        "SMA_5", "EMA_5", "SMA_10", "EMA_10", "SMA_20", "EMA_20", "SMA_50", "EMA_50",
    ]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df[target_col]

    test_start = _two_year_test_start(df.index, test_size)
    split_idx = int(test_start)
    gap = max(0, int(config.PREDICTION_HORIZON))
    train_end = max(0, split_idx - gap)
    X_train, X_test = X.iloc[:train_end], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:train_end], y.iloc[split_idx:]

    if len(X_train) == 0:
        raise ValueError("Not enough data to train. Feature matrix is empty after dropping NaNs. Check if external datasets overlap with the stock's date range.")

    log.info(
        "Train: %d rows (%s → %s) | Test: %d rows (%s → %s)",
        len(X_train), X_train.index[0].date(), X_train.index[-1].date(),
        len(X_test),  X_test.index[0].date(),  X_test.index[-1].date() if len(X_test) > 0 else "N/A",
    )
    return X_train, X_test, y_train, y_test


def _two_year_test_start(index: pd.Index, fallback_test_size: float) -> int:
    """Position of the first row in the final two calendar years."""
    if len(index) == 0:
        return 0
    try:
        dates = pd.DatetimeIndex(index)
        cutoff = dates.max() - pd.DateOffset(years=int(config.BACKTEST_YEARS))
        start = int(dates.searchsorted(cutoff, side="left"))
        if 0 < start < len(dates):
            return start
    except (TypeError, ValueError):
        pass
    return max(1, min(len(index) - 1, int(len(index) * (1 - fallback_test_size))))


def time_series_split_with_validation(
    df: pd.DataFrame,
    target_col: str = "Target",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create train, validation, and final two-year test partitions with purged gaps."""
    if target_col not in df:
        raise ValueError(f"Missing target column: {target_col}")
    drop_cols = {
        target_col, "Future_Return", "Regime_Code", "Regime", "Date",
        "Open", "High", "Low", "Close", "Volume", "Gold_Close",
        "Silver_Close", "SP500_Close", "Forex_Close", "EURUSD", "USDINR",
        "VIX_Close", "OBV", "BB_Upper_20", "BB_Mid_20", "BB_Lower_20",
        "SMA_5", "EMA_5", "SMA_10", "EMA_10", "SMA_20", "EMA_20",
        "SMA_50", "EMA_50",
    }
    feature_cols = [column for column in df.columns if column not in drop_cols]
    X, y = df[feature_cols], df[target_col]
    test_start = _two_year_test_start(df.index, config.TEST_SIZE)
    gap = max(0, int(config.PREDICTION_HORIZON))

    try:
        dates = pd.DatetimeIndex(df.index)
        validation_cutoff = dates[test_start] - pd.DateOffset(months=int(config.STRATEGY_VALIDATION_MONTHS))
        validation_start = int(dates.searchsorted(validation_cutoff, side="left"))
    except (TypeError, ValueError, IndexError):
        validation_start = max(1, test_start - int(len(df) * 0.15))

    train_end = max(1, validation_start - gap)
    validation_end = max(validation_start, test_start - gap)
    X_train, X_val, X_test = X.iloc[:train_end], X.iloc[validation_start:validation_end], X.iloc[test_start:]
    y_train, y_val, y_test = y.iloc[:train_end], y.iloc[validation_start:validation_end], y.iloc[test_start:]
    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError("Not enough rows for a purged train/validation/two-year test split.")

    log.info(
        "Purged split | train %s→%s (%d) | validation %s→%s (%d) | final test %s→%s (%d)",
        X_train.index[0].date(), X_train.index[-1].date(), len(X_train),
        X_val.index[0].date(), X_val.index[-1].date(), len(X_val),
        X_test.index[0].date(), X_test.index[-1].date(), len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────────────────────────────────

def build_random_forest() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)),
    ])


def build_gradient_boosting() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    GradientBoostingClassifier(**config.GRADIENT_BOOSTING_PARAMS)),
    ])


def build_logistic_regression() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(**config.LOGISTIC_REGRESSION_PARAMS)),
    ])


def build_xgboost() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)),
    ])


MODEL_REGISTRY = {
    "RandomForest":        build_random_forest,
    "GradientBoosting":    build_gradient_boosting,
    "XGBoost":             build_xgboost,
    "LogisticRegression":  build_logistic_regression,
}


PARAM_GRIDS = {
    "RandomForest": {
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [3, 5, 10, None],
        "clf__min_samples_split": [2, 5, 10]
    },
    "GradientBoosting": {
        "clf__n_estimators": [50, 100, 200],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__max_depth": [3, 5, 7]
    },
    "XGBoost": {
        "clf__n_estimators": [50, 100, 200],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__max_depth": [3, 5, 7],
        "clf__subsample": [0.8, 1.0]
    },
    "LogisticRegression": {
        "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs", "saga"]
    }
}


# ─────────────────────────────────────────────────────────────────────────────
# Training & evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune: bool = True
) -> Pipeline:
    """Build and fit a named model with automated hyperparameter tuning."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Choose from {list(MODEL_REGISTRY)}")

    log.info("Training %s …", name)
    pipeline = MODEL_REGISTRY[name]()
    
    if tune and name in PARAM_GRIDS:
        log.info("Tuning %s via RandomizedSearchCV...", name)
        # Random search to avoid full exhaustive search taking too long
        search = RandomizedSearchCV(
            pipeline, 
            param_distributions=PARAM_GRIDS[name], 
            n_iter=5,
            cv=TimeSeriesSplit(n_splits=3, gap=max(0, int(config.PREDICTION_HORIZON))),
            scoring="roc_auc", 
            random_state=42, 
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        log.info("Best parameters for %s: %s", name, search.best_params_)
        pipeline = search.best_estimator_
    else:
        pipeline.fit(X_train, y_train)
        
    log.info("%s training complete.", name)
    return pipeline


def evaluate_model(
    name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Return a dict of evaluation metrics."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model":    name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc":  round(roc_auc_score(y_test, y_proba), 4) if y_test.nunique(dropna=True) > 1 else None,
        "report":   classification_report(y_test, y_pred),
    }

    log.info(
        "%s | Accuracy: %.4f | ROC-AUC: %s",
        name, metrics["accuracy"], metrics["roc_auc"],
    )
    return metrics


def plot_confusion_matrix(
    name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: str | None = None,
):
    disp = ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["Down", "Up"],
        cmap="Blues",
    )
    disp.ax_.set_title(f"{name} — Confusion Matrix")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show(block=False)
    plt.pause(0.1)


# ─────────────────────────────────────────────────────────────────────────────
# SHAP Explainability
# ─────────────────────────────────────────────────────────────────────────────

def explain_with_shap(
    model: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    max_display: int = 15,
    save_path: str | None = None,
) -> shap.Explanation:
    """
    Compute SHAP values for the test set using a TreeExplainer
    (falls back to KernelExplainer for non-tree models).
    """
    # Extract the raw classifier and the scaler from the pipeline
    scaler = model.named_steps["scaler"]
    clf    = model.named_steps["clf"]

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    plt.style.use('dark_background')
    try:
        explainer   = shap.TreeExplainer(clf)
        shap_values = explainer(X_test_scaled)
    except Exception:
        log.warning("TreeExplainer failed — falling back to KernelExplainer (slow).")
        explainer   = shap.KernelExplainer(clf.predict_proba, shap.sample(X_train_scaled, 100))
        shap_values = explainer(X_test_scaled)

    # Summary plot
    fig = plt.figure(facecolor='#0d1117')
    # Random Forest returns (samples, features, classes), XGBoost returns (samples, features)
    if len(shap_values.shape) == 3:
        plot_values = shap_values[:, :, 1]
    else:
        plot_values = shap_values
        
    shap.summary_plot(plot_values, X_test_scaled, max_display=max_display, show=False)
    plt.title("SHAP Feature Importance — Class 1 (Price Up)", color='#e6edf3', fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor='#0d1117')
        log.info("SHAP plot saved → %s", save_path)

    plt.close(fig)
    return shap_values


def feature_importance_plot(
    name: str,
    model: Pipeline,
    feature_names: list[str],
    top_n: int = 20,
    save_path: str | None = None,
):
    """Bar chart of feature importance for tree-based models."""
    clf = model.named_steps["clf"]

    if not hasattr(clf, "feature_importances_"):
        log.warning("%s does not expose feature_importances_", name)
        return

    importances = pd.Series(clf.feature_importances_, index=feature_names)
    importances = importances.nlargest(top_n).sort_values()

    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    importances.plot(kind="barh", ax=ax, color="#00e5a0", alpha=0.8)
    ax.set_title(f"{name} — Top {top_n} Feature Importances", color='#e6edf3', fontweight='bold')
    ax.set_xlabel("Importance", color='#7d8590')
    ax.tick_params(colors='#7d8590')
    ax.grid(alpha=0.1, color='#30363d')
    for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor='#0d1117')
    
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model: Pipeline, name: str, path: str | None = None):
    path = path or os.path.join(config.MODELS_DIR, f"{name}.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    log.info("Model saved → %s", path)


def load_model(name: str, path: str | None = None) -> Pipeline:
    path = path or os.path.join(config.MODELS_DIR, f"{name}.pkl")
    return joblib.load(path)


# ─────────────────────────────────────────────────────────────────────────────
# Train all models — convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate_all(
    X_train, X_test, y_train, y_test, X_validation=None, y_validation=None
) -> dict[str, dict]:
    """Tune on chronological folds, choose from validation, refit before final test."""
    results = {}
    for name in MODEL_REGISTRY:
        model   = train_model(name, X_train, y_train)
        validation_metrics = evaluate_model(name, model, X_validation, y_validation) if X_validation is not None else None
        validation_proba = model.predict_proba(X_validation)[:, 1] if X_validation is not None else None
        if X_validation is not None:
            X_refit = pd.concat([X_train, X_validation])
            y_refit = pd.concat([y_train, y_validation])
            model.fit(X_refit, y_refit)
        metrics = evaluate_model(name, model, X_test, y_test)
        save_model(model, name)
        results[name] = {
            "model": model,
            "metrics": metrics,
            "validation_metrics": validation_metrics,
            "validation_proba": validation_proba,
        }
    return results


def train_return_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict]:
    """Fit robust direct-return regressors using purged chronological CV."""
    from scipy.stats import spearmanr

    lower, upper = y_train.quantile([0.01, 0.99]).astype(float)
    y_train_clipped = y_train.clip(lower, upper)
    specifications = {
        "ReturnGradientBoosting": (
            Pipeline([("scaler", StandardScaler()), ("reg", GradientBoostingRegressor(random_state=config.RANDOM_STATE))]),
            {
                "reg__n_estimators": [75, 125, 200],
                "reg__learning_rate": [0.02, 0.05, 0.1],
                "reg__max_depth": [2, 3],
                "reg__loss": ["huber", "squared_error"],
            },
        ),
        "ReturnRandomForest": (
            Pipeline([("scaler", StandardScaler()), ("reg", RandomForestRegressor(random_state=config.RANDOM_STATE, n_jobs=1))]),
            {
                "reg__n_estimators": [100, 200],
                "reg__max_depth": [4, 7, None],
                "reg__min_samples_leaf": [5, 10, 20],
            },
        ),
    }
    cv = TimeSeriesSplit(n_splits=3, gap=max(0, int(config.PREDICTION_HORIZON)))
    fitted = {}
    for name, (pipeline, params) in specifications.items():
        search = RandomizedSearchCV(
            pipeline, param_distributions=params, n_iter=4, cv=cv,
            scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_train, y_train_clipped)
        validation_prediction = pd.Series(search.best_estimator_.predict(X_validation), index=X_validation.index, name=name)
        validation_mae = float(mean_absolute_error(y_validation, validation_prediction))
        correlation = spearmanr(y_validation, validation_prediction).correlation

        final_model = search.best_estimator_
        X_refit = pd.concat([X_train, X_validation])
        y_refit = pd.concat([y_train, y_validation]).clip(lower, upper)
        final_model.fit(X_refit, y_refit)
        test_prediction = pd.Series(final_model.predict(X_test), index=X_test.index, name=name)
        save_model(final_model, name)
        fitted[name] = {
            "model": final_model,
            "validation_prediction": validation_prediction,
            "test_prediction": test_prediction,
            "validation_mae": round(validation_mae, 6),
            "validation_rank_correlation": round(float(correlation), 4) if np.isfinite(correlation) else None,
            "test_mae": round(float(mean_absolute_error(y_test, test_prediction)), 6),
            "best_params": search.best_params_,
        }
        log.info(
            "%s | validation MAE %.5f | validation rank corr %s | untouched test MAE %.5f",
            name, validation_mae,
            f"{correlation:.4f}" if np.isfinite(correlation) else "n/a",
            fitted[name]["test_mae"],
        )
    return fitted
