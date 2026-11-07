"""
scripts/evaluate_models.py
--------------------------
Standalone model evaluation and comparison script.
Run:
    python scripts/evaluate_models.py --ticker AAPL
    python scripts/evaluate_models.py --ticker AAPL --model lstm
"""

from __future__ import annotations
import sys, os, argparse, logging, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import config
import config_dl

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("evaluate_models")


def load_model_checkpoint(model_class, checkpoint_path, device):
    """Generic checkpoint loader."""
    import torch
    if not os.path.exists(checkpoint_path):
        log.warning("Checkpoint not found: %s", checkpoint_path)
        return None
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        model_class.load_state_dict(state["model_state_dict"])
    elif isinstance(state, dict):
        model_class.load_state_dict(state)
    log.info("Loaded checkpoint: %s", checkpoint_path)
    return model_class


def evaluate_all(ticker: str):
    """Load trained models from checkpoints and evaluate on test set."""
    import torch
    from dl_main import set_seed, stage_data
    from utils.deep_learning.evaluation import (
        evaluate_classifier, compare_models, plot_confusion_matrix,
        plot_roc_curve, generate_prediction_table
    )

    set_seed(config_dl.DL_SEED)
    device = torch.device(config_dl.DEVICE)

    log.info("=== Evaluating DL models for %s ===", ticker)
    data = stage_data(ticker)

    all_metrics = {}

    # Evaluate ML models first
    for ml_name in ["RandomForest", "GradientBoosting", "XGBoost", "LogisticRegression"]:
        ml_ckpt = os.path.join(config.MODELS_DIR, f"{ml_name}.pkl")
        if os.path.exists(ml_ckpt):
            try:
                import joblib
                from models.prediction_models import evaluate_model, time_series_split
                ml_model = joblib.load(ml_ckpt)
                ml_df    = data["features_df"].select_dtypes(include="number").dropna()
                X_tr, X_te, y_tr, y_te = time_series_split(ml_df)
                m = evaluate_model(ml_name, ml_model, X_te, y_te)
                all_metrics[ml_name] = m
                log.info("ML %s | Acc: %.4f | AUC: %.4f",
                         ml_name, m.get("accuracy", 0), m.get("roc_auc", 0))
            except Exception as e:
                log.warning("ML eval failed for %s: %s", ml_name, e)

    # Evaluate DL numerical models
    for model_name in ["LSTM", "GRU", "Transformer", "TFT"]:
        ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}_best.pt")
        if not os.path.exists(ckpt):
            # Try alternative naming
            ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}.pt")
        if os.path.exists(ckpt):
            try:
                builder_map = {
                    "LSTM": ("models.deep_learning.lstm_model", "build_lstm", "predict_lstm"),
                    "GRU":  ("models.deep_learning.gru_model",  "build_gru",  "predict_gru"),
                    "Transformer": ("models.deep_learning.transformer_model", "build_transformer", "predict_transformer"),
                    "TFT":  ("models.deep_learning.tft_model",  "build_tft",  "predict_tft"),
                }
                mod_path, build_fn, pred_fn = builder_map[model_name]
                mod = __import__(mod_path, fromlist=[build_fn, pred_fn])
                model = getattr(mod, build_fn)(input_dim=data["input_dim"])
                state = torch.load(ckpt, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    model.load_state_dict(state["model_state_dict"])
                elif isinstance(state, dict) and not any(k.startswith("model_state") for k in state):
                    model.load_state_dict(state)
                model.to(device)
                preds, probas = getattr(mod, pred_fn)(model, data["X_test"], device=str(device))
                m = evaluate_classifier(data["y_test"], preds,
                                        probas[:, 1] if probas.ndim > 1 else probas)
                m["model"] = model_name
                all_metrics[model_name] = m

                # Confusion matrix
                cm_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_{model_name}_cm.png")
                if "confusion_matrix" in m:
                    plot_confusion_matrix(m["confusion_matrix"],
                                         class_names=["Down", "Up"],
                                         title=f"{ticker} {model_name}",
                                         save_path=cm_path)

                log.info("DL %s | Acc: %.4f | F1: %.4f",
                         model_name, m.get("accuracy", 0), m.get("f1", 0))
            except Exception as e:
                log.warning("DL eval failed for %s: %s", model_name, e)

    # Evaluate vision models
    for model_name in ["CNN", "ViT"]:
        ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}.pt")
        if os.path.exists(ckpt):
            log.info("Vision checkpoint found for %s — load and eval via respective module", model_name)

    # Save comparison
    if all_metrics:
        comp_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_full_eval_comparison.csv")
        comp_df   = compare_models(all_metrics, save_path=comp_path)
        log.info("\n%s", comp_df.to_string())
        log.info("Comparison saved → %s", comp_path)

    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate ARTEMIS v2 models")
    parser.add_argument("--ticker", default="AAPL")
    args = parser.parse_args()

    os.makedirs(config_dl.DL_PLOTS_DIR,   exist_ok=True)
    os.makedirs(config_dl.DL_REPORTS_DIR, exist_ok=True)

    results = evaluate_all(args.ticker)
    log.info("=== Evaluation complete. Reports saved to: %s ===", config_dl.DL_REPORTS_DIR)


if __name__ == "__main__":
    main()
