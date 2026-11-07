"""
dl_main.py
----------
ARTEMIS v2: End-to-end Deep Learning pipeline runner.
Runs after main.py (ML pipeline) has completed, or standalone.

Usage:
    python dl_main.py                  # full pipeline
    python dl_main.py --smoke-test     # quick end-to-end smoke test
    python dl_main.py --stage data     # data prep only
    python dl_main.py --stage numerical  # train LSTM/GRU/Transformer/TFT
    python dl_main.py --stage vision   # train CNN/ViT
    python dl_main.py --stage text     # prepare FinBERT features
    python dl_main.py --stage fusion   # train multimodal models
    python dl_main.py --stage eval     # evaluate and compare all models
    python dl_main.py --stage backtest # portfolio backtesting
    python dl_main.py --ticker AAPL    # run for a specific ticker

Team: Aditya R Prasanth · T Anandha Krishnan · Shiv Nandan J
"""

from __future__ import annotations
import os, sys, logging, argparse, json
from pathlib import Path

# Ensure project root is on path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for servers / CI
import matplotlib.pyplot as plt

import config
import config_dl

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ARTEMIS-v2")


# ─────────────────────────────────────────────────────────────────────────────
# Seed everything
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = config_dl.DL_SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Directory setup
# ─────────────────────────────────────────────────────────────────────────────

def make_dirs():
    for d in [
        config_dl.CHECKPOINTS_DIR,
        config_dl.CHARTS_DIR,
        config_dl.DL_RESULTS_DIR,
        config_dl.DL_PLOTS_DIR,
        config_dl.DL_REPORTS_DIR,
        config_dl.PREDICTIONS_DIR,
        os.path.join(config.RESULTS_DIR, "dl"),
    ]:
        os.makedirs(d, exist_ok=True)
    log.info("Output directories created.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Data Preparation
# ─────────────────────────────────────────────────────────────────────────────

def stage_data(ticker: str, smoke: bool = False) -> dict:
    """Load, feature-engineer, split, and scale data for DL training."""
    log.info("=== STAGE 1: Data Preparation (%s) ===", ticker)

    from utils.data_ingestion import download_ticker, download_commodities, download_forex
    from utils.feature_engineering import prepare_dataset
    from models.regime_detection import detect_regimes
    from utils.deep_learning.preprocessing import (
        chronological_split, make_sequences, create_regime_transition_labels,
        TimeSeriesPreprocessor,
    )

    # Download
    stock_df    = download_ticker(ticker)
    commodities = download_commodities()
    forex       = download_forex()
    gold_df     = commodities.get("GOLD")
    forex_df    = forex.get(config.FOREX_PAIRS[0])
    gbpusd_df   = forex.get("GBPUSD=X")
    usdinr_df   = forex.get("USDINR=X")

    if stock_df.empty:
        raise RuntimeError(f"No data for {ticker}")

    # Feature engineering (reuse ML pipeline)
    features_df = prepare_dataset(stock_df, ticker=ticker, gold_df=gold_df, forex_df=forex_df,
                                  gbpusd_df=gbpusd_df, usdinr_df=usdinr_df)

    # Add cached macro and market-emotion inputs when the user has refreshed them.
    from utils.dataset_manager import add_cached_context_features
    features_df = add_cached_context_features(features_df)

    # Smoke-test: truncate
    if smoke and config_dl.SMOKE_TEST_MODE:
        features_df = features_df.iloc[-config_dl.SMOKE_TEST_ROWS:]
        log.info("[SMOKE] Truncated to %d rows", len(features_df))

    # Regime detection (reuse ML detector)
    close = stock_df["Close"].dropna()
    regimes, detector = detect_regimes(close)
    features_df["Regime"]      = regimes.reindex(features_df.index)
    features_df["Regime_Code"] = features_df["Regime"].map(
        config_dl.REGIME_LABEL_MAP).fillna(1).astype(int)

    # Regime transition labels for DL
    transition_df = create_regime_transition_labels(
        features_df["Regime"], horizons=config_dl.FORECAST_HORIZONS
    )
    features_df = features_df.join(transition_df, how="left")
    # Missing future-regime labels at the end are expected: they need up to
    # 20 future trading days. Keep those recent rows for the price-direction
    # Curated high-signal stationary feature set: Macro YoY/diffs, Sector Alpha/Beta, Yield Curve,
    # Earnings Surprises, VIX Term Structure, Realized Risk, and HMM Regimes.
    SELECTED_FEATURES = [
        "Macro_CPI_YoY", "Macro_INDPRO_YoY", "Macro_FEDFUNDS_Change_20", "Macro_DGS10_Change_20", "Macro_UNRATE_Change_252",
        "Yield_Spread_10Y_3M", "Yield_Inverted", "Yield_Spread_Change_20",
        "Last_Earnings_Surprise", "In_Earnings_Window",
        "VIX_Term_Ratio", "Volatility_50", "Volatility_20", "ATR_Pct_14", "VIX_Change_5d",
        "Stock_XLK_RelStrength_20", "XLK_Return_20", "Stock_QQQ_Beta_60", "QQQ_Return_20",
        "SMH_Return_20", "Stock_SMH_Corr_20", "DXY_Return_20",
        "Log_Return", "RSI_14", "MACD_Hist", "Regime_Code",
    ]
    feature_cols = [c for c in SELECTED_FEATURES if c in features_df.columns]
    if not feature_cols:
        drop_cols = {"Target", "Future_Return", "Regime", "Date", "Open", "High", "Low", "Close", "Volume"}
        feature_cols = [c for c in features_df.columns if c not in drop_cols]

    required_cols = [c for c in feature_cols if c in features_df.columns] + ["Target", "Future_Return"]
    features_df = features_df.dropna(subset=required_cols)

    # Chronological split
    train_df, val_df, test_df = chronological_split(
        features_df,
        train_ratio=config_dl.TRAIN_RATIO,
        val_ratio=config_dl.VAL_RATIO,
        test_years=None if smoke else config.BACKTEST_YEARS,
        validation_months=config.STRATEGY_VALIDATION_MONTHS,
        gap=0 if smoke else config.PREDICTION_HORIZON,
        test_context_rows=0 if smoke else config_dl.SEQUENCE_LENGTH - 1,
    )
    log.info("Split sizes — Train: %d | Val: %d | Test: %d",
             len(train_df), len(val_df), len(test_df))
    log.info("Selected %d high-signal curated features for training: %s", len(feature_cols), feature_cols)

    # Scaler fit on train only
    preprocessor = TimeSeriesPreprocessor(scaler_type="standard")
    X_train_raw = train_df[feature_cols].values.astype(np.float32)
    X_val_raw   = val_df[feature_cols].values.astype(np.float32)
    X_test_raw  = test_df[feature_cols].values.astype(np.float32)

    X_train_sc  = preprocessor.fit_transform(X_train_raw)
    X_val_sc    = preprocessor.transform(X_val_raw)
    X_test_sc   = preprocessor.transform(X_test_raw)

    # Save scaler
    scaler_path = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_scaler.pkl")
    preprocessor.save(scaler_path)

    # Build sequences
    seq_len = config_dl.SEQUENCE_LENGTH
    if smoke:
        seq_len = min(seq_len, max(10, min(len(train_df), len(val_df), len(test_df)) - 1))
    y_train = train_df["Target"].values.astype(np.int64)
    y_val   = val_df["Target"].values.astype(np.int64)
    y_test  = test_df["Target"].values.astype(np.int64)

    X_seq_train, y_seq_train = make_sequences(X_train_sc, y_train, seq_len)
    X_seq_val,   y_seq_val   = make_sequences(X_val_sc,   y_val,   seq_len)
    X_seq_test,  y_seq_test  = make_sequences(X_test_sc,  y_test,  seq_len)

    # Regime sequences for regime-classification task
    rc_train = train_df["Regime_Code"].values.astype(np.int64)
    rc_val   = val_df["Regime_Code"].values.astype(np.int64)
    rc_test  = test_df["Regime_Code"].values.astype(np.int64)
    _, rc_seq_train = make_sequences(X_train_sc, rc_train, seq_len)
    _, rc_seq_val   = make_sequences(X_val_sc,   rc_val,   seq_len)
    _, rc_seq_test  = make_sequences(X_test_sc,  rc_test,  seq_len)

    # Transition sequence labels
    transition_seqs = {}
    for h in config_dl.FORECAST_HORIZONS:
        frc_col = f"future_regime_{h}"
        tr_col  = f"transition_{h}"
        if frc_col in train_df.columns:
            # Map string regime labels to int codes (handles both str and numeric)
            def _to_regime_code(series):
                # Pandas may return Arrow-backed string dtypes for CSV/cached
                # data. Treat labels and numeric codes independently of dtype.
                mapped = series.map(config_dl.REGIME_LABEL_MAP)
                numeric = pd.to_numeric(series, errors="coerce")
                return mapped.fillna(numeric).fillna(1).to_numpy(dtype=np.int64)
            frc_train = _to_regime_code(train_df[frc_col])
            frc_val   = _to_regime_code(val_df[frc_col])
            frc_test  = _to_regime_code(test_df[frc_col])
            _, frc_seq_train = make_sequences(X_train_sc, frc_train, seq_len)
            _, frc_seq_val   = make_sequences(X_val_sc,   frc_val,   seq_len)
            _, frc_seq_test  = make_sequences(X_test_sc,  frc_test,  seq_len)
            transition_seqs[h] = {
                "train": frc_seq_train, "val": frc_seq_val, "test": frc_seq_test
            }

    log.info("Sequence shapes — Train: %s | Val: %s | Test: %s",
             X_seq_train.shape, X_seq_val.shape, X_seq_test.shape)

    return {
        "ticker":         ticker,
        "stock_df":       stock_df,
        "features_df":    features_df,
        "feature_cols":   feature_cols,
        "input_dim":      len(feature_cols),
        "train_df":       train_df,
        "val_df":         val_df,
        "test_df":        test_df,
        "X_train":        X_seq_train,
        "X_val":          X_seq_val,
        "X_test":         X_seq_test,
        "y_train":        y_seq_train,
        "y_val":          y_seq_val,
        "y_test":         y_seq_test,
        "rc_train":       rc_seq_train,
        "rc_val":         rc_seq_val,
        "rc_test":        rc_seq_test,
        "transition_seqs": transition_seqs,
        "regimes":        regimes,
        "detector":       detector,
        "preprocessor":   preprocessor,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: Numerical DL Models (LSTM, GRU, Transformer, TFT)
# ─────────────────────────────────────────────────────────────────────────────

def stage_numerical(data: dict, smoke: bool = False, model_names: list[str] | None = None, epochs: int | None = None) -> dict:
    """Train selected numerical models (all four by default)."""
    log.info("=== STAGE 2: Numerical DL Models ===")

    from models.deep_learning.lstm_model        import train_lstm, predict_lstm
    from models.deep_learning.gru_model         import train_gru,  predict_gru
    from models.deep_learning.transformer_model import train_transformer, predict_transformer
    from models.deep_learning.tft_model         import train_tft,  predict_tft
    from utils.deep_learning.evaluation         import evaluate_classifier, compare_models, generate_prediction_table

    ticker    = data["ticker"]
    input_dim = data["input_dim"]
    epochs    = epochs if epochs is not None else (config_dl.SMOKE_TEST_EPOCHS if smoke else config_dl.EPOCHS)
    results   = {}

    # Per-model extra kwargs (TFT does not accept 'task')
    model_extra_kwargs = {
        "LSTM":        {"task": "classification"},
        "GRU":         {"task": "classification"},
        "Transformer": {"task": "classification"},
        "TFT":         {},   # train_tft has no 'task' parameter
    }

    model_trainers = {
        "LSTM":        (train_lstm,        predict_lstm),
        "GRU":         (train_gru,         predict_gru),
        "Transformer": (train_transformer, predict_transformer),
        "TFT":         (train_tft,         predict_tft),
    }
    if model_names:
        canonical_map = {k.upper(): k for k in model_trainers.keys()}
        requested_upper = {str(name).strip().upper() for name in model_names}
        unknown = requested_upper.difference(canonical_map.keys())
        if unknown:
            raise ValueError(f"Unknown numerical model(s): {', '.join(sorted(unknown))}")
        valid_keys = {canonical_map[u] for u in requested_upper if u in canonical_map}
        model_trainers = {name: entry for name, entry in model_trainers.items() if name in valid_keys}
        if not model_trainers:
            raise ValueError("Select at least one numerical model to train.")

    for name, (train_fn, predict_fn) in model_trainers.items():
        log.info("Training %s for %s …", name, ticker)
        try:
            extra = model_extra_kwargs.get(name, {})
            model, history = train_fn(
                X_train    = data["X_train"],
                y_train    = data["y_train"],
                X_val      = data["X_val"],
                y_val      = data["y_val"],
                input_dim  = input_dim,
                output_dim = 2,
                model_name = f"{ticker}_{name}",
                epochs     = epochs,
                **extra,
            )

            # Plot training history
            from utils.deep_learning.training import plot_training_history
            hist_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_{name}_loss.png")
            plot_training_history(history, name, save_path=hist_path)

            # Save validation forecasts as well as test forecasts. The
            # backtest stage uses validation only to decide whether a DL
            # signal has earned the right to replace buy-and-hold.
            val_preds, val_probas = predict_fn(model, data["X_val"])

            # Predict on test set
            preds, probas = predict_fn(model, data["X_test"])

            # Calibrate decision threshold on validation set to eliminate 100% recall drift collapse
            from utils.deep_learning.evaluation import find_optimal_threshold
            v_p1 = val_probas[:, 1] if val_probas.ndim > 1 else val_probas
            t_p1 = probas[:, 1] if probas.ndim > 1 else probas
            cal_threshold = find_optimal_threshold(data["y_val"], v_p1)
            log.info("[%s] Calibrated decision threshold on validation set: %.4f", name, cal_threshold)

            # Apply calibrated threshold to both validation and test predictions
            val_preds = (v_p1 >= cal_threshold).astype(int)
            preds     = (t_p1 >= cal_threshold).astype(int)

            # Evaluate
            metrics = evaluate_classifier(
                data["y_test"], preds, t_p1,
                class_names=["Down", "Up"]
            )
            metrics["optimal_threshold"] = cal_threshold
            metrics["model"] = name
            results[name]    = {"model": model, "metrics": metrics, "history": history,
                                "val_preds": val_preds, "val_probas": val_probas,
                                "preds": preds, "probas": probas}

            val_dates = data["val_df"].index[config_dl.SEQUENCE_LENGTH - 1:]
            if len(val_dates) == len(val_preds):
                val_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{name}_val_preds.csv")
                generate_prediction_table(
                    timestamps=val_dates, y_true=data["y_val"], y_pred=val_preds,
                    y_proba=val_probas[:, 1] if val_probas.ndim > 1 else val_probas,
                    model_name=f"{name} validation", save_path=val_path
                )

            # Prediction table
            test_dates = data["test_df"].index[config_dl.SEQUENCE_LENGTH - 1:]
            if len(test_dates) == len(preds):
                pred_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{name}_preds.csv")
                generate_prediction_table(
                    timestamps=test_dates, y_true=data["y_test"], y_pred=preds,
                    y_proba=probas[:, 1] if probas.ndim > 1 else probas,
                    model_name=name, save_path=pred_path
                )
            log.info("%s | Accuracy: %.4f | F1: %.4f",
                     name, metrics.get("accuracy", 0), metrics.get("f1", 0))
        except Exception as e:
            log.error("Failed to train %s: %s", name, e, exc_info=True)
            results[name] = {"metrics": {"model": name, "error": str(e)}}

    # Comparison table
    if results:
        metrics_dict = {k: v["metrics"] for k, v in results.items() if "error" not in v.get("metrics", {})}
        comp_path    = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_numerical_comparison.csv")
        from utils.deep_learning.evaluation import compare_models
        new_comp = compare_models(metrics_dict)
        if os.path.exists(comp_path):
            try:
                old_comp = pd.read_csv(comp_path, index_col=0)
                merged_comp = pd.concat([old_comp, new_comp])
                merged_comp = merged_comp.loc[~merged_comp.index.duplicated(keep="last")]
                merged_comp.to_csv(comp_path)
            except Exception:
                new_comp.to_csv(comp_path)
        else:
            new_comp.to_csv(comp_path)
        log.info("Numerical model comparison saved → %s", comp_path)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3: Vision Pipeline (Candlestick Charts + CNN + ViT)
# ─────────────────────────────────────────────────────────────────────────────

def stage_vision(data: dict, smoke: bool = False, cnn_only: bool = False, vit_only: bool = False, epochs: int | None = None) -> dict:
    """Generate candlestick chart images and train CNN (plus ViT unless cnn_only)."""
    log.info("=== STAGE 3: Vision Pipeline ===")

    from models.deep_learning.cnn_candlestick import (
        generate_chart_dataset, train_cnn, predict_cnn, get_cnn_embeddings
    )
    if not cnn_only:
        from models.deep_learning.vit_model import (
            train_vit, predict_vit, get_vit_embeddings, compare_cnn_vit
        )
    from utils.deep_learning.evaluation import evaluate_classifier, generate_prediction_table

    ticker    = data["ticker"]
    stock_df  = data["stock_df"]
    epochs    = epochs if epochs is not None else (config_dl.SMOKE_TEST_EPOCHS if smoke else config_dl.CNN_EPOCHS)
    max_charts = config_dl.SMOKE_TEST_CHARTS if smoke else None

    # Target: binary movement label (aligned to stock OHLCV)
    label_series = data["features_df"]["Target"].reindex(stock_df.index).dropna()
    chart_dir    = os.path.join(config_dl.CHARTS_DIR, ticker)
    os.makedirs(chart_dir, exist_ok=True)

    # Generate charts
    log.info("Generating candlestick chart images …")
    try:
        image_paths, labels, dates = generate_chart_dataset(
            stock_df      = stock_df,
            labels        = label_series,
            output_dir    = chart_dir,
            window        = config_dl.CHART_WINDOW,
            image_size    = config_dl.IMAGE_SIZE,
            max_charts    = max_charts,
        )
    except Exception as e:
        log.error("Chart generation failed: %s", e, exc_info=True)
        return {}

    if len(image_paths) < 10:
        log.warning("Too few chart images (%d). Skipping vision stage.", len(image_paths))
        return {}

    # Keep the same chronological validation/test windows as the numerical
    # models. The five-row gaps purge overlapping five-day target labels.
    n = len(image_paths)
    if smoke:
        n_train = int(n * config_dl.TRAIN_RATIO)
        n_val = int(n * config_dl.VAL_RATIO)
        train_end, val_start, test_start = n_train, n_train, n_train + n_val
    else:
        chart_dates = pd.DatetimeIndex(dates)
        test_start = int(chart_dates.searchsorted(
            chart_dates.max() - pd.DateOffset(years=config.BACKTEST_YEARS), side="left"
        ))
        val_start = int(chart_dates.searchsorted(
            chart_dates[test_start] - pd.DateOffset(months=config.STRATEGY_VALIDATION_MONTHS), side="left"
        ))
        gap = int(config.PREDICTION_HORIZON)
        train_end = max(1, val_start - gap)
        val_end = max(val_start, test_start - gap)

    if smoke:
        val_end = test_start
    if min(train_end, val_end - val_start, n - test_start) <= 0:
        raise ValueError("CNN chart split produced an empty train, validation, or two-year test period.")

    img_train = image_paths[:train_end]
    lbl_train = labels[:train_end]
    img_val   = image_paths[val_start:val_end]
    lbl_val   = labels[val_start:val_end]
    img_test  = image_paths[test_start:]
    lbl_test  = labels[test_start:]

    vis_results = {}

    # CNN
    if not vit_only:
        log.info("Training CNN (EfficientNet-B0) …")
        try:
            cnn_model, cnn_history = train_cnn(
                image_paths_train=img_train, labels_train=lbl_train,
                image_paths_val=img_val,   labels_val=lbl_val,
                num_classes=2, backbone=config_dl.CNN_BACKBONE,
                model_name=f"{ticker}_CNN", epochs=epochs,
            )
            cnn_preds, cnn_probas = predict_cnn(cnn_model, img_test)
            cnn_val_preds, cnn_val_probas = predict_cnn(cnn_model, img_val)
            from utils.deep_learning.evaluation import find_optimal_threshold
            cal_th_cnn = find_optimal_threshold(lbl_val, cnn_val_probas[:, 1])
            log.info("[CNN] Calibrated decision threshold on validation set: %.4f", cal_th_cnn)
            cnn_preds = (cnn_probas[:, 1] >= cal_th_cnn).astype(int)

            cnn_metrics = evaluate_classifier(lbl_test, cnn_preds, cnn_probas[:, 1],
                                              class_names=["Down", "Up"])
            cnn_metrics["optimal_threshold"] = cal_th_cnn
            cnn_metrics["model"] = "CNN"
            metrics_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_cnn_metrics.csv")
            os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
            pd.DataFrame([cnn_metrics]).to_csv(metrics_path, index=False)
            log.info("CNN metrics saved → %s", metrics_path)
            cnn_embeddings = get_cnn_embeddings(cnn_model, img_test)
            vis_results["CNN"] = {
                "model": cnn_model, "metrics": cnn_metrics, "history": cnn_history,
                "preds": cnn_preds, "probas": cnn_probas,
                "embeddings_test": cnn_embeddings,
                "img_train": img_train, "img_val": img_val, "img_test": img_test,
                "lbl_train": lbl_train, "lbl_val": lbl_val, "lbl_test": lbl_test,
            }
            log.info("CNN | Accuracy: %.4f | F1: %.4f",
                     cnn_metrics.get("accuracy", 0), cnn_metrics.get("f1", 0))
        except Exception as e:
            log.error("CNN training failed: %s", e, exc_info=True)

    if cnn_only:
        return vis_results

    # ViT — use pretrained=False in smoke mode to skip large download
    vit_pretrained = not smoke   # skip ~330 MB download in smoke test
    log.info("Training ViT (ViT-B/16) [pretrained=%s] …", vit_pretrained)
    try:
        vit_model, vit_history = train_vit(
            image_paths_train=img_train, labels_train=lbl_train,
            image_paths_val=img_val,   labels_val=lbl_val,
            num_classes=2, model_name=f"{ticker}_ViT", epochs=epochs,
            pretrained=vit_pretrained,
        )
        vit_preds, vit_probas = predict_vit(vit_model, img_test)
        vit_val_preds, vit_val_probas = predict_vit(vit_model, img_val)
        from utils.deep_learning.evaluation import find_optimal_threshold
        cal_th_vit = find_optimal_threshold(lbl_val, vit_val_probas[:, 1])
        log.info("[ViT] Calibrated decision threshold on validation set: %.4f", cal_th_vit)
        vit_preds = (vit_probas[:, 1] >= cal_th_vit).astype(int)

        vit_metrics = evaluate_classifier(lbl_test, vit_preds, vit_probas[:, 1],
                                          class_names=["Down", "Up"])
        vit_metrics["optimal_threshold"] = cal_th_vit
        vit_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_vit_metrics.csv")
        os.makedirs(os.path.dirname(vit_path), exist_ok=True)
        pd.DataFrame([vit_metrics]).to_csv(vit_path, index=False)
        log.info("ViT metrics saved → %s", vit_path)

        # Save predictions table
        vit_pred_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_ViT_preds.csv")
        test_dates = [os.path.basename(p)[-14:-4] for p in img_test]
        generate_prediction_table(
            timestamps=test_dates, y_true=lbl_test, y_pred=vit_preds,
            y_proba=vit_probas[:, 1], model_name="ViT", save_path=vit_pred_path
        )

        vit_embeddings = get_vit_embeddings(vit_model, img_test)
        vis_results["ViT"] = {
            "model": vit_model, "metrics": vit_metrics, "history": vit_history,
            "preds": vit_preds, "probas": vit_probas,
            "embeddings_test": vit_embeddings,
        }
        log.info("ViT | Accuracy: %.4f | F1: %.4f",
                 vit_metrics.get("accuracy", 0), vit_metrics.get("f1", 0))
    except Exception as e:
        log.error("ViT training failed: %s", e, exc_info=True)

    # CNN vs ViT comparison
    cnn_m = vis_results.get("CNN", {}).get("metrics")
    if not cnn_m:
        cnn_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_cnn_metrics.csv")
        if os.path.exists(cnn_path):
            try:
                cnn_m = pd.read_csv(cnn_path).to_dict(orient="records")[0]
            except Exception:
                pass

    vit_m = vis_results.get("ViT", {}).get("metrics")
    if not vit_m:
        vit_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_vit_metrics.csv")
        if os.path.exists(vit_path):
            try:
                vit_m = pd.read_csv(vit_path).to_dict(orient="records")[0]
            except Exception:
                pass

    if cnn_m and vit_m:
        try:
            comp_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_CNN_vs_ViT.png")
            from models.deep_learning.vit_model import compare_cnn_vit
            compare_cnn_vit(
                cnn_results=cnn_m,
                vit_results=vit_m,
                save_path=comp_path,
            )
            log.info("CNN vs ViT comparison chart saved → %s", comp_path)
        except Exception as e:
            log.warning("CNN/ViT comparison plot failed: %s", e)

    return vis_results


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4: FinBERT Text Features
# ─────────────────────────────────────────────────────────────────────────────

def stage_text(data: dict) -> pd.DataFrame:
    """Prepare FinBERT sentiment features, return DataFrame aligned to features_df."""
    log.info("=== STAGE 4: FinBERT Text Features ===")

    from models.deep_learning.finbert_encoder import prepare_sentiment_features

    ticker       = data["ticker"]
    stock_dates  = data["features_df"].index
    cache_path   = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_sentiment.csv")

    try:
        from utils.dataset_manager import load_news_frame
        news_df = load_news_frame(ticker, start=stock_dates.min(), end=stock_dates.max())
        log.info("News articles aligned for %s: %d", ticker, len(news_df))
        sentiment_df = prepare_sentiment_features(
            news_df     = news_df,
            stock_dates = stock_dates,
            cache_path  = cache_path,
        )
        log.info("Sentiment features shape: %s", sentiment_df.shape)
        return sentiment_df
    except Exception as e:
        log.warning("FinBERT stage failed (%s). Using neutral fallback.", e)
        # Return neutral sentiment (0.33 per class) for all dates
        sent_df = pd.DataFrame(
            {"sent_positive": 0.33, "sent_negative": 0.33, "sent_neutral": 0.34},
            index=stock_dates,
        )
        return sent_df


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5: Multimodal Fusion Training
# ─────────────────────────────────────────────────────────────────────────────

def stage_fusion(data: dict, num_results: dict, vis_results: dict,
                 sentiment_df: pd.DataFrame, smoke: bool = False, epochs: int | None = None,
                 fusion_models: list[str] | None = None) -> dict:
    """Train SimpleMultimodalFusion, CrossModalAttentionFusion, and RegimeConditionedFusion models."""
    log.info("=== STAGE 5: Multimodal Fusion ===")

    from models.deep_learning.cross_modal_attention import (
        SimpleMultimodalFusion, CrossModalAttentionFusion
    )
    from models.deep_learning.regime_conditioned_fusion import RegimeConditionedFusion
    from utils.deep_learning.training import EarlyStopping, plot_training_history
    from utils.deep_learning.evaluation import evaluate_classifier, generate_prediction_table

    ticker    = data["ticker"]
    device    = torch.device(config_dl.DEVICE)
    input_dim = data["input_dim"]
    visual_dim = getattr(config_dl, "FUSION_DIM", 256)

    epochs = epochs if epochs is not None else (config_dl.SMOKE_TEST_EPOCHS if smoke else config_dl.EPOCHS)

    # Normalize requested fusion models
    if fusion_models:
        norm_map = {
            "simplefusion": "SimpleFusion",
            "simple": "SimpleFusion",
            "crossmodalfusion": "CrossModalFusion",
            "crossmodal": "CrossModalFusion",
            "crossmodel": "CrossModalFusion",
            "crossmodelfusion": "CrossModalFusion",
            "regimeconditionedfusion": "RegimeConditionedFusion",
            "regimeconditioned": "RegimeConditionedFusion",
            "regimecond": "RegimeConditionedFusion",
            "regimefusion": "RegimeConditionedFusion",
        }
        requested_fusion = {norm_map.get(m.lower().replace("_", "").replace("-", ""), m) for m in fusion_models}
    else:
        requested_fusion = {"SimpleFusion", "CrossModalFusion", "RegimeConditionedFusion"}

    log.info("Fusion models requested for training: %s", ", ".join(sorted(requested_fusion)))

    # 1. Obtain numerical model representations (prefer GRU, LSTM, Transformer, or load from checkpoint)
    num_model = None
    num_model_name = None
    for cand_name in ["GRU", "LSTM", "Transformer", "TFT"]:
        if cand_name in num_results and "model" in num_results[cand_name]:
            num_model = num_results[cand_name]["model"].to(device)
            num_model_name = cand_name
            break

    if num_model is None:
        for cand_name in ["GRU", "LSTM", "Transformer"]:
            ckpt_p = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{cand_name}.pt")
            if os.path.exists(ckpt_p):
                try:
                    ckpt = torch.load(ckpt_p, map_location=device)
                    sd = ckpt.get("model_state_dict", ckpt)
                    in_dim = ckpt.get("input_dim", input_dim)
                    if in_dim != input_dim:
                        log.info("Checkpoint %s feature dim (%d) != current data dim (%d), will retrain encoder.", cand_name, in_dim, input_dim)
                        continue
                    if cand_name == "GRU":
                        from models.deep_learning.gru_model import GRUForecaster
                        loaded = GRUForecaster(input_dim=in_dim, hidden_dim=config_dl.GRU_HIDDEN_DIM,
                                               num_layers=config_dl.GRU_NUM_LAYERS, output_dim=2,
                                               dropout=config_dl.DROPOUT, task="classification")
                    elif cand_name == "LSTM":
                        from models.deep_learning.lstm_model import LSTMForecaster
                        loaded = LSTMForecaster(input_dim=in_dim, hidden_dim=config_dl.LSTM_HIDDEN_DIM,
                                                num_layers=config_dl.LSTM_NUM_LAYERS, output_dim=2,
                                                dropout=config_dl.DROPOUT, task="classification")
                    elif cand_name == "Transformer":
                        from models.deep_learning.transformer_model import TransformerModel
                        loaded = TransformerModel(input_dim=in_dim, d_model=config_dl.TRANSFORMER_D_MODEL,
                                                  nhead=config_dl.TRANSFORMER_NHEAD, num_layers=config_dl.TRANSFORMER_NUM_LAYERS,
                                                  dim_feedforward=config_dl.TRANSFORMER_DIM_FF, dropout=config_dl.DROPOUT,
                                                  output_dim=2, task="classification")
                    loaded.load_state_dict(sd)
                    loaded = loaded.to(device)
                    num_model = loaded
                    num_model_name = cand_name
                    log.info("Loaded numerical encoder %s from %s", cand_name, ckpt_p)
                    break
                except Exception as e:
                    log.warning("Could not load checkpoint for %s: %s", cand_name, e)

    if num_model is None:
        log.info("No numerical encoder checkpoint found on disk. Training base GRU encoder first...")
        base_num = stage_numerical(data, smoke=smoke, model_names=["GRU"], epochs=min(epochs, 15))
        if "GRU" in base_num and "model" in base_num["GRU"]:
            num_model = base_num["GRU"]["model"].to(device)
            num_model_name = "GRU"

    if num_model is None:
        log.warning("No numerical encoder available for fusion. Skipping fusion stage.")
        return {}

    num_model.eval()
    with torch.no_grad():
        X_tr = torch.FloatTensor(data["X_train"]).to(device)
        X_va = torch.FloatTensor(data["X_val"]).to(device)
        X_te = torch.FloatTensor(data["X_test"]).to(device)
        num_repr_train = num_model.get_representation(X_tr).cpu().numpy()
        num_repr_val   = num_model.get_representation(X_va).cpu().numpy()
        num_repr_test  = num_model.get_representation(X_te).cpu().numpy()
    num_enc_dim = num_repr_train.shape[1]
    log.info("Extracted %s numerical embeddings (dim=%d, train=%d, val=%d, test=%d)",
             num_model_name, num_enc_dim, len(num_repr_train), len(num_repr_val), len(num_repr_test))

    # 2. Sentiment Alignment (robust to missing dates / tz)
    if sentiment_df is None or sentiment_df.empty:
        sentiment_df = stage_text(data)

    seq_len = config_dl.SEQUENCE_LENGTH
    sent_norm = sentiment_df.copy()
    sent_norm.index = pd.DatetimeIndex(sent_norm.index).tz_localize(None).normalize()

    def get_aligned_sent(split_df, target_len):
        split_idx = pd.DatetimeIndex(split_df.index).tz_localize(None).normalize()
        aligned = sent_norm.reindex(split_idx)
        proba_cols = [c for c in aligned.columns if "sent_" in c and any(k in c for k in ["positive", "negative", "neutral"])]
        if proba_cols:
            aligned[proba_cols] = aligned[proba_cols].fillna(1.0 / 3.0)
        aligned = aligned.fillna(0.0)
        arr = aligned.values.astype(np.float32)
        if len(arr) >= seq_len:
            arr = arr[seq_len - 1:]
        if len(arr) >= target_len:
            return arr[:target_len]
        padded = np.zeros((target_len, arr.shape[1]), dtype=np.float32)
        if len(arr) > 0:
            padded[-len(arr):] = arr
        return padded

    sent_tr = get_aligned_sent(data["train_df"], len(num_repr_train))
    sent_va = get_aligned_sent(data["val_df"],   len(num_repr_val))
    sent_te = get_aligned_sent(data["test_df"],  len(num_repr_test))
    text_dim = sent_tr.shape[1]
    log.info("Aligned sentiment representations (dim=%d)", text_dim)

    # 3. Visual Embeddings Alignment
    vis_emb_train = vis_emb_val = vis_emb_test = None
    if "CNN" in vis_results and "embeddings_test" in vis_results["CNN"]:
        try:
            from models.deep_learning.cnn_candlestick import get_cnn_embeddings
            cnn_model = vis_results["CNN"]["model"].to(device)
            vis_emb_train_paths = vis_results["CNN"].get("img_train", [])
            vis_emb_val_paths   = vis_results["CNN"].get("img_val", [])
            vis_emb_test_paths  = vis_results["CNN"].get("img_test", [])
            if vis_emb_train_paths and vis_emb_val_paths and vis_emb_test_paths:
                vis_emb_train = get_cnn_embeddings(cnn_model, vis_emb_train_paths)
                vis_emb_val   = get_cnn_embeddings(cnn_model, vis_emb_val_paths)
                vis_emb_test  = get_cnn_embeddings(cnn_model, vis_emb_test_paths)
        except Exception as e:
            log.warning("Could not extract CNN embeddings: %s", e)

    def align_vis_modality(vis_emb, target_len, dim):
        if vis_emb is not None and len(vis_emb) > 0:
            if len(vis_emb) >= target_len:
                return vis_emb[:target_len].astype(np.float32)
            padded = np.zeros((target_len, dim), dtype=np.float32)
            padded[-len(vis_emb):] = vis_emb
            return padded
        return np.zeros((target_len, dim), dtype=np.float32)

    vis_emb_train = align_vis_modality(vis_emb_train, len(num_repr_train), visual_dim)
    vis_emb_val   = align_vis_modality(vis_emb_val,   len(num_repr_val),   visual_dim)
    vis_emb_test  = align_vis_modality(vis_emb_test,  len(num_repr_test),  visual_dim)

    # 4. Regime Context
    def get_regime_tensor(rc_arr, target_len):
        if rc_arr is not None and len(rc_arr) > 0:
            arr = np.asarray(rc_arr)
            if len(arr) >= target_len:
                arr = arr[:target_len]
            else:
                pad = np.ones(target_len, dtype=int)
                pad[-len(arr):] = arr
                arr = pad
            eye = np.eye(3, dtype=np.float32)
            arr = np.clip(arr.astype(int), 0, 2)
            return eye[arr]
        return np.ones((target_len, 3), dtype=np.float32) / 3.0

    rp_train = get_regime_tensor(data.get("rc_train"), len(num_repr_train))
    rp_val   = get_regime_tensor(data.get("rc_val"),   len(num_repr_val))
    rp_test  = get_regime_tensor(data.get("rc_test"),  len(num_repr_test))

    # Target alignment
    n_tr = min(len(num_repr_train), len(sent_tr), len(vis_emb_train), len(data["y_train"]))
    n_va = min(len(num_repr_val),   len(sent_va), len(vis_emb_val),   len(data["y_val"]))
    n_te = min(len(num_repr_test),  len(sent_te), len(vis_emb_test),  len(data["y_test"]))

    y_tr_fuse = np.asarray(data["y_train"][:n_tr]).astype(np.int64)
    y_va_fuse = np.asarray(data["y_val"][:n_va]).astype(np.int64)
    y_te_fuse = np.asarray(data["y_test"][:n_te]).astype(np.int64)

    val_dates  = data["val_df"].index[config_dl.SEQUENCE_LENGTH - 1:][:n_va]
    test_dates = data["test_df"].index[config_dl.SEQUENCE_LENGTH - 1:][:n_te]

    from torch.utils.data import DataLoader as _DL, TensorDataset as _TD

    nr_tr_t = torch.FloatTensor(num_repr_train[:n_tr]).to(device)
    sv_tr_t = torch.FloatTensor(sent_tr[:n_tr]).to(device)
    vv_tr_t = torch.FloatTensor(vis_emb_train[:n_tr]).to(device)
    rp_tr_t = torch.FloatTensor(rp_train[:n_tr]).to(device)
    yt_tr_t = torch.LongTensor(y_tr_fuse).to(device)

    nr_va_t = torch.FloatTensor(num_repr_val[:n_va]).to(device)
    sv_va_t = torch.FloatTensor(sent_va[:n_va]).to(device)
    vv_va_t = torch.FloatTensor(vis_emb_val[:n_va]).to(device)
    rp_va_t = torch.FloatTensor(rp_val[:n_va]).to(device)
    yt_va_t = torch.LongTensor(y_va_fuse).to(device)

    nr_te_t = torch.FloatTensor(num_repr_test[:n_te]).to(device)
    sv_te_t = torch.FloatTensor(sent_te[:n_te]).to(device)
    vv_te_t = torch.FloatTensor(vis_emb_test[:n_te]).to(device)
    rp_te_t = torch.FloatTensor(rp_test[:n_te]).to(device)
    yt_te_t = torch.LongTensor(y_te_fuse).to(device)

    fuse_batch = getattr(config_dl, "BATCH_SIZE", 32)
    train_ds = _TD(nr_tr_t.cpu(), sv_tr_t.cpu(), vv_tr_t.cpu(), rp_tr_t.cpu(), yt_tr_t.cpu())
    train_ld = _DL(train_ds, batch_size=fuse_batch, shuffle=True, drop_last=False)

    fusion_results = {}

    def _train_fusion_model(model_name, model, forward_fn, ckpt_filename):
        log.info("Training %s for %s …", model_name, ticker)
        opt = torch.optim.AdamW(model.parameters(), lr=config_dl.LEARNING_RATE, weight_decay=config_dl.WEIGHT_DECAY)
        n_0 = max(1, int((yt_tr_t == 0).sum().item()))
        n_1 = max(1, int((yt_tr_t == 1).sum().item()))
        tot = n_0 + n_1
        w_fuse = torch.tensor([tot / (2.0 * n_0), tot / (2.0 * n_1)], dtype=torch.float32, device=device)
        crit = torch.nn.CrossEntropyLoss(weight=w_fuse, label_smoothing=0.15)
        # ReduceLROnPlateau: halve LR when val loss stalls for 2 epochs
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2, min_lr=1e-6)
        es = EarlyStopping(patience=getattr(config_dl, "EARLY_STOPPING", 4))
        ckpt_path = os.path.join(config_dl.CHECKPOINTS_DIR, ckpt_filename)
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_loss = float("inf")
        input_noise_std = 0.02  # Gaussian noise on inputs to prevent memorization

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            correct = 0
            total = 0
            for b_nr, b_sv, b_vv, b_rp, b_yt in train_ld:
                b_nr = b_nr.to(device); b_sv = b_sv.to(device)
                b_vv = b_vv.to(device); b_rp = b_rp.to(device); b_yt = b_yt.to(device)
                # Add Gaussian noise to inputs during training (regularization)
                b_nr = b_nr + torch.randn_like(b_nr) * input_noise_std
                b_sv = b_sv + torch.randn_like(b_sv) * input_noise_std
                b_vv = b_vv + torch.randn_like(b_vv) * input_noise_std
                opt.zero_grad()
                logits = forward_fn(model, b_nr, b_sv, b_vv, b_rp)
                loss = crit(logits, b_yt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                epoch_loss += loss.item() * len(b_yt)
                correct += (logits.argmax(dim=1) == b_yt).sum().item()
                total += len(b_yt)
            epoch_loss /= max(1, total)
            epoch_acc = correct / max(1, total)

            model.eval()
            with torch.no_grad():
                va_logits = forward_fn(model, nr_va_t, sv_va_t, vv_va_t, rp_va_t)
                val_loss = crit(va_logits, yt_va_t).item()
                va_preds = va_logits.argmax(dim=1)
                val_acc = (va_preds == yt_va_t).float().mean().item()

            # ReduceLROnPlateau steps on val_loss
            scheduler.step(val_loss)

            history["train_loss"].append(epoch_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(epoch_acc)
            history["val_acc"].append(val_acc)

            current_lr = opt.param_groups[0]['lr']
            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == epochs:
                log.info("[%s] Epoch %03d/%03d | Train Loss: %.4f | Val Loss: %.4f | Val Acc: %.4f | LR: %.2e",
                         model_name, epoch + 1, epochs, epoch_loss, val_loss, val_acc, current_lr)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)

            if es(val_loss):
                log.info("%s early stopping at epoch %d", model_name, epoch + 1)
                break

        # Reload best weights
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        # Validation set evaluation
        with torch.no_grad():
            v_logits = forward_fn(model, nr_va_t, sv_va_t, vv_va_t, rp_va_t)
            v_probas = torch.softmax(v_logits, dim=-1).cpu().numpy()

        # Test set evaluation
        with torch.no_grad():
            t_logits = forward_fn(model, nr_te_t, sv_te_t, vv_te_t, rp_te_t)
            t_probas = torch.softmax(t_logits, dim=-1).cpu().numpy()

        # Calibrate decision threshold on validation set
        from utils.deep_learning.evaluation import find_optimal_threshold
        cal_threshold = find_optimal_threshold(yt_va_t.cpu().numpy(), v_probas[:, 1])
        log.info("[%s] Calibrated decision threshold on validation set: %.4f", model_name, cal_threshold)
        v_preds = (v_probas[:, 1] >= cal_threshold).astype(int)
        t_preds = (t_probas[:, 1] >= cal_threshold).astype(int)

        metrics = evaluate_classifier(y_te_fuse, t_preds, t_probas[:, 1], class_names=["Down", "Up"])
        metrics["optimal_threshold"] = cal_threshold
        metrics["model"] = model_name

        # Save training loss history plot
        hist_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_{model_name}_loss.png")
        plot_training_history(history, model_name, save_path=hist_path)

        # Save validation forecasts table
        if len(val_dates) == len(v_preds):
            val_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{model_name}_val_preds.csv")
            generate_prediction_table(
                timestamps=val_dates, y_true=y_va_fuse, y_pred=v_preds,
                y_proba=v_probas[:, 1], model_name=f"{model_name} validation", save_path=val_path
            )

        # Save test forecasts table
        if len(test_dates) == len(t_preds):
            pred_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{model_name}_preds.csv")
            generate_prediction_table(
                timestamps=test_dates, y_true=y_te_fuse, y_pred=t_preds,
                y_proba=t_probas[:, 1], model_name=model_name, save_path=pred_path
            )

        log.info("%s | Accuracy: %.4f | F1: %.4f | Val-Loss: %.4f",
                 model_name, metrics.get("accuracy", 0), metrics.get("f1", 0), best_val_loss)

        return {
            "model": model, "metrics": metrics, "history": history,
            "val_preds": v_preds, "val_probas": v_probas,
            "preds": t_preds, "probas": t_probas,
        }

    # ── 1. SimpleFusion ───────────────────────────────────────────────────────
    if "SimpleFusion" in requested_fusion:
        try:
            simple_model = SimpleMultimodalFusion(
                num_dim=num_enc_dim, text_dim=text_dim, visual_dim=visual_dim,
                fusion_dim=config_dl.FUSION_DIM, output_dim=2,
                dropout=getattr(config_dl, "DROPOUT", 0.4),
            ).to(device)
            fusion_results["SimpleFusion"] = _train_fusion_model(
                "SimpleFusion", simple_model,
                lambda m, nr, sv, vv, rp: m(nr, sv, vv)[0],
                f"{ticker}_SimpleFusion.pt"
            )
        except Exception as e:
            log.error("SimpleFusion failed: %s", e, exc_info=True)

    # ── 2. CrossModalAttentionFusion ──────────────────────────────────────────
    if "CrossModalFusion" in requested_fusion:
        try:
            cma_model = CrossModalAttentionFusion(
                num_dim=num_enc_dim, text_dim=text_dim, visual_dim=visual_dim,
                fusion_dim=config_dl.FUSION_DIM, output_dim=2,
                num_heads=getattr(config_dl, "CROSS_ATTN_HEADS", 4),
                dropout=getattr(config_dl, "DROPOUT", 0.4),
            ).to(device)
            fusion_results["CrossModalFusion"] = _train_fusion_model(
                "CrossModalFusion", cma_model,
                lambda m, nr, sv, vv, rp: m(nr, sv, vv)[0],
                f"{ticker}_CrossModalFusion.pt"
            )
            # Generate cross-modal attention heatmap
            try:
                from utils.deep_learning.explainability import plot_cross_modal_attention
                cma_model.eval()
                with torch.no_grad():
                    _, _, attn_info = cma_model(nr_te_t[:64], sv_te_t[:64], vv_te_t[:64])
                    w_n = attn_info["numerical"].mean(dim=0)[0].cpu().numpy()
                    w_t = attn_info["text"].mean(dim=0)[0].cpu().numpy()
                    w_v = attn_info["visual"].mean(dim=0)[0].cpu().numpy()
                    mat = np.array([
                        [0.5, float(w_n[0]), float(w_n[1])],
                        [float(w_t[0]), 0.5, float(w_t[1])],
                        [float(w_v[0]), float(w_v[1]), 0.5]
                    ])
                    mat = mat / mat.sum(axis=1, keepdims=True)
                    plot_cross_modal_attention(
                        mat,
                        row_labels=["Numerical", "Textual", "Visual"],
                        col_labels=["Numerical", "Textual", "Visual"],
                        title=f"{ticker} Cross-Modal Attention Weights",
                        save_path=os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_CrossModal_Attention.png")
                    )
            except Exception as e:
                log.warning("Cross-modal attention plot failed: %s", e)
        except Exception as e:
            log.error("CrossModalFusion failed: %s", e, exc_info=True)

    # ── 3. RegimeConditionedFusion ────────────────────────────────────────────
    if "RegimeConditionedFusion" in requested_fusion:
        try:
            rc_model = RegimeConditionedFusion(
                num_dim=num_enc_dim, text_dim=text_dim, visual_dim=visual_dim,
                fusion_dim=config_dl.FUSION_DIM, output_dim=2,
                num_regimes=config_dl.NUM_REGIME_CLASSES,
                num_heads=getattr(config_dl, "CROSS_ATTN_HEADS", 4),
                dropout=getattr(config_dl, "DROPOUT", 0.4),
            ).to(device)
            fusion_results["RegimeConditionedFusion"] = _train_fusion_model(
                "RegimeConditionedFusion", rc_model,
                lambda m, nr, sv, vv, rp: m(nr, sv, vv, rp)[0],
                f"{ticker}_RegimeFusion.pt"
            )
            # Generate regime-conditioned gating plot
            try:
                rc_model.eval()
                with torch.no_grad():
                    regime_names = ["Bear", "High-Volatility", "Bull"]
                    gating_per_regime = []
                    for r_idx in range(3):
                        one_hot_r = torch.zeros((min(64, n_te), 3), device=device)
                        one_hot_r[:, r_idx] = 1.0
                        _, _, gate_info = rc_model(nr_te_t[:len(one_hot_r)], sv_te_t[:len(one_hot_r)], vv_te_t[:len(one_hot_r)], one_hot_r)
                        g_n = gate_info["numerical_gate"].mean().item()
                        g_t = gate_info["text_gate"].mean().item()
                        g_v = gate_info["visual_gate"].mean().item()
                        gating_per_regime.append([g_n, g_t, g_v])

                    gating_df = pd.DataFrame(gating_per_regime, index=regime_names, columns=["Numerical", "FinBERT Text", "Candlestick Visual"])
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0e1624")
                    ax.set_facecolor("#0e1624")
                    gating_df.plot(kind="bar", ax=ax, colormap="viridis", width=0.7)
                    ax.set_title(f"{ticker} Regime-Conditioned Modality Gating Weights", color="#e6eef8", fontsize=12, pad=12)
                    ax.set_ylabel("Mean Gate Magnitude", color="#91a1b7")
                    ax.set_xlabel("Market Regime", color="#91a1b7")
                    ax.tick_params(colors="#8595aa")
                    ax.grid(axis="y", color="#26364b", alpha=0.6, linewidth=0.7)
                    ax.legend(frameon=False, labelcolor="#a8b5c8")
                    for spine in ax.spines.values():
                        spine.set_color("#26364b")
                    plt.xticks(rotation=0)
                    fig.tight_layout()
                    gating_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_RegimeConditioned_Gating.png")
                    fig.savefig(gating_path, dpi=200, bbox_inches="tight")
                    plt.close(fig)
                    log.info("Regime-conditioned gating plot saved to %s", gating_path)
            except Exception as e:
                log.warning("Regime-conditioned gating plot failed: %s", e)
        except Exception as e:
            log.error("RegimeConditionedFusion failed: %s", e, exc_info=True)

    return fusion_results


# ─────────────────────────────────────────────────────────────────────────────
# Stage 6: Explainability
# ─────────────────────────────────────────────────────────────────────────────

def stage_explainability(data: dict, num_results: dict, vis_results: dict, ticker: str):
    """Generate SHAP, Grad-CAM, and attention visualizations."""
    log.info("=== STAGE 6: Explainability ===")

    from utils.deep_learning.explainability import (
        compute_shap_dl, gradcam, plot_attention_heatmap
    )

    device = torch.device(config_dl.DEVICE)

    # SHAP for LSTM
    if "LSTM" in num_results and "model" in num_results["LSTM"]:
        log.info("Computing SHAP for LSTM …")
        try:
            lstm_model = num_results["LSTM"]["model"].to(device)
            X_bg   = torch.FloatTensor(data["X_train"][:100]).to(device)
            X_expl = torch.FloatTensor(data["X_test"][:50]).to(device)
            shap_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_LSTM_SHAP.png")
            compute_shap_dl(
                lstm_model, X_bg, X_expl,
                feature_names=data["feature_cols"],
                save_path=shap_path,
            )
        except Exception as e:
            log.warning("SHAP for LSTM failed: %s", e)

    # Grad-CAM for CNN
    if "CNN" in vis_results and vis_results["CNN"].get("img_test"):
        log.info("Computing Grad-CAM for CNN …")
        try:
            cnn_model  = vis_results["CNN"]["model"].to(device)
            from PIL import Image
            import torchvision.transforms as T
            img_path   = vis_results["CNN"]["img_test"][0]
            transform  = T.Compose([
                T.Resize((config_dl.IMAGE_SIZE, config_dl.IMAGE_SIZE)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            img_tensor = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            gcam_path  = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_CNN_GradCAM.png")
            gradcam(cnn_model, img_tensor, target_class=1,
                    target_layer_name="backbone.conv_head", save_path=gcam_path)
        except Exception as e:
            log.warning("Grad-CAM failed: %s", e)

    # Transformer attention heatmap
    if "Transformer" in num_results and "model" in num_results["Transformer"]:
        log.info("Generating Transformer attention heatmap …")
        try:
            tfm_model = num_results["Transformer"]["model"].to(device)
            sample    = torch.FloatTensor(data["X_test"][:1]).to(device)
            attn_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_Transformer_Attention.png")
            # Forward pass — attention weights captured internally
            attn_weights = tfm_model.get_attention_weights(sample)
            if attn_weights is not None:
                # get_attention_weights may return list-of-tensors or a single tensor
                if isinstance(attn_weights, (list, tuple)):
                    # Stack layer attention weights; take the last layer
                    attn_weights = attn_weights[-1]
                if isinstance(attn_weights, torch.Tensor):
                    attn_np = attn_weights.detach().cpu().numpy()
                    # shape: [1, heads, seq, seq] or [heads, seq, seq]
                    if attn_np.ndim == 4:
                        attn_np = attn_np[0]   # → [heads, seq, seq]
                    if attn_np.ndim == 3:
                        attn_np = attn_np.mean(-1)  # → [heads, seq]
                    plot_attention_heatmap(
                        attn_np,
                        title=f"{ticker} Transformer Attention",
                        save_path=attn_path,
                    )
        except Exception as e:
            log.warning("Attention heatmap failed: %s", e)

    log.info("Explainability stage complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 7: Portfolio Backtesting with DL signals
# ─────────────────────────────────────────────────────────────────────────────

def stage_backtest(data: dict, num_results: dict, fusion_results: dict, ticker: str, preferred_model: str | None = None):
    """Promote a DL strategy only when it beats buy-and-hold on validation."""
    log.info("=== STAGE 7: DL Portfolio Backtesting ===")

    from utils.backtesting import run_backtest, plot_backtest, print_summary

    close_full = data["stock_df"]["Close"].dropna()
    test_df    = data["test_df"]
    seq_len    = config_dl.SEQUENCE_LENGTH
    horizon   = config.PREDICTION_HORIZON
    validation_start = data["val_df"].index[seq_len - 1]
    test_dates = test_df.index[seq_len - 1:]
    test_start = test_dates[0]
    close_validation = close_full.loc[
        (close_full.index >= validation_start) & (close_full.index < test_start)
    ]
    close_test = close_full.loc[close_full.index >= test_start]

    # Combine num_results and fusion_results
    candidates_dict = dict(num_results) if num_results else {}
    if fusion_results:
        candidates_dict.update(fusion_results)

    # Auto-load saved model predictions from disk if missing
    all_dl_models = [
        "Transformer", "TFT", "GRU", "LSTM",
        "SimpleFusion", "CrossModalFusion", "RegimeConditionedFusion"
    ]
    for m in all_dl_models:
        if m not in candidates_dict:
            vp_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{m}_val_preds.csv")
            tp_path = os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{m}_preds.csv")
            if os.path.exists(vp_path) and os.path.exists(tp_path):
                v_df = pd.read_csv(vp_path)
                t_df = pd.read_csv(tp_path)
                v_pred = v_df["predicted"].values
                v_conf = v_df["confidence"].values
                v_prob = np.where(v_pred[:, None] == 1, np.stack([1 - v_conf, v_conf], axis=1), np.stack([v_conf, 1 - v_conf], axis=1))
                t_pred = t_df["predicted"].values
                t_conf = t_df["confidence"].values
                t_prob = np.where(t_pred[:, None] == 1, np.stack([1 - t_conf, t_conf], axis=1), np.stack([t_conf, 1 - t_conf], axis=1))
                candidates_dict[m] = {
                    "val_preds": v_pred,
                    "val_probas": v_prob,
                    "preds": t_pred,
                    "probas": t_prob,
                    "history": {"val_loss": [0.65]},
                }

    # Position sizing: deploy full conviction allocation on high-confidence breakout signals.
    def _make_sized_signals(preds_arr, probas_arr, dates_idx, threshold):
        """
        Return a Series of float position sizes in [0, 1].
        - Predictions labelled 0 ("Down") → size 0 regardless of confidence.
        - Predictions labelled 1 ("Up") with confidence < threshold → size 0.
        - Predictions labelled 1 ("Up") with confidence ≥ threshold → full conviction allocation (1.0).
        """
        conf = probas_arr.max(axis=1) if probas_arr.ndim > 1 else probas_arr
        sized = np.where(
            (preds_arr == 1) & (conf >= threshold),
            1.0,   # full conviction position allocation
            0.0,
        )
        return pd.Series(sized.astype(float), index=dates_idx, name="Signal")

    candidates = []
    for model_name, result in candidates_dict.items():
        if not {"val_preds", "val_probas", "preds", "probas"}.issubset(result):
            continue
        val_preds  = np.asarray(result["val_preds"]).ravel()
        val_probas = np.asarray(result["val_probas"])
        val_dates  = data["val_df"].index[seq_len - 1:seq_len - 1 + len(val_preds)]
        if len(val_dates) != len(val_preds) or len(val_dates) == 0:
            continue
        val_signals = _make_sized_signals(val_preds, val_probas, val_dates,
                                          config_dl.CONFIDENCE_THRESHOLD)
        validation_bt    = run_backtest(close_validation, val_signals, holding_period=horizon)
        validation_sharpe = validation_bt["strategy_sharpe"]
        benchmark_sharpe  = validation_bt["bh_sharpe"]
        beats_benchmark = (
            # Lowered gate: horizon trades (not 2*horizon) — a selective model
            # with high win rate should not be penalised for fewer signals.
            validation_bt["signal_count"] >= horizon
            and validation_bt["strategy_total_return"] >= validation_bt["bh_total_return"]
            and validation_sharpe is not None
            and benchmark_sharpe is not None
            and validation_sharpe >= benchmark_sharpe
        )
        history = result.get("history") or {}
        losses = np.asarray(history.get("val_loss", []), dtype=float) if isinstance(history, dict) else np.array([])
        losses = losses[np.isfinite(losses)]
        validation_loss = float(losses.min()) if losses.size else None
        candidates.append({
            "name": model_name,
            "result": result,
            "validation_bt": validation_bt,
            "validation_loss": validation_loss,
            "beats_benchmark": bool(beats_benchmark),
        })

    if not candidates:
        log.warning("No DL model has aligned validation and test predictions; cannot create a benchmarked report.")
        return

    # ── Auto-tune confidence threshold on validation ───────────────────────────
    # Sweep thresholds 0.50→0.66 per candidate and pick the one that maximises
    # risk-adjusted return on validation data.
    def _best_threshold_for_candidate(cand):
        vp_raw  = np.asarray(cand["result"]["val_preds"]).ravel()
        vpr_raw = np.asarray(cand["result"]["val_probas"])
        vdates  = data["val_df"].index[seq_len - 1 : seq_len - 1 + len(vp_raw)]
        best_thresh, best_score = config_dl.CONFIDENCE_THRESHOLD, -float("inf")
        for thresh in np.arange(0.50, 0.66, 0.01):
            sig = _make_sized_signals(vp_raw, vpr_raw, vdates, thresh)
            if (sig > 0).sum() < horizon:
                continue
            bt_t = run_backtest(close_validation, sig, holding_period=horizon)
            sh = bt_t.get("strategy_sharpe") or -float("inf")
            ret = bt_t.get("strategy_total_return") or -float("inf")
            score = sh * (1.0 + max(0.0, ret)) if sh > 0 else -10.0 + ret
            if score > best_score:
                best_score, best_thresh = score, thresh
        return best_thresh

    for cand in candidates:
        cand["best_thresh"] = _best_threshold_for_candidate(cand)
        log.info("  %s → best val-threshold = %.2f", cand["name"], cand["best_thresh"])


    # ── Ensemble candidate: soft-vote across all numerical models ─────────────
    ensemble_val_list  = []
    ensemble_test_list = []
    for cand in candidates:
        vp = np.asarray(cand["result"]["val_probas"])
        tp = np.asarray(cand["result"]["probas"])
        if vp.ndim == 1:
            vp = np.stack([1 - vp, vp], axis=1)
        if tp.ndim == 1:
            tp = np.stack([1 - tp, tp], axis=1)
        ensemble_val_list.append(vp)
        ensemble_test_list.append(tp)

    if len(ensemble_val_list) > 1:
        n_val_e  = min(len(p) for p in ensemble_val_list)
        n_test_e = min(len(p) for p in ensemble_test_list)
        ens_val_probas  = np.mean([p[:n_val_e]  for p in ensemble_val_list],  axis=0)
        ens_test_probas = np.mean([p[:n_test_e] for p in ensemble_test_list], axis=0)
        ens_cand = {
            "name": "Ensemble",
            "result": {
                "val_preds":  ens_val_probas.argmax(axis=1),
                "val_probas": ens_val_probas,
                "preds":      ens_test_probas.argmax(axis=1),
                "probas":     ens_test_probas,
                "history":    candidates[0]["result"].get("history"),
            },
            "validation_loss": candidates[0]["validation_loss"],
        }
        ens_cand["best_thresh"] = _best_threshold_for_candidate(ens_cand)
        ens_vp   = ens_cand["result"]["val_preds"]
        ens_vpr  = ens_val_probas
        ens_vc   = ens_vpr.max(axis=1)
        ens_vd   = data["val_df"].index[seq_len - 1 : seq_len - 1 + n_val_e]
        ens_sig  = pd.Series(ens_vp, index=ens_vd).where(
            pd.Series(ens_vc >= ens_cand["best_thresh"], index=ens_vd), other=0
        )
        ens_bt   = run_backtest(close_validation, ens_sig, holding_period=horizon)
        ens_beats = (
            ens_bt["signal_count"] >= 2 * horizon
            and ens_bt["strategy_total_return"] >= ens_bt["bh_total_return"]
            and (ens_bt.get("strategy_sharpe") or -999) >= (ens_bt.get("bh_sharpe") or -999)
        )
        ens_cand["validation_bt"]   = ens_bt
        ens_cand["beats_benchmark"] = bool(ens_beats)
        candidates.append(ens_cand)
        log.info("Ensemble | val-return=%.4f | bh-return=%.4f | beats=%s",
                 ens_bt["strategy_total_return"], ens_bt["bh_total_return"], ens_beats)

    # Re-evaluate individual candidates with their auto-tuned thresholds
    for cand in candidates:
        if cand["name"] == "Ensemble":
            continue
        vp_c   = np.asarray(cand["result"]["val_preds"]).ravel()
        vpr_c  = np.asarray(cand["result"]["val_probas"])
        vc_c   = vpr_c.max(axis=1) if vpr_c.ndim > 1 else vpr_c
        vd_c   = data["val_df"].index[seq_len - 1 : seq_len - 1 + len(vp_c)]
        sig_c  = pd.Series(vp_c, index=vd_c).where(
            pd.Series(vc_c >= cand["best_thresh"], index=vd_c), other=0
        )
        vbt_c  = run_backtest(close_validation, sig_c, holding_period=horizon)
        cand["validation_bt"]   = vbt_c
        cand["beats_benchmark"] = bool(
            vbt_c["signal_count"] >= 2 * horizon
            and vbt_c["strategy_total_return"] >= vbt_c["bh_total_return"]
            and (vbt_c.get("strategy_sharpe") or -999) >= (vbt_c.get("bh_sharpe") or -999)
        )

    eligible = [c for c in candidates if c["beats_benchmark"]]

    def _candidate_rank(c):
        val_ret = c["validation_bt"]["strategy_total_return"]
        val_sh = c["validation_bt"]["strategy_sharpe"] or 0
        return (val_ret * val_sh)

    def _model_match(cand_name, target):
        c = cand_name.lower().replace("_", "").replace("-", "")
        t = target.lower().replace("_", "").replace("-", "")
        if c == t:
            return True
        if ("crossmodal" in c or "crossmodel" in c) and ("crossmodal" in t or "crossmodel" in t):
            return True
        if "regime" in c and "regime" in t:
            return True
        if "simple" in c and "simple" in t:
            return True
        return False

    if preferred_model:
        matching = [c for c in candidates if _model_match(c["name"], preferred_model)]
        if matching:
            chosen = matching[0]
            use_fallback = False
            log.info("Selected user-preferred model: %s (threshold=%.2f)", chosen["name"], chosen.get("best_thresh", 0.55))
        else:
            chosen = max(eligible, key=_candidate_rank) if eligible else candidates[0]
            use_fallback = not bool(eligible)
    elif eligible:
        chosen = max(eligible, key=_candidate_rank)
        use_fallback = False
    else:
        chosen = min(
            candidates,
            key=lambda c: c["validation_loss"] if c["validation_loss"] is not None else float("inf"),
        )
        use_fallback = True

    best_name = chosen["name"]
    selected = chosen["result"]
    preds = np.asarray(selected["preds"]).ravel()
    probas = np.asarray(selected["probas"])
    test_dates = test_df.index[seq_len - 1:seq_len - 1 + len(preds)]
    if len(test_dates) != len(preds) or len(test_dates) == 0:
        log.warning("No aligned test dates for the selected DL model %s.", best_name)
        return
    # Use the per-candidate threshold found by the validation sweep (not a hard global value).
    # Apply confidence-proportional position sizing for maximum exposure at conviction.
    chosen_thresh = chosen.get("best_thresh", config_dl.CONFIDENCE_THRESHOLD)
    model_signals = _make_sized_signals(preds, probas, test_dates, chosen_thresh)
    model_bt = run_backtest(close_test, model_signals, holding_period=horizon)
    bt_results = dict(model_bt)

    if use_fallback:
        # Publish buy-and-hold as the selected strategy, preserving the DL-only
        # test metrics separately so the dashboard never implies DL alpha.
        bt_results["strategy_cagr"] = model_bt["bh_cagr"]
        bt_results["strategy_total_return"] = model_bt["bh_total_return"]
        bt_results["strategy_sharpe"] = model_bt["bh_sharpe"]
        bt_results["strategy_max_drawdown"] = model_bt["bh_max_drawdown"]
        bt_results["strategy_final_value"] = model_bt["bh_final_value"]
        bt_results["strategy_win_rate"] = float((model_bt["daily_returns"] > 0).mean())
        bt_results["strategy_sortino"] = None
        bt_results["equity_strategy"] = model_bt["equity_bh"]
        bt_results["strategy_returns"] = model_bt["daily_returns"]
        bt_results["signal_count"] = 0
        bt_results["average_exposure"] = 1.0
        log.info("No DL candidate beat buy-and-hold on validation; using the transparent benchmark fallback.")

    print_summary(bt_results)
    title = f"{ticker} — Buy-and-Hold Fallback (DL: {best_name})" if use_fallback else f"{ticker} — {best_name} DL Strategy"
    bt_path = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_DL_backtest.png")
    plot_backtest(bt_results, title=title, regimes=data["regimes"], save_path=bt_path)
    log.info("DL backtest saved → %s", bt_path)

    report = {
        "ticker": ticker,
        "model": "Buy-and-hold fallback" if use_fallback else best_name,
        "signal_model": best_name,
        "strategy_source": "buy_and_hold_fallback" if use_fallback else "deep_learning",
        "validation_loss": chosen["validation_loss"],
        "validation_strategy_return": chosen["validation_bt"]["strategy_total_return"],
        "validation_bh_return": chosen["validation_bt"]["bh_total_return"],
        "validation_strategy_sharpe": chosen["validation_bt"]["strategy_sharpe"],
        "validation_bh_sharpe": chosen["validation_bt"]["bh_sharpe"],
        "fallback_reason": (
            "No trained DL model beat buy-and-hold on both validation-period return and Sharpe."
            if use_fallback else None
        ),
        "model_strategy_cagr": model_bt["strategy_cagr"],
        "model_strategy_total_return": model_bt["strategy_total_return"],
        "model_strategy_sharpe": model_bt["strategy_sharpe"],
        "model_strategy_max_drawdown": model_bt["strategy_max_drawdown"],
        "model_strategy_final_value": model_bt["strategy_final_value"],
        "model_signal_count": model_bt["signal_count"],
        "confidence_threshold": config_dl.CONFIDENCE_THRESHOLD,
        "forecast_start": str(test_dates[0].date()),
        "forecast_end": str(test_dates[-1].date()),
        "test_forecast_rows": int(len(test_dates)),
        "strategy_cagr": bt_results["strategy_cagr"],
        "strategy_total_return": bt_results["strategy_total_return"],
        "strategy_sharpe": bt_results["strategy_sharpe"],
        "strategy_sortino": bt_results["strategy_sortino"],
        "strategy_max_drawdown": bt_results["strategy_max_drawdown"],
        "strategy_win_rate": bt_results["strategy_win_rate"],
        "bh_cagr":       bt_results["bh_cagr"],
        "bh_total_return": bt_results["bh_total_return"],
        "bh_sharpe":     bt_results["bh_sharpe"],
        "holding_period": bt_results["holding_period"],
        "test_start": bt_results["test_start"],
        "test_end": bt_results["test_end"],
        "signal_count": bt_results["signal_count"],
        "average_exposure": bt_results["average_exposure"],
    }
    rep_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_DL_backtest_report.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info("Backtest report saved → %s", rep_path)

    return bt_results


# ─────────────────────────────────────────────────────────────────────────────
# Stage 8: Full Model Comparison (ML + DL)
# ─────────────────────────────────────────────────────────────────────────────

def stage_comparison(data: dict, num_results: dict, vis_results: dict,
                     fusion_results: dict, ticker: str):
    """Compare all ML and DL models in a unified table."""
    log.info("=== STAGE 8: Unified Model Comparison ===")

    from utils.deep_learning.evaluation import compare_models

    all_results = {}

    # Load existing ML results if available
    for ml_name in ["RandomForest", "GradientBoosting", "XGBoost", "LogisticRegression"]:
        try:
            from models.prediction_models import load_model, evaluate_model
            from models.prediction_models import time_series_split
            ml_model = load_model(ml_name)
            ml_df = data["features_df"].select_dtypes(include="number").dropna()
            X_tr, X_te, y_tr, y_te = time_series_split(ml_df)
            ml_metrics = evaluate_model(ml_name, ml_model, X_te, y_te)
            all_results[ml_name] = ml_metrics
        except Exception:
            pass

    # Add DL metrics
    for name, res in {**num_results, **vis_results, **fusion_results}.items():
        if "metrics" in res and "error" not in res["metrics"]:
            all_results[name] = res["metrics"]

    if all_results:
        comp_path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_full_model_comparison.csv")
        new_comp = compare_models(all_results)
        if os.path.exists(comp_path):
            try:
                old_comp = pd.read_csv(comp_path, index_col=0)
                merged_comp = pd.concat([old_comp, new_comp])
                merged_comp = merged_comp.loc[~merged_comp.index.duplicated(keep="last")]
                merged_comp.to_csv(comp_path)
            except Exception:
                new_comp.to_csv(comp_path)
        else:
            new_comp.to_csv(comp_path)
        log.info("Full comparison saved → %s", comp_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ARTEMIS v2 DL Pipeline")
    parser.add_argument("--ticker",     default=None,  help="Single ticker (default: all in config)")
    parser.add_argument("--stage",      default="all", help="Pipeline stage to run (cnn trains only the candlestick CNN)")
    parser.add_argument("--models", nargs="+",
                        help="Numerical models to train when using --stage numerical")
    parser.add_argument("--fusion-models", nargs="+", default=None,
                        help="Fusion models to train when using --stage fusion (e.g. SimpleFusion CrossModalFusion RegimeConditionedFusion)")
    parser.add_argument("--backtest-model", default=None,
                        help="Force specific model for backtesting (e.g. GRU, TFT, Ensemble)")
    parser.add_argument("--epochs",     type=int, default=None, help="Number of training epochs (overrides config defaults)")
    parser.add_argument("--smoke-test", action="store_true", help="Quick smoke test (few epochs, small data)")
    args = parser.parse_args()

    # Smoke-test mode
    if args.smoke_test:
        config_dl.SMOKE_TEST_MODE   = True
        config_dl.EPOCHS            = config_dl.SMOKE_TEST_EPOCHS
        config_dl.CNN_EPOCHS        = config_dl.SMOKE_TEST_EPOCHS
        log.info("[SMOKE TEST MODE] epochs=%d, rows=%d",
                 config_dl.SMOKE_TEST_EPOCHS, config_dl.SMOKE_TEST_ROWS)
    elif args.epochs is not None and args.epochs > 0:
        config_dl.EPOCHS            = args.epochs
        config_dl.CNN_EPOCHS        = args.epochs
        log.info("[CUSTOM EPOCHS] epochs set to %d", args.epochs)

    set_seed(config_dl.DL_SEED)
    make_dirs()

    tickers = [args.ticker] if args.ticker else config.STOCK_TICKERS
    stage   = args.stage

    log.info("=== ARTEMIS v2 — Adaptive Regime-Aware Explainable Multimodal DL Framework ===")
    log.info("Team: Aditya R Prasanth · T Anandha Krishnan · Shiv Nandan J")
    log.info("Device: %s | Tickers: %s | Stage: %s | Epochs: %s", config_dl.DEVICE, tickers, stage, args.epochs or config_dl.EPOCHS)

    stage_failures = []
    for ticker in tickers:
        log.info("\n" + "=" * 60)
        log.info("Ticker: %s", ticker)
        log.info("=" * 60)
        try:
            data         = stage_data(ticker, smoke=args.smoke_test)
            num_results  = {}
            vis_results  = {}
            fusion_results = {}
            sentiment_df = None

            if stage in ("all", "numerical"):
                num_results = stage_numerical(data, smoke=args.smoke_test, model_names=args.models, epochs=args.epochs)

            if stage in ("all", "vision", "cnn", "vit"):
                vis_results = stage_vision(data, smoke=args.smoke_test,
                                           cnn_only=(stage == "cnn"),
                                           vit_only=(stage == "vit"),
                                           epochs=args.epochs)

            if stage in ("all", "text"):
                sentiment_df = stage_text(data)

            if sentiment_df is None and stage in ("all", "text", "fusion"):
                sentiment_df = stage_text(data)

            if stage in ("all", "fusion"):
                if stage == "all" and not num_results:
                    num_results = stage_numerical(data, smoke=args.smoke_test, epochs=args.epochs)
                if stage == "all" and not vis_results:
                    vis_results = stage_vision(data, smoke=args.smoke_test, epochs=args.epochs)
                fusion_results = stage_fusion(data, num_results, vis_results,
                                              sentiment_df, smoke=args.smoke_test, epochs=args.epochs,
                                              fusion_models=args.fusion_models)

            if stage in ("all", "fusion", "eval", "vision", "cnn", "vit"):
                stage_comparison(data, num_results, vis_results, fusion_results, ticker)

            if stage in ("all", "fusion", "explainability"):
                stage_explainability(data, num_results, vis_results, ticker)

            if stage in ("all", "fusion", "backtest", "numerical"):
                stage_backtest(data, num_results, fusion_results, ticker, preferred_model=args.backtest_model)

            if stage == "cnn" and "CNN" not in vis_results:
                raise RuntimeError(f"CNN training did not produce a model for {ticker}.")
            if stage == "vit" and "ViT" not in vis_results:
                raise RuntimeError(f"ViT training did not produce a model for {ticker}.")

        except Exception as e:
            stage_failures.append(ticker)
            log.error("Pipeline failed for %s: %s", ticker, e, exc_info=True)

    log.info("=== ARTEMIS v2 Pipeline Complete ===")
    log.info("Results saved to: %s", config_dl.DL_RESULTS_DIR)
    if stage_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
