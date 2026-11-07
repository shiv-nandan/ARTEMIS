"""
config_dl.py — Deep Learning configuration for ARTEMIS v2.
Extends config.py. Both are imported together for the full config.

Course : 22AIE304 — Deep Learning
Team   : Aditya R Prasanth · T Anandha Krishnan · Shiv Nandan J
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # inherit all ML config values

# ─── Device ───────────────────────────────────────────────────────────────────
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

# ─── Reproducibility ──────────────────────────────────────────────────────────
DL_SEED = 42

# ─── Data / Splits ────────────────────────────────────────────────────────────
SEQUENCE_LENGTH  = 90     # look-back window (trading days) — was 60; 90 captures quarterly cycles
TRAIN_RATIO      = 0.70
VAL_RATIO        = 0.15
TEST_RATIO       = 0.15   # chronological: train | val | test

# ─── Forecast Horizons ────────────────────────────────────────────────────────
FORECAST_HORIZONS = [5, 10, 20]   # trading days ahead for regime-transition

# ─── Common Training Hyperparameters ──────────────────────────────────────────
BATCH_SIZE       = 64
LEARNING_RATE    = 2e-4            # conservative LR to prevent early overshoot
EPOCHS           = 80
DROPOUT          = 0.5             # aggressive dropout to force generalization
EARLY_STOPPING   = 4               # very tight patience — stop before val loss can climb
WEIGHT_DECAY     = 1e-2            # heavy L2 regularization to penalize large weights
LR_SCHEDULER     = "cosine"
LR_WARMUP_EPOCHS = 3

# ─── LSTM ─────────────────────────────────────────────────────────────────────
LSTM_HIDDEN_DIM  = 128
LSTM_NUM_LAYERS  = 2

# ─── GRU ──────────────────────────────────────────────────────────────────────
GRU_HIDDEN_DIM   = 128
GRU_NUM_LAYERS   = 2

# ─── Transformer (time-series) ────────────────────────────────────────────────
TRANSFORMER_D_MODEL    = 64
TRANSFORMER_NHEAD      = 4
TRANSFORMER_NUM_LAYERS = 2
TRANSFORMER_DIM_FF     = 128

# ─── Temporal Fusion Transformer ──────────────────────────────────────────────
TFT_HIDDEN_DIM         = 64
TFT_NUM_HEADS          = 4
TFT_NUM_LAYERS         = 2
TFT_QUANTILES          = [0.1, 0.5, 0.9]  # for uncertainty estimation

# ─── CNN / ViT (candlestick vision) ───────────────────────────────────────────
IMAGE_SIZE             = 224
CNN_BACKBONE           = "efficientnet_b0"  # or "resnet50"
VIT_MODEL_NAME         = "vit_tiny_patch16_224"
CNN_BATCH_SIZE         = 32
CNN_EPOCHS             = 20
CNN_LR                 = 1e-4
CHART_WINDOW           = 30   # OHLCV days per chart image
CNN_PRETRAINED         = True  # use ImageNet weights when available

# ─── FinBERT / Text ───────────────────────────────────────────────────────────
FINBERT_MODEL_NAME     = "ProsusAI/finbert"
FINBERT_CACHE_DIR      = os.path.join(config.BASE_DIR, "checkpoints", "finbert")
FINBERT_MAX_LEN        = 512
FINBERT_BATCH_SIZE     = 16
FINBERT_EMBED_DIM      = 768   # finbert hidden size

# ─── Multimodal Fusion ────────────────────────────────────────────────────────
FUSION_DIM             = 128   # reduced capacity — smaller data needs smaller models
FUSION_STRATEGY        = "cross_attention"   # "concat" | "cross_attention"
NUM_MODALITIES         = 3     # numerical · text · visual
CROSS_ATTN_HEADS       = 4

# ─── Confidence / Calibration ─────────────────────────────────────────────────
# Default fallback; stage_backtest() sweeps 0.50–0.75 on validation and picks
# the threshold that maximises validation Sharpe, overriding this value.
CONFIDENCE_THRESHOLD   = 0.55  # was 0.60 — less aggressive signal suppression
TEMPERATURE_INIT       = 1.5   # temperature scaling initial value

# ─── Regime labels (must match regime_detection.py) ──────────────────────────
REGIME_LABEL_MAP       = {"Bear": 0, "High-Volatility": 1, "Bull": 2}
REGIME_NAME_MAP        = {0: "Bear", 1: "High-Volatility", 2: "Bull"}
NUM_REGIME_CLASSES     = 3

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR           = config.BASE_DIR
CHECKPOINTS_DIR    = os.path.join(BASE_DIR, "checkpoints")
CHARTS_DIR         = os.path.join(BASE_DIR, "data", "charts")
DL_RESULTS_DIR     = os.path.join(BASE_DIR, "results", "dl")
DL_PLOTS_DIR       = os.path.join(DL_RESULTS_DIR, "plots")
DL_REPORTS_DIR     = os.path.join(DL_RESULTS_DIR, "reports")
PREDICTIONS_DIR    = os.path.join(DL_RESULTS_DIR, "predictions")

# ─── Smoke-test mode ──────────────────────────────────────────────────────────
SMOKE_TEST_MODE    = False   # set True for a quick end-to-end pipeline check
SMOKE_TEST_EPOCHS  = 2
SMOKE_TEST_ROWS    = 800     # truncate dataset to N rows in smoke-test mode (must be >= 800 for 90-day sequences)
SMOKE_TEST_CHARTS  = 50      # generate at most N chart images in smoke mode
