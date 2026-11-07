# ARTEMIS v2 — Explainable Multi-Asset Financial Forecasting

**ARTEMIS v2:** Adaptive Regime-Aware Explainable Multimodal Deep Learning Framework with CNN-Vision Financial Intelligence for Early Market Regime Transition Forecasting

| | |
|---|---|
| **ML Course** | 22AIE304 — Machine Learning |
| **DL Course** | 22AIE304 — Deep Learning |
| **Team** | Aditya R Prasanth · T Anandha Krishnan · Shiv Nandan J |

---

## Project Architecture

ARTEMIS v2 integrates **two complete pipelines** built on top of each other:

```
┌─────────────────────────────────────────────────────────────────┐
│                        ARTEMIS v2 DL PIPELINE                   │
│                                                                 │
│  📈 Numerical           📰 Textual           🖼️ Visual          │
│  OHLCV + Indicators     FinBERT Sentiment    Candlestick Charts  │
│  ↓                      ↓                    ↓                  │
│  LSTM / GRU             Sentiment Proba      CNN (EfficientNet)  │
│  Transformer / TFT      (3-class)            ViT (ViT-B/16)     │
│  ↓                      ↓                    ↓                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │   Cross-Modal Attention Fusion / Regime-Conditioned Fusion │  │
│  └────────────────────────────────────────────────────────────┘  │
│                             ↓                                   │
│            Prediction Heads + Confidence Estimation             │
│  • Next-day movement  • Regime (Bull/Bear/HV)                   │
│  • 5d/10d/20d regime-transition forecasting                     │
└─────────────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────────────┐
│                        ML PIPELINE (preserved)                  │
│  Random Forest · Gradient Boosting · XGBoost · Logistic Reg.   │
│  HMM Regime Detection · SHAP · Portfolio Backtesting            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
financial_forecasting/
├── config.py                    # ML configuration
├── config_dl.py                 # DL configuration (NEW)
├── main.py                      # ML pipeline runner (preserved)
├── dl_main.py                   # DL pipeline runner (NEW)
├── requirements.txt             # ML dependencies
├── requirements_dl.txt          # DL dependencies (NEW)
│
├── data/
│   ├── raw/                     # Cached OHLCV CSVs
│   ├── processed/               # Feature-engineered datasets
│   ├── charts/                  # Candlestick chart images (224×224 PNG)
│   ├── macro/                   # Cached FRED macro indicators
│   ├── news/                    # Imported FNSPID-compatible headlines
│   └── sentiment/               # Cached Fear & Greed history
│
├── models/
│   ├── regime_detection.py      # HMM market regime classifier
│   ├── prediction_models.py     # RF/GBM/LR/XGBoost classifiers
│   ├── strategy_optimizer.py    # Regime-adaptive ensemble
│   └── deep_learning/           # NEW: All DL architectures
│       ├── lstm_model.py        # LSTM forecaster (Module C)
│       ├── gru_model.py         # GRU forecaster (Module D)
│       ├── transformer_model.py # Encoder Transformer (Module E)
│       ├── tft_model.py         # Temporal Fusion Transformer (Module F)
│       ├── cnn_candlestick.py   # CNN + chart generation (Module G)
│       ├── vit_model.py         # Vision Transformer (Module H)
│       ├── finbert_encoder.py   # FinBERT sentiment (Module I)
│       ├── cross_modal_attention.py    # Multimodal fusion (Module J)
│       ├── regime_conditioned_fusion.py # Regime fusion (Module K)
│       ├── multimodal_model.py  # ARTEMISModel top-level
│       └── prediction_heads.py  # Output heads + calibration (Module L)
│
├── utils/
│   ├── data_ingestion.py        # yfinance download/cache
│   ├── feature_engineering.py   # 40+ technical indicators
│   ├── sentiment_analysis.py    # TF-IDF Naive Bayes sentiment
│   ├── backtesting.py           # Portfolio simulator
│   └── deep_learning/           # NEW: DL training infrastructure
│       ├── preprocessing.py     # Chronological splits, scalers, sequences
│       ├── datasets.py          # PyTorch Dataset classes
│       ├── training.py          # Training loop, checkpointing, early stopping
│       ├── evaluation.py        # Metrics, comparison tables, prediction export
│       └── explainability.py    # SHAP, Grad-CAM, attention heatmaps
│
├── scripts/                     # NEW: Standalone pipeline scripts
│   ├── train_models.py
│   ├── evaluate_models.py
│   └── generate_explanations.py
│
├── dashboard/                   # NEW: Streamlit dashboard
│   └── app.py
│
├── tests/                       # NEW: Automated test suite
│   └── test_dl.py
│
├── checkpoints/                 # Saved model checkpoints (created at runtime)
└── results/
    ├── plots/                   # ML plots
    ├── reports/                 # ML reports
    └── dl/                      # NEW: DL outputs
        ├── plots/               # DL plots (loss curves, SHAP, Grad-CAM, etc.)
        ├── reports/             # DL metrics and comparison CSVs
        └── predictions/         # Prediction tables with timestamps and confidence
```

---

## Quick Start

### 1. Install Dependencies

```bash
# ML dependencies
pip install -r requirements.txt

# DL dependencies
pip install -r requirements_dl.txt
```

Or install individually:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm transformers mplfinance streamlit
```

### 2. Run the ML Pipeline (prerequisite)

```bash
python main.py
```

### 3. Run the Full DL Pipeline

```bash
python dl_main.py
```

### 4. Run Individual Stages

```bash
# Data preparation only
python dl_main.py --stage data --ticker AAPL

# Train numerical models (LSTM, GRU, Transformer, TFT)
python dl_main.py --stage numerical --ticker AAPL

# Train vision models (CNN, ViT)
python dl_main.py --stage vision --ticker AAPL

# Train only the candlestick CNN
python dl_main.py --stage cnn --ticker AAPL

# Prepare FinBERT text features
python dl_main.py --stage text --ticker AAPL

# Train multimodal fusion models
python dl_main.py --stage fusion --ticker AAPL

# Evaluate and compare all models
python dl_main.py --stage eval --ticker AAPL

# Portfolio backtesting with DL predictions
python dl_main.py --stage backtest --ticker AAPL

# Quick smoke test (2 epochs, 500 rows)
python dl_main.py --smoke-test --ticker AAPL
```

### Dataset setup for the ARTEMIS multimodal inputs

The Deep Learning page has a **Research data coverage** panel for cached market data, macro series, news, sentiment, and derived features. Use its refresh buttons to cache Yahoo Finance market series and the Alternative.me Crypto Fear & Greed history. The latter is a crypto-market proxy, not an equity-specific sentiment index.

FRED requires an API key. Put it in the local, ignored `.env` file in the project root before using **Fetch FRED macro**:

```dotenv
FRED_API_KEY=your-key
```

The key is excluded from version control. An environment variable named `FRED_API_KEY` can also be used instead.

The loader caches Federal Funds, CPI, unemployment, 10-year Treasury yield, and industrial production under `data/macro/`. Daily Treasury yields are lagged one day; monthly macro observations are conservatively lagged 45 days before joining features. FRED revisions are not point-in-time vintages, so historical values can still contain later revisions.

For financial news, import an FNSPID-format CSV from the same page. It must include a date/time column and a headline/title/text column; a ticker/symbol column is optional. Files are stored under `data/news/` and used by the FinBERT stage on the next run. The CSV import limit is 250 MB. This workspace includes `data/news/fnspid_aapl_post2019.csv`: 639 AAPL headlines from March 2020 to December 2023, filtered from a post-2019 FNSPID-derived NASDAQ-100 subset. It is an AAPL slice rather than the full FNSPID archive.

Data references: [FRED API key and observations documentation](https://fred.stlouisfed.org/docs/api/fred/), [Alternative.me Fear & Greed API](https://alternative.me/crypto/fear-and-greed-index/), the [FNSPID dataset repository](https://github.com/Zdong104/FNSPID), and the [post-2019 FNSPID-derived NASDAQ-100 subset](https://huggingface.co/datasets/benstaf/FNSPID-nasdaq-100-post2019-1newsperrow).

### 5. Standalone Scripts

```bash
python scripts/train_models.py --ticker AAPL --model lstm
python scripts/evaluate_models.py --ticker AAPL
python scripts/generate_explanations.py --ticker AAPL --type shap
python scripts/generate_explanations.py --ticker AAPL --type gradcam
python scripts/generate_explanations.py --ticker AAPL --type attention
```

### 6. Run Tests

```bash
python tests/test_dl.py -v
# or with pytest:
python -m pytest tests/test_dl.py -v
```

### 7. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

---

## Module Overview

### DL Data Pipeline (Module A)

| Component | Description |
|---|---|
| `TimeSeriesPreprocessor` | Standard/MinMax/Robust scaling fitted on training set only |
| `chronological_split()` | Strict temporal split with zero overlap (70/15/15) |
| `make_sequences()` | Sliding window (default 60 days) with no future leakage |
| `create_regime_transition_labels()` | Forward labels at 5/10/20-day horizons |
| `FinancialSequenceDataset` | PyTorch Dataset for numerical sequences |
| `MultimodalDataset` | Tri-modal dataset with missing-modality masks |

#### Engineered Technical Indicators & Cross-Asset Features
The numerical feature space includes **57+ features**:
- **Momentum & Trend Oscillators:**
  - `RSI_14` (Relative Strength Index)
  - `MACD`, `MACD_Signal`, `MACD_Hist` (Moving Average Convergence Divergence)
  - `Stoch_K_14`, `Stoch_D_3` (Stochastic Oscillator)
  - `Williams_R_14` (Williams %R)
  - `CCI_20` (Commodity Channel Index)
  - `ROC_10`, `ROC_20` (Rate of Change Momentum)
  - `Plus_DI_14`, `Minus_DI_14`, `ADX_14` (Average Directional Movement Index)
- **Volatility & Bands:**
  - `BB_Upper_20`, `BB_Mid_20`, `BB_Lower_20`, `BB_PctB_20` (Bollinger Bands & %B)
  - `ATR_14`, `ATR_Pct_14` (Average True Range & % ATR)
  - `Volatility_5`, `Volatility_10`, `Volatility_20`, `Volatility_50` (Annualised rolling std)
- **Moving Averages & Price Action:**
  - `SMA_5`, `EMA_5`, `SMA_10`, `EMA_10`, `SMA_20`, `EMA_20`, `SMA_50`, `EMA_50`
  - `Log_Return`, `Candle_Body`, `HL_Range`
- **Volume Indicators:**
  - `OBV` (On-Balance Volume)
  - `Volume_Ratio_20` (20-day volume expansion ratio)
- **Macro & Cross-Asset Market Indicators:**
  - VIX Volatility Fear Index: `VIX_Close`, `VIX_Change_5d`, `VIX_High_Fear`, `VIX_Spike`
  - Commodities: `Gold_Close`, `Silver_Close`, `Gold_Silver_Ratio`, `Gold_Momentum_20`, `Stock_Gold_Corr_20`
  - Forex: `EURUSD`, `USDINR`, `EURUSD_Change_5d`, `USDINR_Change_5d`
  - Equity Benchmark: `SP500_Close`, `SP500_Change_5d`

### Market Regime & Transition Forecasting (Module B)

The HMM-based `MarketRegimeDetector` (Bull / Bear / High-Volatility) is reused from the ML pipeline. The DL system adds:

- **Future regime classification** at t+5, t+10, t+20 trading days
- **Regime-transition events** (binary: will regime change?)
- **Regime probability vectors** for conditioning the fusion layer
- Class-imbalance handling via weighted loss

### Sequential Models (Modules C–F)

| Model | Architecture | Key Features |
|---|---|---|
| **LSTM** | 2-layer stacked LSTM | Hidden 128, batch-first, representation extraction |
| **GRU** | 2-layer stacked GRU | Same interface as LSTM for fair comparison |
| **Transformer** | Encoder-only | Sinusoidal PE, 4-head attention, last-token pooling |
| **TFT** | Full TFT architecture | VSN, GRN, Interpretable attention, quantile outputs |

All models support:
- Classification (binary/regime) and regression tasks
- Configurable hyperparameters via `config_dl.py`
- Early stopping, cosine LR scheduling
- Checkpoint save/load
- `get_representation()` for multimodal fusion

### Vision Pipeline (Modules G–H)

**Chart Generation:**
- 224×224 RGB candlestick charts generated with `mplfinance`
- 30-day OHLCV windows per chart
- On-disk caching (regenerated only if missing)
- Chronological train/val/test image splits

**CNN (EfficientNet-B0):**
- `timm` backbone with pretrained ImageNet weights
- Custom head: Dropout → Linear(1280, 256) → ReLU → Linear(256, classes)
- `get_embedding()` for 256-dim fusion vectors
- Grad-CAM explainability via gradient hooks

**Vision Transformer (ViT-B/16):**
- `timm` ViT backbone with CLS token embedding
- Attention rollout for patch-level visualization
- Offline fallback to random-init ViT

### FinBERT (Module I)

- `ProsusAI/finbert` via HuggingFace `transformers`
- Outputs: `sentiment_proba [N, 3]`, `embeddings [N, 768]`, `labels [N]`
- **Offline fallback:** Keyword-based sentiment (bullish/bearish lexicon) with same output format
- Daily aggregation aligned to trading calendar (no future news leakage)
- Disk caching for processed embeddings

### Multimodal Fusion (Modules J–K)

#### Simple Multimodal Fusion
Concatenation baseline: projects each modality to `FUSION_DIM=256`, concatenates, and passes through an MLP. Missing modalities are zero-masked.

#### Cross-Modal Attention Fusion
Each modality queries the other two modalities via learned attention:
```
Numerical ←→ [Text, Visual]
Text      ←→ [Numerical, Visual]  
Visual    ←→ [Numerical, Text]
```
Returns fused representation + attention weights for explainability.

#### Regime-Conditioned Fusion
The **research contribution** of this project. Current market regime probabilities (from HMM) modulate how modalities are weighted:
```
regime_ctx = RegimeEmbedding(regime_proba)   # 3 → 64 dims
gate_i = σ(W_i · [modality_i ; regime_ctx])  # per-modality gating
fused = CrossModalAttention(gated_modalities) # attend with regime context
```

> **Important:** Only the **current** regime (available at time t) is used — no future regime leakage.

### Prediction Heads & Confidence (Module L)

| Head | Task | Output |
|---|---|---|
| `StockMovementHead` | Next-day direction | 2-class logits |
| `RegimeClassificationHead` | Current regime | 3-class logits |
| `RegimeTransitionHead` | Transition at horizon h | future_regime + transition_event |
| `MultiHorizonHead` | All 3 horizons | Dict keyed by [5, 10, 20] |
| `TemperatureScaling` | Post-hoc calibration | Calibrated probabilities |

**Confidence:** Temperature scaling calibrates raw softmax to reliable probabilities. Predictions below `CONFIDENCE_THRESHOLD=0.60` are flagged as `LOW_CONFIDENCE`.

### Explainability (Module M)

| Method | Target | Output |
|---|---|---|
| **SHAP** | LSTM/GRU/Transformer | Feature importance beeswarm + bar chart |
| **Grad-CAM** | CNN candlestick model | Heatmap overlaid on 224×224 chart image |
| **Attention Heatmap** | Transformer / TFT | Head × TimeStep heatmap |
| **Cross-Modal Attention** | Fusion model | Modality × Modality attention matrix |

> **Clarification:** Attention weights are not causal importance. SHAP provides attribution; Grad-CAM provides localization; attention provides interpretable weight patterns.

### Evaluation Framework (Module N)

All models are evaluated on the same held-out test set with:
- **Classification:** Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, Confusion matrix
- **Regression:** MAE, RMSE, Directional accuracy
- **Financial:** CAGR, Sharpe, Sortino, Max Drawdown, Win Rate

Model families compared: RF, GBM, XGBoost, LR, LSTM, GRU, Transformer, TFT, CNN, ViT, SimpleFusion, CrossModalFusion, RegimeConditionedFusion.

### Portfolio Backtesting (Module O)

DL predictions are converted to Buy/Hold/Sell signals via the existing `run_backtest()` engine:
- **Confidence threshold:** Only trade when `max(proba) ≥ 0.60`
- **Transaction costs:** 0.05% per side
- **No look-ahead:** Signals at t use predictions from data through t
- **Compared against:** ML ensemble strategy and buy-and-hold

### Dashboard (Module P)

```bash
streamlit run dashboard/app.py
```

Pages:
1. **Overview** — Price chart, candlestick, regime plot
2. **Predictions** — Per-model predictions, confidence distribution, loss curves
3. **Market Regimes** — HMM regime visualization, transition forecasts
4. **Vision Models** — Chart images, Grad-CAM, CNN vs ViT comparison
5. **Model Comparison** — Unified ML+DL comparison table and charts
6. **Explainability** — SHAP, Grad-CAM, attention, cross-modal attention
7. **Portfolio Backtest** — Equity curves, metrics, ML vs DL comparison
8. **About** — Architecture, commands, references

> The dashboard loads saved artifacts and checkpoints — it does **not** retrain models.

---

## Configuration

Edit `config_dl.py` to change DL hyperparameters:

| Setting | Default | Description |
|---|---|---|
| `DEVICE` | auto | CPU/CUDA |
| `SEQUENCE_LENGTH` | 60 | Look-back window (days) |
| `TRAIN_RATIO` | 0.70 | Training set fraction |
| `FORECAST_HORIZONS` | [5, 10, 20] | Regime-transition horizons |
| `EPOCHS` | 50 | Training epochs |
| `BATCH_SIZE` | 64 | Mini-batch size |
| `EARLY_STOPPING` | 10 | Patience (epochs) |
| `LSTM_HIDDEN_DIM` | 128 | LSTM hidden size |
| `TRANSFORMER_NHEAD` | 4 | Attention heads |
| `IMAGE_SIZE` | 224 | Chart image size |
| `CNN_BACKBONE` | efficientnet_b0 | CNN architecture |
| `FINBERT_MODEL_NAME` | ProsusAI/finbert | HuggingFace model ID |
| `FUSION_DIM` | 256 | Shared fusion dimension |
| `CONFIDENCE_THRESHOLD` | 0.60 | Min confidence to trade |
| `SMOKE_TEST_MODE` | False | Quick test (2 epochs) |

---

## Hardware Requirements

- **Minimum:** CPU only (all models are CPU-compatible)
- **Recommended:** 8 GB RAM for full pipeline
- **Optional:** CUDA GPU for faster CNN/ViT training
- **FinBERT:** Requires internet connection for first download (~440 MB)

---

## Reproducibility

```bash
# Set seed in config_dl.py:
DL_SEED = 42

# All splits are purely chronological — no randomization in train/test assignment
# Scalers fitted only on training data
# No future data in any feature, label, or model decision
```

---

## Known Limitations

1. **FinBERT without news data:** Without a news CSV (FNSPID dataset), FinBERT operates on an empty input, returning neutral sentiment (0.33, 0.33, 0.33) for all timestamps. Provide a news CSV to enable real sentiment.
2. **Vision models without charts:** If candlestick chart generation fails (e.g., mplfinance error), vision embeddings are zero-padded.
3. **First-time FinBERT download:** Requires internet. Subsequent runs use the local cache.
4. **Indian market data (NSE):** Available via yfinance (e.g., `RELIANCE.NS`) but historical depth may be limited.
5. **TFT complexity:** The implemented TFT is architecturally faithful but uses single-entity time series. The full TFT supports static covariates and known future inputs — these are not applicable in pure price-prediction tasks.

---

## Expected Outputs

After running `python dl_main.py`:

```
results/dl/
├── plots/
│   ├── AAPL_LSTM_loss.png          # Training curve
│   ├── AAPL_GRU_loss.png
│   ├── AAPL_Transformer_loss.png
│   ├── AAPL_LSTM_SHAP.png          # SHAP feature importance
│   ├── AAPL_GradCAM.png            # Grad-CAM overlay
│   ├── AAPL_Transformer_Attention.png
│   ├── AAPL_CNN_vs_ViT.png         # Visual model comparison
│   └── AAPL_DL_backtest.png        # Portfolio equity curve
├── reports/
│   ├── AAPL_numerical_comparison.csv
│   ├── AAPL_full_model_comparison.csv
│   └── AAPL_DL_backtest_report.json
└── predictions/
    ├── AAPL_LSTM_preds.csv         # Timestamps, actuals, predictions, confidence
    ├── AAPL_GRU_preds.csv
    └── AAPL_Transformer_preds.csv
checkpoints/
├── AAPL_LSTM_best.pt
├── AAPL_GRU_best.pt
├── AAPL_Transformer_best.pt
├── AAPL_TFT_best.pt
├── AAPL_CNN.pt
├── AAPL_ViT.pt
└── AAPL_scaler.pkl
```

---

## Literature References

| # | Citation |
|---|---|
| 1 | Lopez de Prado (2018). *Advances in Financial Machine Learning.* |
| 2 | Hamilton (1989). HMM regime switching. *Econometrica.* |
| 3 | Breiman (2001). Random Forests. *Machine Learning.* |
| 4 | Lundberg & Lee (2017). SHAP values. *NeurIPS.* |
| 5 | Lim et al. (2021). Temporal Fusion Transformers. *Int. J. Forecasting.* |
| 6 | Dosovitskiy et al. (2020). ViT: 16×16 words. *ICLR.* |
| 7 | Yang et al. (2020). FinBERT. *arXiv:2006.08097.* |
| 8 | Tan & Le (2019). EfficientNet. *ICML.* |
| 9 | Selvaraju et al. (2017). Grad-CAM. *ICCV.* |
| 10 | Vaswani et al. (2017). Attention is All You Need. *NeurIPS.* |
