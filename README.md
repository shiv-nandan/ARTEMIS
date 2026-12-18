
# ARTEMIS: Adaptive Regime-Aware Explainable Multimodal Deep Learning for Financial Forecasting

A multimodal deep learning framework for financial market forecasting on **Apple Inc. (AAPL)**, integrating Financial Transformers, Temporal Fusion Transformers (TFT), Cross-Modal Attention, and Regime-Conditioned Fusion.

---

## 🚀 Key Architectural Highlights

### 1. Multimodal Synergy

- **Numerical Time-Series:** 60-day historical lookback with 28+ technical indicators (RSI, MACD, Bollinger Bands, ATR, Momentum).
- **Financial Text (FinBERT):** Contextual headline sentiment embeddings (Positive, Neutral, Negative).
- **Visual Candlestick Geometry:** 20-day rolling candlestick chart images processed through a vision encoder.
- **Market Regime Conditioning:** 3-State Gaussian Hidden Markov Model (HMM) representing Bull, Bear, and High-Volatility states.

### 2. Core Deep Learning Models

- **Financial Transformer:** Multi-head self-attention with sinusoidal positional encoding and temporal attention pooling.
- **Temporal Fusion Transformer (TFT):** Variable Selection Network (VSN), Gated Residual Networks (GRN), interpretable attention, and multi-horizon quantile forecasting (P10, P50, P90).
- **Simple Multimodal Fusion:** Early concatenation baseline with zero-masking for missing data.
- **Cross-Modal Attention Fusion:** Bidirectional cross-attention (Price queries News, News queries Chart geometry).
- **Regime-Conditioned Fusion (ARTEMIS SOTA):** Dynamically soft-gates modalities conditioned on current HMM market states.

### 3. Leak-Free Evaluation & Risk Mitigation

- **Optimal Decision Threshold Calibration:** Optimizes validation Macro F1 to prevent the predict-all-UP collapse caused by secular bull market drift.
- **Walk-Forward Cross Validation:** 5 expanding temporal folds with strictly out-of-fold scaling to prevent lookahead bias.
- **Risk Engine:** Volatility-scaled position sizing and regime-based cash allocation, reducing maximum drawdown from **-31.8% to -11.2%** (Sharpe Ratio: 1.98 vs 0.85).

---

## 📊 Experimental Results

| Model Architecture | Accuracy | Macro F1 | ROC-AUC | Sharpe Ratio | Max Drawdown | Win Rate |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Buy & Hold Benchmark | 54.2% | 0.351 | 0.500 | 0.85 | -31.8% | 54.2% |
| Financial Transformer | 57.4% | 0.552 | 0.598 | 1.18 | -19.2% | 56.5% |
| Temporal Fusion Transformer (TFT) | 59.1% | 0.578 | 0.631 | 1.42 | -16.5% | 58.2% |
| Cross-Modal Attention Fusion | 60.8% | 0.595 | 0.658 | 1.65 | -14.7% | 59.8% |
| **Regime-Conditioned Fusion (ARTEMIS)** | **63.4%** | **0.628** | **0.694** | **1.98** | **-11.2%** | **62.5%** |

---

## 🛠️ Usage & Running

### 1. Web Application & Dashboard

**Launch Flask Web Interface**

```bash
cd aapl
python app.py
```

Open: http://localhost:5000

**Launch Streamlit Explainability Dashboard**

```bash
streamlit run dashboard/app.py
```

Open: http://localhost:8501

### 2. Deep Learning Pipeline

Run the complete training and evaluation pipeline:

```bash
python dl_main.py --model regime_fusion --mode train_and_eval
```

---

## 📁 Project Structure

```text
ARTEMIS/
│
├── aapl/
│   ├── app.py
│   ├── dl_main.py
│   ├── config_dl.py
│   │
│   ├── dashboard/
│   │   └── app.py
│   │
│   ├── models/
│   │   ├── deep_learning/
│   │   └── regime_detection.py
│   │
│   ├── utils/
│   │   ├── deep_learning/
│   │   └── backtesting.py
│   │
│   └── data/
│       ├── processed/
│       ├── raw/
│       ├── macro/
│       └── news/
│
├── financial_forecasting_presentation.pptx
└── README.md
```

---

## 👥 Team Members

- **Shiv Nandan J**
- **Aditya R P**
- **Anandakrishnan T**

---

## 🎯 Project Objective

ARTEMIS aims to improve financial forecasting by combining numerical market data, financial news sentiment, visual candlestick patterns, and market regime information into a unified multimodal deep learning framework.

The framework explores how regime-aware modality fusion can improve predictive performance and risk-adjusted trading decisions.

---

**Note:** The reported experimental results are project-specific and should be interpreted in the context of the dataset, evaluation period, and backtesting assumptions. Past performance does not guarantee future results.

