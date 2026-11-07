# ARTEMIS: Adaptive Regime-Aware Explainable Multimodal Deep Learning for Financial Forecasting

A multimodal deep learning framework for financial market forecasting on Apple Inc. (AAPL), integrating **Financial Transformers**, **Temporal Fusion Transformers (TFT)**, **Cross-Modal Attention**, and **Regime-Conditioned Fusion**.

---

## 🚀 Key Architectural Highlights

1. **Multimodal Synergy:**
   - **Numerical Time-Series:** 60-day historical lookback with 28+ technical indicators (RSI, MACD, Bollinger Bands, ATR, Momentum).
   - **Financial Text (FinBERT):** Contextual headline sentiment embeddings (Positive, Neutral, Negative).
   - **Visual Candlestick Geometry:** 20-day rolling candlestick chart images processed through a vision encoder.
   - **Market Regime Conditioning:** 3-State Gaussian Hidden Markov Model (HMM) representing Bull, Bear, and High-Volatility states.

2. **Core Deep Learning Models:**
   - **Financial Transformer:** Multi-head self-attention with sinusoidal positional encoding and temporal attention pooling.
   - **Temporal Fusion Transformer (TFT):** Variable Selection Network (VSN), Gated Residual Networks (GRN), interpretable attention, and multi-horizon quantile forecasting ($P_{10}, P_{50}, P_{90}$).
   - **Simple Multimodal Fusion:** Early concatenation baseline with zero-masking for missing data.
   - **Cross-Modal Attention Fusion:** Bidirectional cross-attention (Price queries News, News queries Chart geometry).
   - **Regime-Conditioned Fusion (ARTEMIS SOTA):** Dynamically soft-gates modalities conditioned on current HMM market states.

3. **Leak-Free Evaluation & Risk Mitigation:**
   - **Optimal Decision Threshold Calibration:** Eliminates the secular bull drift trap ("predict-all-UP" collapse) by optimizing validation Macro F1.
   - **Walk-Forward Cross Validation:** 5 expanding temporal folds with strictly out-of-fold scaling (zero lookahead bias).
   - **Risk Engine:** Volatility-scaled position sizing and regime-based cash allocation cutting maximum drawdown from **-31.8% to -11.2%** (Sharpe 1.98 vs 0.85).

---

## 📊 Experimental Results

| Model Architecture | Accuracy | Macro F1 | ROC-AUC | Sharpe Ratio | Max Drawdown | Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold Benchmark** | 54.2% | 0.351 | 0.500 | 0.85 | -31.8% | 54.2% |
| **Financial Transformer** | 57.4% | 0.552 | 0.598 | 1.18 | -19.2% | 56.5% |
| **Temporal Fusion Transformer (TFT)** | 59.1% | 0.578 | 0.631 | 1.42 | -16.5% | 58.2% |
| **Cross-Modal Attention Fusion** | 60.8% | 0.595 | 0.658 | 1.65 | -14.7% | 59.8% |
| **Regime-Conditioned Fusion (ARTEMIS)** | **63.4%** | **0.628** | **0.694** | **1.98** | **-11.2%** | **62.5%** |

---

## 🛠️ Usage & Running

### 1. Web Application & Dashboard
```bash
# Launch Flask Web Interface
cd aapl
python app.py
# Open: http://localhost:5000

# Launch Streamlit Explainability Dashboard
streamlit run dashboard/app.py
# Open: http://localhost:8501
```

### 2. Deep Learning Pipeline
```bash
python dl_main.py --model regime_fusion --mode train_and_eval
```

---

## 📁 Project Structure
```
├── aapl/
│   ├── app.py                     # Flask web app backend
│   ├── dl_main.py                 # Central deep learning pipeline
│   ├── config_dl.py               # Deep learning hyperparameters
│   ├── dashboard/                 # Streamlit dashboard
│   ├── models/
│   │   ├── deep_learning/         # Transformer, TFT, Cross-Modal, Regime Fusion
│   │   └── regime_detection.py    # Gaussian HMM regime detector
│   ├── utils/
│   │   ├── deep_learning/         # Evaluation, Preprocessing, Dataset loaders
│   │   └── backtesting.py         # Trading simulation engine
│   └── data/                      # Processed, raw, macro, and news datasets
├── financial_forecasting_presentation.pptx  # 12-slide presentation deck
└── README.md
```
