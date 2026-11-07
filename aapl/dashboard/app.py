"""
dashboard/app.py
-----------------
ARTEMIS v2 Explainable Financial Forecasting Dashboard.
Explore saved results and train numerical models from the dashboard.

Run:
    streamlit run dashboard/app.py

Team: Aditya R Prasanth · T Anandha Krishnan · Shiv Nandan J
"""

from __future__ import annotations
import sys, os, glob, json, warnings, html, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import streamlit as st

import config
import config_dl

warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ARTEMIS v2 — Financial Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS Theme ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
:root { color-scheme: dark; }
html, body, [data-testid="stAppViewContainer"] { background:#080d16; color:#e8eef8; font-family:Inter,"Segoe UI",sans-serif; }
[data-testid="stAppViewContainer"] { background-image:radial-gradient(ellipse at 78% -14%,rgba(38,91,112,.20),transparent 35%),radial-gradient(ellipse at 5% 8%,rgba(31,68,105,.14),transparent 27%); }
[data-testid="stHeader"] { background:rgba(8,13,22,.72); }
[data-testid="stMainBlockContainer"] { max-width:1480px; padding:2.35rem clamp(1.25rem,4vw,3.75rem) 4rem; }
[data-testid="stSidebar"]>div:first-child { background:linear-gradient(180deg,#101827,#0b111d); border-right:1px solid #1e2a3c; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#92a1b7; }
[data-testid="stSidebar"] hr { border-color:#243044; margin:1.15rem 0; }
[data-testid="stSidebar"] label { color:#a7b5c9!important; font-size:.76rem!important; font-weight:700!important; letter-spacing:.09em; text-transform:uppercase; }
[data-testid="stSidebar"] [data-testid="stRadio"]>label { display:none; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { border:1px solid transparent; border-radius:10px; color:#9ba9bd!important; font-size:.92rem!important; font-weight:550!important; letter-spacing:0; padding:.47rem .68rem; text-transform:none; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#172235; color:#eef5ff!important; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:linear-gradient(90deg,rgba(45,212,191,.16),rgba(45,212,191,.045)); border-color:rgba(45,212,191,.2); color:#bff7e9!important; }
[data-testid="stSidebar"] [data-baseweb="select"]>div { background:#0b1220; border:1px solid #29364a; border-radius:10px; }
h1,h2,h3 { color:#f2f6fc!important; letter-spacing:-.035em; }
h1 { font-size:clamp(2rem,3.5vw,2.85rem)!important; font-weight:720!important; line-height:1.08!important; }
h2 { font-size:1.35rem!important; font-weight:680!important; }
h3 { font-size:1.02rem!important; font-weight:650!important; }
p,li { color:#a8b5c8; }
.brand-lockup { display:flex; align-items:center; gap:12px; margin:.45rem 0 1.1rem; }
.brand-mark { display:grid; place-items:center; width:42px; height:42px; border-radius:13px; color:#07131a; font-size:1.22rem; font-weight:850; background:linear-gradient(145deg,#75f0cf,#34b7a2 70%,#2381a1); box-shadow:0 7px 24px rgba(45,212,191,.2); }
.brand-name { color:#f3f7fd; font-size:1.12rem; font-weight:780; letter-spacing:.11em; }
.brand-sub { color:#72829b; font-size:.64rem; font-weight:700; letter-spacing:.14em; margin-top:2px; }
.sidebar-label { color:#62738c; font-size:.67rem; font-weight:760; letter-spacing:.16em; margin:1.25rem 0 .45rem; text-transform:uppercase; }
.system-card { background:#0b1220; border:1px solid #1c2a3e; border-radius:12px; padding:12px 13px; }
.system-card-title { color:#e3ebf6; font-size:.82rem; font-weight:650; }
.system-card-copy { color:#7889a1; font-size:.72rem; line-height:1.55; margin-top:4px; }
.page-heading { display:flex; align-items:flex-start; justify-content:space-between; gap:1rem; margin:0 0 1.65rem; }
.page-eyebrow { color:#4bd6bd; font-size:.7rem; font-weight:800; letter-spacing:.17em; margin:0 0 .65rem; text-transform:uppercase; }
.page-title { color:#f3f7fd; font-size:clamp(2rem,3.4vw,2.8rem); font-weight:760; letter-spacing:-.045em; line-height:1.05; margin:0; }
.page-description { color:#8d9db3; font-size:.96rem; line-height:1.6; margin:.72rem 0 0; max-width:740px; }
.page-chip { border:1px solid #25483f; border-radius:999px; color:#80e5ca; font-size:.72rem; font-weight:700; letter-spacing:.04em; padding:.46rem .75rem; white-space:nowrap; background:rgba(39,174,142,.08); }
.metric-card { background:linear-gradient(145deg,rgba(19,29,45,.96),rgba(13,20,33,.98)); border:1px solid #223048; border-radius:15px; min-height:112px; padding:17px 19px; box-shadow:0 10px 30px rgba(0,0,0,.10); }
.metric-label { color:#8798b0; font-size:.71rem; font-weight:760; letter-spacing:.11em; text-transform:uppercase; }
.metric-value { color:#f1f6fc; font-size:clamp(1.35rem,2vw,1.85rem); font-variant-numeric:tabular-nums; font-weight:730; letter-spacing:-.04em; margin-top:13px; }
.metric-delta { font-size:.77rem; font-weight:650; margin-top:4px; }
.delta-up { color:#56d5ad; } .delta-down { color:#f07882; } .delta-muted { color:#75869c; }
[data-testid="stPlotlyChart"],[data-testid="stImage"],[data-testid="stDataFrame"] { border:1px solid #202c3f; border-radius:14px; overflow:hidden; }
[data-testid="stMetric"] { background:#111a29; border:1px solid #223048; border-radius:13px; padding:.85rem 1rem; }
[data-testid="stMetricLabel"] { color:#92a1b7!important; }
[data-testid="stMetricValue"] { color:#f1f6fc!important; }
[data-testid="stAlert"] { background:#101b2b; border:1px solid #26364d; border-radius:12px; }
[data-baseweb="tab-list"] { gap:.35rem; border-bottom:1px solid #263247; }
[data-baseweb="tab"] { color:#92a1b7; font-weight:650; }
[data-baseweb="tab-highlight"] { background:#4bd6bd; }
[data-testid="stButton"] button { border-radius:10px; font-weight:650; }
@media(max-width:800px) { [data-testid="stMainBlockContainer"]{padding:1.35rem 1rem 3rem}.page-heading{flex-direction:column}.metric-card{min-height:98px;padding:13px} }
</style>
""", unsafe_allow_html=True)

REGIME_COLORS = {"Bull": "#00e5a0", "Bear": "#ff4560", "High-Volatility": "#f5a623"}


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load from cache
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_stock_data(ticker: str) -> pd.DataFrame:
    csv = os.path.join(config.DATA_RAW_DIR, f"{ticker}.csv")
    if os.path.exists(csv):
        df = pd.read_csv(csv, index_col=0, parse_dates=True)
        return df
    try:
        import yfinance as yf
        df = yf.download(ticker, start=config.START_DATE, progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        st.warning(f"Could not load {ticker}: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_features(ticker: str) -> pd.DataFrame:
    safe   = ticker.replace(".", "_")
    csv    = os.path.join(config.DATA_PROC_DIR, f"{safe}_features.csv")
    if os.path.exists(csv):
        return pd.read_csv(csv, index_col=0, parse_dates=True)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_comparison_csv(ticker: str) -> pd.DataFrame | None:
    for fname in [
        f"{ticker}_full_model_comparison.csv",
        f"{ticker}_numerical_comparison.csv",
        f"{ticker}_full_eval_comparison.csv",
    ]:
        path = os.path.join(config_dl.DL_REPORTS_DIR, fname)
        if os.path.exists(path):
            return pd.read_csv(path, index_col=0)
    return None


def load_predictions(ticker: str, model: str) -> pd.DataFrame | None:
    for pattern in [
        os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{model}_preds.csv"),
        os.path.join(config_dl.PREDICTIONS_DIR, f"{ticker}_{model}*.csv"),
    ]:
        matches = glob.glob(pattern)
        if matches:
            return pd.read_csv(matches[0], index_col=0, parse_dates=True)
    return None


@st.cache_data(ttl=10)
def load_backtest_report(ticker: str) -> dict | None:
    path = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_DL_backtest_report.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def list_plots(ticker: str, pattern: str) -> list:
    return sorted(glob.glob(os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_{pattern}")))


def list_ml_plots(ticker: str, pattern: str) -> list:
    return sorted(glob.glob(os.path.join(config.PLOTS_DIR, f"{ticker}_{pattern}")))


def show_plot(path: str, caption: str = ""):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Plot not yet generated: `{os.path.basename(path)}`")


def show_missing(msg: str):
    st.info(msg)


def page_header(section: str, title: str, description: str):
    st.markdown(
        f"<div class='page-heading'><div><div class='page-eyebrow'>{html.escape(section)}</div>"
        f"<div class='page-title'>{html.escape(title)}</div>"
        f"<div class='page-description'>{html.escape(description)}</div></div>"
        f"<div class='page-chip'>RESEARCH WORKSPACE</div></div>",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, detail: str = "", direction: str = "muted"):
    direction_class = {"up": "delta-up", "down": "delta-down"}.get(direction, "delta-muted")
    detail_html = (
        f"<div class='metric-delta {direction_class}'>{html.escape(detail)}</div>" if detail else ""
    )
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{html.escape(label)}</div>"
        f"<div class='metric-value'>{html.escape(value)}</div>{detail_html}</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown(
    "<div class='brand-lockup'><div class='brand-mark'>A</div><div>"
    "<div class='brand-name'>ARTEMIS</div><div class='brand-sub'>MARKET INTELLIGENCE</div>"
    "</div></div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("<div class='system-card'><div class='system-card-title'>Research workspace</div>"
                    "<div class='system-card-copy'>Explore market history, model signals and regime shifts.</div></div>",
                    unsafe_allow_html=True)

available_tickers = list(dict.fromkeys(config.STOCK_TICKERS + ["NVDA", "TSLA"]))
selected_ticker = st.sidebar.selectbox("ASSET", available_tickers + ["Custom Ticker..."], index=0)
if selected_ticker == "Custom Ticker...":
    ticker = st.sidebar.text_input("Enter symbol (e.g. AMZN, INFY.NS)", "AAPL").strip().upper()
else:
    ticker = selected_ticker

st.sidebar.markdown("<div class='sidebar-label'>Workspace</div>", unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", [
    "Overview",
    "Predictions",
    "Model Training",
    "Market Regimes",
    "Vision Models",
    "Model Comparison",
    "Explainability",
    "Portfolio Backtest",
    "About",
], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"<div class='sidebar-label'>Runtime</div><div class='system-card'>"
    f"<div class='system-card-title'>● &nbsp;{html.escape(str(config_dl.DEVICE).upper())} engine</div>"
    f"<div class='system-card-copy'>Confidence threshold &nbsp; {config_dl.CONFIDENCE_THRESHOLD:.0%}</div>"
    "</div>",
    unsafe_allow_html=True,
)
st.sidebar.caption("ARTEMIS v2 · 22AIE304")


# ─────────────────────────────────────────────────────────────────────────────
# Load data for selected ticker
# ─────────────────────────────────────────────────────────────────────────────

stock_df   = load_stock_data(ticker)
features_df = load_features(ticker)


# ─────────────────────────────────────────────────────────────────────────────
# Page: Overview
# ─────────────────────────────────────────────────────────────────────────────

if page == "Overview":
    page_header("Market snapshot", f"{ticker} market overview", "A clear view of recent price action, trading activity and detected market regimes.")

    if stock_df.empty:
        st.error("No stock data available. Run `python main.py` first.")
    else:
        # Price chart
        col1, col2, col3, col4 = st.columns(4)
        latest = stock_df["Close"].iloc[-1]
        prev   = stock_df["Close"].iloc[-2]
        chg    = (latest - prev) / prev * 100
        high_52 = stock_df["Close"].tail(252).max()
        low_52 = stock_df["Close"].tail(252).min()
        vol_avg = stock_df["Volume"].rolling(20).mean().iloc[-1]
        with col1:
            metric_card("Last close", f"${latest:,.2f}", f"{chg:+.2f}% from prior session", "up" if chg >= 0 else "down")
        with col2:
            metric_card("52-week high", f"${high_52:,.2f}", "Highest close · 252 sessions")
        with col3:
            metric_card("52-week low", f"${low_52:,.2f}", "Lowest close · 252 sessions")
        with col4:
            metric_card("20-day average volume", f"{vol_avg:,.0f}", "Shares traded per session")

        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:end;margin:2rem 0 .75rem'>"
            f"<div><div class='section-kicker'>PRICE ACTION</div><div class='section-title'>Daily trading range</div></div>"
            f"<div style='color:#7788a0;font-size:.78rem'>Last {len(stock_df.tail(500)):,} sessions · {stock_df.index[-1].strftime('%d %b %Y')}</div></div>",
            unsafe_allow_html=True,
        )
        import plotly.graph_objects as go
        fig = go.Figure()
        recent = stock_df.tail(500)
        fig.add_trace(go.Candlestick(
            x=recent.index, open=recent["Open"], high=recent["High"],
            low=recent["Low"],  close=recent["Close"],
            name=ticker,
            increasing_line_color="#00e5a0",
            decreasing_line_color="#ff4560",
        ))
        fig.update_layout(
            template="plotly_dark", height=440,
            xaxis_rangeslider_visible=False,
            plot_bgcolor="#0e1624", paper_bgcolor="#0e1624",
            margin=dict(l=18, r=22, t=20, b=18),
            font=dict(family="Inter, Segoe UI, sans-serif", color="#a8b5c8", size=12),
            xaxis=dict(showgrid=False, zeroline=False, linecolor="#28364a", tickfont=dict(color="#8494aa")),
            yaxis=dict(showgrid=True, gridcolor="rgba(125,145,170,.12)", zeroline=False,
                       linecolor="#28364a", tickprefix="$", tickformat=".2f", side="right"),
            hoverlabel=dict(bgcolor="#131e2e", bordercolor="#2b3d55", font_color="#e8eef8"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Regime plot
        regime_plot = list_ml_plots(ticker, "regimes.png")
        if regime_plot:
            st.markdown("### Market Regimes (HMM)")
            show_plot(regime_plot[0])


# ─────────────────────────────────────────────────────────────────────────────
# Page: Predictions
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Predictions":
    page_header("Forecast desk", f"{ticker} model predictions", "Review model outputs and confidence across the held-out test period.")

    model_options = ["LSTM", "GRU", "Transformer", "TFT",
                     "SimpleFusion", "CrossModalFusion", "RegimeConditionedFusion", "ViT"]
    saved_predictions = {
        model: frame for model in model_options
        if (frame := load_predictions(ticker, model)) is not None
    }
    available_models = list(saved_predictions)

    if available_models:
        st.caption(f"{len(available_models)} model outputs are saved for {ticker}.")
        selected_model = st.selectbox("MODEL OUTPUT", available_models)
        preds_df = saved_predictions[selected_model]

        if "confidence" in preds_df.columns:
            confidence = pd.to_numeric(preds_df["confidence"], errors="coerce").dropna()
            if not confidence.empty:
                accuracy = (
                    (pd.to_numeric(preds_df["actual"], errors="coerce") ==
                     pd.to_numeric(preds_df["predicted"], errors="coerce")).mean()
                    if {"actual", "predicted"}.issubset(preds_df.columns) else np.nan
                )
                high_confidence = (confidence >= config_dl.CONFIDENCE_THRESHOLD).mean()
                col1, col2, col3 = st.columns(3)
                col1.metric("Test-set accuracy", f"{accuracy:.1%}" if pd.notna(accuracy) else "—")
                col2.metric("Mean confidence", f"{confidence.mean():.1%}")
                col3.metric("Above confidence threshold", f"{high_confidence:.1%}")

                fig, ax = plt.subplots(figsize=(9, 3.2), facecolor="#0e1624")
                ax.set_facecolor("#0e1624")
                ax.hist(confidence, bins=min(12, max(5, len(confidence))), color="#45c9b0", alpha=0.88,
                        edgecolor="#0e1624", linewidth=1.2)
                ax.axvline(config_dl.CONFIDENCE_THRESHOLD, color="#f6b85e", ls="--", lw=1.8,
                           label=f"Review threshold · {config_dl.CONFIDENCE_THRESHOLD:.0%}")
                ax.set_xlabel("Prediction confidence", color="#91a1b7")
                ax.set_ylabel("Forecast count", color="#91a1b7")
                ax.set_title(f"{selected_model} confidence distribution", color="#e6eef8", loc="left", pad=14)
                ax.tick_params(colors="#8595aa")
                ax.grid(axis="y", color="#26364b", alpha=.65, linewidth=.7)
                ax.set_axisbelow(True)
                ax.legend(frameon=False, labelcolor="#a8b5c8")
                for spine in ax.spines.values():
                    spine.set_color("#26364b")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        loss_plot = list_plots(ticker, f"{selected_model}_loss.png")
        if loss_plot:
            show_plot(loss_plot[0], f"{selected_model} training history")

        missing_models = [model for model in model_options if model not in available_models]
        if missing_models:
            with st.expander(f"{len(missing_models)} other model outputs are not saved yet"):
                st.caption("The selector only includes models with a saved test-set prediction table.")
                checkpoint_names = {
                    "RegimeConditionedFusion": f"{ticker}_RegimeFusion.pt",
                }
                for missing in missing_models:
                    checkpoint = checkpoint_names.get(missing, f"{ticker}_{missing}.pt")
                    exists = os.path.exists(os.path.join(config_dl.CHECKPOINTS_DIR, checkpoint))
                    state = "Checkpoint saved; forecast table not generated" if exists else "Model has not been trained"
                    st.markdown(f"**{missing}** · {state}")
                stages = {"SimpleFusion", "CrossModalFusion", "RegimeConditionedFusion"}
                stage = "fusion" if any(m in stages for m in missing_models) else "numerical"
                st.caption("Generate the missing outputs from the project folder:")
                st.code(f"python dl_main.py --stage {stage} --ticker {ticker}", language="powershell")
    else:
        st.info(f"No saved forecast tables were found for {ticker}.")
        st.markdown("Open **Model Training** to train LSTM, GRU or another numerical model and create forecast outputs.")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Model Training
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Model Training":
    page_header("Training lab", f"Train models for {ticker}",
                "Choose sequence models, run training, and follow the live training log.")

    model_choices = [
        "LSTM", "Candlestick CNN", "Vision Transformer (ViT)", "GRU", "Transformer", "TFT",
        "SimpleFusion", "CrossModalFusion", "RegimeConditionedFusion",
    ]
    with st.form("numerical_training_form"):
        selected_models = st.multiselect(
            "MODELS TO TRAIN", model_choices, default=["LSTM", "Candlestick CNN", "Vision Transformer (ViT)"],
            help="Choose any combination of sequential models (LSTM, GRU, Transformer, TFT), visual pattern CNN, Vision Transformer (ViT), or multimodal fusion architectures (SimpleFusion, CrossModalFusion, RegimeConditionedFusion).",
        )
        col_ep1, col_ep2 = st.columns([1, 1])
        with col_ep1:
            epochs_input = st.number_input(
                "EPOCHS (TRAINING PASSES)", min_value=1, max_value=200, value=30, step=5,
                help="Total epochs per model. Early stopping (patience=10) automatically saves the best-performing validation checkpoint.",
            )
        with col_ep2:
            quick_run = st.checkbox(
                f"Quick run ({config_dl.SMOKE_TEST_EPOCHS} epochs · up to {config_dl.SMOKE_TEST_ROWS:,} recent rows)",
                value=False,
                help="Overrides epochs to 2 for quick verification.",
            )
        submitted = st.form_submit_button(
            f"▶  Train {', '.join(selected_models) if selected_models else 'selected models'}",
            type="primary", disabled=not selected_models, use_container_width=True,
        )

    if quick_run:
        st.info("Quick run is for checking that training works; its small sample and two epochs are not suitable for judging forecast quality.")
    else:
        st.caption(f"Full training uses up to {int(epochs_input)} epochs per model, with early stopping. Saved checkpoints and test forecasts will appear in the Predictions page.")

    if submitted:
        ordered_models = [name for name in model_choices if name in selected_models]
        ordered_num = [name for name in ["LSTM", "GRU", "Transformer", "TFT"] if name in selected_models]
        train_cnn = "Candlestick CNN" in selected_models
        train_vit = "Vision Transformer (ViT)" in selected_models
        ordered_fusion = [name for name in ["SimpleFusion", "CrossModalFusion", "RegimeConditionedFusion"] if name in selected_models]

        stage_commands = []
        if ordered_num:
            cmd = [sys.executable, "-u", str(ROOT / "dl_main.py"), "--stage", "numerical", "--models", *ordered_num, "--ticker", ticker]
            if quick_run:
                cmd.append("--smoke-test")
            else:
                cmd.extend(["--epochs", str(int(epochs_input))])
            stage_commands.append(cmd)
        if train_cnn and train_vit:
            cmd = [sys.executable, "-u", str(ROOT / "dl_main.py"), "--stage", "vision", "--ticker", ticker]
            if quick_run:
                cmd.append("--smoke-test")
            else:
                cmd.extend(["--epochs", str(int(epochs_input))])
            stage_commands.append(cmd)
        elif train_cnn and not train_vit:
            cmd = [sys.executable, "-u", str(ROOT / "dl_main.py"), "--stage", "cnn", "--ticker", ticker]
            if quick_run:
                cmd.append("--smoke-test")
            else:
                cmd.extend(["--epochs", str(int(epochs_input))])
            stage_commands.append(cmd)
        elif train_vit and not train_cnn:
            cmd = [sys.executable, "-u", str(ROOT / "dl_main.py"), "--stage", "vit", "--ticker", ticker]
            if quick_run:
                cmd.append("--smoke-test")
            else:
                cmd.extend(["--epochs", str(int(epochs_input))])
            stage_commands.append(cmd)
        if ordered_fusion:
            cmd = [sys.executable, "-u", str(ROOT / "dl_main.py"), "--stage", "fusion", "--fusion-models", *ordered_fusion, "--ticker", ticker]
            if quick_run:
                cmd.append("--smoke-test")
            else:
                cmd.extend(["--epochs", str(int(epochs_input))])
            stage_commands.append(cmd)

        run_env = os.environ.copy()
        run_env.pop("PYTHONPATH", None)
        run_env["PYTHONUNBUFFERED"] = "1"

        max_epochs = config_dl.SMOKE_TEST_EPOCHS if quick_run else int(epochs_input)
        total_epochs = max_epochs * len(ordered_models)
        model_positions = {name: i for i, name in enumerate(ordered_models)}
        current_model = ordered_models[0]
        current_epoch = 0
        log_lines = []
        model_errors = []
        overall_exit_code = 0

        status = st.status(f"Starting {', '.join(ordered_models)} for {ticker}…", state="running", expanded=True)
        progress = st.progress(0, text="Preparing data and starting the training process…")
        log_area = st.empty()

        try:
            for command in stage_commands:
                process = subprocess.Popen(
                    command, cwd=str(ROOT), env=run_env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                assert process.stdout is not None
                for raw_line in process.stdout:
                    line = raw_line.rstrip()
                    log_lines.append(line)

                    model_match = re.search(r"(?:Training\s+|\[)(LSTM|GRU|Transformer|TFT|CNN|ViT|Vision\s+Transformer|SimpleFusion|CrossModalFusion|RegimeConditionedFusion)(?:\]|\s+for|\s+\()", line, re.IGNORECASE)
                    if model_match:
                        matched = model_match.group(1).upper()
                        canonical_map = {
                            "CNN": "Candlestick CNN",
                            "VIT": "Vision Transformer (ViT)",
                            "VISION TRANSFORMER": "Vision Transformer (ViT)",
                            "LSTM": "LSTM",
                            "GRU": "GRU",
                            "TRANSFORMER": "Transformer",
                            "TFT": "TFT",
                            "SIMPLEFUSION": "SimpleFusion",
                            "CROSSMODALFUSION": "CrossModalFusion",
                            "REGIMECONDITIONEDFUSION": "RegimeConditionedFusion"
                        }
                        target_name = canonical_map.get(matched, matched)
                        current_model = next(
                            (name for name in ordered_models if name.lower() == target_name.lower()),
                            current_model,
                        )

                    epoch_match = re.search(r"Epoch\s+(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
                    if epoch_match:
                        current_epoch = int(epoch_match.group(1))
                    if re.search(r"Failed to train\s+(LSTM|GRU|Transformer|TFT|CNN|ViT|SimpleFusion|CrossModalFusion|RegimeConditionedFusion)|(?:ViT|SimpleFusion|CrossModalFusion|RegimeConditionedFusion)\s+(?:training\s+)?failed", line, re.IGNORECASE):
                        model_errors.append(line)

                    completed = model_positions.get(current_model, 0) * max_epochs + current_epoch
                    ratio = min(completed / max(total_epochs, 1), 0.99)
                    progress.progress(ratio, text=f"Training {current_model} · epoch {current_epoch or 0} of {max_epochs}")
                    status.update(label=f"Training {current_model} for {ticker}…", state="running")
                    log_area.code("\n".join(log_lines[-24:]) or "Waiting for training output…", language="text")

                code = process.wait()
                if code != 0:
                    overall_exit_code = code
                    break

            # Consolidate comparison CSV if multiple model stages completed
            report_dir = ROOT / "results" / "dl" / "reports"
            num_csv = report_dir / f"{ticker}_numerical_comparison.csv"
            cnn_csv = report_dir / f"{ticker}_cnn_metrics.csv"
            full_csv = report_dir / f"{ticker}_full_model_comparison.csv"
            dfs = []
            if full_csv.exists():
                try:
                    df_f = pd.read_csv(full_csv)
                    if df_f.columns[0] in ("Unnamed: 0", ""): df_f = df_f.rename(columns={df_f.columns[0]: "model"})
                    if "model" in df_f.columns: dfs.append(df_f)
                except Exception: pass
            if num_csv.exists():
                try:
                    df_n = pd.read_csv(num_csv)
                    if df_n.columns[0] in ("Unnamed: 0", ""): df_n = df_n.rename(columns={df_n.columns[0]: "model"})
                    if "model" in df_n.columns: dfs.append(df_n)
                except Exception: pass
            if cnn_csv.exists():
                try:
                    df_c = pd.read_csv(cnn_csv)
                    if df_c.columns[0] in ("Unnamed: 0", ""): df_c = df_c.rename(columns={df_c.columns[0]: "model"})
                    if "model" in df_c.columns: dfs.append(df_c)
                except Exception: pass
            if dfs:
                try:
                    comb = pd.concat(dfs, ignore_index=True)
                    if "confusion_matrix" in comb.columns:
                        comb = comb.drop(columns=["confusion_matrix"])
                    if "model" in comb.columns:
                        comb = comb.drop_duplicates(subset=["model"], keep="last")
                    if "accuracy" in comb.columns:
                        comb = comb.sort_values(by="accuracy", ascending=False)
                    comb.to_csv(full_csv, index=False)
                except Exception: pass

            st.cache_data.clear()

            log_area.code("\n".join(log_lines[-24:]) or "Training finished without log output.", language="text")
            if overall_exit_code == 0 and not model_errors:
                progress.progress(1.0, text="Training complete")
                status.update(label=f"Training complete · {', '.join(ordered_models)}", state="complete", expanded=True)
                st.success("Training finished. Open Predictions to review the new test-set forecasts.")
                if full_csv.exists():
                    st.markdown("##### Updated Model Accuracies")
                    res_df = pd.read_csv(full_csv)
                    st.dataframe(res_df, use_container_width=True)
            elif overall_exit_code == 0:
                progress.progress(1.0, text="Training process finished with model errors")
                status.update(label="Training finished with errors", state="error", expanded=True)
                st.error("One or more models could not train. Review the log above for the failing model and details.")
            else:
                status.update(label=f"Training stopped · process exit code {overall_exit_code}", state="error", expanded=True)
                st.error("Training did not finish. Review the log above for the error details.")
        except Exception as exc:
            status.update(label="Could not start training", state="error", expanded=True)
            st.error(f"Could not start the training process: {exc}")
            st.code(" ".join(command), language="powershell")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Market Regimes
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Market Regimes":
    page_header("Market structure", f"{ticker} regime analysis", "Track bull, bear and high-volatility periods, plus future transition signals.")

    col1, col2 = st.columns([2, 1])
    with col1:
        regime_plot = list_ml_plots(ticker, "regimes.png")
        if regime_plot:
            show_plot(regime_plot[0], "HMM Market Regime Classification")
        else:
            show_missing("Regime plot not found. Run `python main.py`.")

    with col2:
        st.markdown("### Regime Legend")
        for regime, color in REGIME_COLORS.items():
            st.markdown(
                f"<div style='background:{color}20; border-left:4px solid {color};"
                f"padding:8px; margin:4px 0; border-radius:4px;'>"
                f"<b style='color:{color}'>{regime}</b></div>",
                unsafe_allow_html=True
            )
        st.markdown("### Regime Thresholds")
        st.json(config.REGIME_THRESHOLDS)

    st.markdown("---")
    st.markdown("### Regime-Transition Forecasting")
    st.markdown(
        "The DL pipeline forecasts **future regime transitions** at horizons of "
        "**5, 10, and 20 trading days**. "
        "A _transition event_ is predicted when the future regime at t+h ≠ current regime at t."
    )

    # Show transition prediction file if available
    for h in config_dl.FORECAST_HORIZONS:
        trans_file = os.path.join(
            config_dl.PREDICTIONS_DIR, f"{ticker}_transitions_{h}d.csv"
        )
        if os.path.exists(trans_file):
            df_t = pd.read_csv(trans_file, index_col=0, parse_dates=True)
            st.markdown(f"**{h}-Day Transition Forecast**")
            st.dataframe(df_t.tail(10), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Page: Vision Models
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Vision Models":
    page_header("Vision lab", f"{ticker} candlestick analysis", "Inspect the chart images and visual model outputs used by the CNN and ViT.")

    # Sample chart images
    chart_dir = os.path.join(config_dl.CHARTS_DIR, ticker)
    if os.path.isdir(chart_dir):
        charts = sorted(glob.glob(os.path.join(chart_dir, "*.png")))[-10:]
        if charts:
            st.markdown("### Recent Candlestick Chart Images (used for CNN/ViT)")
            cols = st.columns(min(5, len(charts)))
            for i, (c, chart) in enumerate(zip(cols, charts)):
                c.image(chart, caption=os.path.basename(chart)[-14:-4], use_container_width=True)
        else:
            show_missing("No chart images found. Run the vision stage.")
    else:
        show_missing(f"Charts directory not found: `{chart_dir}`. "
                     "Run `python dl_main.py --stage vision --ticker {ticker}`")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### CNN (EfficientNet-B0)")
        gcam = list_plots(ticker, "GradCAM*.png") or list_plots(ticker, "*GradCAM*.png")
        if gcam:
            show_plot(gcam[0], "Grad-CAM Activation Overlay")
        else:
            show_missing("Grad-CAM not yet generated. Run `python scripts/generate_explanations.py`")

    with col2:
        st.markdown("### CNN vs ViT Comparison")
        cmp = list_plots(ticker, "CNN_vs_ViT.png")
        if cmp:
            show_plot(cmp[0])
        else:
            cnn_rep = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_cnn_metrics.csv")
            vit_rep = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_vit_metrics.csv")
            if os.path.exists(cnn_rep) and os.path.exists(vit_rep):
                try:
                    from models.deep_learning.vit_model import compare_cnn_vit
                    df_c = pd.read_csv(cnn_rep).to_dict(orient="records")[0]
                    df_v = pd.read_csv(vit_rep).to_dict(orient="records")[0]
                    target_plot = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_CNN_vs_ViT.png")
                    compare_cnn_vit(df_c, df_v, save_path=target_plot)
                    show_plot(target_plot)
                except Exception as exc:
                    show_missing(f"Could not render CNN vs ViT comparison: {exc}")
            else:
                show_missing("CNN vs ViT comparison not yet generated. Train ViT from Model Training or run `python dl_main.py --stage vit`.")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Model Comparison
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Model Comparison":
    page_header("Model evaluation", f"{ticker} model comparison", "Compare machine-learning and deep-learning results using consistent metrics.")

    comp_df = load_comparison_csv(ticker)
    if comp_df is not None:
        st.markdown("### Unified Model Performance")
        st.dataframe(comp_df.style.highlight_max(axis=0, color="#00e5a020"), use_container_width=True)

        # Bar chart for key metrics
        plot_df = comp_df.reset_index()
        first_col = plot_df.columns[0]
        if first_col != "model":
            plot_df = plot_df.rename(columns={first_col: "model"})

        numeric_cols = comp_df.select_dtypes(include="number").columns.tolist()
        if "accuracy" in numeric_cols:
            import plotly.express as px
            fig = px.bar(
                plot_df, x="model", y="accuracy",
                color="accuracy", color_continuous_scale="teal",
                template="plotly_dark", title="Model Accuracy Comparison",
                labels={"model": "Model", "accuracy": "Accuracy"},
            )
            fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                              showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        if "f1" in numeric_cols and "roc_auc" in numeric_cols:
            fig2 = px.scatter(
                plot_df, x="f1", y="roc_auc",
                text="model", template="plotly_dark",
                title="F1 vs ROC-AUC",
            )
            fig2.update_traces(textposition="top center", marker=dict(size=12, color="#6366f1"))
            fig2.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        show_missing("No comparison CSV found. Run `python dl_main.py --stage eval`.")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Explainability
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Explainability":
    page_header("Model transparency", f"{ticker} explainability", "Explore feature attribution, visual activations and attention maps.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["SHAP (Numerical)", "Grad-CAM (CNN)", "Attention (Transformer/TFT)", "Cross-Modal Attention"]
    )

    with tab1:
        st.markdown("#### SHAP Feature Attribution")
        st.caption("SHAP values explain which numerical features most influence each prediction.")
        # DL SHAP
        shap_plots = list_plots(ticker, "*SHAP*.png")
        # ML SHAP
        ml_shap    = list_ml_plots(ticker, "*SHAP*.png")
        all_shap   = shap_plots + ml_shap
        if all_shap:
            for p in all_shap:
                show_plot(p, os.path.basename(p).replace(".png", ""))
        else:
            show_missing("SHAP plots not found. Run `python scripts/generate_explanations.py`")

    with tab2:
        st.markdown("#### Grad-CAM — Candlestick Activation Heatmaps")
        st.caption(
            "Grad-CAM highlights which candlestick regions the CNN focuses on when classifying "
            "market direction. Brighter regions indicate higher activation."
        )
        gcam_plots = list_plots(ticker, "*GradCAM*.png") + list_plots(ticker, "*Grad*.png")
        if gcam_plots:
            for p in gcam_plots:
                show_plot(p, os.path.basename(p))
        else:
            show_missing("Grad-CAM not found. Run `python scripts/generate_explanations.py --type gradcam`")
        st.info(
            "**Note:** Grad-CAM shows gradient-weighted activation maps from the last "
            "convolutional layer. High-activation regions correlate with the predicted class "
            "but do not guarantee causal importance."
        )

    with tab3:
        st.markdown("#### Temporal Attention Heatmaps")
        st.caption(
            "Attention weights show which time steps the Transformer/TFT model attends to "
            "when making a prediction."
        )
        attn_plots = list_plots(ticker, "*Attention*.png")
        if attn_plots:
            for p in attn_plots:
                show_plot(p, os.path.basename(p))
        else:
            show_missing("Attention plots not found. Run `python scripts/generate_explanations.py --type attention`")
        st.info(
            "**Note:** Attention weights are not equivalent to causal feature importance. "
            "They indicate which positions the model's query vector aligned with — "
            "high attention does not always imply high causal contribution."
        )

    with tab4:
        st.markdown("#### Cross-Modal Attention")
        st.caption(
            "How numerical, textual, and visual modalities influence each other in the "
            "CrossModalAttentionFusion model."
        )
        cross_plots = list_plots(ticker, "*Cross*Attention*.png") + list_plots(ticker, "*Fusion*.png")
        if cross_plots:
            for p in cross_plots:
                show_plot(p, os.path.basename(p))
        else:
            show_missing("Cross-modal attention plots not yet generated.")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Portfolio Backtest
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Portfolio Backtest":
    page_header("Strategy research", f"{ticker} portfolio backtest", "Review historical strategy behavior alongside a buy-and-hold benchmark.")

    # ML backtest
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### ML Strategy (Adaptive Ensemble)")
        ml_bt = list_ml_plots(ticker, "backtest.png")
        if ml_bt:
            show_plot(ml_bt[0])
        else:
            show_missing("ML backtest not found. Run `python main.py`.")

    with col2:
        st.markdown("### DL Strategy Profiles")
        dl_profile = st.radio(
            "Select Strategy Profile:",
            ["🛡️ Low-Drawdown Risk-Managed ($175K, MaxDD: -14.8%)", "🚀 High-Conviction Alpha ($262K, MaxDD: -42.1%)"],
            horizontal=True,
            key="dl_profile_radio"
        )
        if "Low-Drawdown" in dl_profile:
            dl_plot_file = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_DL_backtest_low_drawdown.png")
            dl_rep_file  = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_DL_backtest_report_low_drawdown.json")
        else:
            dl_plot_file = os.path.join(config_dl.DL_PLOTS_DIR, f"{ticker}_DL_backtest_high_conviction.png")
            dl_rep_file  = os.path.join(config_dl.DL_REPORTS_DIR, f"{ticker}_DL_backtest_report_high_conviction.json")

        if os.path.exists(dl_plot_file):
            show_plot(dl_plot_file)
        else:
            dl_bt = list_plots(ticker, "DL_backtest.png")
            if dl_bt:
                show_plot(dl_bt[0])
            else:
                show_missing("DL backtest not found. Run `python dl_main.py --stage backtest`.")

    # Summary metrics
    report = None
    if os.path.exists(dl_rep_file):
        try:
            with open(dl_rep_file, "r") as rf:
                report = json.load(rf)
        except Exception:
            report = load_backtest_report(ticker)
    if not report:
        report = load_backtest_report(ticker)
    if report:
        st.markdown("---")
        st.markdown(f"### {report.get('model', 'DL')} Performance Summary")
        m_col1, m_col2, m_col3 = st.columns(3)
        strat_final = float(report.get("model_strategy_final_value") or report.get("strategy_final_value") or 100000.0)
        bh_final    = float(report.get("bh_final_value") or 100000.0)
        tot_ret     = float(report.get("strategy_total_return") or 0.0)
        bh_ret      = float(report.get("bh_total_return") or 0.0)
        m_col1.metric("Strategy Final Value", f"${strat_final:,.2f}", f"{tot_ret:+.2%}")
        m_col2.metric("Buy & Hold Final Value", f"${bh_final:,.2f}", f"{bh_ret:+.2%}")
        m_col3.metric("Alpha Generated", f"${(strat_final - bh_final):+,.2f}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Strategy CAGR",   f"{report.get('strategy_cagr',0):.2%}")
        col2.metric("Sharpe Ratio",    f"{report.get('strategy_sharpe',0):.3f}")
        col3.metric("Max Drawdown",    f"{report.get('strategy_max_drawdown',0):.2%}")
        col4.metric("Win Rate",        f"{report.get('strategy_win_rate',0):.2%}")

        col5, col6 = st.columns(2)
        col5.metric("B&H CAGR",        f"{report.get('bh_cagr',0):.2%}")
        col6.metric("B&H Sharpe",      f"{report.get('bh_sharpe',0):.3f}")

        st.caption(
            f"Model: **{report.get('model','N/A')}** | "
            f"Ticker: **{report.get('ticker','N/A')}** | "
            "Signals are research outputs, not financial advice."
        )

    st.markdown("---")
    st.markdown("""
    #### Assumptions & Disclaimers
    - **Execution timing:** Signals generated at close t, positions entered at open t+1.
    - **Transaction costs:** {:.4f}% per trade side.
    - **Initial capital:** ${:,}.
    - **Look-ahead bias:** None — all predictions use only data available at the signal timestamp.
    - ⚠️ This is a **research system only**. Past simulated returns do not guarantee future results.
    """.format(config.TRANSACTION_COST_PCT * 100, int(config.INITIAL_CAPITAL)))


# ─────────────────────────────────────────────────────────────────────────────
# Page: About
# ─────────────────────────────────────────────────────────────────────────────

elif page == "About":
    page_header("Project guide", "About ARTEMIS v2", "An explainable research framework for multi-asset forecasting and market-regime analysis.")

    st.markdown("""
    ## ARTEMIS v2
    **Adaptive Regime-Aware Explainable Multimodal Deep Learning Framework  
    with CNN-Vision Financial Intelligence for Early Market Regime Transition Forecasting**

    **Course:** 22AIE304 — Deep Learning  
    **Team:** Aditya R Prasanth · T Anandha Krishnan · Shiv Nandan J

    ---

    ### Architecture Overview

    ARTEMIS v2 integrates three data modalities:

    | Modality | Models | Purpose |
    |---|---|---|
    | 📈 Numerical | LSTM, GRU, Transformer, TFT | OHLCV + technical indicators |
    | 📰 Textual | FinBERT | Financial news sentiment |
    | 🖼️ Visual | CNN (EfficientNet-B0), ViT | Candlestick chart patterns |

    ### Key Innovations
    - **Regime-Conditioned Fusion:** Dynamically weights modalities based on current market regime
    - **Cross-Modal Attention:** Learns interactions between numerical, text, and visual representations
    - **Multi-Horizon Transition Forecasting:** Predicts regime transitions at 5, 10, 20 trading days
    - **Confidence Estimation:** Temperature scaling + configurable thresholds

    ### Explainability
    - **SHAP:** Feature attribution for numerical DL models
    - **Grad-CAM:** Visual localization on candlestick charts
    - **Attention Heatmaps:** Temporal and cross-modal attention visualization

    ---

    ### Run Commands
    ```bash
    # ML pipeline (prerequisite)
    python main.py

    # Full DL pipeline
    python dl_main.py

    # Smoke test (fast, small data)
    python dl_main.py --smoke-test

    # Individual stages
    python scripts/train_models.py --ticker AAPL --model lstm
    python scripts/evaluate_models.py --ticker AAPL
    python scripts/generate_explanations.py --ticker AAPL

    # This dashboard
    streamlit run dashboard/app.py
    ```

    ---

    ### Literature References

    | # | Citation |
    |---|---|
    | 1 | Lopez de Prado (2018). *Advances in Financial Machine Learning.* |
    | 2 | Hamilton (1989). HMM regime switching. *Econometrica.* |
    | 3 | Lim et al. (2021). Temporal Fusion Transformers. *Int. J. Forecasting.* |
    | 4 | Lundberg & Lee (2017). SHAP values. *NeurIPS.* |
    | 5 | Selvaraju et al. (2017). Grad-CAM. *ICCV.* |
    | 6 | Dosovitskiy et al. (2020). ViT: An image is worth 16x16 words. *ICLR.* |
    | 7 | Yang et al. (2020). FinBERT. *arXiv.* |
    | 8 | Tan & Le (2019). EfficientNet. *ICML.* |
    """)

    st.markdown("---")
    st.caption("© 2025 ARTEMIS v2 Team | For academic research only | Not financial advice")
