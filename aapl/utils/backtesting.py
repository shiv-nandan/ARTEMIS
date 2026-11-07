"""
utils/backtesting.py
--------------------
Portfolio backtesting engine using model predictions.
Computes: Sharpe ratio, Sortino ratio, max drawdown,
          CAGR, win rate, and equity curve.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import logging

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Core backtest
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    close: pd.Series,
    predictions: pd.Series,
    initial_capital: float = config.INITIAL_CAPITAL,
    txn_cost_pct:    float = config.TRANSACTION_COST_PCT,
    risk_free_rate:  float = config.RISK_FREE_RATE,
    holding_period: int = config.PREDICTION_HORIZON,
) -> dict:
    """
    Horizon-aligned daily cohorts: each signal invests 1/H of capital for H
    trading days. Signals without H future closes are excluded.

    Parameters
    ----------
    close        : daily close prices
    predictions  : binary series (0 / 1) aligned to close
    initial_capital, txn_cost_pct, risk_free_rate: from config

    Returns
    -------
    dict with metrics and equity curve DataFrames
    """
    holding_period = max(1, int(holding_period))
    close = close.dropna().sort_index().astype(float)
    if close.empty:
        raise ValueError("Backtest needs at least one valid close price.")
    preds = predictions.reindex(close.index).fillna(0).astype(float).clip(-1, 1)
    if getattr(config, "STRATEGY_TYPE", "long_only") != "long_short":
        preds = preds.clip(lower=0)
    # The final H bars are for realizing earlier forecasts, not new entries.
    if len(preds) > holding_period:
        preds.iloc[-holding_period:] = 0
    else:
        preds[:] = 0

    daily_returns = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)
    leverage = float(getattr(config, "LEVERAGE", 1.0))
    exposure = preds.shift(1).rolling(holding_period, min_periods=1).sum() / holding_period
    exposure = exposure.fillna(0).clip(-1, 1) * leverage
    entry_cost = preds.abs() * (txn_cost_pct * leverage / holding_period)
    exit_cost = preds.shift(holding_period).abs().fillna(0) * (txn_cost_pct * leverage / holding_period)
    strategy_returns = (exposure * daily_returns - entry_cost - exit_cost).clip(lower=-0.99)
    equity_strategy = initial_capital * (1 + strategy_returns).cumprod()
    equity_bh = initial_capital * (1 + daily_returns).cumprod()

    elapsed_days = max(1, int((close.index[-1] - close.index[0]).days)) if len(close) > 1 else 1
    n_years = elapsed_days / 365.2425

    def cagr(equity: pd.Series) -> float:
        if n_years < 0.05 or equity.empty or equity.iloc[-1] <= 0:
            return float("nan")
        return float((equity.iloc[-1] / initial_capital) ** (1 / n_years) - 1)

    def annualized_ratio(returns: pd.Series, downside_only: bool = False):
        excess = returns - risk_free_rate / 252
        sample = excess[excess < 0] if downside_only else excess
        deviation = float(sample.std(ddof=1)) if len(sample) > 1 else 0.0
        if not np.isfinite(deviation) or deviation <= 1e-12:
            return None
        return float(np.sqrt(252) * excess.mean() / deviation)

    def max_drawdown(equity: pd.Series) -> float:
        peak = equity.cummax()
        dd   = (equity - peak) / peak
        return dd.min()

    def win_rate(returns: pd.Series) -> float:
        active = returns[exposure.reindex(returns.index).abs() > 1e-12]
        return (active > 0).mean() if len(active) > 0 else 0.0

    strategy_sharpe = annualized_ratio(strategy_returns)
    strategy_sortino = annualized_ratio(strategy_returns, downside_only=True)
    bh_sharpe = annualized_ratio(daily_returns)

    metrics = {
        # Strategy
        "strategy_cagr":          round(cagr(equity_strategy), 4),
        "strategy_total_return":  round(float(equity_strategy.iloc[-1] / initial_capital - 1), 4),
        "strategy_sharpe":        round(strategy_sharpe, 4) if strategy_sharpe is not None else None,
        "strategy_sortino":       round(strategy_sortino, 4) if strategy_sortino is not None else None,
        "strategy_max_drawdown":  round(max_drawdown(equity_strategy), 4),
        "strategy_win_rate":      round(win_rate(strategy_returns), 4),
        "strategy_final_value":   round(equity_strategy.iloc[-1], 2),
        # Buy & Hold benchmark
        "bh_cagr":                round(cagr(equity_bh), 4),
        "bh_total_return":        round(float(equity_bh.iloc[-1] / initial_capital - 1), 4),
        "bh_sharpe":              round(bh_sharpe, 4) if bh_sharpe is not None else None,
        "bh_max_drawdown":        round(max_drawdown(equity_bh), 4),
        "bh_final_value":         round(equity_bh.iloc[-1], 2),
        "holding_period":         holding_period,
        "test_start":             str(close.index[0].date()) if hasattr(close.index[0], "date") else str(close.index[0]),
        "test_end":               str(close.index[-1].date()) if hasattr(close.index[-1], "date") else str(close.index[-1]),
        "signal_count":           int((preds != 0).sum()),
        "average_exposure":       round(float(exposure.abs().mean()), 4),
        # Data
        "equity_strategy":        equity_strategy,
        "equity_bh":              equity_bh,
        "strategy_returns":       strategy_returns,
        "daily_returns":          daily_returns,
    }

    log.info(
        "Backtest | CAGR: %.2f%% | Sharpe: %s | MaxDD: %.2f%% | WinRate: %.2f%%",
        metrics["strategy_cagr"] * 100,
        metrics["strategy_sharpe"] if metrics["strategy_sharpe"] is not None else "n/a",
        metrics["strategy_max_drawdown"] * 100,
        metrics["strategy_win_rate"] * 100,
    )
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_backtest(results: dict, title: str = "Backtest Results", regimes: pd.Series | None = None, save_path: str | None = None):
    """Plot equity curve with regime shading, drawdown, and monthly returns."""

    equity_s = results["equity_strategy"]
    equity_b = results["equity_bh"]
    strat_r  = results["strategy_returns"]

    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 10), facecolor='#0d1117')
    gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1.5, 1.5])
    fig.suptitle(title, fontsize=14, fontweight="bold", color='#e6edf3')

    # ── Equity curves ─────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0], facecolor='#0d1117')
    
    # Regime shading if available
    if regimes is not None:
        from models.regime_detection import REGIME_COLORS
        regimes_aligned = regimes.reindex(equity_s.index).fillna("High-Volatility")
        for regime, colour in REGIME_COLORS.items():
            mask = regimes_aligned == regime
            ax1.fill_between(
                equity_s.index,
                equity_s.min() * 0.8,
                equity_s.max() * 1.2,
                where=mask,
                alpha=0.07,
                color=colour,
                label=f"{regime} Regime"
            )

    ax1.plot(equity_s.index, equity_s.values, label="Strategy Equity", color="#00e5a0", lw=2.5)
    ax1.plot(equity_b.index, equity_b.values, label="Stock (Buy & Hold)", color="#6366f1", lw=1.5, alpha=0.5)
    ax1.set_ylabel("Portfolio Value ($)", color='#7d8590')
    ax1.legend(loc='upper left', frameon=False, ncol=2, fontsize=9)
    ax1.grid(alpha=0.1, color='#30363d')
    ax1.tick_params(colors='#7d8590')
    for spine in ax1.spines.values(): spine.set_edgecolor('#30363d')
    
    # Ensure shading is behind the lines
    ax1.set_axisbelow(True)

    # Annotate final values
    ax1.annotate(
        f"${equity_s.iloc[-1]:,.0f}",
        xy=(equity_s.index[-1], equity_s.iloc[-1]),
        xytext=(-60, 10), textcoords="offset points",
        color="#00e5a0", fontsize=10, fontweight='bold'
    )

    # ── Drawdown ──────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1, facecolor='#0d1117')
    peak = equity_s.cummax()
    dd   = (equity_s - peak) / peak * 100
    ax2.fill_between(dd.index, dd.values, 0, alpha=0.3, color="#ff4560")
    ax2.plot(dd.index, dd.values, color="#ff4560", lw=1)
    ax2.set_ylabel("Drawdown (%)", color='#7d8590')
    ax2.grid(alpha=0.1, color='#30363d')
    ax2.tick_params(colors='#7d8590')
    for spine in ax2.spines.values(): spine.set_edgecolor('#30363d')

    # ── Monthly returns bar ───────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1, facecolor='#0d1117')
    monthly = strat_r.resample("ME").apply(lambda r: (1 + r).prod() - 1) * 100
    colors  = ["#00e5a0" if v >= 0 else "#ff4560" for v in monthly]
    ax3.bar(monthly.index, monthly.values, color=colors, width=20, alpha=0.8)
    ax3.axhline(0, color="#30363d", lw=1)
    ax3.set_ylabel("Monthly Return (%)", color='#7d8590')
    ax3.grid(alpha=0.1, color='#30363d')
    ax3.tick_params(colors='#7d8590')
    for spine in ax3.spines.values(): spine.set_edgecolor('#30363d')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor='#0d1117')
        log.info("Backtest plot saved → %s", save_path)

    plt.close(fig)
    return fig


def print_summary(results: dict):
    """Pretty-print strategy vs buy-and-hold metrics."""
    keys = [
        ("CAGR",          "strategy_cagr",         "bh_cagr",         "{:.2%}"),
        ("Sharpe",        "strategy_sharpe",        "bh_sharpe",       "{:.3f}"),
        ("Max Drawdown",  "strategy_max_drawdown",  "bh_max_drawdown", "{:.2%}"),
        ("Final Value $", "strategy_final_value",   "bh_final_value",  "${:,.2f}"),
    ]
    print(f"\n{'Metric':<20} {'Strategy':>14} {'Buy & Hold':>14}")
    print("-" * 50)
    for label, s_key, b_key, fmt in keys:
        s_val = fmt.format(results[s_key]) if results[s_key] is not None else "n/a"
        b_val = fmt.format(results[b_key]) if results[b_key] is not None else "n/a"
        print(f"{label:<20} {s_val:>14} {b_val:>14}")
    print(f"\n{'Win Rate':<20} {results['strategy_win_rate']:>13.2%}")
    sortino = results["strategy_sortino"]
    print(f"{'Sortino':<20} {sortino:>13.3f}" if sortino is not None else f"{'Sortino':<20} {'n/a':>14}")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import yfinance as yf
    df = yf.download("AAPL", start="2018-01-01", end="2024-01-01",
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Random predictions as a placeholder
    np.random.seed(42)
    preds = pd.Series(
        np.random.randint(0, 2, len(df)),
        index=df.index,
    )

    results = run_backtest(df["Close"], preds)
    print_summary(results)
    plot_backtest(results, title="AAPL — Random Strategy Smoke Test")
