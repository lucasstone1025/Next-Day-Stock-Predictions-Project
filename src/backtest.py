from __future__ import annotations
import numpy as np
import pandas as pd

def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns.fillna(0)).cumprod()

def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity / roll_max - 1
    return float(dd.min())

#CAGR: Compound annual growth rate; average yearly growth implied by the equity curve.
def cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.empty:
        return 0.0
    total = float((1 + returns).prod())
    years = len(returns) / periods_per_year
    return total ** (1 / max(years, 1e-9)) - 1

#Sharpe ratio: Risk‑adjusted return = (mean excess return / volatility) annualized; higher is better.
def sharpe(returns: pd.Series, rf: float = 0.0, periods_per_year: int = 252) -> float:
    excess = returns - rf / periods_per_year
    vol = excess.std()
    if vol == 0 or np.isnan(vol):
        return 0.0
    return float((excess.mean() / vol) * np.sqrt(periods_per_year))

def backtest_next_day_strategy(daily_ret: pd.Series, prob: pd.Series, threshold: float = 0.55) -> dict:
    """
    Long-only next-day strategy:
    - Go long tomorrow if today's predicted prob(up) > threshold, else stay in cash.
    - Uses close-to-close returns aligned to the OOS probability index.
    """
    # Signal uses today's probability for tomorrow's return
    signal = (prob > threshold).astype(int)
    strat_ret = signal.shift(1).fillna(0) * daily_ret

    eq_strat = equity_curve(strat_ret)
    eq_bh = equity_curve(daily_ret)

    stats = {
        "threshold": float(threshold),
        "days": int(len(daily_ret)),
        "cagr_strategy": float(cagr(strat_ret)),
        "cagr_buy_hold": float(cagr(daily_ret)),
        "sharpe_strategy": float(sharpe(strat_ret)),
        "sharpe_buy_hold": float(sharpe(daily_ret)),
        "max_drawdown_strategy": float(max_drawdown(eq_strat)),
        "max_drawdown_buy_hold": float(max_drawdown(eq_bh)),
        "turnover": float((signal.diff().abs().fillna(0)).mean()),
    }
    return {
        "stats": stats,
        "equity_strategy": eq_strat,
        "equity_buy_hold": eq_bh,
        "strat_returns": strat_ret,
    }