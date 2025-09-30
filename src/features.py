from __future__ import annotations
import numpy as np
import pandas as pd

def _sma(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window).mean()

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(gain, index=close.index).rolling(window).mean()
    roll_down = pd.Series(loss, index=close.index).rolling(window).mean()
    rs = roll_up / (roll_down + 1e-12)
    return 100 - (100 / (1 + rs))

def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    line = ema_fast - ema_slow
    sig = _ema(line, signal)
    hist = line - sig
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": hist})

def bollinger(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    ma = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = ma + n_std * std
    lower = ma - n_std * std
    pctb = (close - lower) / ((upper - lower).replace(0, np.nan))
    width = (upper - lower) / ma
    return pd.DataFrame({"bb_upper": upper, "bb_lower": lower, "bb_pctb": pctb, "bb_width": width})

def on_balance_volume(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0))
    obv = (direction * volume).cumsum()
    return (obv - obv.rolling(252).min()) / (obv.rolling(252).max() - obv.rolling(252).min())

def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["Close"]
    volume = df["Volume"]
    ret = close.pct_change()
    out["r1"] = ret
    out["r5"] = close.pct_change(5)
    out["r10"] = close.pct_change(10)
    out["vol_21"] = ret.rolling(21).std() * np.sqrt(252)
    out["sma_10"] = _sma(close, 10) / close - 1
    out["sma_50"] = _sma(close, 50) / close - 1
    out["ema_20"] = _ema(close, 20) / close - 1
    out["rsi_14"] = rsi(close, 14)
    out = out.join(macd(close))
    out = out.join(bollinger(close))
    out["obv_norm"] = on_balance_volume(close, volume)
    # Calendar features
    out["dow_sin"] = np.sin(2 * np.pi * out.index.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out.index.dayofweek / 7)
    # Target: next-day up/down
    out["target_up"] = (ret.shift(-1) > 0).astype(int)
    # Drop warm-up rows
    out = out.dropna()
    return out