from __future__ import annotations
from pathlib import Path
import contextlib, io
import pandas as pd
import yfinance as yf

def _cache_path(ticker: str, start: str, end: str | None, cache_dir: str) -> Path:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return Path(cache_dir) / f"{ticker}_{start}_{end or 'latest'}.csv"

def _read_cache(cache: Path) -> pd.DataFrame | None:
    if cache.exists():
        try:
            df = pd.read_csv(cache, parse_dates=["Date"], index_col="Date")
            if not df.empty:
                return df
        except Exception:
            pass
    return None

def _download_yahoo_quiet(ticker: str, start: str, end: str | None) -> pd.DataFrame | None:
    # this function lowers the noise in terminal from annoying outputs which arent needed
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            if isinstance(df, pd.DataFrame) and not df.empty:
                df.index.name = "Date"
                return df
        except Exception:
            pass
        try:
            df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if isinstance(df, pd.DataFrame) and not df.empty:
                df.index.name = "Date"
                return df
        except Exception:
            pass
    return None

def _download_stooq(ticker: str, start: str, end: str | None) -> pd.DataFrame | None:
    t = ticker.lower()
    if "." not in t:
        t = f"{t}.us"
    url = f"https://stooq.com/q/d/l/?s={t}&i=d"
    try:
        df = pd.read_csv(url)
        if df.empty:
            return None
        df.rename(columns=str.title, inplace=True)  # Date,Open,High,Low,Close,Volume
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date").sort_index()
        if start:
            df = df.loc[df.index >= pd.to_datetime(start)]
        if end:
            df = df.loc[df.index <= pd.to_datetime(end)]
        return df
    except Exception:
        return None

def get_price_data(ticker: str, start: str = "2014-01-01", end: str | None = None, cache_dir: str = "data") -> pd.DataFrame:
    cache = _cache_path(ticker, start, end, cache_dir)

    # 1) Cache
    df = _read_cache(cache)
    if df is not None:
        return df

    # 2) Yahoo (quiet)
    df = _download_yahoo_quiet(ticker, start, end)
    if df is not None:
        df.to_csv(cache)
        return df

    # 3) Stooq fallback (quiet)
    df = _download_stooq(ticker, start, end)
    if df is not None:
        df.to_csv(cache)
        return df

    raise RuntimeError(f"No data returned for {ticker}. Try another ticker (e.g., QQQ) or check your network.")