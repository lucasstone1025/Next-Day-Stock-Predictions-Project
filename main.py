from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from src.data import get_price_data
from src.features import build_feature_table
import src.model as model_mod
from src.backtest import backtest_next_day_strategy
from src.plots import plot_equity

def run(ticker: str, start: str, end: str | None, threshold: float, model_name: str):
    print(f"Downloading data for {ticker}...")
    prices = get_price_data(ticker, start=start, end=end)
    features = build_feature_table(prices)
    X = features.drop(columns=["target_up"])
    y = features["target_up"]

    models = model_mod.build_models()
    model = models[model_name]
    print(f"Training {model_name} with time-series CV...")
    preds = model_mod.time_series_oos_predictions(X, y, model)
    metrics = model_mod.evaluate(y.loc[preds.proba.index], preds.proba, preds.labels)

    print("Evaluating strategy...")
    daily_ret = prices["Close"].pct_change().loc[preds.proba.index]
    bt = backtest_next_day_strategy(daily_ret, preds.proba, threshold=threshold)

    Path("outputs").mkdir(exist_ok=True, parents=True)
    with open("outputs/metrics.json", "w") as f:
        json.dump({"model": model_name, "clf_metrics": metrics, "bt_stats": bt["stats"]}, f, indent=2)
    plot_equity(bt["equity_strategy"], bt["equity_buy_hold"], "outputs/equity.png")
    print("Done. See outputs/metrics.json and outputs/equity.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", type=str, default="SPY")
    ap.add_argument("--start", type=str, default="2014-01-01")
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--model", type=str, choices=["logreg", "rf"], default="logreg")
    args = ap.parse_args()
    run(args.ticker, args.start, args.end, args.threshold, args.model)