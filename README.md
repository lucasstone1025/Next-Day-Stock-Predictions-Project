# ML Chooses Next-Day Predictions for a stock using classifications and probablilities

A compact project that predicts the next day’s SPY direction using machine‑learning on technical features and evaluates a simple trading rule against buy‑and‑hold with proper time‑series cross‑validation.

Pros of this project 
- Finance: market prediction, indicators, backtesting, risk metrics (Sharpe, max drawdown).
- AI/ML: feature engineering, time‑series CV, classification, probability thresholds, evaluation metrics.
- Practical: runs in minutes with zero API keys; clean outputs for your portfolio.

This project is and uses...
- practical - no API needed and runs in minutes!
- finance technologies: market prediction, indicators, and risk metrics like Sharpe
- AI/ML: uses classification, probablility thresholds, logistic regression, and random    forest classifier

## How to run

```bash
pip install -r requirements.txt
python main.py
# or can try the random forest model
python main.py --model rf --threshold 0.55
# change ticker or start window
python main.py --ticker QQQ --start 2016-01-01
```

Outputs:
- `outputs/metrics.json`: classifier metrics (ROC‑AUC, F1, etc.) and backtest stats 
- `outputs/equity.png`: Shows the results of the strategy vs SPY buy and hold
- The blue line on the graph is the ticker chosen (default SPY) if it had followed the strategy

## Method

1. Download daily OHLCV (Open, High, Low, Close, Volume) via `yfinance`.
2. Build features: lagged returns, RSI, MACD, Bollinger %B/width, 21‑day volatility, moving‑average distances, OBV, and calendar signals.
3. Target: whether the next day’s return is positive.
4. Train with expanding‑window `TimeSeriesSplit` to avoid look‑ahead.
5. Strategy: go long next day when predicted probability > threshold (default 0.55). Compare to buy‑and‑hold.


## What I learned 

- This strategy would not make me much money compared to holding SPY.
- The risk measures I tracked (CAGR, Sharpe, Max DD) and why they matter in ML.
- Logistic Regression and Random Forest Classifier ML Models
