from __future__ import annotations
from pathlib import Path
import plotly.graph_objects as go

def plot_equity(eq_strategy, eq_bh, out_path: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    strat = eq_strategy / eq_strategy.iloc[0]
    bh = eq_bh / eq_bh.iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=strat.index, y=strat.values, name="Strategy"))
    fig.add_trace(go.Scatter(x=bh.index, y=bh.values, name="Buy & Hold (SPY)"))
    fig.update_layout(
        title="Next-Day Direction Strategy vs Buy & Hold",
        xaxis_title="Date",
        yaxis_title="Cumulative Growth (Normalized)",
        template="plotly_white",
        legend=dict(x=0.01, y=0.99),
    )
    # Save PNG via kaleido
    fig.write_image(out_path, scale=2)