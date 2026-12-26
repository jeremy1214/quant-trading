from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.types import Bar, DecisionCard, ForecastPaths


def _taipei_naive(ts: datetime) -> datetime:
    """Strip tzinfo after converting to Asia/Taipei so Plotly displays local clock time."""
    return to_taipei_ts(ts).replace(tzinfo=None)


def build_signal_fan_chart(
    history_bars: list[Bar],
    forecast: ForecastPaths,
    card: DecisionCard,
    actual_future_bars: list[Bar] | None = None,
    show_sample_paths: bool = False,
) -> go.Figure:
    fig = go.Figure()

    hist = history_bars[-96:]
    if hist:
        fig.add_trace(
            go.Candlestick(
                x=[_taipei_naive(b.close_ts) for b in hist],
                open=[b.raw_open for b in hist],
                high=[b.raw_high for b in hist],
                low=[b.raw_low for b in hist],
                close=[b.raw_close for b in hist],
                name="歷史 K 線",
                increasing_line_color="#D32F2F",
                decreasing_line_color="#2E7D32",
            )
        )

    fut_x = [_taipei_naive(ts) for ts in forecast.future_timestamps]
    closes = np.asarray(forecast.ohlc_paths, dtype=float)[:, :, 3]
    p10, p25, p50, p75, p90 = np.percentile(closes, [10, 25, 50, 75, 90], axis=0)

    fig.add_trace(
        go.Scatter(
            x=fut_x,
            y=p90,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="P90",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_x,
            y=p10,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(33, 150, 243, 0.16)",
            name="P10–P90",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_x,
            y=p75,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="P75",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_x,
            y=p25,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(33, 150, 243, 0.30)",
            name="P25–P75",
        )
    )

    if show_sample_paths:
        for idx in range(closes.shape[0]):
            fig.add_trace(
                go.Scatter(
                    x=fut_x,
                    y=closes[idx],
                    mode="lines",
                    line=dict(color="#64B5F6", width=1),
                    opacity=0.25,
                    legendgroup="sample_paths",
                    showlegend=(idx == 0),
                    name="樣本路徑",
                    hoverinfo="skip",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=fut_x,
            y=p50,
            mode="lines+markers",
            line=dict(color="#1565C0", width=2.5),
            name="P50 中位數",
        )
    )

    if actual_future_bars:
        fig.add_trace(
            go.Candlestick(
                x=[_taipei_naive(b.close_ts) for b in actual_future_bars],
                open=[b.raw_open for b in actual_future_bars],
                high=[b.raw_high for b in actual_future_bars],
                low=[b.raw_low for b in actual_future_bars],
                close=[b.raw_close for b in actual_future_bars],
                name="實際後續 K 線",
                opacity=0.45,
                increasing_line_color="#E65100",
                decreasing_line_color="#00897B",
            )
        )

    if card.direction != "FLAT":
        fig.add_hline(
            y=card.stop_loss_price,
            line_dash="dash",
            line_color="#D32F2F",
            annotation_text=f"SL {card.stop_loss_price:.0f}",
            annotation_position="top left",
        )
        fig.add_hline(
            y=card.take_profit_price,
            line_dash="dash",
            line_color="#2E7D32",
            annotation_text=f"TP {card.take_profit_price:.0f}",
            annotation_position="top left",
        )
        fig.add_hline(
            y=card.current_price,
            line_dash="dot",
            line_color="#757575",
            annotation_text=f"現價 {card.current_price:.0f}",
            annotation_position="bottom left",
        )

    fig.update_layout(
        title=f"{card.model_name} | {card.direction} ({card.status} / Tier {card.confidence_tier})",
        xaxis_title="時間 (Asia/Taipei)",
        yaxis_title="台指期點位",
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def build_equity_and_drawdown_chart(
    equity_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
        subplot_titles=("累積損益 (點數)", "回撤 (點數)"),
    )

    eq_has = not equity_df.empty and {"timestamp", "equity_pts", "drawdown_pts"}.issubset(
        equity_df.columns
    )
    bm_has = not benchmark_df.empty and {"timestamp", "benchmark_pts"}.issubset(
        benchmark_df.columns
    )

    eq_x = [_taipei_naive(ts) for ts in equity_df["timestamp"]] if eq_has else []
    bm_x = [_taipei_naive(ts) for ts in benchmark_df["timestamp"]] if bm_has else []

    fig.add_trace(
        go.Scatter(
            x=eq_x,
            y=equity_df["equity_pts"] if eq_has else [],
            mode="lines",
            line=dict(color="#1565C0", width=2),
            name="策略累積點數",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bm_x,
            y=benchmark_df["benchmark_pts"] if bm_has else [],
            mode="lines",
            line=dict(color="#757575", width=1.5, dash="dash"),
            name="買進持有基準",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq_x,
            y=equity_df["drawdown_pts"] if eq_has else [],
            mode="lines",
            line=dict(color="#D32F2F", width=1.2),
            fill="tozeroy",
            fillcolor="rgba(211, 47, 47, 0.22)",
            name="回撤 (點數)",
        ),
        row=2,
        col=1,
    )

    if not eq_has and not bm_has:
        fig.add_annotation(
            text="尚無回測曲線資料",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )

    fig.update_yaxes(title_text="點數", row=1, col=1)
    fig.update_yaxes(title_text="回撤", row=2, col=1)
    fig.update_xaxes(title_text="時間 (Asia/Taipei)", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig
