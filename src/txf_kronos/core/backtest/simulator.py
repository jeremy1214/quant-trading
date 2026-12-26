from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from txf_kronos.core.config import AppConfig
from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.events.calendar import EventCalendar, third_wednesday_of_month
from txf_kronos.core.model.kronos_runner import KronosRunner
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.signal.filters import is_in_awake_window
from txf_kronos.core.types import (
    CONTRACT_MULTIPLIERS,
    BacktestConfig,
    BacktestMetrics,
    BacktestTrade,
    Bar,
    DecisionCard,
)

# Approximate TXF 1H bars per trading day (5 day + 14 night) for annualized Sharpe.
_ANNUAL_BARS = 252 * 19


@dataclass(slots=True)
class BacktestResult:
    config: BacktestConfig
    metrics: BacktestMetrics
    trades: list[BacktestTrade]
    signals: list[DecisionCard]
    equity_curve_df: pd.DataFrame
    benchmark_curve_df: pd.DataFrame
    oos_leakage_warning: bool


@dataclass(slots=True)
class _OpenPosition:
    card: DecisionCard
    direction: Literal["LONG", "SHORT"]
    session: str
    entry_ts: datetime
    entry_price: float
    sl_price: float
    tp_price: float
    bars_held: int = 0
    overdue_exit: bool = False


def _exit_with_slippage(
    direction: Literal["LONG", "SHORT"], base_price: float, slippage: float
) -> float:
    return base_price - slippage if direction == "LONG" else base_price + slippage


def _summarize_trades(trades: list[BacktestTrade]) -> dict[str, Any]:
    count = len(trades)
    nets = np.array([t.net_pts for t in trades], dtype=float)
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    gross_win = float(np.sum(wins))
    gross_loss = float(abs(np.sum(losses)))
    if gross_loss > 0:
        pf = gross_win / gross_loss
    else:
        pf = float("inf") if gross_win > 0 else 0.0
    return {
        "trade_count": count,
        "net_pts": float(np.sum(nets)),
        "net_twd": float(sum(t.net_twd for t in trades)),
        "win_rate": float(len(wins) / count) if count else 0.0,
        "expectancy_pts": float(np.mean(nets)) if count else 0.0,
        "profit_factor": pf,
    }


def _group_metrics(
    trades: list[BacktestTrade], key_fn
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[BacktestTrade]] = {}
    for trade in trades:
        key = str(key_fn(trade))
        buckets.setdefault(key, []).append(trade)
    return {k: _summarize_trades(v) for k, v in sorted(buckets.items())}


def _compute_metrics(
    trades: list[BacktestTrade],
    equity_pts: list[float],
    max_drawdown_pts: float,
    max_drawdown_pct: float,
) -> BacktestMetrics:
    if not trades:
        return BacktestMetrics(
            trade_count=0,
            net_pts=0.0,
            net_twd=0.0,
            win_rate=0.0,
            avg_win_pts=0.0,
            avg_loss_pts=0.0,
            profit_factor=0.0,
            expectancy_pts=0.0,
            max_drawdown_pts=0.0,
            max_drawdown_pct=0.0,
            sharpe_ratio=0.0,
            by_confidence={},
            by_session={},
        )

    nets = np.array([t.net_pts for t in trades], dtype=float)
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    summary = _summarize_trades(trades)

    eq_arr = np.asarray(equity_pts, dtype=float)
    deltas = np.diff(eq_arr, prepend=0.0)
    if len(deltas) >= 2:
        std = float(np.std(deltas, ddof=1))
        sharpe = (
            float(np.mean(deltas) / std * math.sqrt(_ANNUAL_BARS))
            if std > 1e-12
            else 0.0
        )
    else:
        sharpe = 0.0

    return BacktestMetrics(
        trade_count=summary["trade_count"],
        net_pts=summary["net_pts"],
        net_twd=summary["net_twd"],
        win_rate=summary["win_rate"],
        avg_win_pts=float(np.mean(wins)) if len(wins) else 0.0,
        avg_loss_pts=float(np.mean(losses)) if len(losses) else 0.0,
        profit_factor=summary["profit_factor"],
        expectancy_pts=summary["expectancy_pts"],
        max_drawdown_pts=float(max_drawdown_pts),
        max_drawdown_pct=float(max_drawdown_pct),
        sharpe_ratio=sharpe,
        by_confidence=_group_metrics(trades, lambda t: t.confidence_tier),
        by_session=_group_metrics(trades, lambda t: t.session),
    )


class BacktestEngine:
    """Zero-lookahead TXF 1H backtest simulator with human-delay awake/muted rules."""

    def __init__(
        self,
        config: AppConfig,
        runner: KronosRunner,
        signal_engine: SignalEngine,
        calendar: EventCalendar,
    ) -> None:
        self.config = config
        self.runner = runner
        self.signal_engine = signal_engine
        self.calendar = calendar

    def run(self, bars: list[Bar], bt_config: BacktestConfig) -> BacktestResult:
        if not bars:
            raise ValueError("bars must not be empty")

        contract_type = bt_config.contract_type
        if contract_type not in CONTRACT_MULTIPLIERS:
            raise ValueError(f"Unknown contract_type: {contract_type!r}")
        mult = CONTRACT_MULTIPLIERS[contract_type]

        start_idx = bt_config.start_idx
        end_idx = len(bars) - 1 if bt_config.end_idx is None else bt_config.end_idx
        if not (0 <= start_idx <= end_idx < len(bars)):
            raise ValueError(
                f"Invalid index range start_idx={start_idx}, end_idx={end_idx} "
                f"for {len(bars)} bars"
            )

        slippage = float(
            self.config.costs.slippage_pts
            if bt_config.slippage_pts is None
            else bt_config.slippage_pts
        )
        tax_rate = float(self.config.costs.tax_rate)
        fee_twd = 2.0 * float(self.config.costs.fees_twd.get(contract_type, 0.0))
        awake_windows = self.config.session.awake_windows
        pred_len = self.config.model.pred_len

        sig_cfg = self.signal_engine.config
        if (
            sig_cfg.risk.default_contract != contract_type
            or float(sig_cfg.costs.slippage_pts) != slippage
        ):
            synced_cfg = replace(
                sig_cfg,
                costs=replace(sig_cfg.costs, slippage_pts=slippage),
                risk=replace(sig_cfg.risk, default_contract=contract_type),
            )
            signal_engine = SignalEngine(
                synced_cfg,
                calendar=self.signal_engine.calendar,
                filters=self.signal_engine.filters,
            )
        else:
            signal_engine = self.signal_engine

        oos_leakage_warning = bool(
            self.runner.is_before_training_cutoff(bars[start_idx].close_ts)
        )

        trades: list[BacktestTrade] = []
        signals: list[DecisionCard] = []
        eq_rows: list[dict[str, Any]] = []
        bm_rows: list[dict[str, Any]] = []
        eq_pts_series: list[float] = []

        pending: DecisionCard | None = None
        pos: _OpenPosition | None = None
        realized_pts = 0.0
        peak_pts = 0.0
        max_dd_pts = 0.0
        base_price = float(bars[start_idx].raw_close)
        base_offset = float(bars[start_idx].cum_roll_offset)
        peak_abs = base_price
        max_dd_pct = 0.0

        def close_position(
            active: _OpenPosition, exit_ts: datetime, exit_price: float, reason: str
        ) -> None:
            nonlocal realized_pts
            gross_pts = (
                exit_price - active.entry_price
                if active.direction == "LONG"
                else active.entry_price - exit_price
            )
            tax_twd = (active.entry_price + exit_price) * mult * tax_rate
            cost_pts = (tax_twd + fee_twd) / mult
            net_pts = gross_pts - cost_pts
            net_twd = net_pts * mult
            realized_pts += net_pts
            trades.append(
                BacktestTrade(
                    signal_id=active.card.signal_id,
                    direction=active.direction,
                    confidence_tier=active.card.confidence_tier,
                    session=active.session,
                    entry_ts=active.entry_ts,
                    exit_ts=exit_ts,
                    entry_price=float(active.entry_price),
                    exit_price=float(exit_price),
                    gross_pts=float(gross_pts),
                    cost_pts=float(cost_pts),
                    net_pts=float(net_pts),
                    net_twd=float(net_twd),
                    exit_reason=reason,
                )
            )

        for t in range(start_idx, end_idx + 1):
            bar = bars[t]
            bar_ts = to_taipei_ts(bar.close_ts)
            o_t = float(bar.raw_open)
            h_t = float(bar.raw_high)
            l_t = float(bar.raw_low)
            c_t = float(bar.raw_close)
            awake = is_in_awake_window(bar_ts, awake_windows)

            # Isolate contract rollovers before executing entries or SL/TP on the new contract.
            if bar.is_rollover_bar and t > 0:
                if pos is not None:
                    prev_bar = bars[t - 1]
                    exit_px = _exit_with_slippage(
                        pos.direction, float(prev_bar.raw_close), slippage
                    )
                    close_position(
                        pos,
                        to_taipei_ts(prev_bar.close_ts),
                        exit_px,
                        "ROLLOVER_FORCE_CLOSE",
                    )
                    pos = None
                pending = None

            # Step A: Execute pending entry queued from bar t-1 close.
            if pending is not None and pos is None:
                cand = pending
                pending = None
                if cand.direction == "LONG":
                    skip = (
                        (o_t - cand.current_price) > cand.chase_limit_pts
                        or o_t <= cand.stop_loss_price
                    )
                    if not skip:
                        entry_price = o_t + slippage
                        pos = _OpenPosition(
                            card=cand,
                            direction="LONG",
                            session=bar.session,
                            entry_ts=bar_ts,
                            entry_price=entry_price,
                            sl_price=entry_price - cand.sl_pts,
                            tp_price=entry_price + cand.tp_pts,
                        )
                elif cand.direction == "SHORT":
                    skip = (
                        (cand.current_price - o_t) > cand.chase_limit_pts
                        or o_t >= cand.stop_loss_price
                    )
                    if not skip:
                        entry_price = o_t - slippage
                        pos = _OpenPosition(
                            card=cand,
                            direction="SHORT",
                            session=bar.session,
                            entry_ts=bar_ts,
                            entry_price=entry_price,
                            sl_price=entry_price + cand.sl_pts,
                            tp_price=entry_price - cand.tp_pts,
                        )

            # Step B: Manage active position on bar t.
            if pos is not None:
                pos.bars_held += 1
                if pos.overdue_exit and awake:
                    exit_px = _exit_with_slippage(pos.direction, o_t, slippage)
                    close_position(pos, bar_ts, exit_px, "TIME_STOP_DEFERRED_AWAKE")
                    pos = None
                else:
                    if pos.direction == "LONG":
                        hit_sl = l_t <= pos.sl_price
                        hit_tp = h_t >= pos.tp_price
                        sl_base = min(pos.sl_price, o_t)
                    else:
                        hit_sl = h_t >= pos.sl_price
                        hit_tp = l_t <= pos.tp_price
                        sl_base = max(pos.sl_price, o_t)

                    # Worst-case tie-break: STOP_LOSS wins when both SL and TP hit.
                    if hit_sl:
                        exit_px = _exit_with_slippage(pos.direction, sl_base, slippage)
                        close_position(pos, bar_ts, exit_px, "STOP_LOSS")
                        pos = None
                    elif hit_tp:
                        close_position(pos, bar_ts, pos.tp_price, "TAKE_PROFIT")
                        pos = None
                    elif (
                        bar_ts.date()
                        == third_wednesday_of_month(bar_ts.year, bar_ts.month)
                        and (bar_ts.hour, bar_ts.minute) == (12, 45)
                    ):
                        exit_px = _exit_with_slippage(pos.direction, c_t, slippage)
                        close_position(pos, bar_ts, exit_px, "SETTLEMENT_FORCE_CLOSE")
                        pos = None
                    elif pos.bars_held >= pred_len:
                        if awake:
                            exit_px = _exit_with_slippage(pos.direction, c_t, slippage)
                            close_position(pos, bar_ts, exit_px, "TIME_STOP")
                            pos = None
                        else:
                            pos.overdue_exit = True

            # Step C: Evaluate signal at bar t close (strictly no bars > t).
            fc = self.runner.forecast_at(bars, end_idx=t)
            card = signal_engine.evaluate(bars, end_idx=t, forecast=fc)
            signals.append(card)

            if pos is not None:
                opposite = (
                    card.direction in ("LONG", "SHORT")
                    and card.direction != pos.direction
                )
                if (
                    bt_config.allow_reverse_exit
                    and opposite
                    and card.confidence_tier in ("A", "B")
                ):
                    if awake:
                        exit_px = _exit_with_slippage(pos.direction, c_t, slippage)
                        close_position(pos, bar_ts, exit_px, "REVERSE_SIGNAL")
                        pos = None
                    else:
                        pos.overdue_exit = True
            elif t < end_idx and card.direction in ("LONG", "SHORT"):
                blocked_close = card.status == "SESSION_CLOSE_INFO_ONLY"
                blocked_muted = (
                    bt_config.awake_only_entry and card.status == "MUTED"
                )
                blocked_settlement = bool(
                    fc.future_timestamps
                    and self.calendar.crosses_monthly_settlement(
                        bar_ts, fc.future_timestamps[-1]
                    )
                )
                if not (blocked_close or blocked_muted or blocked_settlement):
                    pending = card

            # Mark-to-market equity & benchmark curves at bar t close.
            if pos is None:
                unrealized_pts = 0.0
                pos_label = "FLAT"
            else:
                unrealized_pts = (
                    c_t - pos.entry_price
                    if pos.direction == "LONG"
                    else pos.entry_price - c_t
                )
                pos_label = pos.direction

            eq_pts = realized_pts + unrealized_pts
            peak_pts = max(peak_pts, eq_pts)
            dd_pts = eq_pts - peak_pts
            max_dd_pts = max(max_dd_pts, -dd_pts)

            eq_abs = base_price + eq_pts
            peak_abs = max(peak_abs, eq_abs)
            if peak_abs > 0:
                max_dd_pct = max(max_dd_pct, (peak_abs - eq_abs) / peak_abs)

            eq_pts_series.append(eq_pts)
            eq_rows.append(
                {
                    "timestamp": bar_ts,
                    "equity_pts": float(eq_pts),
                    "equity_twd": float(eq_pts * mult),
                    "realized_pts": float(realized_pts),
                    "drawdown_pts": float(dd_pts),
                    "position": pos_label,
                }
            )
            bm_pts = (c_t - base_price) - (float(bar.cum_roll_offset) - base_offset)
            bm_rows.append(
                {
                    "timestamp": bar_ts,
                    "benchmark_pts": float(bm_pts),
                    "benchmark_twd": float(bm_pts * mult),
                }
            )

        metrics = _compute_metrics(trades, eq_pts_series, max_dd_pts, max_dd_pct)
        return BacktestResult(
            config=bt_config,
            metrics=metrics,
            trades=trades,
            signals=signals,
            equity_curve_df=pd.DataFrame(eq_rows),
            benchmark_curve_df=pd.DataFrame(bm_rows),
            oos_leakage_warning=oos_leakage_warning,
        )
