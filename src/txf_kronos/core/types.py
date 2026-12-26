from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np

ContractType = Literal["TXF", "MXF", "TMF"]
CONTRACT_MULTIPLIERS: dict[str, int] = {"TXF": 200, "MXF": 50, "TMF": 10}

SignalDirection = Literal["LONG", "SHORT", "FLAT"]
SignalStatus = Literal["ACTIVE", "MUTED", "SESSION_CLOSE_INFO_ONLY"]
ConfidenceTier = Literal["A", "B", "C", "NONE"]


@dataclass(slots=True)
class Bar:
    close_ts: datetime
    raw_open: float
    raw_high: float
    raw_low: float
    raw_close: float
    volume: float
    amount: float | None = None
    contract: str | None = None
    cum_roll_offset: float = 0.0
    is_rollover_bar: bool = False
    session: str = "DAY"


@dataclass(slots=True)
class DataQualityReport:
    total_bars: int
    start_ts: datetime | None
    end_ts: datetime | None
    duplicate_timestamps: list[datetime]
    invalid_ohlc_count: int
    missing_bar_count: int
    rollover_count: int
    spike_bar_timestamps: list[datetime]


@dataclass(slots=True)
class ForecastPaths:
    model_name: str
    bar_close_ts: datetime
    future_timestamps: list[datetime]
    ohlc_paths: np.ndarray  # shape (N, H, 4) in (O, H, L, C) order


@dataclass(slots=True)
class EventWarning:
    event_time: datetime
    title: str
    severity: str
    source: str


@dataclass(slots=True)
class PositionSizing:
    contract_type: ContractType
    recommended_contracts: int
    risk_budget_twd: float | None
    per_contract_risk_twd: float
    warning: str | None


@dataclass(slots=True)
class DecisionCard:
    signal_id: str
    model_name: str
    bar_close_ts: datetime
    direction: SignalDirection
    status: SignalStatus
    confidence_tier: ConfidenceTier
    current_price: float
    expected_return_pts: float
    mean_return_pts: float
    net_expected_pts: float
    win_prob: float
    dispersion_iqr: float
    dispersion_ratio: float
    entry_low: float
    entry_high: float
    stop_loss_price: float
    take_profit_price: float
    sl_pts: float
    tp_pts: float
    rr_ratio: float
    expiry_minutes: int
    chase_limit_pts: float
    rejection_reasons: list[str]
    event_warnings: list[EventWarning]
    sizing: PositionSizing | None


@dataclass(slots=True)
class BacktestConfig:
    start_idx: int = 0
    end_idx: int | None = None
    contract_type: ContractType = "TMF"
    awake_only_entry: bool = True
    allow_reverse_exit: bool = False
    slippage_pts: float | None = None


@dataclass(slots=True)
class BacktestTrade:
    signal_id: str
    direction: SignalDirection
    confidence_tier: ConfidenceTier
    session: str
    entry_ts: datetime
    exit_ts: datetime
    entry_price: float
    exit_price: float
    gross_pts: float
    cost_pts: float
    net_pts: float
    net_twd: float
    exit_reason: str


@dataclass(slots=True)
class BacktestMetrics:
    trade_count: int
    net_pts: float
    net_twd: float
    win_rate: float
    avg_win_pts: float
    avg_loss_pts: float
    profit_factor: float
    expectancy_pts: float
    max_drawdown_pts: float
    max_drawdown_pct: float
    sharpe_ratio: float
    by_confidence: dict[str, Any]
    by_session: dict[str, Any]


@dataclass(slots=True)
class JournalEntry:
    entry_id: str
    signal_id: str
    entry_ts: datetime
    followed: bool
    direction: SignalDirection
    contract_type: ContractType
    contracts: int
    actual_entry_price: float | None
    actual_exit_price: float | None
    actual_pnl_pts: float | None
    actual_pnl_twd: float | None
    deviation_tag: str
    notes: str
