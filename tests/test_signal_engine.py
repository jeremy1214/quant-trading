from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from txf_kronos.core.config import AppConfig
from txf_kronos.core.data.txf_session import TAIPEI_TZ, next_txf_1h_close_timestamps
from txf_kronos.core.events.calendar import EventCalendar
from txf_kronos.core.notify.base import Notifier
from txf_kronos.core.signal import (
    AwakeWindowMarker,
    SignalEngine,
    SignalFilter,
    calculate_position_sizing,
    is_in_awake_window,
)
from txf_kronos.core.types import Bar, DecisionCard, ForecastPaths


def _make_bars(
    count: int = 20,
    base_price: float = 22000.0,
    bar_range: float = 40.0,
    end_ts: datetime | None = None,
) -> list[Bar]:
    ts = end_ts or datetime(2026, 7, 6, 10, 45, tzinfo=TAIPEI_TZ)
    start = ts - timedelta(hours=count - 1)
    bars: list[Bar] = []
    half = bar_range / 2.0
    for i in range(count):
        t = start + timedelta(hours=i)
        bars.append(
            Bar(
                close_ts=t,
                raw_open=base_price,
                raw_high=base_price + half,
                raw_low=base_price - half,
                raw_close=base_price,
                volume=1000.0,
            )
        )
    return bars


def _make_forecast(
    bar_ts: datetime,
    p0: float,
    terminal_offsets: list[float],
    path_low_offsets: list[float] | None = None,
    path_high_offsets: list[float] | None = None,
    horizon: int = 6,
) -> ForecastPaths:
    n = len(terminal_offsets)
    paths = np.full((n, horizon, 4), p0, dtype=float)
    for i, off in enumerate(terminal_offsets):
        low_off = path_low_offsets[i] if path_low_offsets is not None else min(0.0, off)
        high_off = path_high_offsets[i] if path_high_offsets is not None else max(0.0, off)
        paths[i, :, 0] = p0
        paths[i, :, 1] = p0 + high_off
        paths[i, :, 2] = p0 + low_off
        paths[i, :-1, 3] = p0 + off * 0.5
        paths[i, -1, 3] = p0 + off
    return ForecastPaths(
        model_name="Kronos-small",
        bar_close_ts=bar_ts,
        future_timestamps=next_txf_1h_close_timestamps(bar_ts, horizon),
        ohlc_paths=paths,
    )


def test_strong_bullish_paths_generate_active_long_decision_card() -> None:
    cfg = AppConfig()
    cfg.risk.account_equity_twd = 200_000.0
    bars = _make_bars(count=20, base_price=22000.0, bar_range=40.0)
    end_idx = len(bars) - 1
    bar_ts = bars[end_idx].close_ts

    # 24 bullish (+90 pts, -30 MAE) and 6 bearish (-30 pts)
    term_offsets = [90.0] * 24 + [-30.0] * 6
    low_offsets = [-30.0] * 24 + [-30.0] * 6
    high_offsets = [90.0] * 24 + [5.0] * 6
    forecast = _make_forecast(bar_ts, 22000.0, term_offsets, low_offsets, high_offsets)

    engine = SignalEngine(cfg)
    card = engine.evaluate(bars, end_idx, forecast)

    assert card.direction == "LONG"
    assert card.status == "ACTIVE"
    assert card.win_prob >= 0.75
    assert card.confidence_tier in ("A", "B")
    assert card.stop_loss_price < card.current_price < card.take_profit_price
    assert card.entry_low < card.current_price < card.entry_high
    assert card.rejection_reasons == []
    assert card.sizing is not None
    assert card.sizing.recommended_contracts >= 1


def test_session_close_bar_and_muted_hours_status_marking() -> None:
    cfg = AppConfig()
    engine = SignalEngine(cfg)

    term_offsets = [90.0] * 24 + [-30.0] * 6
    low_offsets = [-30.0] * 30
    high_offsets = [90.0] * 24 + [5.0] * 6

    close_ts = datetime(2026, 7, 6, 13, 45, tzinfo=TAIPEI_TZ)
    close_bars = _make_bars(count=20, base_price=22000.0, bar_range=40.0, end_ts=close_ts)
    close_card = engine.evaluate(
        close_bars,
        len(close_bars) - 1,
        _make_forecast(close_ts, 22000.0, term_offsets, low_offsets, high_offsets),
    )
    assert close_card.status == "SESSION_CLOSE_INFO_ONLY"

    night_close_ts = datetime(2026, 7, 7, 5, 0, tzinfo=TAIPEI_TZ)
    night_close_bars = _make_bars(
        count=20, base_price=22000.0, bar_range=40.0, end_ts=night_close_ts
    )
    night_close_card = engine.evaluate(
        night_close_bars,
        len(night_close_bars) - 1,
        _make_forecast(night_close_ts, 22000.0, term_offsets, low_offsets, high_offsets),
    )
    assert night_close_card.status == "SESSION_CLOSE_INFO_ONLY"

    muted_ts = datetime(2026, 7, 7, 2, 0, tzinfo=TAIPEI_TZ)
    muted_bars = _make_bars(count=20, base_price=22000.0, bar_range=40.0, end_ts=muted_ts)
    muted_card = engine.evaluate(
        muted_bars,
        len(muted_bars) - 1,
        _make_forecast(muted_ts, 22000.0, term_offsets, low_offsets, high_offsets),
    )
    assert muted_card.status == "MUTED"
    assert not is_in_awake_window(muted_ts, cfg.session.awake_windows)
    assert is_in_awake_window(datetime(2026, 7, 6, 10, 45, tzinfo=TAIPEI_TZ), cfg.session.awake_windows)


def test_zero_atr_flat_market_and_zero_lot_sizing_never_crash() -> None:
    cfg = AppConfig()
    engine = SignalEngine(cfg)

    flat_bars = _make_bars(count=20, base_price=22000.0, bar_range=0.0)
    end_idx = len(flat_bars) - 1
    flat_forecast = _make_forecast(flat_bars[end_idx].close_ts, 22000.0, [0.0] * 30)

    card = engine.evaluate(flat_bars, end_idx, flat_forecast)
    assert card.direction == "FLAT"
    assert card.confidence_tier == "NONE"
    assert card.dispersion_ratio == 0.0
    assert len(card.rejection_reasons) > 0
    assert any("ATR" in r for r in card.rejection_reasons)

    # Zero-lot sizing: 50,000 TWD @ 1% = 500 TWD budget, 80 pt SL * 10 = 800 TWD -> 0 lots
    sizing = calculate_position_sizing(50_000.0, 0.01, 80.0, "TMF", 10)
    assert sizing.recommended_contracts == 0
    assert sizing.warning is not None
    assert sizing.per_contract_risk_twd == pytest.approx(800.0)

    # Missing equity and invalid SL edge cases
    no_eq = calculate_position_sizing(None, 0.01, 40.0, "TMF", 10)
    assert no_eq.recommended_contracts == 0
    assert no_eq.warning is not None

    bad_sl = calculate_position_sizing(100_000.0, 0.01, 0.0, "TMF", 10)
    assert bad_sl.recommended_contracts == 0
    assert bad_sl.warning is not None


def test_bearish_short_signal_and_rejection_reasons() -> None:
    cfg = AppConfig()
    engine = SignalEngine(cfg)
    bars = _make_bars(count=20, base_price=22000.0, bar_range=40.0)
    end_idx = len(bars) - 1
    bar_ts = bars[end_idx].close_ts

    # Strong bearish paths: 24 bearish (-90 pts, +30 MAE), 6 bullish (+30 pts)
    bear_forecast = _make_forecast(
        bar_ts,
        22000.0,
        terminal_offsets=[-90.0] * 24 + [30.0] * 6,
        path_low_offsets=[-90.0] * 24 + [-5.0] * 6,
        path_high_offsets=[30.0] * 30,
    )
    short_card = engine.evaluate(bars, end_idx, bear_forecast)
    assert short_card.direction == "SHORT"
    assert short_card.take_profit_price < short_card.current_price < short_card.stop_loss_price
    assert short_card.confidence_tier in ("A", "B")

    # High-dispersion & weak-edge paths -> FLAT with multiple rejection reasons
    noisy_offsets = [180.0] * 8 + [-180.0] * 8 + [10.0] * 14
    noisy_forecast = _make_forecast(
        bar_ts,
        22000.0,
        terminal_offsets=noisy_offsets,
        path_low_offsets=[-180.0] * 30,
        path_high_offsets=[180.0] * 30,
    )
    rejected = engine.evaluate(bars, end_idx, noisy_forecast)
    assert rejected.direction == "FLAT"
    assert rejected.confidence_tier == "NONE"
    assert len(rejected.rejection_reasons) >= 2


def test_calendar_warnings_custom_filter_and_notifier_protocol() -> None:
    cfg = AppConfig()
    settlement_ts = datetime(2026, 7, 15, 11, 45, tzinfo=TAIPEI_TZ)
    bars = _make_bars(count=20, base_price=22000.0, bar_range=40.0, end_ts=settlement_ts)
    end_idx = len(bars) - 1
    forecast = _make_forecast(
        settlement_ts,
        22000.0,
        terminal_offsets=[90.0] * 24 + [-30.0] * 6,
        path_low_offsets=[-30.0] * 30,
        path_high_offsets=[90.0] * 24 + [5.0] * 6,
    )

    class ForceMutedFilter:
        def apply(self, card: DecisionCard, bars: list[Bar], end_idx: int) -> DecisionCard:
            return replace(card, status="MUTED")

    assert isinstance(ForceMutedFilter(), SignalFilter)
    assert isinstance(AwakeWindowMarker(cfg.session.awake_windows), SignalFilter)

    engine = SignalEngine(cfg, calendar=EventCalendar(), filters=[ForceMutedFilter()])
    card = engine.evaluate(bars, end_idx, forecast)
    assert len(card.event_warnings) == 1
    assert card.event_warnings[0].source == "SETTLEMENT"
    assert card.status == "MUTED"

    # Verify round-trip cost calculation matches formula
    expected_cost = 2 * 2.0 + (2 * 12 + 2 * 22000.0 * 10 * 0.00002) / 10
    assert engine.estimate_roundtrip_cost_pts(22000.0, "TMF") == pytest.approx(expected_cost)

    class DummyNotifier:
        def send_decision_card(
            self, card: DecisionCard, chart_png_path: Path | None = None
        ) -> None:
            return None

    assert isinstance(DummyNotifier(), Notifier)
