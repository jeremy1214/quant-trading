from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from txf_kronos.core.backtest import BacktestEngine, BacktestResult
from txf_kronos.core.config import AppConfig
from txf_kronos.core.data.rollover import compute_point_in_time_rollover
from txf_kronos.core.data.txf_session import TAIPEI_TZ, next_txf_1h_close_timestamps
from txf_kronos.core.events.calendar import EventCalendar
from txf_kronos.core.model.kronos_runner import KronosRunner
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import BacktestConfig, Bar


class _ScriptedBackend:
    """Deterministic fake backend returning scripted path offsets keyed by bar close_ts."""

    def __init__(
        self,
        horizon: int = 6,
        signal_map: dict[datetime, tuple[list[float], list[float], list[float]]] | None = None,
    ) -> None:
        self.horizon = horizon
        self.signal_map = signal_map or {}

    def sample_ohlc_paths(
        self,
        context_df,
        x_timestamps,
        y_timestamps,
        pred_len: int,
        sample_count: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> np.ndarray:
        bar_ts = context_df["timestamp"].iloc[-1]
        p0 = float(context_df["close"].iloc[-1])
        paths = np.full((sample_count, pred_len, 4), p0, dtype=np.float32)
        if bar_ts in self.signal_map:
            term_offs, low_offs, high_offs = self.signal_map[bar_ts]
            for i in range(sample_count):
                off = term_offs[i]
                paths[i, :, 0] = p0
                paths[i, :, 1] = p0 + high_offs[i]
                paths[i, :, 2] = p0 + low_offs[i]
                paths[i, :-1, 3] = p0 + off * 0.5
                paths[i, -1, 3] = p0 + off
        return paths


def _bullish_offsets(n: int = 30) -> tuple[list[float], list[float], list[float]]:
    bull = int(n * 0.8)
    bear = n - bull
    return (
        [90.0] * bull + [-30.0] * bear,
        [-30.0] * n,
        [90.0] * bull + [5.0] * bear,
    )


def _make_warmup_and_test_bars(
    start_ts: datetime,
    test_specs: list[tuple[float, float, float, float]],
    warmup_count: int = 19,
    warmup_price: float = 22000.0,
    bar_range: float = 40.0,
) -> tuple[list[Bar], int]:
    """Create `warmup_count` warm-up bars ending before `start_ts`, plus valid TXF 1H bars."""
    half = bar_range / 2.0
    # Step backwards over valid hourly slots ending cleanly just before start_ts.
    warmup_ts: list[datetime] = []
    cur = start_ts - timedelta(hours=1)
    while len(warmup_ts) < warmup_count:
        warmup_ts.append(cur)
        cur -= timedelta(hours=1)
    warmup_ts.reverse()

    bars: list[Bar] = [
        Bar(
            close_ts=ts,
            raw_open=warmup_price,
            raw_high=warmup_price + half,
            raw_low=warmup_price - half,
            raw_close=warmup_price,
            volume=1000.0,
        )
        for ts in warmup_ts
    ]

    future_ts = [start_ts] + next_txf_1h_close_timestamps(start_ts, len(test_specs) - 1)
    for ts, (o, h, l, c) in zip(future_ts, test_specs):
        bars.append(
            Bar(
                close_ts=ts,
                raw_open=o,
                raw_high=h,
                raw_low=l,
                raw_close=c,
                volume=1000.0,
                session="DAY" if (8, 45) <= (ts.hour, ts.minute) <= (13, 45) else "NIGHT",
            )
        )
    return bars, warmup_count


def test_overnight_oco_and_deferred_0845_timestop_and_worst_case_tiebreak(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    signal_ts = datetime(2026, 7, 6, 22, 0, tzinfo=TAIPEI_TZ)  # Mon night, ACTIVE
    # Baseline bars at 22010 per Ruling 6 (O_{t+1} - P0 = +10 pts <= chase_limit_pts=30.0)
    # Slots:
    # 0: Mon 22:00 (signal bar, P0=22000)
    # 1: Mon 23:00 (entry at open 22010, bars_held=1)
    # 2: Tue 00:00 (MUTED, bars_held=2)
    # 3: Tue 01:00 (MUTED, bars_held=3)
    # 4: Tue 02:00 (MUTED, bars_held=4)
    # 5: Tue 03:00 (MUTED, bars_held=5)
    # 6: Tue 04:00 (MUTED, bars_held=6 -> overdue_exit=True)
    # 7: Tue 05:00 (MUTED, SESSION_CLOSE_INFO_ONLY, bars_held=7)
    # 8: Tue 09:45 (awake bar opening 08:45, open=22025 -> TIME_STOP_DEFERRED_AWAKE)
    specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22010.0, 22025.0, 21995.0, 22010.0),
        (22025.0, 22040.0, 22015.0, 22030.0),
    ]
    bars, start_idx = _make_warmup_and_test_bars(signal_ts, specs)
    backend = _ScriptedBackend(signal_map={signal_ts: _bullish_offsets()})
    runner = KronosRunner(cfg.model, backend=backend)
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar())

    bt_cfg = BacktestConfig(start_idx=start_idx, contract_type="TMF")
    result = engine.run(bars, bt_cfg)

    assert isinstance(result, BacktestResult)
    assert result.oos_leakage_warning is False
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.direction == "LONG"
    assert trade.exit_reason == "TIME_STOP_DEFERRED_AWAKE"
    assert trade.exit_ts == datetime(2026, 7, 7, 9, 45, tzinfo=TAIPEI_TZ)
    assert trade.entry_price == pytest.approx(22012.0)  # 22010 + 2.0 slippage
    assert trade.exit_price == pytest.approx(22023.0)  # 22025 - 2.0 slippage
    expected_tax = (22012.0 + 22023.0) * 10 * 0.00002
    expected_cost_pts = (expected_tax + 2 * 12) / 10
    assert trade.gross_pts == pytest.approx(11.0)
    assert trade.cost_pts == pytest.approx(expected_cost_pts)
    assert trade.net_pts == pytest.approx(trade.gross_pts - trade.cost_pts)
    assert trade.net_twd == pytest.approx(trade.net_pts * 10)
    assert trade.signal_id == result.signals[0].signal_id
    assert result.metrics.trade_count == 1
    assert result.metrics.net_pts == pytest.approx(trade.net_pts)
    assert len(result.equity_curve_df) == len(specs)
    assert len(result.benchmark_curve_df) == len(specs)

    # SQLite persistence check for signal_id consistency
    store = SQLiteStore(tmp_path / "bt.db")
    store.init_schema()
    run_id = store.save_backtest_run(
        result.config, result.metrics, result.trades, cfg.model.name, result.oos_leakage_warning
    )
    saved_trades = store.load_backtest_trades(run_id)
    assert len(saved_trades) == 1
    assert saved_trades[0].signal_id == trade.signal_id

    # Now mutate Tue 02:00 (MUTED overnight bar, index start_idx + 4) to hit BOTH SL and TP.
    tie_specs = list(specs)
    tie_specs[4] = (22010.0, 22200.0, 21900.0, 22010.0)
    tie_bars, _ = _make_warmup_and_test_bars(signal_ts, tie_specs)
    tie_result = engine.run(tie_bars, bt_cfg)

    assert len(tie_result.trades) == 1
    tie_trade = tie_result.trades[0]
    assert tie_trade.exit_reason == "STOP_LOSS"
    assert tie_trade.exit_ts == datetime(2026, 7, 7, 2, 0, tzinfo=TAIPEI_TZ)
    expected_sl = tie_trade.entry_price - tie_result.signals[0].sl_pts
    assert tie_trade.exit_price == pytest.approx(expected_sl - 2.0)


def test_zero_lookahead_future_bar_mutation_does_not_change_signal_at_t() -> None:
    cfg = AppConfig()
    start_ts = datetime(2026, 7, 6, 9, 45, tzinfo=TAIPEI_TZ)
    specs = [
        (22000.0, 22020.0, 21980.0, 22005.0),
        (22005.0, 22030.0, 21990.0, 22015.0),
        (22015.0, 22040.0, 22000.0, 22020.0),
        (22020.0, 22045.0, 22010.0, 22030.0),
        (22030.0, 22055.0, 22015.0, 22040.0),
        (22040.0, 22060.0, 22020.0, 22045.0),
        (22045.0, 22070.0, 22030.0, 22050.0),
        (22050.0, 22075.0, 22035.0, 22055.0),
    ]
    bars_a, start_idx = _make_warmup_and_test_bars(start_ts, specs)
    for b in bars_a:
        b.contract = "TXFG6"
    bars_a = compute_point_in_time_rollover(bars_a)

    # Mutate all bars strictly after cutoff offset 3 with extreme prices & contract roll.
    cutoff_offset = 3
    bars_b = [
        Bar(
            close_ts=b.close_ts,
            raw_open=b.raw_open if i <= start_idx + cutoff_offset else 35000.0,
            raw_high=b.raw_high if i <= start_idx + cutoff_offset else 39000.0,
            raw_low=b.raw_low if i <= start_idx + cutoff_offset else 10000.0,
            raw_close=b.raw_close if i <= start_idx + cutoff_offset else 12000.0,
            volume=b.volume if i <= start_idx + cutoff_offset else 999999.0,
            contract=b.contract if i <= start_idx + cutoff_offset else "TXFH6",
            session=b.session,
        )
        for i, b in enumerate(bars_a)
    ]
    bars_b = compute_point_in_time_rollover(bars_b)

    class _ContextSensitiveBackend:
        def sample_ohlc_paths(
            self, context_df, x_timestamps, y_timestamps, pred_len, sample_count, temperature, top_p, seed
        ) -> np.ndarray:
            last_close = float(context_df["close"].iloc[-1])
            mean_close = float(context_df["close"].mean())
            drift = last_close - mean_close + 80.0
            paths = np.full((sample_count, pred_len, 4), last_close, dtype=np.float32)
            paths[:, :, 1] = last_close + max(drift, 20.0)
            paths[:, :, 2] = last_close - 25.0
            paths[:, -1, 3] = last_close + drift
            return paths

    runner = KronosRunner(cfg.model, backend=_ContextSensitiveBackend())
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar())
    bt_cfg = BacktestConfig(start_idx=start_idx, contract_type="TMF")

    res_a = engine.run(bars_a, bt_cfg)
    res_b = engine.run(bars_b, bt_cfg)

    assert res_a.signals[: cutoff_offset + 1] == res_b.signals[: cutoff_offset + 1]


def test_chase_limit_gap_skip_and_settlement_blocking_and_oos_warning() -> None:
    cfg = AppConfig()
    # 2025-06-17 is before training_cutoff_date (2025-07-01); 2025-06-18 is 3rd Wednesday.
    gap_signal_ts = datetime(2025, 6, 17, 10, 45, tzinfo=TAIPEI_TZ)
    gap_specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),
        (22045.0, 22060.0, 22035.0, 22050.0),  # +45 pt gap > chase_limit_pts (30.0)
        (22050.0, 22065.0, 22035.0, 22050.0),
    ]
    gap_bars, start_idx = _make_warmup_and_test_bars(gap_signal_ts, gap_specs)
    backend = _ScriptedBackend(signal_map={gap_signal_ts: _bullish_offsets()})
    runner = KronosRunner(cfg.model, backend=backend)
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar())

    gap_result = engine.run(gap_bars, BacktestConfig(start_idx=start_idx, contract_type="TMF"))
    assert gap_result.oos_leakage_warning is True
    assert gap_result.signals[0].direction == "LONG"
    assert len(gap_result.trades) == 0

    # 3rd Wednesday of June 2025 is 2025-06-18; 11:45 + 6 bars crosses 13:30 settlement.
    settle_signal_ts = datetime(2025, 6, 18, 11, 45, tzinfo=TAIPEI_TZ)
    settle_specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),
        (22000.0, 22020.0, 21980.0, 22000.0),
        (22000.0, 22020.0, 21980.0, 22000.0),
    ]
    settle_bars, s_start_idx = _make_warmup_and_test_bars(settle_signal_ts, settle_specs)
    settle_backend = _ScriptedBackend(signal_map={settle_signal_ts: _bullish_offsets()})
    settle_engine = BacktestEngine(
        cfg,
        KronosRunner(cfg.model, backend=settle_backend),
        SignalEngine(cfg),
        EventCalendar(),
    )
    settle_result = settle_engine.run(
        settle_bars, BacktestConfig(start_idx=s_start_idx, contract_type="TMF")
    )
    assert settle_result.oos_leakage_warning is True
    assert settle_result.signals[0].direction == "LONG"
    assert len(settle_result.trades) == 0


def test_settlement_force_close_at_1245() -> None:
    cfg = AppConfig()
    # 3rd Wednesday of July 2026 is 2026-07-15.
    # Signal bar 2026-07-15 03:00 (pred_len=6 future ts end at 12:45 < 13:30 -> allowed).
    # Enters at 04:00 open (bars_held=1); reaches 12:45 (bars_held=6) -> SETTLEMENT_FORCE_CLOSE
    # takes precedence over TIME_STOP.
    signal_ts = datetime(2026, 7, 15, 3, 0, tzinfo=TAIPEI_TZ)
    specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),  # 03:00 signal bar
        (22005.0, 22020.0, 21990.0, 22005.0),  # 04:00 entry
        (22005.0, 22020.0, 21990.0, 22005.0),  # 05:00
        (22005.0, 22020.0, 21990.0, 22005.0),  # 09:45
        (22005.0, 22020.0, 21990.0, 22005.0),  # 10:45
        (22005.0, 22020.0, 21990.0, 22005.0),  # 11:45
        (22005.0, 22020.0, 21990.0, 22015.0),  # 12:45 force close at close 22015 - 2 = 22013
    ]
    bars, start_idx = _make_warmup_and_test_bars(signal_ts, specs)
    backend = _ScriptedBackend(signal_map={signal_ts: _bullish_offsets()})
    runner = KronosRunner(cfg.model, backend=backend)
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar())

    result = engine.run(
        bars,
        BacktestConfig(start_idx=start_idx, contract_type="TMF", awake_only_entry=False),
    )
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_reason == "SETTLEMENT_FORCE_CLOSE"
    assert trade.exit_ts == datetime(2026, 7, 15, 12, 45, tzinfo=TAIPEI_TZ)
    assert trade.entry_price == pytest.approx(22007.0)
    assert trade.exit_price == pytest.approx(22013.0)


def test_backtest_engine_syncs_contract_and_slippage_overrides_to_signal_engine() -> None:
    cfg = AppConfig()
    cfg.risk.account_equity_twd = 1_000_000.0
    cfg.risk.default_contract = "TMF"
    cfg.costs.slippage_pts = 2.0
    cfg.signal.min_net_expected_pts = 25.0

    # Median return = +40 pts.
    # At TMF + slippage 2: roundtrip cost ~7.28 pts -> net ~32.72 >= 25 (passes).
    # At TXF + slippage 10: roundtrip cost ~21.38 pts -> net ~18.62 < 25 (blocked!).
    signal_ts = datetime(2026, 7, 6, 9, 45, tzinfo=TAIPEI_TZ)
    bull = int(30 * 0.8)
    bear = 30 - bull
    scripted = (
        [40.0] * bull + [-20.0] * bear,
        [-20.0] * 30,
        [40.0] * bull + [5.0] * bear,
    )
    specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),
        (22000.0, 22015.0, 21990.0, 22010.0),
        (22010.0, 22030.0, 22000.0, 22025.0),
    ]
    bars, start_idx = _make_warmup_and_test_bars(signal_ts, specs)
    engine = BacktestEngine(
        cfg,
        KronosRunner(cfg.model, backend=_ScriptedBackend(signal_map={signal_ts: scripted})),
        SignalEngine(cfg),
        EventCalendar(),
    )

    res_default = engine.run(
        bars, BacktestConfig(start_idx=start_idx, contract_type="TMF", slippage_pts=2.0)
    )
    res_override = engine.run(
        bars, BacktestConfig(start_idx=start_idx, contract_type="TXF", slippage_pts=10.0)
    )

    assert res_default.signals[0].direction == "LONG"
    assert res_default.signals[0].sizing is not None
    assert res_default.signals[0].sizing.contract_type == "TMF"

    assert res_override.signals[0].direction == "FLAT"
    assert res_override.signals[0].sizing is not None
    assert res_override.signals[0].sizing.contract_type == "TXF"
    assert res_override.signals[0].net_expected_pts < 25.0
    assert len(res_override.trades) == 0

    # Caller's SignalEngine config must remain unmutated.
    assert engine.signal_engine.config.risk.default_contract == "TMF"
    assert engine.signal_engine.config.costs.slippage_pts == 2.0


def test_early_rollover_force_closes_position_and_adjusts_benchmark() -> None:
    cfg = AppConfig()
    # Early contract switch on Tue 2026-07-07 (well before 3rd Wed 2026-07-15).
    signal_ts = datetime(2026, 7, 6, 9, 45, tzinfo=TAIPEI_TZ)
    specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),  # 0: TXF202607 signal bar
        (22005.0, 22025.0, 21995.0, 22015.0),  # 1: TXF202607 entry (22007), closes 22015
        (21715.0, 21735.0, 21700.0, 21730.0),  # 2: TXF202608 rollover (-300 dividend jump, +15 real move)
        (21730.0, 21750.0, 21720.0, 21740.0),  # 3: TXF202608 (+25 real move from roll open)
    ]
    bars, start_idx = _make_warmup_and_test_bars(signal_ts, specs)
    for i, b in enumerate(bars):
        b.contract = "TXF202607" if i < start_idx + 2 else "TXF202608"
    bars = compute_point_in_time_rollover(bars)
    assert bars[start_idx + 2].is_rollover_bar is True
    assert bars[start_idx + 2].cum_roll_offset == pytest.approx(-300.0)

    engine = BacktestEngine(
        cfg,
        KronosRunner(cfg.model, backend=_ScriptedBackend(signal_map={signal_ts: _bullish_offsets()})),
        SignalEngine(cfg),
        EventCalendar(),
    )
    res = engine.run(bars, BacktestConfig(start_idx=start_idx, contract_type="TMF"))

    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.exit_reason == "ROLLOVER_FORCE_CLOSE"
    assert trade.exit_ts == bars[start_idx + 1].close_ts
    assert trade.entry_price == pytest.approx(22007.0)
    assert trade.exit_price == pytest.approx(22013.0)  # prev_bar.raw_close 22015 - 2.0 slippage

    # Rollover-adjusted Buy & Hold:
    # bar 0: 0; bar 1: +15; bar 2: (21730 - 22000) - (-300) = +30; bar 3: (21740 - 22000) - (-300) = +40
    assert res.benchmark_curve_df["benchmark_pts"].tolist() == pytest.approx(
        [0.0, 15.0, 30.0, 40.0]
    )


def test_pending_entry_is_cancelled_on_rollover_bar() -> None:
    cfg = AppConfig()
    signal_ts = datetime(2026, 7, 6, 9, 45, tzinfo=TAIPEI_TZ)
    specs = [
        (22000.0, 22020.0, 21980.0, 22000.0),  # 0: TXF202607 signal bar
        (22010.0, 22025.0, 21995.0, 22015.0),  # 1: TXF202608 rollover (+10 small roll gap)
        (22015.0, 22030.0, 22005.0, 22020.0),  # 2: TXF202608
    ]
    bars, start_idx = _make_warmup_and_test_bars(signal_ts, specs)
    for i, b in enumerate(bars):
        b.contract = "TXF202607" if i <= start_idx else "TXF202608"
    bars = compute_point_in_time_rollover(bars)
    assert bars[start_idx + 1].is_rollover_bar is True

    engine = BacktestEngine(
        cfg,
        KronosRunner(cfg.model, backend=_ScriptedBackend(signal_map={signal_ts: _bullish_offsets()})),
        SignalEngine(cfg),
        EventCalendar(),
    )
    res = engine.run(bars, BacktestConfig(start_idx=start_idx, contract_type="TMF"))
    assert res.signals[0].direction == "LONG"
    assert len(res.trades) == 0
