from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from txf_kronos.core.data.txf_session import TAIPEI_TZ, next_txf_1h_close_timestamps
from txf_kronos.core.model.cache import CacheKey, InferenceCache, compute_context_sha256
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import (
    BacktestConfig,
    BacktestMetrics,
    BacktestTrade,
    Bar,
    DecisionCard,
    EventWarning,
    ForecastPaths,
    JournalEntry,
    PositionSizing,
)


def _make_store(tmp_path: Path) -> SQLiteStore:
    db_path = tmp_path / "nested" / "txf_kronos.db"
    store = SQLiteStore(db_path)
    store.init_schema()
    return store


def test_inference_cache_roundtrip_preserves_all_sample_paths(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    cache = InferenceCache(store)

    # Verify WAL mode was enabled on the database file
    with sqlite3.connect(store.db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"

    ctx = pd.DataFrame(
        {
            "timestamp": [
                datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ),
                datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ),
            ],
            "open": [22000.12341, 22010.50004],
            "high": [22030.00001, 22040.99999],
            "low": [21990.25001, 22005.10002],
            "close": [22015.75001, 22035.25003],
            "volume": [1200.0, 1350.0],
            "amount": [np.nan, np.nan],
        }
    )
    # Identical context after 4-decimal rounding with different DataFrame index
    ctx_reindexed = ctx.copy()
    ctx_reindexed.index = [10, 11]
    ctx_reindexed["open"] = [22000.12344, 22010.49998]
    ctx_reindexed["close"] = [22015.75004, 22035.25001]
    assert compute_context_sha256(ctx) == compute_context_sha256(ctx_reindexed)

    # Different column presence (no amount) produces distinct hash
    ctx_no_amt = ctx.drop(columns=["amount"])
    assert compute_context_sha256(ctx_no_amt) != compute_context_sha256(ctx)

    bar_ts = datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ)
    key = CacheKey(
        "Kronos-small",
        "2026-07-01T10:45:00+08:00",
        compute_context_sha256(ctx),
        6,
        30,
        1.0,
        0.9,
        42,
    )
    assert cache.get(key) is None

    rng = np.random.default_rng(42)
    paths = (22000.0 + rng.normal(0.0, 25.0, size=(30, 6, 4))).astype(np.float32)
    future_ts = next_txf_1h_close_timestamps(bar_ts, 6)
    forecast = ForecastPaths(
        model_name="Kronos-small",
        bar_close_ts=bar_ts,
        future_timestamps=future_ts,
        ohlc_paths=paths,
    )

    cache.put(key, forecast)
    hit = cache.get(key)
    assert hit is not None
    assert hit.model_name == "Kronos-small"
    assert hit.bar_close_ts == bar_ts
    assert hit.bar_close_ts.tzinfo == TAIPEI_TZ
    assert len(hit.future_timestamps) == 6
    assert hit.future_timestamps == future_ts
    assert all(ts.tzinfo == TAIPEI_TZ for ts in hit.future_timestamps)
    assert hit.ohlc_paths.dtype == np.float32
    assert hit.ohlc_paths.shape == (30, 6, 4)
    np.testing.assert_array_equal(hit.ohlc_paths, paths)

    # seed=None must also upsert/hit cleanly without SQLite NULL-PK duplicates
    key_none_seed = CacheKey(
        "Kronos-small",
        "2026-07-01T10:45:00+08:00",
        compute_context_sha256(ctx),
        6,
        30,
        1.0,
        0.9,
        None,
    )
    cache.put(key_none_seed, forecast)
    paths_updated = (paths + 10.0).astype(np.float32)
    cache.put(
        key_none_seed,
        ForecastPaths("Kronos-small", bar_ts, future_ts, paths_updated),
    )
    hit_none = cache.get(key_none_seed)
    assert hit_none is not None
    np.testing.assert_array_equal(hit_none.ohlc_paths, paths_updated)


def test_journal_entry_upsert_and_list(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    ts = datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ)

    entry = JournalEntry(
        entry_id="jrn-001",
        signal_id="sig-001",
        entry_ts=ts,
        followed=True,
        direction="LONG",
        contract_type="TMF",
        contracts=2,
        actual_entry_price=22010.0,
        actual_exit_price=22090.0,
        actual_pnl_pts=80.0,
        actual_pnl_twd=1600.0,
        deviation_tag="照表操作",
        notes="Clean entry at close",
    )
    row_id_1 = store.upsert_journal_entry(entry)
    assert isinstance(row_id_1, int)

    loaded = store.list_journal_entries()
    assert len(loaded) == 1
    assert loaded[0] == entry
    assert loaded[0].entry_ts.tzinfo == TAIPEI_TZ

    updated = JournalEntry(
        entry_id="jrn-001",
        signal_id="sig-001",
        entry_ts=ts,
        followed=True,
        direction="LONG",
        contract_type="TMF",
        contracts=2,
        actual_entry_price=22010.0,
        actual_exit_price=22110.0,
        actual_pnl_pts=100.0,
        actual_pnl_twd=2000.0,
        deviation_tag="照表操作",
        notes="Updated exit price",
    )
    row_id_2 = store.upsert_journal_entry(updated)
    assert row_id_2 == row_id_1

    loaded_after = store.list_journal_entries()
    assert len(loaded_after) == 1
    assert loaded_after[0] == updated


def test_bars_signals_and_backtest_runs_roundtrip(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    # 1. Bars upsert & range load
    b1 = Bar(
        close_ts=datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ),
        raw_open=22000.0,
        raw_high=22030.0,
        raw_low=21990.0,
        raw_close=22020.0,
        volume=500.0,
        amount=11000000.0,
        contract="TXF202607",
        cum_roll_offset=0.0,
        is_rollover_bar=False,
        session="DAY",
    )
    b2 = Bar(
        close_ts=datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ),
        raw_open=22020.0,
        raw_high=22050.0,
        raw_low=22010.0,
        raw_close=22040.0,
        volume=620.0,
        amount=None,
        contract="TXF202608",
        cum_roll_offset=-50.0,
        is_rollover_bar=True,
        session="DAY",
    )
    assert store.upsert_bars([b1, b2]) == 2

    # Update b2 via upsert
    b2_upd = Bar(
        close_ts=b2.close_ts,
        raw_open=22020.0,
        raw_high=22055.0,
        raw_low=22010.0,
        raw_close=22045.0,
        volume=630.0,
        amount=None,
        contract="TXF202608",
        cum_roll_offset=-50.0,
        is_rollover_bar=True,
        session="DAY",
    )
    assert store.upsert_bars([b2_upd]) == 1

    all_bars = store.load_bars()
    assert all_bars == [b1, b2_upd]
    assert all_bars[0].close_ts.tzinfo == TAIPEI_TZ
    ranged = store.load_bars(start=b2.close_ts, end=b2.close_ts)
    assert ranged == [b2_upd]

    # 2. Signals save, list, forward returns
    card1 = DecisionCard(
        signal_id="sig-20260701-0945",
        model_name="Kronos-small",
        bar_close_ts=b1.close_ts,
        direction="LONG",
        status="ACTIVE",
        confidence_tier="A",
        current_price=22020.0,
        expected_return_pts=45.0,
        mean_return_pts=48.0,
        net_expected_pts=38.6,
        win_prob=0.73,
        dispersion_iqr=30.0,
        dispersion_ratio=0.95,
        entry_low=22005.0,
        entry_high=22035.0,
        stop_loss_price=21965.0,
        take_profit_price=22100.0,
        sl_pts=55.0,
        tp_pts=80.0,
        rr_ratio=1.45,
        expiry_minutes=15,
        chase_limit_pts=30.0,
        rejection_reasons=[],
        event_warnings=[
            EventWarning(
                event_time=datetime(2026, 7, 1, 12, 30, tzinfo=TAIPEI_TZ),
                title="Taiwan CPI",
                severity="MEDIUM",
                source="events.csv",
            )
        ],
        sizing=PositionSizing(
            contract_type="TMF",
            recommended_contracts=3,
            risk_budget_twd=3000.0,
            per_contract_risk_twd=574.0,
            warning=None,
        ),
    )
    card2 = DecisionCard(
        signal_id="sig-20260701-1045",
        model_name="Kronos-small",
        bar_close_ts=b2.close_ts,
        direction="FLAT",
        status="MUTED",
        confidence_tier="NONE",
        current_price=22045.0,
        expected_return_pts=10.0,
        mean_return_pts=12.0,
        net_expected_pts=3.6,
        win_prob=0.53,
        dispersion_iqr=65.0,
        dispersion_ratio=2.1,
        entry_low=22030.0,
        entry_high=22060.0,
        stop_loss_price=22000.0,
        take_profit_price=22090.0,
        sl_pts=45.0,
        tp_pts=45.0,
        rr_ratio=1.0,
        expiry_minutes=15,
        chase_limit_pts=30.0,
        rejection_reasons=["Net expected points below minimum", "Dispersion ratio too high"],
        event_warnings=[],
        sizing=None,
    )
    sig_id_1 = store.save_signal(card1)
    sig_id_2 = store.save_signal(card2, fwd_return_pts=-5.5)
    assert isinstance(sig_id_1, int) and isinstance(sig_id_2, int)
    assert sig_id_1 != sig_id_2

    listed_all = store.list_signals()
    assert listed_all == [card2, card1]
    assert listed_all[1].event_warnings[0].event_time.tzinfo == TAIPEI_TZ
    assert store.list_signals(limit=1) == [card2]

    store.update_signal_forward_return(sig_id_1, 42.5)
    assert store.get_signal_forward_returns() == {sig_id_1: 42.5, sig_id_2: -5.5}

    # 3. Backtest runs & trades
    bt_cfg = BacktestConfig(
        start_idx=512,
        end_idx=600,
        contract_type="TMF",
        awake_only_entry=True,
        allow_reverse_exit=False,
        slippage_pts=2.0,
    )
    bt_metrics = BacktestMetrics(
        trade_count=1,
        net_pts=40.0,
        net_twd=400.0,
        win_rate=1.0,
        avg_win_pts=40.0,
        avg_loss_pts=0.0,
        profit_factor=float("inf"),
        expectancy_pts=40.0,
        max_drawdown_pts=0.0,
        max_drawdown_pct=0.0,
        sharpe_ratio=2.5,
        by_confidence={"A": {"trades": 1, "net_pts": 40.0}},
        by_session={"DAY": {"trades": 1, "net_pts": 40.0}},
    )
    bt_trade = BacktestTrade(
        signal_id="sig-20260701-0945",
        direction="LONG",
        confidence_tier="A",
        session="DAY",
        entry_ts=datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ),
        exit_ts=datetime(2026, 7, 1, 11, 45, tzinfo=TAIPEI_TZ),
        entry_price=22020.0,
        exit_price=22066.4,
        gross_pts=46.4,
        cost_pts=6.4,
        net_pts=40.0,
        net_twd=400.0,
        exit_reason="TP_HIT",
    )
    run_id = store.save_backtest_run(
        bt_cfg,
        bt_metrics,
        [bt_trade],
        model_name="Kronos-small",
        oos_leakage_warning=True,
    )
    assert isinstance(run_id, int)

    runs = store.list_backtest_runs()
    assert len(runs) == 1
    assert runs[0]["id"] == run_id
    assert runs[0]["model_name"] == "Kronos-small"
    assert runs[0]["oos_leakage_warning"] is True
    assert runs[0]["config"] == bt_cfg
    assert runs[0]["metrics"] == bt_metrics
    assert runs[0]["created_at"].tzinfo == TAIPEI_TZ

    trades = store.load_backtest_trades(run_id)
    assert trades == [bt_trade]
    assert trades[0].entry_ts.tzinfo == TAIPEI_TZ
    assert trades[0].exit_ts.tzinfo == TAIPEI_TZ

    # 4. Events save & load
    events = [
        {
            "event_time_taipei": "2026-01-29 03:00",
            "title": "FOMC Rate Decision",
            "severity": "HIGH",
            "window_before_hours": 2,
            "window_after_hours": 2,
        }
    ]
    store.save_events(events)
    assert store.load_events() == events
