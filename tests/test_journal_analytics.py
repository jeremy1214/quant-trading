from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from txf_kronos.core.data.rollover import compute_point_in_time_rollover
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.storage.journal_analytics import (
    JournalComparisonSummary,
    backfill_signal_forward_returns,
    compute_journal_comparison,
)
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import (
    BacktestTrade,
    Bar,
    DecisionCard,
    JournalEntry,
)


def _make_trade(
    signal_id: str,
    net_pts: float,
    direction: str = "LONG",
    ts_hour: int = 9,
) -> BacktestTrade:
    entry_ts = datetime(2026, 7, 1, ts_hour, 45, tzinfo=TAIPEI_TZ)
    exit_ts = entry_ts + timedelta(hours=2)
    return BacktestTrade(
        signal_id=signal_id,
        direction=direction,  # type: ignore[arg-type]
        confidence_tier="A",
        session="DAY",
        entry_ts=entry_ts,
        exit_ts=exit_ts,
        entry_price=22000.0,
        exit_price=22000.0 + net_pts,
        gross_pts=net_pts + 6.4,
        cost_pts=6.4,
        net_pts=net_pts,
        net_twd=net_pts * 10.0,
        exit_reason="TAKE_PROFIT" if net_pts > 0 else "STOP_LOSS",
    )


def _make_card(signal_id: str, bar_close_ts: datetime) -> DecisionCard:
    return DecisionCard(
        signal_id=signal_id,
        model_name="Kronos-small",
        bar_close_ts=bar_close_ts,
        direction="LONG",
        status="ACTIVE",
        confidence_tier="A",
        current_price=22000.0,
        expected_return_pts=40.0,
        mean_return_pts=42.0,
        net_expected_pts=33.6,
        win_prob=0.72,
        dispersion_iqr=25.0,
        dispersion_ratio=0.9,
        entry_low=21990.0,
        entry_high=22010.0,
        stop_loss_price=21950.0,
        take_profit_price=22080.0,
        sl_pts=50.0,
        tp_pts=80.0,
        rr_ratio=1.6,
        expiry_minutes=15,
        chase_limit_pts=30.0,
        rejection_reasons=[],
        event_warnings=[],
        sizing=None,
    )


def test_journal_comparison_points_neutral_and_missed_vs_dodged() -> None:
    canonical_trades = [
        _make_trade("sig-1", 76.0, ts_hour=9),
        _make_trade("sig-2", -64.0, ts_hour=10),
        _make_trade("sig-3", 96.0, ts_hour=11),
    ]
    entries = [
        JournalEntry(
            entry_id="jrn-1",
            signal_id="sig-1",
            entry_ts=datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ),
            followed=True,
            direction="LONG",
            contract_type="MXF",
            contracts=1,
            actual_entry_price=22006.0,
            actual_exit_price=22076.0,
            actual_pnl_pts=70.0,
            actual_pnl_twd=3500.0,
            deviation_tag="照表操作",
            notes="Followed with MXF",
        ),
        JournalEntry(
            entry_id="jrn-2",
            signal_id="sig-2",
            entry_ts=datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ),
            followed=False,
            direction="LONG",
            contract_type="MXF",
            contracts=1,
            actual_entry_price=None,
            actual_exit_price=None,
            actual_pnl_pts=None,
            actual_pnl_twd=None,
            deviation_tag="重大事件避險",
            notes="Skipped before CPI",
        ),
    ]

    summary = compute_journal_comparison(canonical_trades, entries, ref_contract="TMF")

    assert isinstance(summary, JournalComparisonSummary)
    assert summary.system_trade_count == 3
    assert summary.system_net_pts == pytest.approx(108.0)
    assert summary.system_win_rate == pytest.approx(2.0 / 3.0)
    assert summary.system_ref_twd == pytest.approx(1080.0)
    assert summary.actual_followed_count == 1
    assert summary.actual_net_pts == pytest.approx(70.0)
    assert summary.actual_win_rate == pytest.approx(1.0)
    assert summary.actual_net_twd == pytest.approx(3500.0)
    assert summary.discretionary_count == 0
    assert summary.dodged_bad_count == 1
    assert summary.dodged_bad_pts == pytest.approx(64.0)
    assert summary.missed_good_count == 1
    assert summary.missed_good_pts == pytest.approx(96.0)
    assert summary.deviation_breakdown == {"照表操作": 1, "重大事件避險": 1}


def test_journal_comparison_discretionary_and_empty_edge_cases() -> None:
    empty = compute_journal_comparison([], [], ref_contract="TXF")
    assert empty == JournalComparisonSummary(
        system_trade_count=0,
        system_net_pts=0.0,
        system_win_rate=0.0,
        system_ref_twd=0.0,
        actual_followed_count=0,
        actual_net_pts=0.0,
        actual_win_rate=0.0,
        actual_net_twd=0.0,
        discretionary_count=0,
        missed_good_count=0,
        missed_good_pts=0.0,
        dodged_bad_count=0,
        dodged_bad_pts=0.0,
        deviation_breakdown={},
    )

    entries = [
        JournalEntry(
            entry_id="jrn-disc-none",
            signal_id=None,  # type: ignore[arg-type]
            entry_ts=datetime(2026, 7, 1, 13, 0, tzinfo=TAIPEI_TZ),
            followed=False,
            direction="SHORT",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=22100.0,
            actual_exit_price=22120.0,
            actual_pnl_pts=-20.0,
            actual_pnl_twd=-200.0,
            deviation_tag="主觀加碼",
            notes="Discretionary short",
        ),
        JournalEntry(
            entry_id="jrn-disc-empty",
            signal_id="",
            entry_ts=datetime(2026, 7, 1, 14, 0, tzinfo=TAIPEI_TZ),
            followed=False,
            direction="LONG",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=22100.0,
            actual_exit_price=22110.0,
            actual_pnl_pts=10.0,
            actual_pnl_twd=100.0,
            deviation_tag="  ",
            notes="Blank tag should not appear in breakdown",
        ),
    ]
    summary = compute_journal_comparison([], entries, ref_contract="MXF")
    assert summary.discretionary_count == 2
    assert summary.actual_followed_count == 0
    assert summary.deviation_breakdown == {"主觀加碼": 1}


def test_backfill_signal_forward_returns_updates_once_and_adjusts_rollover(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "journal.db")
    store.init_schema()

    t0 = datetime(2026, 7, 15, 9, 45, tzinfo=TAIPEI_TZ)
    raw_bars = [
        # Bar 0 (old contract): close 22000
        Bar(t0, 21990.0, 22010.0, 21985.0, 22000.0, 500.0, contract="TXF202607"),
        # Bar 1 (rollover to TXF202608): opens +100 higher at 22100, closes 22115 (+15 move)
        Bar(
            t0 + timedelta(hours=1),
            22100.0,
            22120.0,
            22095.0,
            22115.0,
            600.0,
            contract="TXF202608",
        ),
        # Bar 2 (new contract): closes 22130 (+30 true move from bar 0)
        Bar(
            t0 + timedelta(hours=2),
            22115.0,
            22135.0,
            22110.0,
            22130.0,
            550.0,
            contract="TXF202608",
        ),
        # Bar 3 (new contract): closes 22155 (+40 true move from bar 1)
        Bar(
            t0 + timedelta(hours=3),
            22130.0,
            22160.0,
            22125.0,
            22155.0,
            520.0,
            contract="TXF202608",
        ),
    ]
    bars = compute_point_in_time_rollover(raw_bars)
    assert bars[0].cum_roll_offset == pytest.approx(0.0)
    assert bars[1].cum_roll_offset == pytest.approx(100.0)

    # Save signals at bar 0 (no fwd), bar 1 (pre-populated fwd=999.0 should NOT overwrite),
    # and bar 2 (near end of series for horizon=2 -> idx+2=4 >= len(bars), stays None).
    sig_row_0 = store.save_signal(_make_card("sig-b0", bars[0].close_ts))
    sig_row_1 = store.save_signal(
        _make_card("sig-b1", bars[1].close_ts), fwd_return_pts=999.0
    )
    sig_row_2 = store.save_signal(_make_card("sig-b2", bars[2].close_ts))

    updated_first = backfill_signal_forward_returns(store, bars, horizon=2)
    assert updated_first == 1

    returns = store.get_signal_forward_returns()
    # (22130 - 22000) - (100 - 0) = +30.0 (excludes the +100 rollover gap)
    assert returns[sig_row_0] == pytest.approx(30.0)
    # Already populated signal was not overwritten
    assert returns[sig_row_1] == pytest.approx(999.0)
    # Insufficient future bars remains None
    assert returns[sig_row_2] is None

    # Second run with same bars is idempotent (already updated signal is skipped)
    updated_second = backfill_signal_forward_returns(store, bars, horizon=2)
    assert updated_second == 0


def test_journal_comparison_deduplicates_signal_id_and_excludes_discretionary_followed() -> None:
    canonical_trades = [
        _make_trade("sig-1", 80.0, ts_hour=9),
        _make_trade("sig-2", -40.0, ts_hour=10),
    ]
    # Newest-first ordering matching SQLiteStore.list_journal_entries().
    entries = [
        JournalEntry(
            entry_id="jrn-1-new",
            signal_id="sig-1",
            entry_ts=datetime(2026, 7, 1, 12, 0, tzinfo=TAIPEI_TZ),
            followed=True,
            direction="LONG",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=22000.0,
            actual_exit_price=22075.0,
            actual_pnl_pts=75.0,
            actual_pnl_twd=750.0,
            deviation_tag="照表操作",
            notes="Updated fill",
        ),
        JournalEntry(
            entry_id="jrn-1-old",
            signal_id="sig-1",
            entry_ts=datetime(2026, 7, 1, 10, 0, tzinfo=TAIPEI_TZ),
            followed=True,
            direction="LONG",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=22000.0,
            actual_exit_price=22050.0,
            actual_pnl_pts=50.0,
            actual_pnl_twd=500.0,
            deviation_tag="猶豫漏單",
            notes="Stale duplicate",
        ),
        # Older entry marked followed=True superseded by newer followed=False.
        JournalEntry(
            entry_id="jrn-2-new",
            signal_id="sig-2",
            entry_ts=datetime(2026, 7, 1, 12, 30, tzinfo=TAIPEI_TZ),
            followed=False,
            direction="LONG",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=None,
            actual_exit_price=None,
            actual_pnl_pts=None,
            actual_pnl_twd=None,
            deviation_tag="事件觀望",
            notes="Actually skipped",
        ),
        JournalEntry(
            entry_id="jrn-2-old",
            signal_id="sig-2",
            entry_ts=datetime(2026, 7, 1, 10, 30, tzinfo=TAIPEI_TZ),
            followed=True,
            direction="LONG",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=22000.0,
            actual_exit_price=21960.0,
            actual_pnl_pts=-40.0,
            actual_pnl_twd=-400.0,
            deviation_tag="違規扛單",
            notes="Stale followed entry",
        ),
        # Discretionary trade erroneously flagged followed=True must NOT pollute actual_followed_*.
        JournalEntry(
            entry_id="jrn-disc-flagged",
            signal_id="",
            entry_ts=datetime(2026, 7, 1, 13, 0, tzinfo=TAIPEI_TZ),
            followed=True,
            direction="LONG",
            contract_type="TMF",
            contracts=1,
            actual_entry_price=22000.0,
            actual_exit_price=22200.0,
            actual_pnl_pts=200.0,
            actual_pnl_twd=2000.0,
            deviation_tag="提早平倉",
            notes="Standalone discretionary trade",
        ),
    ]

    summary = compute_journal_comparison(canonical_trades, entries, ref_contract="TMF")
    assert summary.actual_followed_count == 1
    assert summary.actual_net_pts == pytest.approx(75.0)
    assert summary.actual_net_twd == pytest.approx(750.0)
    assert summary.actual_win_rate == pytest.approx(1.0)
    assert summary.discretionary_count == 1
    assert summary.dodged_bad_count == 1
    assert summary.dodged_bad_pts == pytest.approx(40.0)
    assert summary.deviation_breakdown == {"照表操作": 1, "事件觀望": 1, "提早平倉": 1}
