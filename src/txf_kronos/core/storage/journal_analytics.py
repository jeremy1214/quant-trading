from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import (
    CONTRACT_MULTIPLIERS,
    BacktestTrade,
    Bar,
    ContractType,
    JournalEntry,
)


@dataclass(slots=True)
class JournalComparisonSummary:
    system_trade_count: int
    system_net_pts: float
    system_win_rate: float
    system_ref_twd: float
    actual_followed_count: int
    actual_net_pts: float
    actual_win_rate: float
    actual_net_twd: float
    discretionary_count: int
    missed_good_count: int
    missed_good_pts: float
    dodged_bad_count: int
    dodged_bad_pts: float
    deviation_breakdown: dict[str, int]


def compute_journal_comparison(
    canonical_trades: list[BacktestTrade],
    entries: list[JournalEntry],
    ref_contract: ContractType = "TMF",
) -> JournalComparisonSummary:
    """Compare user journal execution against canonical single-position system trades."""
    if ref_contract not in CONTRACT_MULTIPLIERS:
        raise ValueError(f"Unknown ref_contract: {ref_contract!r}")

    system_trade_count = len(canonical_trades)
    system_net_pts = float(sum(t.net_pts for t in canonical_trades))
    system_win_rate = (
        float(sum(1 for t in canonical_trades if t.net_pts > 0) / system_trade_count)
        if system_trade_count
        else 0.0
    )
    system_ref_twd = float(system_net_pts * CONTRACT_MULTIPLIERS[ref_contract])

    latest_by_sig: dict[str, JournalEntry] = {}
    discretionary_entries: list[JournalEntry] = []
    for entry in entries:
        sid = (entry.signal_id or "").strip()
        if not sid:
            discretionary_entries.append(entry)
            continue
        prev = latest_by_sig.get(sid)
        if prev is None or to_taipei_ts(entry.entry_ts) > to_taipei_ts(prev.entry_ts):
            latest_by_sig[sid] = entry

    followed_entries = [e for e in latest_by_sig.values() if e.followed]
    actual_followed_count = len(followed_entries)
    closed_pts = [
        float(e.actual_pnl_pts)
        for e in followed_entries
        if e.actual_pnl_pts is not None
    ]
    actual_net_pts = float(sum(closed_pts))
    actual_win_rate = (
        float(sum(1 for p in closed_pts if p > 0) / len(closed_pts))
        if closed_pts
        else 0.0
    )
    actual_net_twd = float(
        sum(
            float(e.actual_pnl_twd)
            for e in followed_entries
            if e.actual_pnl_twd is not None
        )
    )

    discretionary_count = len(discretionary_entries)
    deviation_breakdown: dict[str, int] = {}
    for entry in (*latest_by_sig.values(), *discretionary_entries):
        tag = entry.deviation_tag.strip() if entry.deviation_tag else ""
        if tag:
            deviation_breakdown[tag] = deviation_breakdown.get(tag, 0) + 1

    followed_signal_ids = {e.signal_id.strip() for e in followed_entries}
    missed_good_count = 0
    missed_good_pts = 0.0
    dodged_bad_count = 0
    dodged_bad_pts = 0.0

    for trade in canonical_trades:
        if trade.signal_id in followed_signal_ids:
            continue
        if trade.net_pts > 0:
            missed_good_count += 1
            missed_good_pts += float(trade.net_pts)
        elif trade.net_pts < 0:
            dodged_bad_count += 1
            dodged_bad_pts += abs(float(trade.net_pts))

    return JournalComparisonSummary(
        system_trade_count=system_trade_count,
        system_net_pts=system_net_pts,
        system_win_rate=system_win_rate,
        system_ref_twd=system_ref_twd,
        actual_followed_count=actual_followed_count,
        actual_net_pts=actual_net_pts,
        actual_win_rate=actual_win_rate,
        actual_net_twd=actual_net_twd,
        discretionary_count=discretionary_count,
        missed_good_count=missed_good_count,
        missed_good_pts=float(missed_good_pts),
        dodged_bad_count=dodged_bad_count,
        dodged_bad_pts=float(dodged_bad_pts),
        deviation_breakdown=deviation_breakdown,
    )


def backfill_signal_forward_returns(
    store: SQLiteStore, bars: list[Bar], horizon: int
) -> int:
    """Populate missing H-bar rollover-adjusted forward returns for stored signals."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not bars:
        return 0

    ts_to_idx = {to_taipei_ts(bar.close_ts): idx for idx, bar in enumerate(bars)}
    with store._session() as conn:
        rows = conn.execute(
            "SELECT id, bar_close_ts FROM signals WHERE fwd_return_pts IS NULL ORDER BY id ASC"
        ).fetchall()

    updated = 0
    for row in rows:
        bar_ts = to_taipei_ts(datetime.fromisoformat(row["bar_close_ts"]))
        idx = ts_to_idx.get(bar_ts)
        if idx is None or idx + horizon >= len(bars):
            continue
        future_bar = bars[idx + horizon]
        entry_bar = bars[idx]
        # Subtract rollover offset delta so contract switches do not distort forward return.
        fwd_pts = (float(future_bar.raw_close) - float(entry_bar.raw_close)) - (
            float(future_bar.cum_roll_offset) - float(entry_bar.cum_roll_offset)
        )
        store.update_signal_forward_return(int(row["id"]), fwd_pts)
        updated += 1
    return updated
