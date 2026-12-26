from __future__ import annotations

import math
from datetime import datetime

from txf_kronos.core.data.txf_session import iter_txf_1h_closes, to_taipei_ts
from txf_kronos.core.types import Bar, DataQualityReport


def is_valid_ohlc(bar: Bar) -> bool:
    vals = (bar.raw_open, bar.raw_high, bar.raw_low, bar.raw_close)
    if not all(math.isfinite(v) for v in vals):
        return False
    if bar.raw_high < bar.raw_low:
        return False
    if bar.raw_low > min(bar.raw_open, bar.raw_close):
        return False
    if bar.raw_high < max(bar.raw_open, bar.raw_close):
        return False
    return True


def validate_bars(
    bars: list[Bar], spike_threshold_pct: float = 0.05
) -> DataQualityReport:
    """Inspect loaded TXF 1H bars for duplicates, OHLC errors, missing slots, rollovers, and spikes."""
    if not bars:
        return DataQualityReport(
            total_bars=0,
            start_ts=None,
            end_ts=None,
            duplicate_timestamps=[],
            invalid_ohlc_count=0,
            missing_bar_count=0,
            rollover_count=0,
            spike_bar_timestamps=[],
        )

    timestamps = [to_taipei_ts(b.close_ts) for b in bars]
    start_ts = min(timestamps)
    end_ts = max(timestamps)

    seen: set[datetime] = set()
    duplicate_timestamps: list[datetime] = []
    for ts in timestamps:
        if ts in seen:
            duplicate_timestamps.append(ts)
        else:
            seen.add(ts)

    invalid_ohlc_count = sum(0 if is_valid_ohlc(b) else 1 for b in bars)

    expected = set(iter_txf_1h_closes(start_ts, end_ts))
    missing_bar_count = len(expected - seen)

    rollover_count = sum(1 for b in bars if b.is_rollover_bar)

    spike_bar_timestamps: list[datetime] = []
    for i in range(1, len(bars)):
        if bars[i].is_rollover_bar:
            continue
        prev_close = bars[i - 1].raw_close
        curr_close = bars[i].raw_close
        if (
            math.isfinite(prev_close)
            and math.isfinite(curr_close)
            and prev_close > 0
            and abs(curr_close - prev_close) / prev_close >= spike_threshold_pct
        ):
            spike_bar_timestamps.append(timestamps[i])

    return DataQualityReport(
        total_bars=len(bars),
        start_ts=start_ts,
        end_ts=end_ts,
        duplicate_timestamps=duplicate_timestamps,
        invalid_ohlc_count=invalid_ohlc_count,
        missing_bar_count=missing_bar_count,
        rollover_count=rollover_count,
        spike_bar_timestamps=spike_bar_timestamps,
    )
