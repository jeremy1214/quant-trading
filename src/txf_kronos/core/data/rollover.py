from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from txf_kronos.core.types import Bar


def compute_point_in_time_rollover(bars: list[Bar]) -> list[Bar]:
    """Compute cumulative point-in-time rollover offsets without mutating raw OHLC prices."""
    if not bars:
        return []

    out: list[Bar] = []
    cum_offset = 0.0
    for i, bar in enumerate(bars):
        is_roll = False
        if i > 0:
            prev_contract = (bars[i - 1].contract or "").strip()
            curr_contract = (bar.contract or "").strip()
            if prev_contract and curr_contract and curr_contract != prev_contract:
                cum_offset += bar.raw_open - bars[i - 1].raw_close
                is_roll = True
        out.append(
            replace(
                bar,
                cum_roll_offset=cum_offset,
                is_rollover_bar=is_roll,
            )
        )
    return out


def build_local_context_window(
    bars: list[Bar], end_idx: int, max_len: int
) -> pd.DataFrame:
    """Build locally backward-adjusted OHLCV(+amount) context anchored at bars[end_idx]."""
    if not bars or not (0 <= end_idx < len(bars)):
        raise IndexError(f"end_idx {end_idx} out of range for {len(bars)} bars")
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")

    start_idx = max(0, end_idx - max_len + 1)
    window = bars[start_idx : end_idx + 1]
    end_offset = bars[end_idx].cum_roll_offset

    rows = []
    for bar in window:
        adj = end_offset - bar.cum_roll_offset
        rows.append(
            {
                "timestamp": bar.close_ts,
                "open": float(bar.raw_open + adj),
                "high": float(bar.raw_high + adj),
                "low": float(bar.raw_low + adj),
                "close": float(bar.raw_close + adj),
                "volume": float(bar.volume),
                "amount": np.nan if bar.amount is None else float(bar.amount),
            }
        )
    df = pd.DataFrame(
        rows,
        columns=["timestamp", "open", "high", "low", "close", "volume", "amount"],
    )
    df["amount"] = df["amount"].astype(float)
    return df
