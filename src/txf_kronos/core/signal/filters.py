from __future__ import annotations

from dataclasses import replace
from datetime import datetime, time
from typing import Protocol, Sequence, runtime_checkable

from txf_kronos.core.data.txf_session import is_session_close_bar, to_taipei_ts
from txf_kronos.core.types import Bar, DecisionCard, SignalStatus


@runtime_checkable
class SignalFilter(Protocol):
    """Post-evaluation filter that transforms or annotates a DecisionCard."""

    def apply(self, card: DecisionCard, bars: list[Bar], end_idx: int) -> DecisionCard: ...


def _parse_hhmm(raw: str) -> time:
    hh, mm = raw.strip().split(":", 1)
    return time(int(hh), int(mm))


def is_in_awake_window(
    ts: datetime,
    awake_windows: Sequence[tuple[str, str] | Sequence[str]],
) -> bool:
    """Return True when `ts` (converted to Asia/Taipei) falls inside any awake window."""
    t = to_taipei_ts(ts).time()
    for window in awake_windows:
        if len(window) != 2:
            raise ValueError(f"Awake window must have 2 elements, got {window!r}")
        start_t = _parse_hhmm(window[0])
        end_t = _parse_hhmm(window[1])
        if start_t <= end_t:
            if start_t <= t <= end_t:
                return True
        elif t >= start_t or t <= end_t:
            return True
    return False


class AwakeWindowMarker:
    """Marks signal status as SESSION_CLOSE_INFO_ONLY, ACTIVE, or MUTED."""

    def __init__(self, awake_windows: Sequence[tuple[str, str] | Sequence[str]]) -> None:
        self.awake_windows = [tuple(w) for w in awake_windows]

    def apply(self, card: DecisionCard, bars: list[Bar], end_idx: int) -> DecisionCard:
        ts = bars[end_idx].close_ts
        status: SignalStatus
        if is_session_close_bar(ts):
            status = "SESSION_CLOSE_INFO_ONLY"
        elif is_in_awake_window(ts, self.awake_windows):
            status = "ACTIVE"
        else:
            status = "MUTED"
        return replace(card, status=status)
