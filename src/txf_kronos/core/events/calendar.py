from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
from pathlib import Path

from txf_kronos.core.data.txf_session import TAIPEI_TZ, to_taipei_ts
from txf_kronos.core.types import EventWarning


def third_wednesday_of_month(year: int, month: int) -> date:
    """Return the 3rd Wednesday of the given year and month."""
    first = date(year, month, 1)
    offset = (2 - first.weekday()) % 7  # Wednesday == 2
    return first + timedelta(days=offset + 14)


def settlement_close_ts(year: int, month: int) -> datetime:
    """Return TXF monthly settlement close timestamp (3rd Wednesday 13:30 Asia/Taipei)."""
    d = third_wednesday_of_month(year, month)
    return datetime(d.year, d.month, d.day, 13, 30, tzinfo=TAIPEI_TZ)


def _months_in_range(start_date: date, end_date: date) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return months


def _parse_event(raw: dict) -> dict:
    raw_ts = raw.get("event_time") if raw.get("event_time") is not None else raw.get("event_time_taipei")
    if isinstance(raw_ts, str):
        parsed_ts = datetime.fromisoformat(raw_ts.strip())
    elif isinstance(raw_ts, datetime):
        parsed_ts = raw_ts
    else:
        raise ValueError(f"Unsupported event timestamp: {raw_ts!r}")

    return {
        "event_time": to_taipei_ts(parsed_ts),
        "title": str(raw["title"]).strip(),
        "severity": str(raw.get("severity") or "MEDIUM").strip(),
        "window_before_hours": float(raw.get("window_before_hours") or 0),
        "window_after_hours": float(raw.get("window_after_hours") or 0),
    }


class EventCalendar:
    """Calendar combining TXF monthly settlement days and custom macro event windows."""

    def __init__(self, custom_events: list[dict] | None = None) -> None:
        self.custom_events: list[dict] = [_parse_event(ev) for ev in (custom_events or [])]

    @classmethod
    def from_csv(cls, path: Path) -> EventCalendar:
        csv_path = Path(path)
        if not csv_path.exists():
            return cls([])
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return cls([])
            rows = [
                row
                for row in reader
                if (row.get("event_time_taipei") or "").strip() and (row.get("title") or "").strip()
            ]
        return cls(rows)

    def warnings_for_window(self, start_ts: datetime, end_ts: datetime) -> list[EventWarning]:
        start = to_taipei_ts(start_ts)
        end = to_taipei_ts(end_ts)
        if end < start:
            return []

        warnings: list[EventWarning] = []
        for year, month in _months_in_range(start.date(), end.date()):
            close_ts = settlement_close_ts(year, month)
            day_open = close_ts.replace(hour=8, minute=45)
            close_window_start = close_ts.replace(hour=12, minute=45)
            if start <= close_ts and day_open <= end:
                overlaps_close = start <= close_ts and close_window_start <= end
                title = (
                    "台指期月結算日 (12:45–13:30 結算價波動)"
                    if overlaps_close
                    else "台指期月結算日"
                )
                warnings.append(
                    EventWarning(
                        event_time=close_ts,
                        title=title,
                        severity="HIGH",
                        source="SETTLEMENT",
                    )
                )

        for ev in self.custom_events:
            ev_ts: datetime = ev["event_time"]
            win_start = ev_ts - timedelta(hours=ev["window_before_hours"])
            win_end = ev_ts + timedelta(hours=ev["window_after_hours"])
            if start <= win_end and win_start <= end:
                warnings.append(
                    EventWarning(
                        event_time=ev_ts,
                        title=ev["title"],
                        severity=ev["severity"],
                        source="CUSTOM",
                    )
                )

        warnings.sort(key=lambda w: w.event_time)
        return warnings

    def crosses_monthly_settlement(self, start_ts: datetime, end_ts: datetime) -> bool:
        start = to_taipei_ts(start_ts)
        end = to_taipei_ts(end_ts)
        if end < start:
            return False
        return any(
            start <= settlement_close_ts(year, month) <= end
            for year, month in _months_in_range(start.date(), end.date())
        )
