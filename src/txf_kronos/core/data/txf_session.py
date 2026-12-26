from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd

TAIPEI_TZ = ZoneInfo("Asia/Taipei")

_DAY_CLOSE_SLOTS: tuple[tuple[int, int], ...] = (
    (9, 45),
    (10, 45),
    (11, 45),
    (12, 45),
    (13, 45),
)
_NIGHT_EVENING_CLOSE_SLOTS: tuple[tuple[int, int], ...] = tuple(
    (h, 0) for h in range(16, 24)
)
_NIGHT_MORNING_CLOSE_SLOTS: tuple[tuple[int, int], ...] = tuple(
    (h, 0) for h in range(0, 6)
)


def to_taipei_ts(ts: datetime) -> datetime:
    """Localize naive timestamps directly to Asia/Taipei; convert tz-aware timestamps."""
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    if ts.tzinfo is None:
        return ts.replace(tzinfo=TAIPEI_TZ)
    return ts.astimezone(TAIPEI_TZ)


def parse_taipei_timestamps(series: pd.Series) -> pd.Series:
    """Parse a pandas Series of timestamps into Asia/Taipei-localized datetimes."""
    if series.empty:
        return pd.Series([], dtype="datetime64[ns, Asia/Taipei]")
    try:
        parsed = pd.to_datetime(series)
        if parsed.dt.tz is None:
            return parsed.dt.tz_localize(TAIPEI_TZ)
        return parsed.dt.tz_convert(TAIPEI_TZ)
    except (TypeError, ValueError):
        normalized = [to_taipei_ts(pd.Timestamp(val).to_pydatetime()) for val in series]
        return pd.Series(pd.DatetimeIndex(normalized).tz_convert(TAIPEI_TZ), index=series.index)


def classify_txf_session(ts: datetime) -> Literal["DAY", "NIGHT"]:
    """Classify an Asia/Taipei timestamp into DAY (08:45-13:45) or NIGHT."""
    t = to_taipei_ts(ts).time()
    return "DAY" if time(8, 45) <= t <= time(13, 45) else "NIGHT"


def is_session_close_bar(ts: datetime) -> bool:
    """Return True when the Asia/Taipei close timestamp ends a DAY (13:45) or NIGHT (05:00) session."""
    t = to_taipei_ts(ts)
    return (t.hour, t.minute) in ((13, 45), (5, 0))


def _valid_closes_for_date(d: date) -> list[datetime]:
    wd = d.weekday()  # Mon=0 .. Sun=6
    slots: list[tuple[int, int]] = []
    if wd in (1, 2, 3, 4, 5):  # Tue-Sat 00:00..05:00 from prior night session
        slots.extend(_NIGHT_MORNING_CLOSE_SLOTS)
    if wd in (0, 1, 2, 3, 4):  # Mon-Fri day & evening sessions
        slots.extend(_DAY_CLOSE_SLOTS)
        slots.extend(_NIGHT_EVENING_CLOSE_SLOTS)
    return [datetime(d.year, d.month, d.day, h, m, tzinfo=TAIPEI_TZ) for h, m in slots]


def next_txf_1h_close_timestamps(last_close_ts: datetime, count: int) -> list[datetime]:
    """Return the next `count` valid TXF 1H close timestamps skipping breaks and weekends."""
    if count <= 0:
        return []
    cur = to_taipei_ts(last_close_ts)
    out: list[datetime] = []
    d = cur.date()
    while len(out) < count:
        for slot in _valid_closes_for_date(d):
            if slot > cur:
                out.append(slot)
                cur = slot
                if len(out) == count:
                    break
        d += timedelta(days=1)
    return out


def iter_txf_1h_closes(start_ts: datetime, end_ts: datetime) -> list[datetime]:
    """Return all valid TXF 1H close timestamps in [start_ts, end_ts] inclusive."""
    start = to_taipei_ts(start_ts)
    end = to_taipei_ts(end_ts)
    if end < start:
        return []
    out: list[datetime] = []
    d = start.date()
    end_d = end.date()
    while d <= end_d:
        for slot in _valid_closes_for_date(d):
            if start <= slot <= end:
                out.append(slot)
        d += timedelta(days=1)
    return out


def _map_1m_to_1h_bucket(ts: pd.Timestamp) -> tuple[datetime, Literal["DAY", "NIGHT"]] | None:
    dt = to_taipei_ts(ts.to_pydatetime())
    hm = dt.hour * 60 + dt.minute
    if 525 <= hm < 825:  # 08:45 <= t < 13:45
        bucket_idx = (hm - 525) // 60
        close_ts = dt.replace(hour=8, minute=45, second=0, microsecond=0) + timedelta(
            hours=bucket_idx + 1
        )
        return close_ts, "DAY"
    if hm >= 900 or hm < 300:  # 15:00 <= t <= 23:59 or 00:00 <= t < 05:00
        close_ts = dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        return close_ts, "NIGHT"
    return None


def bucket_1m_to_txf_1h(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-minute TXF bars into TXF 1H close-timestamp buckets in Asia/Taipei."""
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for 1m bucketing: {sorted(missing)}")

    extra_cols = [c for c in ("amount", "contract") if c in df.columns]
    out_cols = ["timestamp", "open", "high", "low", "close", "volume", *extra_cols, "session"]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    work = df.copy()
    work["_ts"] = parse_taipei_timestamps(work["timestamp"])
    work = work.sort_values("_ts", kind="mergesort")

    mapped = [_map_1m_to_1h_bucket(ts) for ts in work["_ts"]]
    valid_mask = [m is not None for m in mapped]
    work = work.loc[valid_mask].copy()
    if work.empty:
        return pd.DataFrame(columns=out_cols)

    valid_mapped = [m for m in mapped if m is not None]
    work["timestamp"] = pd.DatetimeIndex([m[0] for m in valid_mapped]).tz_convert(TAIPEI_TZ)
    work["session"] = [m[1] for m in valid_mapped]

    agg_spec: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "amount" in work.columns:
        agg_spec["amount"] = "sum"
    if "contract" in work.columns:
        agg_spec["contract"] = "last"
    agg_spec["session"] = "first"

    grouped = work.groupby("timestamp", sort=True, as_index=False).agg(agg_spec)
    return grouped[out_cols]
