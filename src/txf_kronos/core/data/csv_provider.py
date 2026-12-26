from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from txf_kronos.core.data.rollover import compute_point_in_time_rollover
from txf_kronos.core.data.txf_session import (
    bucket_1m_to_txf_1h,
    classify_txf_session,
    parse_taipei_timestamps,
    to_taipei_ts,
)
from txf_kronos.core.data.validator import is_valid_ohlc
from txf_kronos.core.types import Bar

_REQUIRED_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}


class CsvDataProvider:
    """Load TXF 1H or 1m CSV bars with Asia/Taipei normalization and point-in-time rollover."""

    def __init__(
        self,
        csv_path: Path,
        timeframe: Literal["auto", "1H", "1m"] = "auto",
        strict: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.timeframe = timeframe
        self.strict = strict
        self._bars: list[Bar] | None = None

    def _detect_timeframe(self, ts_series: pd.Series) -> Literal["1H", "1m"]:
        if self.timeframe != "auto":
            return self.timeframe
        diffs = ts_series.sort_values().diff().dropna()
        if not diffs.empty and diffs.median() <= pd.Timedelta(minutes=5):
            return "1m"
        return "1H"

    def _load(self) -> list[Bar]:
        df = pd.read_csv(self.csv_path, encoding="utf-8-sig")
        df.columns = [str(col).strip().lower() for col in df.columns]
        missing = _REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        if df.empty:
            return []

        ts_parsed = parse_taipei_timestamps(df["timestamp"])
        tf = self._detect_timeframe(ts_parsed)
        if tf == "1m":
            work = bucket_1m_to_txf_1h(df)
        else:
            work = df.copy()
            work["timestamp"] = ts_parsed
            if self.strict:
                work = work.sort_values("timestamp", kind="mergesort")
                work = work.drop_duplicates(subset=["timestamp"], keep="last")

        has_amount = "amount" in work.columns
        has_contract = "contract" in work.columns
        has_session = "session" in work.columns

        bars: list[Bar] = []
        for row in work.itertuples(index=False):
            close_ts = to_taipei_ts(row.timestamp)
            amount = (
                None
                if not has_amount or pd.isna(row.amount)
                else float(row.amount)
            )
            contract_raw = getattr(row, "contract", None) if has_contract else None
            contract = (
                None
                if contract_raw is None or pd.isna(contract_raw) or not str(contract_raw).strip()
                else str(contract_raw).strip()
            )
            session = (
                str(row.session)
                if has_session
                else classify_txf_session(close_ts)
            )
            bar = Bar(
                close_ts=close_ts,
                raw_open=float(row.open),
                raw_high=float(row.high),
                raw_low=float(row.low),
                raw_close=float(row.close),
                volume=float(row.volume),
                amount=amount,
                contract=contract,
                session=session,
            )
            if self.strict and not is_valid_ohlc(bar):
                raise ValueError(f"Invalid OHLC values at {close_ts.isoformat()}")
            bars.append(bar)

        return compute_point_in_time_rollover(bars)

    def _ensure_loaded(self) -> list[Bar]:
        if self._bars is None:
            self._bars = self._load()
        return self._bars

    def fetch_bars(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> list[Bar]:
        bars = self._ensure_loaded()
        start_tz = to_taipei_ts(start) if start is not None else None
        end_tz = to_taipei_ts(end) if end is not None else None
        return [
            b
            for b in bars
            if (start_tz is None or b.close_ts >= start_tz)
            and (end_tz is None or b.close_ts <= end_tz)
        ]

    def get_latest_closed_bar(self) -> Bar | None:
        bars = self._ensure_loaded()
        return bars[-1] if bars else None
