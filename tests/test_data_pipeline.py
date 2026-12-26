from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from txf_kronos.core.data.csv_provider import CsvDataProvider
from txf_kronos.core.data.provider import DataProvider
from txf_kronos.core.data.rollover import (
    build_local_context_window,
    compute_point_in_time_rollover,
)
from txf_kronos.core.data.txf_session import (
    TAIPEI_TZ,
    bucket_1m_to_txf_1h,
    classify_txf_session,
    is_session_close_bar,
    next_txf_1h_close_timestamps,
)
from txf_kronos.core.data.validator import validate_bars
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import Bar


def test_1m_naive_timestamps_and_midnight_crossing_bucket_to_exact_txf_1h() -> None:
    rows = [
        {"timestamp": "2026-07-01 08:45:00", "open": 22000, "high": 22020, "low": 21990, "close": 22010, "volume": 100},
        {"timestamp": "2026-07-01 09:44:00", "open": 22010, "high": 22050, "low": 22005, "close": 22040, "volume": 150},
        {"timestamp": "2026-07-01 23:10:00", "open": 22100, "high": 22110, "low": 22090, "close": 22105, "volume": 80},
        {"timestamp": "2026-07-02 00:15:00", "open": 22105, "high": 22130, "low": 22100, "close": 22120, "volume": 90},
    ]
    df = pd.DataFrame(rows)
    out = bucket_1m_to_txf_1h(df)
    ts_list = [ts.strftime("%Y-%m-%d %H:%M") for ts in out["timestamp"]]
    assert ts_list == ["2026-07-01 09:45", "2026-07-02 00:00", "2026-07-02 01:00"]
    assert out.iloc[0]["close"] == 22040 and out.iloc[0]["volume"] == 250
    assert out["timestamp"].iloc[0].tzinfo == TAIPEI_TZ
    assert out["session"].tolist() == ["DAY", "NIGHT", "NIGHT"]


def test_session_close_bar_detection() -> None:
    assert is_session_close_bar(datetime(2026, 7, 1, 13, 45, tzinfo=TAIPEI_TZ)) is True
    assert is_session_close_bar(datetime(2026, 7, 2, 5, 0, tzinfo=TAIPEI_TZ)) is True
    assert is_session_close_bar(datetime(2026, 7, 1, 12, 45, tzinfo=TAIPEI_TZ)) is False
    assert classify_txf_session(datetime(2026, 7, 1, 13, 45, tzinfo=TAIPEI_TZ)) == "DAY"
    assert classify_txf_session(datetime(2026, 7, 2, 0, 0, tzinfo=TAIPEI_TZ)) == "NIGHT"


def test_point_in_time_rollover_is_invariant_to_future_month_append(tmp_path: Path) -> None:
    base_rows = [
        {"timestamp": "2026-06-16 12:45:00", "open": 22000, "high": 22020, "low": 21980, "close": 22000, "volume": 500, "contract": "TXF202606"},
        {"timestamp": "2026-06-16 13:45:00", "open": 22000, "high": 22030, "low": 21990, "close": 22010, "volume": 600, "contract": "TXF202606"},
        {"timestamp": "2026-06-16 16:00:00", "open": 21710, "high": 21730, "low": 21700, "close": 21720, "volume": 400, "contract": "TXF202607"},
    ]
    p1 = tmp_path / "m1.csv"
    pd.DataFrame(base_rows).to_csv(p1, index=False)
    provider1 = CsvDataProvider(p1, timeframe="1H")
    assert isinstance(provider1, DataProvider)
    bars_before = provider1.fetch_bars()
    ctx_before = build_local_context_window(bars_before, end_idx=2, max_len=10)

    extended = base_rows + [
        {"timestamp": "2026-07-14 13:45:00", "open": 21800, "high": 21820, "low": 21790, "close": 21810, "volume": 500, "contract": "TXF202607"},
        {"timestamp": "2026-07-14 16:00:00", "open": 21560, "high": 21580, "low": 21550, "close": 21570, "volume": 450, "contract": "TXF202608"},
    ]
    p2 = tmp_path / "m2.csv"
    pd.DataFrame(extended).to_csv(p2, index=False)
    bars_after = CsvDataProvider(p2, timeframe="1H").fetch_bars()
    ctx_after = build_local_context_window(bars_after, end_idx=2, max_len=10)

    assert list(ctx_before.columns) == ["timestamp", "open", "high", "low", "close", "volume", "amount"]
    assert pd.api.types.is_float_dtype(ctx_before["amount"])
    assert ctx_before["amount"].isna().all()
    assert ctx_before["close"].tolist() == pytest.approx([21700.0, 21710.0, 21720.0])
    assert ctx_after["close"].tolist() == pytest.approx(ctx_before["close"].tolist())
    assert bars_after[2].raw_close == 21720.0
    assert bars_after[2].is_rollover_bar is True
    assert bars_after[4].is_rollover_bar is True


def test_validator_flags_ohlc_violation_and_duplicates(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    pd.DataFrame([
        {"timestamp": "2026-07-01 09:45:00", "open": 22000, "high": 21950, "low": 21990, "close": 22010, "volume": 10},
        {"timestamp": "2026-07-01 09:45:00", "open": 22000, "high": 22020, "low": 21990, "close": 22010, "volume": 10},
    ]).to_csv(bad, index=False)
    bars = CsvDataProvider(bad, timeframe="1H", strict=False).fetch_bars()
    report = validate_bars(bars)
    assert len(report.duplicate_timestamps) == 1
    assert report.invalid_ohlc_count == 1


def test_next_txf_1h_close_timestamps_skips_breaks_and_weekends() -> None:
    # Wednesday 11:45 -> 12:45, 13:45, 16:00, 17:00
    wed_1145 = datetime(2026, 7, 1, 11, 45, tzinfo=TAIPEI_TZ)
    res_day = next_txf_1h_close_timestamps(wed_1145, 4)
    assert [ts.strftime("%Y-%m-%d %H:%M") for ts in res_day] == [
        "2026-07-01 12:45",
        "2026-07-01 13:45",
        "2026-07-01 16:00",
        "2026-07-01 17:00",
    ]

    # Saturday 03:00 -> Sat 04:00, Sat 05:00, Mon 09:45, Mon 10:45
    sat_0300 = datetime(2026, 7, 4, 3, 0, tzinfo=TAIPEI_TZ)
    res_wknd = next_txf_1h_close_timestamps(sat_0300, 4)
    assert [ts.strftime("%a %H:%M") for ts in res_wknd] == [
        "Sat 04:00",
        "Sat 05:00",
        "Mon 09:45",
        "Mon 10:45",
    ]

    # Non-standard anchor 15:00 -> starts from 16:00
    wed_1500 = datetime(2026, 7, 1, 15, 0, tzinfo=TAIPEI_TZ)
    res_anchor = next_txf_1h_close_timestamps(wed_1500, 2)
    assert [ts.strftime("%H:%M") for ts in res_anchor] == ["16:00", "17:00"]


def test_csv_provider_auto_1m_and_strict_mode_and_validator_missing_spike(tmp_path: Path) -> None:
    p_1m = tmp_path / "auto_1m.csv"
    pd.DataFrame([
        {"timestamp": "2026-07-01 08:45:00", "open": 22000, "high": 22010, "low": 21995, "close": 22005, "volume": 50, "amount": 1000.0},
        {"timestamp": "2026-07-01 08:46:00", "open": 22005, "high": 22020, "low": 22000, "close": 22015, "volume": 60, "amount": 1200.0},
    ]).to_csv(p_1m, index=False)
    prov = CsvDataProvider(p_1m, timeframe="auto")
    bars = prov.fetch_bars()
    assert len(bars) == 1
    assert bars[0].close_ts == datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ)
    assert bars[0].amount == 2200.0
    assert prov.get_latest_closed_bar() == bars[0]

    # Strict=True rejects invalid OHLC
    bad = tmp_path / "bad_strict.csv"
    pd.DataFrame([
        {"timestamp": "2026-07-01 09:45:00", "open": 22000, "high": 21950, "low": 21990, "close": 22010, "volume": 10},
    ]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="OHLC"):
        CsvDataProvider(bad, timeframe="1H", strict=True).fetch_bars()

    # Validator missing bars & spike check
    b0 = Bar(datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ), 22000, 22010, 21990, 22000, 100)
    b2 = Bar(datetime(2026, 7, 1, 11, 45, tzinfo=TAIPEI_TZ), 23200, 23210, 23190, 23200, 100)
    rep = validate_bars([b0, b2], spike_threshold_pct=0.05)
    assert rep.missing_bar_count == 1  # 10:45 missing
    assert rep.spike_bar_timestamps == [datetime(2026, 7, 1, 11, 45, tzinfo=TAIPEI_TZ)]


def test_csv_provider_reads_utf8_bom(tmp_path: Path) -> None:
    bom_csv = tmp_path / "bom_txf.csv"
    content = (
        "timestamp,open,high,low,close,volume\n"
        "2026-07-01 09:45:00,22000,22030,21990,22020,120\n"
    )
    bom_csv.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

    bars = CsvDataProvider(bom_csv, timeframe="1H").fetch_bars()
    assert len(bars) == 1
    assert bars[0].raw_close == pytest.approx(22020.0)


def test_incremental_csv_import_recomputes_boundary_rollover_offset(
    tmp_path: Path,
) -> None:
    m1 = tmp_path / "june.csv"
    m2 = tmp_path / "july.csv"
    pd.DataFrame([
        {"timestamp": "2026-06-16 12:45:00", "open": 22000, "high": 22020, "low": 21980, "close": 22000, "volume": 500, "contract": "TXF202606"},
        {"timestamp": "2026-06-16 13:45:00", "open": 22000, "high": 22030, "low": 21990, "close": 22010, "volume": 600, "contract": "TXF202606"},
    ]).to_csv(m1, index=False)
    pd.DataFrame([
        {"timestamp": "2026-06-16 16:00:00", "open": 21710, "high": 21730, "low": 21700, "close": 21720, "volume": 400, "contract": "TXF202607"},
        {"timestamp": "2026-06-16 17:00:00", "open": 21720, "high": 21750, "low": 21710, "close": 21740, "volume": 450, "contract": "TXF202607"},
    ]).to_csv(m2, index=False)

    store = SQLiteStore(tmp_path / "inc.db")
    store.init_schema()
    for csv_path in (m1, m2):
        batch = CsvDataProvider(csv_path, timeframe="1H").fetch_bars()
        store.upsert_bars(batch)
        all_bars = store.load_bars()
        adjusted = compute_point_in_time_rollover(all_bars)
        changed = [
            new
            for old, new in zip(all_bars, adjusted)
            if old.cum_roll_offset != new.cum_roll_offset
            or old.is_rollover_bar != new.is_rollover_bar
        ]
        if changed:
            store.upsert_bars(changed)

    loaded = store.load_bars()
    assert [b.cum_roll_offset for b in loaded] == pytest.approx([0.0, 0.0, -300.0, -300.0])
    assert [b.is_rollover_bar for b in loaded] == [False, False, True, False]
