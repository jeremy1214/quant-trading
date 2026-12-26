from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.events.calendar import (
    EventCalendar,
    settlement_close_ts,
    third_wednesday_of_month,
)


def test_third_wednesday_and_settlement_detection() -> None:
    assert third_wednesday_of_month(2026, 7) == date(2026, 7, 15)
    assert third_wednesday_of_month(2026, 8) == date(2026, 8, 19)
    assert settlement_close_ts(2026, 7) == datetime(2026, 7, 15, 13, 30, tzinfo=TAIPEI_TZ)

    cal = EventCalendar()
    w_close = cal.warnings_for_window(
        datetime(2026, 7, 15, 9, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 15, 13, 45, tzinfo=TAIPEI_TZ),
    )
    assert len(w_close) == 1
    assert "結算日" in w_close[0].title
    assert "12:45–13:30" in w_close[0].title
    assert w_close[0].severity == "HIGH"
    assert w_close[0].source == "SETTLEMENT"

    # Earlier day session before 12:45 still warns about settlement day without close-window suffix
    w_early = cal.warnings_for_window(
        datetime(2026, 7, 15, 9, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 15, 11, 45, tzinfo=TAIPEI_TZ),
    )
    assert len(w_early) == 1
    assert w_early[0].title == "台指期月結算日"

    assert cal.crosses_monthly_settlement(
        datetime(2026, 7, 15, 10, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 15, 16, 0, tzinfo=TAIPEI_TZ),
    )
    assert not cal.crosses_monthly_settlement(
        datetime(2026, 7, 15, 16, 0, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 15, 22, 0, tzinfo=TAIPEI_TZ),
    )


def test_custom_event_window_overlap(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    csv_path.write_text(
        "event_time_taipei,title,severity,window_before_hours,window_after_hours\n"
        "2026-07-10 20:30,美國 CPI,HIGH,2,2\n",
        encoding="utf-8",
    )
    cal = EventCalendar.from_csv(csv_path)

    # 20:30 - 2h = 18:30 overlaps 17:00..19:00
    hit = cal.warnings_for_window(
        datetime(2026, 7, 10, 17, 0, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 10, 19, 0, tzinfo=TAIPEI_TZ),
    )
    assert len(hit) == 1
    assert hit[0].title == "美國 CPI"
    assert hit[0].severity == "HIGH"
    assert hit[0].source == "CUSTOM"
    assert hit[0].event_time == datetime(2026, 7, 10, 20, 30, tzinfo=TAIPEI_TZ)

    # 10:45..13:45 is outside [18:30, 22:30]
    miss = cal.warnings_for_window(
        datetime(2026, 7, 10, 10, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 10, 13, 45, tzinfo=TAIPEI_TZ),
    )
    assert miss == []

    # Naive and UTC timestamps normalize to Asia/Taipei (17:00..19:00 TST == 09:00..11:00 UTC)
    hit_utc = cal.warnings_for_window(
        datetime(2026, 7, 10, 9, 0, tzinfo=timezone.utc),
        datetime(2026, 7, 10, 11, 0, tzinfo=timezone.utc),
    )
    assert len(hit_utc) == 1


def test_window_spanning_month_boundary_and_missing_csv(tmp_path: Path) -> None:
    cal = EventCalendar.from_csv(tmp_path / "does_not_exist.csv")
    assert cal.custom_events == []

    # Empty CSV file is also tolerated
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert EventCalendar.from_csv(empty_csv).custom_events == []

    # Window from 2026-07-31 into 2026-08-20 crosses August 2026 settlement (Aug 19 13:30)
    # and includes a custom event sorted chronologically with the settlement warning
    cal_with_event = EventCalendar(
        custom_events=[
            {
                "event_time_taipei": "2026-08-05 14:00",
                "title": "FOMC",
                "severity": "MEDIUM",
                "window_before_hours": 1,
                "window_after_hours": 1,
            }
        ]
    )
    start = datetime(2026, 7, 31, 9, 45)
    end = datetime(2026, 8, 20, 13, 45)
    warnings = cal_with_event.warnings_for_window(start, end)
    assert [w.title for w in warnings] == [
        "FOMC",
        "台指期月結算日 (12:45–13:30 結算價波動)",
    ]
    assert cal_with_event.crosses_monthly_settlement(start, end)
