from __future__ import annotations

import ast
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from txf_kronos.app._shared import (
    DemoForecastBackend,
    parse_awake_windows,
    validate_events_df,
)
from txf_kronos.app.charts import (
    build_equity_and_drawdown_chart,
    build_signal_fan_chart,
)
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.types import Bar, DecisionCard, ForecastPaths

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "src" / "txf_kronos" / "core"
APP_DIR = REPO_ROOT / "src" / "txf_kronos" / "app"


def _make_bars(count: int, start_price: float = 22000.0) -> list[Bar]:
    base = datetime(2026, 3, 2, 9, 45, tzinfo=TAIPEI_TZ)
    bars: list[Bar] = []
    price = start_price
    for i in range(count):
        open_p = price
        close_p = price + (10.0 if i % 2 == 0 else -5.0)
        high_p = max(open_p, close_p) + 15.0
        low_p = min(open_p, close_p) - 12.0
        bars.append(
            Bar(
                close_ts=base + timedelta(hours=i),
                raw_open=open_p,
                raw_high=high_p,
                raw_low=low_p,
                raw_close=close_p,
                volume=1000.0 + i,
                session="DAY",
            )
        )
        price = close_p
    return bars


def _make_forecast_and_card(last_bar: Bar, pred_len: int = 6, n_paths: int = 12):
    future_ts = [last_bar.close_ts + timedelta(hours=i + 1) for i in range(pred_len)]
    base = last_bar.raw_close
    rng = np.random.default_rng(7)
    paths = np.zeros((n_paths, pred_len, 4), dtype=np.float32)
    for i in range(n_paths):
        drift = np.linspace(15.0, 90.0, pred_len) + rng.normal(0.0, 12.0, size=pred_len)
        close_p = base + drift
        open_p = np.concatenate([[base], close_p[:-1]])
        high_p = np.maximum(open_p, close_p) + 10.0
        low_p = np.minimum(open_p, close_p) - 10.0
        paths[i] = np.stack([open_p, high_p, low_p, close_p], axis=-1)

    forecast = ForecastPaths(
        model_name="Kronos-small",
        bar_close_ts=last_bar.close_ts,
        future_timestamps=future_ts,
        ohlc_paths=paths,
    )
    card = DecisionCard(
        signal_id="sig_test_001",
        model_name="Kronos-small",
        bar_close_ts=last_bar.close_ts,
        direction="LONG",
        status="ACTIVE",
        confidence_tier="A",
        current_price=base,
        expected_return_pts=80.0,
        mean_return_pts=82.0,
        net_expected_pts=72.0,
        win_prob=0.83,
        dispersion_iqr=20.0,
        dispersion_ratio=0.75,
        entry_low=base - 15.0,
        entry_high=base + 15.0,
        stop_loss_price=base - 40.0,
        take_profit_price=base + 90.0,
        sl_pts=40.0,
        tp_pts=90.0,
        rr_ratio=2.25,
        expiry_minutes=15,
        chase_limit_pts=30.0,
        rejection_reasons=[],
        event_warnings=[],
        sizing=None,
    )
    return forecast, card


def test_fan_chart_renders_candlesticks_quantiles_and_sl_tp_lines() -> None:
    bars = _make_bars(60)
    history = bars[:54]
    actual_future = bars[54:]
    forecast, card = _make_forecast_and_card(history[-1], pred_len=6, n_paths=12)

    fig = build_signal_fan_chart(
        history_bars=history,
        forecast=forecast,
        card=card,
        actual_future_bars=actual_future,
        show_sample_paths=True,
    )

    assert isinstance(fig, go.Figure)
    trace_types = [t.type for t in fig.data]
    assert "candlestick" in trace_types
    # History + actual future candlesticks
    assert trace_types.count("candlestick") == 2
    assert len(fig.data) >= 6

    shapes = fig.layout.shapes or ()
    y_lines = sorted(float(s.y0) for s in shapes if s.y0 == s.y1)
    assert card.stop_loss_price in y_lines
    assert card.take_profit_price in y_lines
    assert card.current_price in y_lines


def test_equity_and_drawdown_chart_renders_two_subplots() -> None:
    ts = pd.date_range("2026-03-02 09:45", periods=5, freq="h", tz="Asia/Taipei")
    eq_df = pd.DataFrame(
        {
            "timestamp": ts,
            "equity_pts": [0.0, 25.0, 10.0, 50.0, 40.0],
            "drawdown_pts": [0.0, 0.0, -15.0, 0.0, -10.0],
        }
    )
    bm_df = pd.DataFrame(
        {
            "timestamp": ts,
            "benchmark_pts": [0.0, 10.0, -5.0, 15.0, 20.0],
        }
    )

    fig = build_equity_and_drawdown_chart(eq_df, bm_df)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3
    y_axes = {t.yaxis for t in fig.data}
    assert len(y_axes) == 2

    empty_fig = build_equity_and_drawdown_chart(pd.DataFrame(), pd.DataFrame())
    assert isinstance(empty_fig, go.Figure)
    assert len(empty_fig.data) == 3


def test_core_has_zero_streamlit_imports() -> None:
    py_files = sorted(CORE_DIR.rglob("*.py"))
    assert py_files, "No Python files found under src/txf_kronos/core"
    offenders: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "streamlit" or alias.name.startswith("streamlit."):
                        offenders.append(f"{path}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "streamlit" or node.module.startswith("streamlit."):
                    offenders.append(f"{path}: from {node.module} import ...")
    assert not offenders, f"Forbidden streamlit imports in core/: {offenders}"


def test_all_app_pages_parse_cleanly() -> None:
    targets = [
        APP_DIR / "main.py",
        APP_DIR / "pages" / "1_signal_replay.py",
        APP_DIR / "pages" / "2_backtest_compare.py",
        APP_DIR / "pages" / "3_trade_journal.py",
        APP_DIR / "pages" / "4_data_settings.py",
    ]
    for path in targets:
        assert path.exists(), f"Missing app file: {path}"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert isinstance(tree, ast.Module)


def test_demo_backend_is_deterministic_and_valid_ohlc() -> None:
    bars = _make_bars(20)
    ctx = pd.DataFrame(
        {
            "timestamp": [b.close_ts for b in bars],
            "open": [b.raw_open for b in bars],
            "high": [b.raw_high for b in bars],
            "low": [b.raw_low for b in bars],
            "close": [b.raw_close for b in bars],
            "volume": [b.volume for b in bars],
        }
    )
    future_ts = pd.Series([bars[-1].close_ts + timedelta(hours=i + 1) for i in range(6)])
    backend = DemoForecastBackend()
    out1 = backend.sample_ohlc_paths(
        ctx, ctx["timestamp"], future_ts, pred_len=6, sample_count=20, temperature=1.0, top_p=0.9, seed=42
    )
    out2 = backend.sample_ohlc_paths(
        ctx, ctx["timestamp"], future_ts, pred_len=6, sample_count=20, temperature=1.0, top_p=0.9, seed=42
    )
    assert out1.shape == (20, 6, 4)
    np.testing.assert_allclose(out1, out2)
    opens, highs, lows, closes = out1[..., 0], out1[..., 1], out1[..., 2], out1[..., 3]
    assert np.all(highs >= np.maximum(opens, closes))
    assert np.all(lows <= np.minimum(opens, closes))


def test_validate_events_df_rejects_invalid_timestamp_and_accepts_valid() -> None:
    valid = pd.DataFrame(
        [
            {
                "event_time_taipei": "2026-01-29 03:00",
                "title": "FOMC Rate Decision",
                "severity": "HIGH",
                "window_before_hours": 2,
                "window_after_hours": 2,
            },
            {
                "event_time_taipei": "",
                "title": "",
                "severity": None,
                "window_before_hours": None,
                "window_after_hours": None,
            },
        ]
    )
    cleaned = validate_events_df(valid)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["event_time_taipei"] == "2026-01-29 03:00"

    for bad_ts in ("2026/05/01", "TBD", "not-a-date"):
        bad_df = pd.DataFrame(
            [
                {
                    "event_time_taipei": bad_ts,
                    "title": "Bad Event",
                    "severity": "HIGH",
                    "window_before_hours": 1,
                    "window_after_hours": 1,
                }
            ]
        )
        with pytest.raises(ValueError):
            validate_events_df(bad_df)


def test_parse_awake_windows_validates_strict_hhmm() -> None:
    assert parse_awake_windows("08:45-13:45\n15:00-23:00\n") == [
        ["08:45", "13:45"],
        ["15:00", "23:00"],
    ]
    for bad_text in (
        "08:45-99:99",
        "abc-def",
        "24:00-05:00",
        "08:60-13:45",
        "8:45-13:45",
        "08:45",
    ):
        with pytest.raises(ValueError):
            parse_awake_windows(bad_text)


def test_run_backtest_cli_syncs_contract_and_slippage_to_signal_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import sys

    script_path = REPO_ROOT / "scripts" / "run_backtest.py"
    spec = importlib.util.spec_from_file_location("run_backtest_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_backtest_cli"] = mod
    spec.loader.exec_module(mod)

    csv_path = tmp_path / "cli_bars.csv"
    pd.DataFrame(
        [
            {"timestamp": "2026-07-06 09:45:00", "open": 22000, "high": 22020, "low": 21980, "close": 22010, "volume": 100},
            {"timestamp": "2026-07-06 10:45:00", "open": 22010, "high": 22030, "low": 21995, "close": 22020, "volume": 110},
        ]
    ).to_csv(csv_path, index=False)

    captured: dict[str, object] = {}

    class _DummyEngine:
        def __init__(self, cfg, runner, signal_engine, calendar) -> None:
            captured["contract"] = signal_engine.config.risk.default_contract
            captured["slippage"] = signal_engine.config.costs.slippage_pts

        def run(self, bars, bt_cfg):
            from txf_kronos.core.backtest.simulator import BacktestResult, _compute_metrics

            return BacktestResult(
                config=bt_cfg,
                metrics=_compute_metrics([], [0.0], 0.0, 0.0),
                trades=[],
                signals=[],
                equity_curve_df=pd.DataFrame(),
                benchmark_curve_df=pd.DataFrame(),
                oos_leakage_warning=False,
            )

    monkeypatch.setattr(mod, "BacktestEngine", _DummyEngine)
    rc = mod.main(["--csv", str(csv_path), "--contract", "TXF", "--slippage", "5.0"])
    assert rc == 0
    assert captured == {"contract": "TXF", "slippage": 5.0}


def test_app_pages_include_final_fix_wiring() -> None:
    p1 = (APP_DIR / "pages" / "1_signal_replay.py").read_text(encoding="utf-8")
    assert "bars[selected_idx].close_ts.isoformat()" in p1
    assert "len(bars)" in p1
    assert "cfg_fp" in p1
    assert "events_fp" in p1

    p2 = (APP_DIR / "pages" / "2_backtest_compare.py").read_text(encoding="utf-8")
    assert "slippage_pts=float(slippage_pts)" in p2
    assert "default_contract=contract_type" in p2

    p3 = (APP_DIR / "pages" / "3_trade_journal.py").read_text(encoding="utf-8")
    assert "canonical_signal_ids" in p3
    assert "existing_by_sig" in p3
    assert "followed=False if is_discretionary else bool(followed)" in p3

    p4 = (APP_DIR / "pages" / "4_data_settings.py").read_text(encoding="utf-8")
    assert "compute_point_in_time_rollover(all_bars)" in p4
    assert 'number_input("期交稅率", min_value=0.0' in p4
    assert 'number_input("預設滑價 (pts)", min_value=0.0' in p4
