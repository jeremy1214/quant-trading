# TXF 1H Kronos Signal & Decision Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local, human-in-the-loop Taiwan Index Futures (TXF/MXF/TMF) 1-hour Kronos probabilistic signal, out-of-sample backtest, event warning, and trade-journal tool with a Streamlit + Plotly dashboard and clean V2 extension seams.

**Architecture:** Strictly decoupled two-layer Python architecture (`core/` domain engine + `app/` Streamlit/Plotly presentation) backed by a single local SQLite database (`data/txf_kronos.db`). `core/` owns TXF 1H session bucketing, point-in-time rollover storage, multi-path Kronos batch inference with local SQLite caching, probabilistic Decision Card generation, realistic human-delay/OCO backtesting, and sequential-baseline journal attribution; `app/` is a thin UI calling only `core/` APIs so V2 live scheduling (`ShioajiDataProvider` + `Telegram/Discord Notifier`) reuses `core/` untouched.

**Tech Stack:** Python 3.12, PyTorch (CUDA 12.8+ for RTX 5060 Blackwell), `huggingface_hub` / Kronos (`NeoQuasar/Kronos-{mini,small,base}` + `Kronos-Tokenizer-{2k,base}`), pandas, numpy, PyYAML, SQLite (`sqlite3`), Streamlit, Plotly, pytest.

**Spec:** [2026-12-25-txf-kronos-signal-tool-design.md](file:///d:/Tools/quant%20trading/docs/superpowers/specs/2026-12-25-txf-kronos-signal-tool-design.md)

## Global Constraints

- Platform & Runtime: Windows, Python `3.12`, local NVIDIA RTX 5060 Laptop GPU (8 GB VRAM, Blackwell `sm_120`); all unit tests under `tests/` MUST pass without GPU or network access (using a deterministic fake forecast backend).
- Timezone & TXF 1H Session Buckets: `Asia/Taipei`; Day session 5 bars (`08:45–09:45`, `09:45–10:45`, `10:45–11:45`, `11:45–12:45`, `12:45–13:45`); Night session 14 bars (`15:00–16:00` through `04:00–05:00` next day); timestamps represent **bar close time**.
- Model Context & Tokenizer Pairing: `Kronos-mini` (`NeoQuasar/Kronos-mini`, tokenizer `NeoQuasar/Kronos-Tokenizer-2k`, max context `2048`); `Kronos-small` (`NeoQuasar/Kronos-small`, tokenizer `NeoQuasar/Kronos-Tokenizer-base`, max context `512`); `Kronos-base` (`NeoQuasar/Kronos-base`, tokenizer `NeoQuasar/Kronos-Tokenizer-base`, max context `512`).
- Horizon & Sampling Defaults: `pred_len = 6` (configurable `4–6`), `sample_count = 30` (configurable `10–100`), `T = 1.0`, `top_p = 0.9`, optional fixed `seed`. Must preserve all `N` individual Monte Carlo paths (never use averaged single-path output).
- Signal Threshold Defaults (`config/default.yaml`): `min_net_expected_pts = 25.0`, `min_win_prob = 0.60`, `max_dispersion_ratio = 1.8`, `min_rr_ratio = 1.0`, `entry_tolerance_pts = 15.0`, `sl_atr_min = 0.8`, `sl_atr_max = 2.5`, `expiry_minutes = 15`, `chase_limit_pts = 30.0`.
- Contract Specs & Costs: Multipliers `TXF = 200`, `MXF = 50`, `TMF = 10` TWD/pt; futures tax `0.00002` per side on real contract notional; configurable per-contract fee (TWD) and single-side slippage (default `2.0` pts).
- Session & Sleep Rules: Default awake window `08:45–13:45` and `15:00–23:00` (`23:00–08:45` marked `MUTED`); session-close bars (`13:45`, `05:00`, Sat `05:00`) marked `SESSION_CLOSE_INFO_ONLY` (no entry); overnight positions allow OCO SL/TP during `MUTED`, defer time-stop and reverse-signal exits to next `08:45`; monthly settlement is 3rd Wednesday `13:30` (force-close at `12:45`, block entries whose horizon crosses settlement).
- Architecture Boundaries: Zero `streamlit` imports inside `src/txf_kronos/core/`; zero look-ahead bias; OOS leakage warning whenever backtest start `< kronos_training_cutoff_date`.

## Review Focus

1. **Timezone-naive / overnight CSV timestamps & partial sessions:** User imports TXF CSV without timezone suffix or with `00:00–05:00` bars crossing midnight — importer must localize cleanly to `Asia/Taipei` without an 8-hour shift and assign exact TXF 1H close timestamps (`09:45`–`13:45` day, `16:00`–`05:00` night). *(Pinned in Task 2)*
2. **Monthly rollover cache & chart invariance:** Appending a new contract month with a 300-pt dividend roll must NOT change `local_context_sha256` for past bars or shift past Decision Card `P0`/`SL`/`TP` and journal fills. *(Pinned in Task 2 & Task 3)*
3. **Future `y_timestamp` generation across closures/weekends & short history:** Generating `pred_len=6` future timestamps from `11:45` (across `13:45→15:00`) or Sat `03:00` (across weekend to Mon `08:45`) must emit only valid TXF 1H close timestamps; history shorter than `max_context` must run without index errors. *(Pinned in Task 4)*
4. **Zero-ATR / flat paths & 0-lot under-capitalized sizing:** Flat bars where `ATR(14) == 0` or `IQR == 0` must not divide by zero; small accounts where calculated contracts `< 1` must return `recommended_contracts = 0` with explicit warning rather than crashing or rounding up. *(Pinned in Task 6)*
5. **Overnight OCO vs. deferred `08:45` time-stop, intra-bar SL+TP tie-break & zero look-ahead:** A `21:00` entry with 6H horizon hitting `MUTED` at `03:00` must trigger OCO SL/TP during sleep, defer time-stop to `08:45` if untouched, resolve same-bar SL+TP hits conservatively as SL, and yield identical bar-$t$ signals when bars $> t$ are arbitrarily mutated. *(Pinned in Task 7)*

---

## File Map Overview

- **Task 1 (Scaffolding & Types):** `pyproject.toml`, `config/default.yaml`, `config/events.csv`, `src/txf_kronos/__init__.py`, `src/txf_kronos/core/types.py`, `src/txf_kronos/core/config.py`, `scripts/check_env.py`, `tests/test_config_and_types.py`
- **Task 2 (TXF Data Pipeline):** `src/txf_kronos/core/data/provider.py`, `txf_session.py`, `rollover.py`, `validator.py`, `csv_provider.py`, `docs/data_acquisition_guide.md`, `tests/test_data_pipeline.py`
- **Task 3 (SQLite Store & Inference Cache):** `src/txf_kronos/core/storage/sqlite_store.py`, `src/txf_kronos/core/model/cache.py`, `tests/test_storage_and_cache.py`
- **Task 4 (Kronos Runner):** `src/txf_kronos/core/model/kronos_runner.py`, `tests/test_kronos_runner.py`
- **Task 5 (Event Risk Calendar):** `src/txf_kronos/core/events/calendar.py`, `tests/test_event_calendar.py`
- **Task 6 (Signal Engine, Sizing & Filters):** `src/txf_kronos/core/signal/sizing.py`, `filters.py`, `engine.py`, `src/txf_kronos/core/notify/base.py`, `tests/test_signal_engine.py`
- **Task 7 (Backtest Engine & CLI):** `src/txf_kronos/core/backtest/simulator.py`, `scripts/run_backtest.py`, `tests/test_backtest_simulator.py`
- **Task 8 (Journal Analytics):** `src/txf_kronos/core/storage/journal_analytics.py`, `tests/test_journal_analytics.py`
- **Task 9 (Streamlit + Plotly Dashboard):** `src/txf_kronos/app/charts.py`, `main.py`, `pages/1_signal_replay.py`, `pages/2_backtest_compare.py`, `pages/3_trade_journal.py`, `pages/4_data_settings.py`, `tests/test_app_charts_and_wiring.py`

---

### Task 1: Project Scaffolding, Config Loader, Shared Types & Environment Check

**Files:**
- Create: `pyproject.toml`
- Create: `config/default.yaml`
- Create: `config/events.csv`
- Create: `src/txf_kronos/__init__.py`
- Create: `src/txf_kronos/core/__init__.py`
- Create: `src/txf_kronos/core/types.py`
- Create: `src/txf_kronos/core/config.py`
- Create: `scripts/check_env.py`
- Test: `tests/test_config_and_types.py`

**Interfaces:**
- Consumes: None
- Produces:
  - `ContractType` (`Literal["TXF", "MXF", "TMF"]`), `CONTRACT_MULTIPLIERS: dict[str, int]`
  - `SignalDirection` (`Literal["LONG", "SHORT", "FLAT"]`), `SignalStatus` (`Literal["ACTIVE", "MUTED", "SESSION_CLOSE_INFO_ONLY"]`), `ConfidenceTier` (`Literal["A", "B", "C", "NONE"]`)
  - Dataclasses in `core/types.py` (exact field names consumed by later tasks):
    - `Bar(close_ts, raw_open, raw_high, raw_low, raw_close, volume, amount, contract, cum_roll_offset, is_rollover_bar, session)`
    - `DataQualityReport(total_bars, start_ts, end_ts, duplicate_timestamps, invalid_ohlc_count, missing_bar_count, rollover_count, spike_bar_timestamps)`
    - `ForecastPaths(model_name, bar_close_ts, future_timestamps, ohlc_paths)` where `ohlc_paths` has shape `(N, H, 4)` in `(O, H, L, C)` order
    - `EventWarning(event_time, title, severity, source)`
    - `PositionSizing(contract_type, recommended_contracts, risk_budget_twd, per_contract_risk_twd, warning)`
    - `DecisionCard(signal_id, model_name, bar_close_ts, direction, status, confidence_tier, current_price, expected_return_pts, mean_return_pts, net_expected_pts, win_prob, dispersion_iqr, dispersion_ratio, entry_low, entry_high, stop_loss_price, take_profit_price, sl_pts, tp_pts, rr_ratio, expiry_minutes, chase_limit_pts, rejection_reasons, event_warnings, sizing)`
    - `BacktestConfig(start_idx=0, end_idx=None, contract_type="TMF", awake_only_entry=True, allow_reverse_exit=False, slippage_pts=None)`
    - `BacktestTrade(signal_id, direction, confidence_tier, session, entry_ts, exit_ts, entry_price, exit_price, gross_pts, cost_pts, net_pts, net_twd, exit_reason)`
    - `BacktestMetrics(trade_count, net_pts, net_twd, win_rate, avg_win_pts, avg_loss_pts, profit_factor, expectancy_pts, max_drawdown_pts, max_drawdown_pct, sharpe_ratio, by_confidence, by_session)`
    - `JournalEntry(entry_id, signal_id, entry_ts, followed, direction, contract_type, contracts, actual_entry_price, actual_exit_price, actual_pnl_pts, actual_pnl_twd, deviation_tag, notes)`
  - `AppConfig` and `load_config(path: Path | None = None) -> AppConfig`, `save_config(cfg: AppConfig, path: Path) -> None` in `core/config.py`

- [ ] **Step 1: Initialize `pyproject.toml`, `config/default.yaml`, and `config/events.csv`**

Create `pyproject.toml` using `src/` layout (`txf_kronos`), Python `>=3.12`, core deps (`pandas`, `numpy`, `pyyaml`, `streamlit`, `plotly`, `huggingface-hub`, `tzdata`), optional `[dev]` (`pytest`), and note PyTorch CUDA 12.8+ installation for RTX 5060 Blackwell.
Create `config/default.yaml` with exact spec defaults:
- `model`: `name: "Kronos-small"`, `pred_len: 6`, `sample_count: 30`, `temperature: 1.0`, `top_p: 0.9`, `seed: 42`, `training_cutoff_date: "2025-07-01"`, `device: "auto"`
- `session`: `timezone: "Asia/Taipei"`, `awake_windows: [["08:45", "13:45"], ["15:00", "23:00"]]`
- `signal`: `min_net_expected_pts: 25.0`, `min_win_prob: 0.60`, `max_dispersion_ratio: 1.8`, `min_rr_ratio: 1.0`, `entry_tolerance_pts: 15.0`, `sl_atr_min: 0.8`, `sl_atr_max: 2.5`, `sl_mae_quantile: 0.80`, `tp_mfe_quantile: 0.60`, `expiry_minutes: 15`, `chase_limit_pts: 30.0`
- `costs`: `tax_rate: 0.00002`, `slippage_pts: 2.0`, `fees_twd: {TXF: 50, MXF: 25, TMF: 12}`
- `risk`: `account_equity_twd: null`, `risk_per_trade_pct: 0.01`, `default_contract: "TMF"`, `max_contracts: 10`
- `storage`: `db_path: "data/txf_kronos.db"`, `events_csv: "config/events.csv"`

Create `config/events.csv` with header `event_time_taipei,title,severity,window_before_hours,window_after_hours` and 2 sample template rows (FOMC / US CPI).

- [ ] **Step 2: Write the failing tests in `tests/test_config_and_types.py`**

```python
from pathlib import Path
import pytest
from txf_kronos.core.config import load_config, save_config
from txf_kronos.core.types import CONTRACT_MULTIPLIERS, Bar

def test_load_default_config_matches_spec():
    cfg = load_config(Path("config/default.yaml"))
    assert cfg.model.pred_len == 6
    assert cfg.model.sample_count == 30
    assert cfg.signal.min_net_expected_pts == 25.0
    assert cfg.signal.min_win_prob == 0.60
    assert cfg.signal.max_dispersion_ratio == 1.8
    assert cfg.signal.chase_limit_pts == 30.0
    assert cfg.costs.tax_rate == pytest.approx(0.00002)
    assert cfg.costs.slippage_pts == 2.0
    assert CONTRACT_MULTIPLIERS == {"TXF": 200, "MXF": 50, "TMF": 10}

def test_config_rejects_out_of_range_pred_len(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  pred_len: 12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pred_len"):
        load_config(bad)

def test_config_roundtrip(tmp_path):
    cfg = load_config(Path("config/default.yaml"))
    cfg.risk.account_equity_twd = 300_000.0
    out = tmp_path / "saved.yaml"
    save_config(cfg, out)
    reloaded = load_config(out)
    assert reloaded.risk.account_equity_twd == 300_000.0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_config_and_types.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'txf_kronos'`)

- [ ] **Step 4: Implement `core/types.py`, `core/config.py`, and `scripts/check_env.py`**

- `core/types.py`: Define immutable/typed dataclasses for all shared domain entities (`Bar` must carry `close_ts: datetime`, `raw_open`, `raw_high`, `raw_low`, `raw_close`, `volume`, `amount: float | None`, `contract: str | None`, `cum_roll_offset: float = 0.0`, `is_rollover_bar: bool = False`, `session: Literal["DAY", "NIGHT"] = "DAY"`).
- `core/config.py`: Implement `load_config` merging user YAML over defaults, validating `4 <= pred_len <= 6`, `10 <= sample_count <= 100`, `0 < min_win_prob < 1`, valid contract type; implement `save_config`.
- `scripts/check_env.py`: CLI script verifying Python 3.12, `torch.cuda.is_available()`, GPU device name & compute capability (flagging Blackwell `sm_120` mismatch if test matmul on CUDA fails), and `huggingface_hub` availability.

- [ ] **Step 5: Install editable package and run tests**

Run: `pip install -e ".[dev]" ; pytest tests/test_config_and_types.py -v`
Expected: PASS (3 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml config/ src/txf_kronos/ scripts/check_env.py tests/test_config_and_types.py
git commit -m "feat: scaffold txf_kronos package, typed config, and env check"
```

---

### Task 2: TXF Session Bucketing, Rollover Point-in-Time Adjustment & CSV Data Provider

**Files:**
- Create: `src/txf_kronos/core/data/__init__.py`
- Create: `src/txf_kronos/core/data/provider.py`
- Create: `src/txf_kronos/core/data/txf_session.py`
- Create: `src/txf_kronos/core/data/rollover.py`
- Create: `src/txf_kronos/core/data/validator.py`
- Create: `src/txf_kronos/core/data/csv_provider.py`
- Create: `docs/data_acquisition_guide.md`
- Test: `tests/test_data_pipeline.py`

**Interfaces:**
- Consumes: `Bar`, `DataQualityReport` from `core/types.py`
- Produces:
  - `DataProvider` Protocol in `provider.py`: `fetch_bars(start: datetime | None = None, end: datetime | None = None) -> list[Bar]`, `get_latest_closed_bar() -> Bar | None`
  - `TAIPEI_TZ`, `bucket_1m_to_txf_1h(df: pd.DataFrame) -> pd.DataFrame`, `classify_txf_session(ts: datetime) -> Literal["DAY", "NIGHT"]`, `is_session_close_bar(ts: datetime) -> bool`, `next_txf_1h_close_timestamps(last_close_ts: datetime, count: int) -> list[datetime]` in `txf_session.py`
  - `compute_point_in_time_rollover(bars: list[Bar]) -> list[Bar]`, `build_local_context_window(bars: list[Bar], end_idx: int, max_len: int) -> pd.DataFrame` in `rollover.py`
  - `validate_bars(bars: list[Bar], spike_threshold_pct: float = 0.05) -> DataQualityReport` in `validator.py`
  - `CsvDataProvider(csv_path: Path, timeframe: Literal["auto", "1H", "1m"] = "auto")` in `csv_provider.py`

- [ ] **Step 1: Write the failing tests in `tests/test_data_pipeline.py` (including Review Focus #1 & #2)**

```python
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import pytest
from txf_kronos.core.data.txf_session import (
    TAIPEI_TZ, bucket_1m_to_txf_1h, is_session_close_bar, next_txf_1h_close_timestamps
)
from txf_kronos.core.data.rollover import compute_point_in_time_rollover, build_local_context_window
from txf_kronos.core.data.csv_provider import CsvDataProvider
from txf_kronos.core.data.validator import validate_bars

def test_1m_naive_timestamps_and_midnight_crossing_bucket_to_exact_txf_1h(tmp_path):
    # Review Focus #1: naive Asia/Taipei timestamps, day 08:45..09:44 -> 09:45, night 23:00..00:59 -> 00:00 & 01:00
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

def test_session_close_bar_detection():
    assert is_session_close_bar(datetime(2026, 7, 1, 13, 45, tzinfo=TAIPEI_TZ)) is True
    assert is_session_close_bar(datetime(2026, 7, 2, 5, 0, tzinfo=TAIPEI_TZ)) is True
    assert is_session_close_bar(datetime(2026, 7, 1, 12, 45, tzinfo=TAIPEI_TZ)) is False

def test_point_in_time_rollover_is_invariant_to_future_month_append(tmp_path):
    # Review Focus #2: 300-pt summer dividend roll appended later must NOT alter earlier bar's local context
    base_rows = [
        {"timestamp": "2026-06-16 12:45:00", "open": 22000, "high": 22020, "low": 21980, "close": 22000, "volume": 500, "contract": "TXF202606"},
        {"timestamp": "2026-06-16 13:45:00", "open": 22000, "high": 22030, "low": 21990, "close": 22010, "volume": 600, "contract": "TXF202606"},
        {"timestamp": "2026-06-16 16:00:00", "open": 21710, "high": 21730, "low": 21700, "close": 21720, "volume": 400, "contract": "TXF202607"},
    ]
    p1 = tmp_path / "m1.csv"
    pd.DataFrame(base_rows).to_csv(p1, index=False)
    bars_before = CsvDataProvider(p1, timeframe="1H").fetch_bars()
    ctx_before = build_local_context_window(bars_before, end_idx=2, max_len=10)

    # Append a new contract switch in July with another -250 pt roll
    extended = base_rows + [
        {"timestamp": "2026-07-14 13:45:00", "open": 21800, "high": 21820, "low": 21790, "close": 21810, "volume": 500, "contract": "TXF202607"},
        {"timestamp": "2026-07-14 16:00:00", "open": 21560, "high": 21580, "low": 21550, "close": 21570, "volume": 450, "contract": "TXF202608"},
    ]
    p2 = tmp_path / "m2.csv"
    pd.DataFrame(extended).to_csv(p2, index=False)
    bars_after = CsvDataProvider(p2, timeframe="1H").fetch_bars()
    ctx_after = build_local_context_window(bars_after, end_idx=2, max_len=10)

    # Bar 2's raw close stays 21720; Bar 1 adjusted locally to 22010 + (21710 - 22010) = 21710 (smooth!)
    assert ctx_before["close"].tolist() == pytest.approx([21700.0, 21710.0, 21720.0])
    assert ctx_after["close"].tolist() == pytest.approx(ctx_before["close"].tolist())
    assert bars_after[2].raw_close == 21720.0

def test_validator_flags_ohlc_violation_and_duplicates(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame([
        {"timestamp": "2026-07-01 09:45:00", "open": 22000, "high": 21950, "low": 21990, "close": 22010, "volume": 10},
        {"timestamp": "2026-07-01 09:45:00", "open": 22000, "high": 22020, "low": 21990, "close": 22010, "volume": 10},
    ]).to_csv(bad, index=False)
    bars = CsvDataProvider(bad, timeframe="1H", strict=False).fetch_bars()
    report = validate_bars(bars)
    assert report.duplicate_timestamps == 1
    assert report.invalid_ohlc_count == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data_pipeline.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `provider.py`, `txf_session.py`, `rollover.py`, `validator.py`, `csv_provider.py`, and `docs/data_acquisition_guide.md`**

- `txf_session.py`:
  - Map `08:45 <= t < 13:45` to 60-min buckets closing at `09:45, 10:45, 11:45, 12:45, 13:45` (`session="DAY"`).
  - Map `15:00 <= t <= 23:59` and `00:00 <= t < 05:00` to 60-min buckets closing on the top of the next hour `16:00..05:00` (`session="NIGHT"`).
  - Naive timestamps are localized directly to `Asia/Taipei` (`ZoneInfo("Asia/Taipei")`); tz-aware timestamps are converted via `.astimezone(TAIPEI_TZ)`.
  - `next_txf_1h_close_timestamps(last_close_ts, count)`: advances through valid TXF 1H closes, jumping `13:45 → 16:00` (night open 15:00 closes at 16:00), `05:00 (Tue–Fri) → 09:45`, and `Sat 05:00 → Mon 09:45`.
- `rollover.py`:
  - When `bars[i].contract != bars[i-1].contract` (both non-empty), `roll_delta = bars[i].raw_open - bars[i-1].raw_close`, `cum_roll_offset[i] = cum_roll_offset[i-1] + roll_delta`, `is_rollover_bar = True`.
  - `build_local_context_window(bars, end_idx, max_len)`: slices `bars[max(0, end_idx - max_len + 1) : end_idx + 1]`; for each bar $k$, `adj = bars[end_idx].cum_roll_offset - bars[k].cum_roll_offset`; adds `adj` to OHLC so bar `end_idx` equals its exact `raw_close` and every prior bar aligns continuously without mutating stored raw prices.
- `docs/data_acquisition_guide.md`: Document exact CSV column schema (`1H` and `1m`), recommended export steps for Shioaji (V2), XQ 全球贏家, MultiCharts, TradingView, and warn about TAIFEX 30-day rolling free limit vs. 512-bar context + OOS requirements.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data_pipeline.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/data/ docs/data_acquisition_guide.md tests/test_data_pipeline.py
git commit -m "feat: add TXF 1H session bucketing, point-in-time rollover, and CSV provider"
```

---

### Task 3: SQLite Persistence Layer & Inference Cache

**Files:**
- Create: `src/txf_kronos/core/storage/__init__.py`
- Create: `src/txf_kronos/core/storage/sqlite_store.py`
- Create: `src/txf_kronos/core/model/__init__.py`
- Create: `src/txf_kronos/core/model/cache.py`
- Test: `tests/test_storage_and_cache.py`

**Interfaces:**
- Consumes: `Bar`, `ForecastPaths`, `DecisionCard`, `BacktestConfig`, `BacktestTrade`, `BacktestMetrics`, `JournalEntry` from `core/types.py`
- Produces:
  - `SQLiteStore(db_path: Path)` with methods:
    - `init_schema() -> None`
    - `upsert_bars(bars: list[Bar]) -> int`, `load_bars(start: datetime | None = None, end: datetime | None = None) -> list[Bar]`
    - `save_signal(card: DecisionCard, fwd_return_pts: float | None = None) -> int`, `list_signals(...) -> list[DecisionCard]`, `update_signal_forward_return(signal_id: int, fwd_return_pts: float) -> None`
    - `save_backtest_run(config: BacktestConfig, metrics: BacktestMetrics, trades: list[BacktestTrade], model_name: str) -> int`, `list_backtest_runs() -> list[dict]`, `load_backtest_trades(run_id: int) -> list[BacktestTrade]`
    - `upsert_journal_entry(entry: JournalEntry) -> int`, `list_journal_entries() -> list[JournalEntry]`
    - `save_events(events: list[dict]) -> None`, `load_events() -> list[dict]`
  - `compute_context_sha256(context_df: pd.DataFrame) -> str` and `InferenceCache(store: SQLiteStore)` with `get(key: CacheKey) -> ForecastPaths | None` and `put(key: CacheKey, forecast: ForecastPaths) -> None` in `core/model/cache.py`

- [ ] **Step 1: Write the failing tests in `tests/test_storage_and_cache.py` (including Review Focus #2 cache stability)**

```python
from datetime import datetime
import numpy as np
import pandas as pd
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.model.cache import CacheKey, InferenceCache, compute_context_sha256
from txf_kronos.core.types import ForecastPaths, JournalEntry

def test_inference_cache_roundtrip_preserves_all_sample_paths(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")
    store.init_schema()
    cache = InferenceCache(store)
    ctx = pd.DataFrame({"open": [22000.0], "high": [22050.0], "low": [21980.0], "close": [22020.0], "volume": [1000.0]})
    key = CacheKey("Kronos-small", "2026-07-01T10:45:00+08:00", compute_context_sha256(ctx), 6, 30, 1.0, 0.9, 42)
    paths = np.arange(30 * 6 * 4, dtype=np.float32).reshape(30, 6, 4)  # (N, H, OHLC)
    forecast = ForecastPaths(
        model_name="Kronos-small",
        bar_close_ts=datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ),
        future_timestamps=[datetime(2026, 7, 1, 11 + i, 45, tzinfo=TAIPEI_TZ) for i in range(6)],
        ohlc_paths=paths,
    )
    assert cache.get(key) is None
    cache.put(key, forecast)
    loaded = cache.get(key)
    assert loaded is not None
    np.testing.assert_allclose(loaded.ohlc_paths, paths)
    assert len(loaded.future_timestamps) == 6

def test_journal_entry_upsert_and_list(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")
    store.init_schema()
    entry = JournalEntry(
        entry_id=None,
        signal_id=None,
        entry_ts=datetime(2026, 7, 1, 10, 46, tzinfo=TAIPEI_TZ),
        followed=True,
        direction="LONG",
        contract_type="TMF",
        contracts=2,
        actual_entry_price=22025.0,
        actual_exit_price=22105.0,
        actual_pnl_pts=80.0,
        actual_pnl_twd=1600.0,
        deviation_tag="照表操作",
        notes="依決策卡進場",
    )
    eid = store.upsert_journal_entry(entry)
    rows = store.list_journal_entries()
    assert len(rows) == 1 and rows[0].entry_id == eid and rows[0].actual_pnl_pts == 80.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_storage_and_cache.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `sqlite_store.py` and `cache.py`**

- Use SQLite WAL mode and explicit table definitions for `bars`, `inference_cache` (zlib-compressed float32 BLOB for `ohlc_paths`), `signals`, `backtest_runs`, `backtest_trades`, `journal_entries`, `events`.
- `compute_context_sha256` rounds OHLCV floats deterministically (e.g., 4 decimals) and hashes the byte buffer so identical local-adjusted context windows always hit the cache.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_storage_and_cache.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/storage/ src/txf_kronos/core/model/ tests/test_storage_and_cache.py
git commit -m "feat: add SQLite persistence store and compressed inference cache"
```

---

### Task 4: Kronos Model Runner (Multi-Path Batch Sampling + Cache Integration)

**Files:**
- Create: `src/txf_kronos/core/model/kronos_runner.py`
- Test: `tests/test_kronos_runner.py`

**Interfaces:**
- Consumes: `Bar`, `ForecastPaths` (`core/types.py`), `ModelConfig` (`core/config.py`), `build_local_context_window` (`core/data/rollover.py`), `next_txf_1h_close_timestamps` (`core/data/txf_session.py`), `InferenceCache`, `compute_context_sha256` (`core/model/cache.py`)
- Produces:
  - `MODEL_REGISTRY: dict[str, ModelSpec]` mapping `"Kronos-mini"`, `"Kronos-small"`, `"Kronos-base"` to `(hf_model_id, hf_tokenizer_id, max_context)`
  - `ForecastBackend` Protocol: `sample_ohlc_paths(context_df: pd.DataFrame, x_timestamps: pd.Series, y_timestamps: pd.Series, pred_len: int, sample_count: int, temperature: float, top_p: float, seed: int | None) -> np.ndarray` returning shape `(sample_count, pred_len, 4)` (O, H, L, C)
  - `KronosBackend` (loads official Kronos tokenizer/model, runs batched `auto_regressive_inference` without averaging across the sample dimension)
  - `KronosRunner(config: ModelConfig, cache: InferenceCache | None = None, backend: ForecastBackend | None = None)` with `forecast_at(bars: list[Bar], end_idx: int) -> ForecastPaths` and `is_before_training_cutoff(ts: datetime) -> bool`

- [ ] **Step 1: Write the failing tests in `tests/test_kronos_runner.py` (including Review Focus #3)**

```python
from datetime import datetime
import numpy as np
from txf_kronos.core.config import ModelConfig
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.model.cache import InferenceCache
from txf_kronos.core.model.kronos_runner import MODEL_REGISTRY, KronosRunner
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import Bar

class FakeBackend:
    def __init__(self):
        self.calls = 0
    def sample_ohlc_paths(self, context_df, x_timestamps, y_timestamps, pred_len, sample_count, temperature, top_p, seed):
        self.calls += 1
        last_close = float(context_df["close"].iloc[-1])
        rng = np.random.default_rng(seed or 0)
        deltas = rng.normal(10.0, 20.0, size=(sample_count, pred_len, 4)).astype(np.float32)
        return last_close + np.cumsum(deltas, axis=1)

def test_model_registry_pairs_correct_tokenizers_and_context_limits():
    assert MODEL_REGISTRY["Kronos-mini"].tokenizer_id == "NeoQuasar/Kronos-Tokenizer-2k"
    assert MODEL_REGISTRY["Kronos-mini"].max_context == 2048
    assert MODEL_REGISTRY["Kronos-small"].tokenizer_id == "NeoQuasar/Kronos-Tokenizer-base"
    assert MODEL_REGISTRY["Kronos-small"].max_context == 512
    assert MODEL_REGISTRY["Kronos-base"].max_context == 512

def test_future_timestamps_skip_market_closures_and_weekends_and_short_history(tmp_path):
    # Review Focus #3: Sat 03:00 with pred_len=6 -> Sat 04:00, Sat 05:00, Mon 09:45, Mon 10:45, Mon 11:45, Mon 12:45
    bars = [
        Bar(datetime(2026, 7, 4, 2, 0, tzinfo=TAIPEI_TZ), 22000, 22020, 21990, 22010, 100, None, "TXF202607", 0.0, False, "NIGHT"),
        Bar(datetime(2026, 7, 4, 3, 0, tzinfo=TAIPEI_TZ), 22010, 22030, 22000, 22020, 120, None, "TXF202607", 0.0, False, "NIGHT"),
    ]
    store = SQLiteStore(tmp_path / "c.db"); store.init_schema()
    fake = FakeBackend()
    runner = KronosRunner(ModelConfig(name="Kronos-small", pred_len=6, sample_count=15, seed=7), InferenceCache(store), backend=fake)
    fc1 = runner.forecast_at(bars, end_idx=1)
    fc2 = runner.forecast_at(bars, end_idx=1)  # Must hit cache
    assert fake.calls == 1
    assert fc1.ohlc_paths.shape == (15, 6, 4)
    assert [ts.strftime("%a %H:%M") for ts in fc1.future_timestamps] == [
        "Sat 04:00", "Sat 05:00", "Mon 09:45", "Mon 10:45", "Mon 11:45", "Mon 12:45"
    ]
    assert runner.is_before_training_cutoff(datetime(2025, 6, 1, 9, 45, tzinfo=TAIPEI_TZ)) is True
    assert runner.is_before_training_cutoff(datetime(2026, 7, 4, 3, 0, tzinfo=TAIPEI_TZ)) is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_kronos_runner.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/txf_kronos/core/model/kronos_runner.py`**

- Implement `MODEL_REGISTRY`, `ForecastBackend`, `KronosRunner`, and `KronosBackend`.
- In `KronosBackend.sample_ohlc_paths`: lazily import Kronos modules (`Kronos`, `KronosTokenizer`, `auto_regressive_inference`), normalize context OHLCV(+amount if present), repeat context along batch dimension `sample_count` times (chunking into safe VRAM micro-batches, e.g., batch size `<= 32` for 8 GB VRAM), run `auto_regressive_inference`, inverse-normalize, and return raw `(sample_count, pred_len, 4)` float32 array without averaging across samples.
- In `KronosRunner.forecast_at`: slice local-adjusted context up to `MODEL_REGISTRY[config.name].max_context`, compute `local_context_sha256`, check `InferenceCache`, invoke backend on miss, store in cache, and return `ForecastPaths`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_kronos_runner.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/model/kronos_runner.py tests/test_kronos_runner.py
git commit -m "feat: add Kronos multi-path runner with tokenizer registry and cache"
```

---

### Task 5: Event Risk Calendar & Monthly Settlement Calculator

**Files:**
- Create: `src/txf_kronos/core/events/__init__.py`
- Create: `src/txf_kronos/core/events/calendar.py`
- Test: `tests/test_event_calendar.py`

**Interfaces:**
- Consumes: `EventWarning` (`core/types.py`), `TAIPEI_TZ` (`core/data/txf_session.py`)
- Produces:
  - `third_wednesday_of_month(year: int, month: int) -> date`
  - `settlement_close_ts(year: int, month: int) -> datetime` (3rd Wednesday `13:30` `Asia/Taipei`)
  - `EventCalendar(custom_events: list[dict])` with:
    - `from_csv(path: Path) -> EventCalendar`
    - `warnings_for_window(start_ts: datetime, end_ts: datetime) -> list[EventWarning]`
    - `crosses_monthly_settlement(start_ts: datetime, end_ts: datetime) -> bool`

- [ ] **Step 1: Write the failing tests in `tests/test_event_calendar.py`**

```python
from datetime import date, datetime
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.events.calendar import EventCalendar, third_wednesday_of_month

def test_third_wednesday_and_settlement_detection():
    # July 2026: July 1 is Wednesday -> 3rd Wednesday is July 15
    assert third_wednesday_of_month(2026, 7) == date(2026, 7, 15)
    cal = EventCalendar([])
    warnings = cal.warnings_for_window(
        datetime(2026, 7, 15, 9, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 15, 13, 45, tzinfo=TAIPEI_TZ),
    )
    assert any("結算日" in w.title for w in warnings)
    assert cal.crosses_monthly_settlement(
        datetime(2026, 7, 15, 10, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 15, 16, 0, tzinfo=TAIPEI_TZ),
    ) is True

def test_custom_event_window_overlap(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "event_time_taipei,title,severity,window_before_hours,window_after_hours\n"
        "2026-07-10 20:30,美國 CPI,HIGH,2,2\n",
        encoding="utf-8",
    )
    cal = EventCalendar.from_csv(csv)
    hit = cal.warnings_for_window(
        datetime(2026, 7, 10, 17, 0, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 10, 19, 0, tzinfo=TAIPEI_TZ),
    )
    miss = cal.warnings_for_window(
        datetime(2026, 7, 10, 10, 45, tzinfo=TAIPEI_TZ),
        datetime(2026, 7, 10, 13, 45, tzinfo=TAIPEI_TZ),
    )
    assert len(hit) == 1 and hit[0].title == "美國 CPI"
    assert miss == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_event_calendar.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/txf_kronos/core/events/calendar.py`**

Compute 3rd Wednesday for every `(year, month)` spanned by `[start_ts, end_ts]`, attaching a `HIGH` warning when the window overlaps `08:45–13:30` on settlement day (emphasizing `12:45–13:30`), plus interval-overlap checks against all custom events `[event_time - before_h, event_time + after_h]`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_event_calendar.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/events/ tests/test_event_calendar.py
git commit -m "feat: add TXF settlement day calculator and event risk calendar"
```

---

### Task 6: Probabilistic Signal Engine, Position Sizing, Filter Pipeline & V2 Notifier Interface

**Files:**
- Create: `src/txf_kronos/core/signal/__init__.py`
- Create: `src/txf_kronos/core/signal/sizing.py`
- Create: `src/txf_kronos/core/signal/filters.py`
- Create: `src/txf_kronos/core/signal/engine.py`
- Create: `src/txf_kronos/core/notify/__init__.py`
- Create: `src/txf_kronos/core/notify/base.py`
- Test: `tests/test_signal_engine.py`

**Interfaces:**
- Consumes: `Bar`, `ForecastPaths`, `DecisionCard`, `PositionSizing`, `EventWarning` (`core/types.py`), `AppConfig` (`core/config.py`), `is_session_close_bar` (`core/data/txf_session.py`), `EventCalendar` (`core/events/calendar.py`)
- Produces:
  - `calculate_position_sizing(equity_twd: float | None, risk_pct: float, sl_pts: float, contract_type: ContractType, max_contracts: int) -> PositionSizing` in `sizing.py`
  - `SignalFilter` Protocol (`apply(card: DecisionCard, bars: list[Bar], end_idx: int) -> DecisionCard`) and `AwakeWindowMarker(awake_windows: list[tuple[str, str]])` in `filters.py`
  - `SignalEngine(config: AppConfig, calendar: EventCalendar | None = None, filters: list[SignalFilter] | None = None)` with `evaluate(bars: list[Bar], end_idx: int, forecast: ForecastPaths) -> DecisionCard` in `engine.py`
  - `Notifier` Protocol (`send_decision_card(card: DecisionCard, chart_png_path: Path | None = None) -> None`) in `core/notify/base.py`

- [ ] **Step 1: Write the failing tests in `tests/test_signal_engine.py` (including Review Focus #4)**

```python
from datetime import datetime, timedelta
import numpy as np
from txf_kronos.core.config import load_config
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.signal.sizing import calculate_position_sizing
from txf_kronos.core.types import Bar, ForecastPaths

def _make_bars(n=20, price=22000.0, spread=40.0, last_hour=10, last_min=45):
    base = datetime(2026, 7, 2, last_hour, last_min, tzinfo=TAIPEI_TZ)
    return [
        Bar(base - timedelta(hours=n - 1 - i), price, price + spread / 2, price - spread / 2, price, 500, None, "TXF202607", 0.0, False, "DAY")
        for i in range(n)
    ]

def test_strong_bullish_paths_generate_active_long_decision_card():
    cfg = load_config()
    bars = _make_bars(20, price=22000.0, spread=60.0, last_hour=10, last_min=45)
    # 24 bullish paths (+90 pts, mild -30 MAE), 6 bearish (-30 pts) -> 80% win rate, strong net edge
    paths = np.full((30, 6, 4), 22000.0, dtype=np.float32)
    paths[:24, :, 3] = np.linspace(22015, 22090, 6)
    paths[:24, :, 1] = paths[:24, :, 3] + 15
    paths[:24, :, 2] = 21970.0
    paths[24:, :, 3] = np.linspace(21995, 21970, 6)
    paths[24:, :, 2] = 21950.0
    fc = ForecastPaths("Kronos-small", bars[-1].close_ts, [bars[-1].close_ts + timedelta(hours=i+1) for i in range(6)], paths)
    card = SignalEngine(cfg).evaluate(bars, len(bars) - 1, fc)
    assert card.direction == "LONG"
    assert card.status == "ACTIVE"
    assert card.win_prob >= 0.75
    assert card.confidence_tier in ("A", "B")
    assert card.stop_loss_price < card.current_price < card.take_profit_price

def test_session_close_bar_and_muted_hours_status_marking():
    cfg = load_config()
    bars_close = _make_bars(20, last_hour=13, last_min=45)
    bars_night = _make_bars(20, last_hour=2, last_min=0)
    paths = np.full((30, 6, 4), 22120.0, dtype=np.float32)
    fc_close = ForecastPaths("Kronos-small", bars_close[-1].close_ts, [bars_close[-1].close_ts + timedelta(hours=i+1) for i in range(6)], paths)
    fc_night = ForecastPaths("Kronos-small", bars_night[-1].close_ts, [bars_night[-1].close_ts + timedelta(hours=i+1) for i in range(6)], paths)
    assert SignalEngine(cfg).evaluate(bars_close, 19, fc_close).status == "SESSION_CLOSE_INFO_ONLY"
    assert SignalEngine(cfg).evaluate(bars_night, 19, fc_night).status == "MUTED"

def test_zero_atr_flat_market_and_zero_lot_sizing_never_crash():
    # Review Focus #4
    cfg = load_config()
    bars_flat = _make_bars(20, price=22000.0, spread=0.0, last_hour=10, last_min=45)
    paths_flat = np.full((30, 6, 4), 22000.0, dtype=np.float32)
    fc_flat = ForecastPaths("Kronos-small", bars_flat[-1].close_ts, [bars_flat[-1].close_ts + timedelta(hours=i+1) for i in range(6)], paths_flat)
    card = SignalEngine(cfg).evaluate(bars_flat, 19, fc_flat)
    assert card.direction == "FLAT" and len(card.rejection_reasons) > 0

    sizing = calculate_position_sizing(equity_twd=50_000, risk_pct=0.01, sl_pts=80.0, contract_type="TMF", max_contracts=10)
    # 500 TWD risk budget < 80 * 10 = 800 TWD per 1 TMF -> 0 lots + explicit warning
    assert sizing.recommended_contracts == 0
    assert sizing.warning is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_signal_engine.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `sizing.py`, `filters.py`, `engine.py`, and `core/notify/base.py`**

- Compute round-trip estimated cost in points: `2 * slippage_pts + (2 * fee_twd + 2 * P0 * multiplier * tax_rate) / multiplier`.
- Compute ATR(14) on locally-adjusted context (guarding `atr <= 1e-6` with a safe floor or direct `FLAT` with `"低波動/ATR為零"`).
- Compute `sl_pts = clamp(quantile(mae, sl_mae_quantile), sl_atr_min * atr, sl_atr_max * atr)` and `tp_pts = quantile(mfe, tp_mfe_quantile)` (with floor `> 0`); `rr_ratio = tp_pts / sl_pts`.
- Confidence tier rules: `A` (`win_prob >= 0.72` and `net_expected_pts >= 2 * min_net` and `dispersion_ratio <= 1.2`), `B` (`win_prob >= 0.65` and `dispersion_ratio <= 1.5`), `C` (otherwise when passing entry thresholds), `NONE` when `FLAT`.
- Always apply `AwakeWindowMarker` (marking `13:45`/`05:00` as `SESSION_CLOSE_INFO_ONLY` and outside awake windows as `MUTED`), attach `EventCalendar` warnings, and run optional `filters`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_signal_engine.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/signal/ src/txf_kronos/core/notify/ tests/test_signal_engine.py
git commit -m "feat: add probabilistic signal engine, position sizing, filters, and notifier protocol"
```

---

### Task 7: Out-of-Sample Backtest Engine, Human-Delay State Machine & Headless CLI

**Files:**
- Create: `src/txf_kronos/core/backtest/__init__.py`
- Create: `src/txf_kronos/core/backtest/simulator.py`
- Create: `scripts/run_backtest.py`
- Test: `tests/test_backtest_simulator.py`

**Interfaces:**
- Consumes: `Bar`, `BacktestConfig`, `BacktestTrade`, `BacktestMetrics`, `DecisionCard` (`core/types.py`), `AppConfig` (`core/config.py`), `KronosRunner` (`core/model/kronos_runner.py`), `SignalEngine` (`core/signal/engine.py`), `EventCalendar` (`core/events/calendar.py`)
- Produces:
  - `BacktestResult` dataclass (`config`, `metrics`, `trades`, `signals`, `equity_curve_df`, `benchmark_curve_df`, `oos_leakage_warning: bool`)
  - `BacktestEngine(config: AppConfig, runner: KronosRunner, signal_engine: SignalEngine, calendar: EventCalendar)` with `run(bars: list[Bar], bt_config: BacktestConfig) -> BacktestResult`
  - Headless CLI `scripts/run_backtest.py` (`--csv`, `--model`, `--start`, `--end`, `--contract`, `--slippage`, `--save-db`)

- [ ] **Step 1: Write the failing tests in `tests/test_backtest_simulator.py` (including Review Focus #5)**

```python
from datetime import datetime
import numpy as np
from txf_kronos.core.backtest.simulator import BacktestEngine
from txf_kronos.core.config import load_config
from txf_kronos.core.data.txf_session import TAIPEI_TZ, next_txf_1h_close_timestamps
from txf_kronos.core.events.calendar import EventCalendar
from txf_kronos.core.model.kronos_runner import KronosRunner
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.types import BacktestConfig, Bar

class ScriptedBackend:
    """Returns deterministic bullish paths only when last close == trigger_price."""
    def __init__(self, trigger_price=22000.0):
        self.trigger_price = trigger_price
    def sample_ohlc_paths(self, context_df, x_ts, y_ts, pred_len, sample_count, T, top_p, seed):
        p0 = float(context_df["close"].iloc[-1])
        paths = np.full((sample_count, pred_len, 4), p0, dtype=np.float32)
        if abs(p0 - self.trigger_price) < 0.5:
            paths[:, :, 3] = np.linspace(p0 + 20, p0 + 120, pred_len)
            paths[:, :, 1] = paths[:, :, 3] + 20
            paths[:, :, 2] = p0 - 40
        return paths

def test_overnight_oco_and_deferred_0845_timestop_and_worst_case_tiebreak():
    # Review Focus #5a & #5b:
    # Entry triggered at 21:00 (awake), fills at 22:00 open; pred_len=4 expires at 02:00 (MUTED).
    # Case 1: untouched overnight -> time-stop defers to next awake bar (09:45 close / 08:45 open).
    # Case 2: bar hits BOTH SL and TP in same candle -> conservative worst-case resolves to SL.
    cfg = load_config()
    cfg.model.pred_len = 4
    cfg.costs.slippage_pts = 0.0
    ts0 = datetime(2026, 7, 1, 15, 0, tzinfo=TAIPEI_TZ)
    timestamps = next_txf_1h_close_timestamps(ts0, 22)
    bars = [Bar(ts, 22050, 22075, 22025, 22050, 500, None, "TXF202607", 0.0, False, "NIGHT" if ts.hour >= 16 or ts.hour <= 5 else "DAY") for ts in timestamps]
    # Trigger LONG at 21:00 bar (index 5 -> 21:00)
    idx_21 = next(i for i, b in enumerate(bars) if b.close_ts.hour == 21)
    bars[idx_21] = Bar(bars[idx_21].close_ts, 22000, 22025, 21975, 22000, 500, None, "TXF202607", 0.0, False, "NIGHT")
    runner = KronosRunner(cfg.model, backend=ScriptedBackend(22000.0))
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar([]))
    res = engine.run(bars, BacktestConfig(start_idx=idx_21, end_idx=len(bars) - 1, contract_type="TMF", awake_only_entry=True))
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "TIME_STOP_DEFERRED_AWAKE"
    assert res.trades[0].exit_ts.hour == 9 and res.trades[0].exit_ts.minute == 45

    # Now mutate 23:00 bar so BOTH SL and TP are hit simultaneously -> MUST resolve as STOP_LOSS
    bars[idx_21 + 2] = Bar(bars[idx_21 + 2].close_ts, 22050, 22400, 21600, 22050, 800, None, "TXF202607", 0.0, False, "NIGHT")
    res_tie = engine.run(bars, BacktestConfig(start_idx=idx_21, end_idx=len(bars) - 1, contract_type="TMF", awake_only_entry=True))
    assert res_tie.trades[0].exit_reason == "STOP_LOSS"

def test_zero_lookahead_future_bar_mutation_does_not_change_signal_at_t():
    # Review Focus #5c: mutating bars > t must produce bit-identical DecisionCard at bar t
    cfg = load_config()
    ts0 = datetime(2026, 7, 1, 9, 45, tzinfo=TAIPEI_TZ)
    timestamps = next_txf_1h_close_timestamps(ts0, 25)
    bars_a = [Bar(ts, 22000 + i, 22030 + i, 21970 + i, 22000 + i, 500, None, "TXF202607", 0.0, False, "DAY") for i, ts in enumerate(timestamps)]
    bars_b = list(bars_a)
    for j in range(18, len(bars_b)):
        bars_b[j] = Bar(bars_b[j].close_ts, 25000, 25500, 24500, 25200, 9999, None, "TXF202607", 0.0, False, "DAY")
    runner = KronosRunner(cfg.model, backend=ScriptedBackend(22017.0))
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar([]))
    sig_a = engine.run(bars_a, BacktestConfig(start_idx=15, end_idx=17, contract_type="TMF")).signals
    sig_b = engine.run(bars_b, BacktestConfig(start_idx=15, end_idx=17, contract_type="TMF")).signals
    assert [(s.direction, s.expected_return_pts, s.stop_loss_price) for s in sig_a] == [
        (s.direction, s.expected_return_pts, s.stop_loss_price) for s in sig_b
    ]

def test_chase_limit_gap_skip_and_settlement_blocking_and_oos_warning():
    cfg = load_config()
    cfg.model.pred_len = 4
    # Pre-cutoff date triggers oos_leakage_warning; gap > 30 pts skips entry
    ts0 = datetime(2025, 5, 1, 9, 45, tzinfo=TAIPEI_TZ)
    timestamps = next_txf_1h_close_timestamps(ts0, 20)
    bars = [Bar(ts, 22050, 22075, 22025, 22050, 500, None, "TXF202505", 0.0, False, "DAY") for ts in timestamps]
    bars[15] = Bar(bars[15].close_ts, 22000, 22025, 21975, 22000, 500, None, "TXF202505", 0.0, False, "DAY")
    bars[16] = Bar(bars[16].close_ts, 22045, 22060, 22030, 22050, 500, None, "TXF202505", 0.0, False, "DAY")  # +45 pt gap > 30
    runner = KronosRunner(cfg.model, backend=ScriptedBackend(22000.0))
    engine = BacktestEngine(cfg, runner, SignalEngine(cfg), EventCalendar([]))
    res = engine.run(bars, BacktestConfig(start_idx=15, end_idx=19, contract_type="TMF", awake_only_entry=False))
    assert res.oos_leakage_warning is True
    assert len(res.trades) == 0  # skipped due to chase_limit_pts=30
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtest_simulator.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/txf_kronos/core/backtest/simulator.py` and `scripts/run_backtest.py`**

Implement the exact state machine specified in Section 6.5 of the spec:
- Fixed 1-contract evaluation (`contract_type` = TMF/MXF/TXF).
- Zero look-ahead: at bar `t`, call `runner.forecast_at(bars, end_idx=t)` and `signal_engine.evaluate(bars, end_idx=t, forecast=fc)`.
- Entry gating: skip if `status == "SESSION_CLOSE_INFO_ONLY"`, skip if `awake_only_entry and status == "MUTED"`, skip if `calendar.crosses_monthly_settlement(bar[t].close_ts, forecast.future_timestamps[-1])`.
- Gap invalidation at `t+1`: skip if `abs(O_{t+1} - P0) > chase_limit_pts` (in signal direction) or if `O_{t+1}` already breaches `stop_loss_price`. Anchor fill SL/TP using card's `sl_pts`/`tp_pts` distance from `fill_price = O_{t+1} ± slippage_pts`.
- Exit checks per bar `k`: (1) OCO SL/TP (active even during `MUTED`, worst-case SL wins ties); (2) 3rd-Wednesday `12:45` pre-settlement force close; (3) time-stop (`bars_held >= pred_len`) or optional reverse-signal exit only when `k` is in awake window (if overdue during `MUTED`, exit at next awake bar `08:45` open / first awake bar with `exit_reason = "TIME_STOP_DEFERRED_AWAKE"`).
- Compute all metrics (net pts & TWD, win rate, avg win/loss, Profit Factor, expectancy, MDD pts & %, Sharpe, breakdown by ConfidenceTier and DAY/NIGHT, Buy & Hold benchmark, and `oos_leakage_warning`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtest_simulator.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/backtest/ scripts/run_backtest.py tests/test_backtest_simulator.py
git commit -m "feat: add zero-lookahead OOS backtest engine with OCO sleep rules and CLI"
```

---

### Task 8: Trade Journal Analytics & System-vs-Actual Attribution

**Files:**
- Create: `src/txf_kronos/core/storage/journal_analytics.py`
- Test: `tests/test_journal_analytics.py`

**Interfaces:**
- Consumes: `BacktestTrade`, `JournalEntry`, `DecisionCard` (`core/types.py`), `SQLiteStore` (`core/storage/sqlite_store.py`)
- Produces:
  - `JournalComparisonSummary` dataclass (`system_trade_count`, `system_net_pts`, `system_win_rate`, `system_ref_twd`, `actual_followed_count`, `actual_net_pts`, `actual_win_rate`, `actual_net_twd`, `missed_good_count`, `missed_good_pts`, `dodged_bad_count`, `dodged_bad_pts`, `deviation_breakdown: dict[str, int]`)
  - `compute_journal_comparison(canonical_trades: list[BacktestTrade], entries: list[JournalEntry], ref_contract: ContractType = "TMF") -> JournalComparisonSummary`
  - `backfill_signal_forward_returns(store: SQLiteStore, bars: list[Bar], horizon: int) -> int`

- [ ] **Step 1: Write the failing tests in `tests/test_journal_analytics.py`**

```python
from datetime import datetime
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.storage.journal_analytics import compute_journal_comparison
from txf_kronos.core.types import BacktestTrade, JournalEntry

def test_journal_comparison_points_neutral_and_missed_vs_dodged():
    t0 = datetime(2026, 7, 1, 10, 45, tzinfo=TAIPEI_TZ)
    canonical = [
        BacktestTrade(signal_id=1, direction="LONG", confidence_tier="A", session="DAY", entry_ts=t0, exit_ts=t0, entry_price=22000, exit_price=22080, gross_pts=80, cost_pts=4, net_pts=76, net_twd=760, exit_reason="TAKE_PROFIT"),
        BacktestTrade(signal_id=2, direction="SHORT", confidence_tier="B", session="DAY", entry_ts=t0, exit_ts=t0, entry_price=22100, exit_price=22160, gross_pts=-60, cost_pts=4, net_pts=-64, net_twd=-640, exit_reason="STOP_LOSS"),
        BacktestTrade(signal_id=3, direction="LONG", confidence_tier="B", session="NIGHT", entry_ts=t0, exit_ts=t0, entry_price=22050, exit_price=22150, gross_pts=100, cost_pts=4, net_pts=96, net_twd=960, exit_reason="TAKE_PROFIT"),
    ]
    # User followed #1 (with MXF 1 lot, +70 pts), skipped #2 (dodged bad!), skipped #3 (missed good!)
    entries = [
        JournalEntry(1, signal_id=1, entry_ts=t0, followed=True, direction="LONG", contract_type="MXF", contracts=1, actual_entry_price=22005, actual_exit_price=22075, actual_pnl_pts=70.0, actual_pnl_twd=3500.0, deviation_tag="照表操作", notes=""),
        JournalEntry(2, signal_id=2, entry_ts=t0, followed=False, direction="SHORT", contract_type="TMF", contracts=0, actual_entry_price=None, actual_exit_price=None, actual_pnl_pts=0.0, actual_pnl_twd=0.0, deviation_tag="事件觀望", notes="CPI 前跳過"),
    ]
    summary = compute_journal_comparison(canonical, entries, ref_contract="TMF")
    assert summary.system_net_pts == 108.0
    assert summary.actual_net_pts == 70.0
    assert summary.actual_net_twd == 3500.0
    assert summary.dodged_bad_count == 1 and summary.dodged_bad_pts == 64.0
    assert summary.missed_good_count == 1 and summary.missed_good_pts == 96.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_journal_analytics.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/txf_kronos/core/storage/journal_analytics.py`**

Compute single-position canonical baseline metrics in Points (primary) and reference-contract TWD (secondary), match `journal_entries` by `signal_id`, classify unfollowed winning canonical trades as `missed_good` and unfollowed losing canonical trades as `dodged_bad`, and implement `backfill_signal_forward_returns` to record raw `H`-bar forward return on each stored signal.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_journal_analytics.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/core/storage/journal_analytics.py tests/test_journal_analytics.py
git commit -m "feat: add journal attribution analytics and forward return backfill"
```

---

### Task 9: Streamlit + Plotly Local Dashboard (4 Pages)

**Files:**
- Create: `src/txf_kronos/app/__init__.py`
- Create: `src/txf_kronos/app/charts.py`
- Create: `src/txf_kronos/app/main.py`
- Create: `src/txf_kronos/app/pages/1_signal_replay.py`
- Create: `src/txf_kronos/app/pages/2_backtest_compare.py`
- Create: `src/txf_kronos/app/pages/3_trade_journal.py`
- Create: `src/txf_kronos/app/pages/4_data_settings.py`
- Test: `tests/test_app_charts_and_wiring.py`

**Interfaces:**
- Consumes: All `core/` modules (`config`, `data`, `model`, `events`, `signal`, `backtest`, `storage`) — strictly one-way dependency (`app/` → `core/`).
- Produces:
  - `build_signal_fan_chart(history_bars: list[Bar], forecast: ForecastPaths, card: DecisionCard, actual_future_bars: list[Bar] | None = None, show_sample_paths: bool = False) -> go.Figure` in `app/charts.py`
  - `build_equity_and_drawdown_chart(equity_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> go.Figure` in `app/charts.py`
  - Launchable Streamlit app: `streamlit run src/txf_kronos/app/main.py`

- [ ] **Step 1: Write the failing tests in `tests/test_app_charts_and_wiring.py`**

```python
from datetime import datetime, timedelta
from pathlib import Path
import ast
import numpy as np
import plotly.graph_objects as go
from txf_kronos.app.charts import build_signal_fan_chart
from txf_kronos.core.config import load_config
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.types import Bar, ForecastPaths

def test_fan_chart_renders_candlesticks_quantiles_and_sl_tp_lines():
    cfg = load_config()
    t0 = datetime(2026, 7, 2, 10, 45, tzinfo=TAIPEI_TZ)
    bars = [Bar(t0 - timedelta(hours=19 - i), 22000, 22030, 21970, 22000, 500, None, "TXF202607", 0.0, False, "DAY") for i in range(20)]
    paths = np.full((30, 6, 4), 22000.0, dtype=np.float32)
    paths[:, :, 3] = np.linspace(22015, 22100, 6)
    paths[:, :, 1] = paths[:, :, 3] + 15
    paths[:, :, 2] = 21960.0
    fc = ForecastPaths("Kronos-small", t0, [t0 + timedelta(hours=i + 1) for i in range(6)], paths)
    card = SignalEngine(cfg).evaluate(bars, 19, fc)
    fig = build_signal_fan_chart(bars, fc, card, actual_future_bars=None, show_sample_paths=True)
    assert isinstance(fig, go.Figure)
    assert any(tr.type == "candlestick" for tr in fig.data)
    assert len(fig.data) >= 6  # candlestick + P10/P25/P50/P75/P90 + sample paths

def test_core_has_zero_streamlit_imports():
    # Global Constraint check: strict core/ vs app/ decoupling
    core_root = Path("src/txf_kronos/core")
    for py_file in core_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("streamlit") for alias in node.names), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), py_file
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_app_charts_and_wiring.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `app/charts.py`, `app/main.py`, and the 4 Streamlit pages**

- `charts.py`:
  - `build_signal_fan_chart`: Plotly Candlestick for last 48–96 history bars + shaded P10–P90 and P25–P75 fan bands + P50 median line + optional individual sample traces + horizontal dashed SL/TP/Entry lines + optional translucent overlay of `actual_future_bars` in Replay mode.
  - `build_equity_and_drawdown_chart`: Two-row subplot (Equity curve vs. Buy & Hold benchmark; Drawdown underwater curve).
- `main.py` & 4 pages (matching Section 6.7 of spec):
  - `1_signal_replay.py`: Select bar timestamp & model (`mini`/`small`/`base`), display structured Decision Card (direction, confidence badge, yellow event warnings, entry/SL/TP, invalidation, optional contract sizing), interactive fan chart, and toggle for actual future K-lines overlay.
  - `2_backtest_compare.py`: Parameter sidebar (model, OOS date range with red leakage warning banner if `< cutoff`, thresholds, slippage sensitivity, awake-only toggle, contract type), run & persist backtest, display equity/drawdown chart, KPI cards, confidence & DAY/NIGHT breakdown, trade log, and side-by-side comparison table of saved `mini / small / base` runs.
  - `3_trade_journal.py`: Headline KPI comparison (`System Full-Follow` vs. `Actual Followed` in Points & TWD + `Missed Good / Dodged Bad`), editable form to mark canonical signals followed/unfollowed with actual fills & deviation tag (`照表操作 / 猶豫漏單 / 提早平倉 / 違規扛單`) or add standalone discretionary trades.
  - `4_data_settings.py`: CSV upload/path import with `DataQualityReport` & rollover summary, interactive `events.csv` editor, `default.yaml` risk/cost/awake-window editor, local GPU status readout, and V2 `Shioaji` / `Telegram-Discord` readiness status.

- [ ] **Step 4: Run full test suite**

Run: `pytest -v`
Expected: ALL tests across Tasks 1–9 PASS with 0 failures and 0 GPU requirements.

- [ ] **Step 5: Commit**

```bash
git add src/txf_kronos/app/ tests/test_app_charts_and_wiring.py
git commit -m "feat: add Streamlit + Plotly 4-page dashboard and decoupling tests"
```
