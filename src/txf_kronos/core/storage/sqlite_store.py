from __future__ import annotations

import json
import sqlite3
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from txf_kronos.core.data.txf_session import TAIPEI_TZ, to_taipei_ts
from txf_kronos.core.types import (
    BacktestConfig,
    BacktestMetrics,
    BacktestTrade,
    Bar,
    DecisionCard,
    EventWarning,
    ForecastPaths,
    JournalEntry,
    PositionSizing,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bars (
    close_ts TEXT PRIMARY KEY,
    raw_open REAL NOT NULL,
    raw_high REAL NOT NULL,
    raw_low REAL NOT NULL,
    raw_close REAL NOT NULL,
    volume REAL NOT NULL,
    amount REAL,
    contract TEXT,
    cum_roll_offset REAL NOT NULL DEFAULT 0.0,
    is_rollover_bar INTEGER NOT NULL DEFAULT 0,
    session TEXT NOT NULL DEFAULT 'DAY'
);

CREATE TABLE IF NOT EXISTS inference_cache (
    cache_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    bar_close_ts TEXT NOT NULL,
    context_sha256 TEXT NOT NULL,
    pred_len INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    temperature REAL NOT NULL,
    top_p REAL NOT NULL,
    seed INTEGER,
    model_name TEXT NOT NULL,
    forecast_bar_close_ts TEXT NOT NULL,
    future_timestamps_json TEXT NOT NULL,
    paths_shape_json TEXT NOT NULL,
    paths_dtype TEXT NOT NULL,
    ohlc_paths_zlib BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    bar_close_ts TEXT NOT NULL,
    direction TEXT NOT NULL,
    status TEXT NOT NULL,
    confidence_tier TEXT NOT NULL,
    current_price REAL NOT NULL,
    expected_return_pts REAL NOT NULL,
    mean_return_pts REAL NOT NULL,
    net_expected_pts REAL NOT NULL,
    win_prob REAL NOT NULL,
    dispersion_iqr REAL NOT NULL,
    dispersion_ratio REAL NOT NULL,
    entry_low REAL NOT NULL,
    entry_high REAL NOT NULL,
    stop_loss_price REAL NOT NULL,
    take_profit_price REAL NOT NULL,
    sl_pts REAL NOT NULL,
    tp_pts REAL NOT NULL,
    rr_ratio REAL NOT NULL,
    expiry_minutes INTEGER NOT NULL,
    chase_limit_pts REAL NOT NULL,
    rejection_reasons_json TEXT NOT NULL,
    event_warnings_json TEXT NOT NULL,
    sizing_json TEXT,
    fwd_return_pts REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    oos_leakage_warning INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL,
    trade_count INTEGER NOT NULL,
    net_pts REAL NOT NULL,
    net_twd REAL NOT NULL,
    win_rate REAL NOT NULL,
    avg_win_pts REAL NOT NULL,
    avg_loss_pts REAL NOT NULL,
    profit_factor REAL NOT NULL,
    expectancy_pts REAL NOT NULL,
    max_drawdown_pts REAL NOT NULL,
    max_drawdown_pct REAL NOT NULL,
    sharpe_ratio REAL NOT NULL,
    by_confidence_json TEXT NOT NULL,
    by_session_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES backtest_runs(id) ON DELETE CASCADE,
    signal_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence_tier TEXT NOT NULL,
    session TEXT NOT NULL,
    entry_ts TEXT NOT NULL,
    exit_ts TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    gross_pts REAL NOT NULL,
    cost_pts REAL NOT NULL,
    net_pts REAL NOT NULL,
    net_twd REAL NOT NULL,
    exit_reason TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT UNIQUE NOT NULL,
    signal_id TEXT NOT NULL,
    entry_ts TEXT NOT NULL,
    followed INTEGER NOT NULL,
    direction TEXT NOT NULL,
    contract_type TEXT NOT NULL,
    contracts INTEGER NOT NULL,
    actual_entry_price REAL,
    actual_exit_price REAL,
    actual_pnl_pts REAL,
    actual_pnl_twd REAL,
    deviation_tag TEXT NOT NULL,
    notes TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT,
    title TEXT,
    severity TEXT,
    source TEXT,
    payload_json TEXT NOT NULL
);
"""


def _ts_to_iso(ts: datetime) -> str:
    return to_taipei_ts(ts).isoformat()


def _iso_to_ts(raw: str) -> datetime:
    return to_taipei_ts(datetime.fromisoformat(raw))


def _now_iso() -> str:
    return datetime.now(TAIPEI_TZ).isoformat()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return _ts_to_iso(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class SQLiteStore:
    """SQLite persistence layer with WAL mode and JSON/zlib serialization."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            # WAL must be enabled outside an active transaction.
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                conn.executescript(_SCHEMA_SQL)
        finally:
            conn.close()

    def upsert_bars(self, bars: list[Bar]) -> int:
        if not bars:
            return 0
        rows = [
            (
                _ts_to_iso(b.close_ts),
                float(b.raw_open),
                float(b.raw_high),
                float(b.raw_low),
                float(b.raw_close),
                float(b.volume),
                None if b.amount is None else float(b.amount),
                b.contract,
                float(b.cum_roll_offset),
                int(bool(b.is_rollover_bar)),
                b.session,
            )
            for b in bars
        ]
        sql = """
            INSERT INTO bars (
                close_ts, raw_open, raw_high, raw_low, raw_close,
                volume, amount, contract, cum_roll_offset, is_rollover_bar, session
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(close_ts) DO UPDATE SET
                raw_open = excluded.raw_open,
                raw_high = excluded.raw_high,
                raw_low = excluded.raw_low,
                raw_close = excluded.raw_close,
                volume = excluded.volume,
                amount = excluded.amount,
                contract = excluded.contract,
                cum_roll_offset = excluded.cum_roll_offset,
                is_rollover_bar = excluded.is_rollover_bar,
                session = excluded.session
        """
        with self._session() as conn:
            conn.executemany(sql, rows)
        return len(bars)

    def load_bars(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> list[Bar]:
        clauses: list[str] = []
        params: list[str] = []
        if start is not None:
            clauses.append("close_ts >= ?")
            params.append(_ts_to_iso(start))
        if end is not None:
            clauses.append("close_ts <= ?")
            params.append(_ts_to_iso(end))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM bars {where} ORDER BY close_ts ASC"
        with self._session() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            Bar(
                close_ts=_iso_to_ts(r["close_ts"]),
                raw_open=float(r["raw_open"]),
                raw_high=float(r["raw_high"]),
                raw_low=float(r["raw_low"]),
                raw_close=float(r["raw_close"]),
                volume=float(r["volume"]),
                amount=None if r["amount"] is None else float(r["amount"]),
                contract=r["contract"],
                cum_roll_offset=float(r["cum_roll_offset"]),
                is_rollover_bar=bool(r["is_rollover_bar"]),
                session=r["session"],
            )
            for r in rows
        ]

    def save_signal(
        self, card: DecisionCard, fwd_return_pts: float | None = None
    ) -> int:
        events_json = json.dumps(
            [
                {
                    "event_time": _ts_to_iso(w.event_time),
                    "title": w.title,
                    "severity": w.severity,
                    "source": w.source,
                }
                for w in card.event_warnings
            ],
            ensure_ascii=False,
        )
        sizing_json = (
            None
            if card.sizing is None
            else json.dumps(asdict(card.sizing), ensure_ascii=False)
        )
        sql = """
            INSERT INTO signals (
                signal_id, model_name, bar_close_ts, direction, status,
                confidence_tier, current_price, expected_return_pts,
                mean_return_pts, net_expected_pts, win_prob, dispersion_iqr,
                dispersion_ratio, entry_low, entry_high, stop_loss_price,
                take_profit_price, sl_pts, tp_pts, rr_ratio, expiry_minutes,
                chase_limit_pts, rejection_reasons_json, event_warnings_json,
                sizing_json, fwd_return_pts, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            card.signal_id,
            card.model_name,
            _ts_to_iso(card.bar_close_ts),
            card.direction,
            card.status,
            card.confidence_tier,
            float(card.current_price),
            float(card.expected_return_pts),
            float(card.mean_return_pts),
            float(card.net_expected_pts),
            float(card.win_prob),
            float(card.dispersion_iqr),
            float(card.dispersion_ratio),
            float(card.entry_low),
            float(card.entry_high),
            float(card.stop_loss_price),
            float(card.take_profit_price),
            float(card.sl_pts),
            float(card.tp_pts),
            float(card.rr_ratio),
            int(card.expiry_minutes),
            float(card.chase_limit_pts),
            json.dumps(card.rejection_reasons, ensure_ascii=False),
            events_json,
            sizing_json,
            None if fwd_return_pts is None else float(fwd_return_pts),
            _now_iso(),
        )
        with self._session() as conn:
            cur = conn.execute(sql, params)
            return int(cur.lastrowid)

    def list_signals(self, limit: int | None = None) -> list[DecisionCard]:
        if limit is not None and limit <= 0:
            return []
        sql = "SELECT * FROM signals ORDER BY bar_close_ts DESC, id DESC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        with self._session() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[DecisionCard] = []
        for r in rows:
            warnings = [
                EventWarning(
                    event_time=_iso_to_ts(w["event_time"]),
                    title=w["title"],
                    severity=w["severity"],
                    source=w["source"],
                )
                for w in json.loads(r["event_warnings_json"])
            ]
            sizing_raw = r["sizing_json"]
            sizing = (
                None if sizing_raw is None else PositionSizing(**json.loads(sizing_raw))
            )
            out.append(
                DecisionCard(
                    signal_id=r["signal_id"],
                    model_name=r["model_name"],
                    bar_close_ts=_iso_to_ts(r["bar_close_ts"]),
                    direction=r["direction"],
                    status=r["status"],
                    confidence_tier=r["confidence_tier"],
                    current_price=float(r["current_price"]),
                    expected_return_pts=float(r["expected_return_pts"]),
                    mean_return_pts=float(r["mean_return_pts"]),
                    net_expected_pts=float(r["net_expected_pts"]),
                    win_prob=float(r["win_prob"]),
                    dispersion_iqr=float(r["dispersion_iqr"]),
                    dispersion_ratio=float(r["dispersion_ratio"]),
                    entry_low=float(r["entry_low"]),
                    entry_high=float(r["entry_high"]),
                    stop_loss_price=float(r["stop_loss_price"]),
                    take_profit_price=float(r["take_profit_price"]),
                    sl_pts=float(r["sl_pts"]),
                    tp_pts=float(r["tp_pts"]),
                    rr_ratio=float(r["rr_ratio"]),
                    expiry_minutes=int(r["expiry_minutes"]),
                    chase_limit_pts=float(r["chase_limit_pts"]),
                    rejection_reasons=json.loads(r["rejection_reasons_json"]),
                    event_warnings=warnings,
                    sizing=sizing,
                )
            )
        return out

    def update_signal_forward_return(
        self, signal_id: int, fwd_return_pts: float
    ) -> None:
        with self._session() as conn:
            cur = conn.execute(
                "UPDATE signals SET fwd_return_pts = ? WHERE id = ?",
                (float(fwd_return_pts), int(signal_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Signal row id {signal_id} not found")

    def get_signal_forward_returns(self) -> dict[int, float | None]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT id, fwd_return_pts FROM signals ORDER BY id ASC"
            ).fetchall()
        return {
            int(r["id"]): (
                None if r["fwd_return_pts"] is None else float(r["fwd_return_pts"])
            )
            for r in rows
        }

    def save_backtest_run(
        self,
        config: BacktestConfig,
        metrics: BacktestMetrics,
        trades: list[BacktestTrade],
        model_name: str,
        oos_leakage_warning: bool = False,
    ) -> int:
        run_sql = """
            INSERT INTO backtest_runs (
                created_at, model_name, oos_leakage_warning, config_json,
                trade_count, net_pts, net_twd, win_rate, avg_win_pts,
                avg_loss_pts, profit_factor, expectancy_pts, max_drawdown_pts,
                max_drawdown_pct, sharpe_ratio, by_confidence_json, by_session_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        trade_sql = """
            INSERT INTO backtest_trades (
                run_id, signal_id, direction, confidence_tier, session,
                entry_ts, exit_ts, entry_price, exit_price, gross_pts,
                cost_pts, net_pts, net_twd, exit_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._session() as conn:
            cur = conn.execute(
                run_sql,
                (
                    _now_iso(),
                    model_name,
                    int(bool(oos_leakage_warning)),
                    json.dumps(asdict(config), ensure_ascii=False),
                    int(metrics.trade_count),
                    float(metrics.net_pts),
                    float(metrics.net_twd),
                    float(metrics.win_rate),
                    float(metrics.avg_win_pts),
                    float(metrics.avg_loss_pts),
                    float(metrics.profit_factor),
                    float(metrics.expectancy_pts),
                    float(metrics.max_drawdown_pts),
                    float(metrics.max_drawdown_pct),
                    float(metrics.sharpe_ratio),
                    json.dumps(metrics.by_confidence, ensure_ascii=False),
                    json.dumps(metrics.by_session, ensure_ascii=False),
                ),
            )
            run_id = int(cur.lastrowid)
            if trades:
                trade_rows = [
                    (
                        run_id,
                        t.signal_id,
                        t.direction,
                        t.confidence_tier,
                        t.session,
                        _ts_to_iso(t.entry_ts),
                        _ts_to_iso(t.exit_ts),
                        float(t.entry_price),
                        float(t.exit_price),
                        float(t.gross_pts),
                        float(t.cost_pts),
                        float(t.net_pts),
                        float(t.net_twd),
                        t.exit_reason,
                    )
                    for t in trades
                ]
                conn.executemany(trade_sql, trade_rows)
        return run_id

    def list_backtest_runs(self) -> list[dict]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_runs ORDER BY id DESC"
            ).fetchall()
        out: list[dict] = []
        for r in rows:
            run_id = int(r["id"])
            out.append(
                {
                    "id": run_id,
                    "run_id": run_id,
                    "created_at": _iso_to_ts(r["created_at"]),
                    "model_name": r["model_name"],
                    "oos_leakage_warning": bool(r["oos_leakage_warning"]),
                    "config": BacktestConfig(**json.loads(r["config_json"])),
                    "metrics": BacktestMetrics(
                        trade_count=int(r["trade_count"]),
                        net_pts=float(r["net_pts"]),
                        net_twd=float(r["net_twd"]),
                        win_rate=float(r["win_rate"]),
                        avg_win_pts=float(r["avg_win_pts"]),
                        avg_loss_pts=float(r["avg_loss_pts"]),
                        profit_factor=float(r["profit_factor"]),
                        expectancy_pts=float(r["expectancy_pts"]),
                        max_drawdown_pts=float(r["max_drawdown_pts"]),
                        max_drawdown_pct=float(r["max_drawdown_pct"]),
                        sharpe_ratio=float(r["sharpe_ratio"]),
                        by_confidence=json.loads(r["by_confidence_json"]),
                        by_session=json.loads(r["by_session_json"]),
                    ),
                }
            )
        return out

    def load_backtest_trades(self, run_id: int) -> list[BacktestTrade]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM backtest_trades WHERE run_id = ? ORDER BY id ASC",
                (int(run_id),),
            ).fetchall()
        return [
            BacktestTrade(
                signal_id=r["signal_id"],
                direction=r["direction"],
                confidence_tier=r["confidence_tier"],
                session=r["session"],
                entry_ts=_iso_to_ts(r["entry_ts"]),
                exit_ts=_iso_to_ts(r["exit_ts"]),
                entry_price=float(r["entry_price"]),
                exit_price=float(r["exit_price"]),
                gross_pts=float(r["gross_pts"]),
                cost_pts=float(r["cost_pts"]),
                net_pts=float(r["net_pts"]),
                net_twd=float(r["net_twd"]),
                exit_reason=r["exit_reason"],
            )
            for r in rows
        ]

    def upsert_journal_entry(self, entry: JournalEntry) -> int:
        sql = """
            INSERT INTO journal_entries (
                entry_id, signal_id, entry_ts, followed, direction,
                contract_type, contracts, actual_entry_price, actual_exit_price,
                actual_pnl_pts, actual_pnl_twd, deviation_tag, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entry_id) DO UPDATE SET
                signal_id = excluded.signal_id,
                entry_ts = excluded.entry_ts,
                followed = excluded.followed,
                direction = excluded.direction,
                contract_type = excluded.contract_type,
                contracts = excluded.contracts,
                actual_entry_price = excluded.actual_entry_price,
                actual_exit_price = excluded.actual_exit_price,
                actual_pnl_pts = excluded.actual_pnl_pts,
                actual_pnl_twd = excluded.actual_pnl_twd,
                deviation_tag = excluded.deviation_tag,
                notes = excluded.notes,
                updated_at = excluded.updated_at
        """
        params = (
            entry.entry_id,
            entry.signal_id,
            _ts_to_iso(entry.entry_ts),
            int(bool(entry.followed)),
            entry.direction,
            entry.contract_type,
            int(entry.contracts),
            None if entry.actual_entry_price is None else float(entry.actual_entry_price),
            None if entry.actual_exit_price is None else float(entry.actual_exit_price),
            None if entry.actual_pnl_pts is None else float(entry.actual_pnl_pts),
            None if entry.actual_pnl_twd is None else float(entry.actual_pnl_twd),
            entry.deviation_tag,
            entry.notes,
            _now_iso(),
        )
        with self._session() as conn:
            conn.execute(sql, params)
            row = conn.execute(
                "SELECT id FROM journal_entries WHERE entry_id = ?",
                (entry.entry_id,),
            ).fetchone()
            return int(row["id"])

    def list_journal_entries(self) -> list[JournalEntry]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM journal_entries ORDER BY entry_ts DESC, id DESC"
            ).fetchall()
        return [
            JournalEntry(
                entry_id=r["entry_id"],
                signal_id=r["signal_id"],
                entry_ts=_iso_to_ts(r["entry_ts"]),
                followed=bool(r["followed"]),
                direction=r["direction"],
                contract_type=r["contract_type"],
                contracts=int(r["contracts"]),
                actual_entry_price=(
                    None
                    if r["actual_entry_price"] is None
                    else float(r["actual_entry_price"])
                ),
                actual_exit_price=(
                    None
                    if r["actual_exit_price"] is None
                    else float(r["actual_exit_price"])
                ),
                actual_pnl_pts=(
                    None if r["actual_pnl_pts"] is None else float(r["actual_pnl_pts"])
                ),
                actual_pnl_twd=(
                    None if r["actual_pnl_twd"] is None else float(r["actual_pnl_twd"])
                ),
                deviation_tag=r["deviation_tag"],
                notes=r["notes"],
            )
            for r in rows
        ]

    def save_events(self, events: list[dict]) -> None:
        rows = []
        for ev in events:
            et = ev.get("event_time") or ev.get("event_time_taipei")
            et_str = _ts_to_iso(et) if isinstance(et, datetime) else (None if et is None else str(et))
            rows.append(
                (
                    et_str,
                    None if ev.get("title") is None else str(ev["title"]),
                    None if ev.get("severity") is None else str(ev["severity"]),
                    None if ev.get("source") is None else str(ev["source"]),
                    json.dumps(ev, ensure_ascii=False, default=_json_default),
                )
            )
        with self._session() as conn:
            conn.execute("DELETE FROM events")
            if rows:
                conn.executemany(
                    """
                    INSERT INTO events (event_time, title, severity, source, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def load_events(self) -> list[dict]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM events ORDER BY id ASC"
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def get_cached_forecast(self, cache_key: str) -> ForecastPaths | None:
        with self._session() as conn:
            row = conn.execute(
                """
                SELECT model_name, forecast_bar_close_ts, future_timestamps_json,
                       paths_shape_json, paths_dtype, ohlc_paths_zlib
                FROM inference_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        shape = tuple(int(dim) for dim in json.loads(row["paths_shape_json"]))
        if row["paths_dtype"] != "float32" or len(shape) != 3 or shape[2] != 4:
            raise ValueError(
                f"Corrupt cached ohlc_paths metadata: dtype={row['paths_dtype']!r}, shape={shape}"
            )
        raw_bytes = zlib.decompress(row["ohlc_paths_zlib"])
        paths = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
        future_ts = [_iso_to_ts(s) for s in json.loads(row["future_timestamps_json"])]
        return ForecastPaths(
            model_name=row["model_name"],
            bar_close_ts=_iso_to_ts(row["forecast_bar_close_ts"]),
            future_timestamps=future_ts,
            ohlc_paths=paths,
        )

    def put_cached_forecast(
        self, cache_key: str, meta: dict[str, Any], forecast: ForecastPaths
    ) -> None:
        arr = np.ascontiguousarray(forecast.ohlc_paths, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(
                f"ohlc_paths must have shape (N, H, 4), got {arr.shape}"
            )
        compressed = zlib.compress(arr.tobytes())
        future_json = json.dumps(
            [_ts_to_iso(ts) for ts in forecast.future_timestamps],
            ensure_ascii=False,
        )
        shape_json = json.dumps(list(arr.shape))
        sql = """
            INSERT INTO inference_cache (
                cache_key, model_id, bar_close_ts, context_sha256,
                pred_len, sample_count, temperature, top_p, seed,
                model_name, forecast_bar_close_ts, future_timestamps_json,
                paths_shape_json, paths_dtype, ohlc_paths_zlib, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                model_name = excluded.model_name,
                forecast_bar_close_ts = excluded.forecast_bar_close_ts,
                future_timestamps_json = excluded.future_timestamps_json,
                paths_shape_json = excluded.paths_shape_json,
                paths_dtype = excluded.paths_dtype,
                ohlc_paths_zlib = excluded.ohlc_paths_zlib,
                created_at = excluded.created_at
        """
        params = (
            cache_key,
            str(meta["model_id"]),
            str(meta["bar_close_ts"]),
            str(meta["context_sha256"]),
            int(meta["pred_len"]),
            int(meta["sample_count"]),
            float(meta["temperature"]),
            float(meta["top_p"]),
            None if meta["seed"] is None else int(meta["seed"]),
            forecast.model_name,
            _ts_to_iso(forecast.bar_close_ts),
            future_json,
            shape_json,
            "float32",
            sqlite3.Binary(compressed),
            _now_iso(),
        )
        with self._session() as conn:
            conn.execute(sql, params)
