from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from txf_kronos.core.backtest import BacktestEngine
from txf_kronos.core.config import load_config
from txf_kronos.core.data.csv_provider import CsvDataProvider
from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.events.calendar import EventCalendar
from txf_kronos.core.model.cache import InferenceCache
from txf_kronos.core.model.kronos_runner import MODEL_REGISTRY, KronosRunner
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.storage.sqlite_store import SQLiteStore
from txf_kronos.core.types import CONTRACT_MULTIPLIERS, BacktestConfig


def _parse_bound(raw: str, is_end: bool) -> datetime:
    dt = datetime.fromisoformat(raw.strip())
    if is_end and len(raw.strip()) == 10:
        dt = dt.replace(hour=23, minute=59, second=59)
    return to_taipei_ts(dt)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run headless TXF 1H Kronos out-of-sample backtest."
    )
    parser.add_argument("--csv", required=True, type=Path, help="Path to TXF CSV file.")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_REGISTRY),
        default=None,
        help="Kronos model name override.",
    )
    parser.add_argument(
        "--start", default=None, help="Start date/datetime (Asia/Taipei ISO format)."
    )
    parser.add_argument(
        "--end", default=None, help="End date/datetime (Asia/Taipei ISO format)."
    )
    parser.add_argument(
        "--contract",
        choices=tuple(CONTRACT_MULTIPLIERS),
        default=None,
        help="Contract type override (TXF/MXF/TMF).",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=None,
        help="Single-side slippage override in index points.",
    )
    parser.add_argument(
        "--awake-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict entries to awake windows (default: True).",
    )
    parser.add_argument(
        "--save-db",
        action="store_true",
        help="Persist backtest run, trades, and forecast cache to SQLite DB.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    if args.model is not None:
        cfg.model.name = args.model
    contract_type = args.contract or cfg.risk.default_contract
    cfg.risk.default_contract = contract_type
    if args.slippage is not None:
        cfg.costs.slippage_pts = float(args.slippage)

    bars = CsvDataProvider(args.csv).fetch_bars()
    if not bars:
        raise SystemExit("No bars loaded from CSV.")

    start_idx = 0
    if args.start is not None:
        start_ts = _parse_bound(args.start, is_end=False)
        matching = [i for i, b in enumerate(bars) if b.close_ts >= start_ts]
        if not matching:
            raise SystemExit(f"No bars found on or after --start {args.start}.")
        start_idx = matching[0]

    end_idx = len(bars) - 1
    if args.end is not None:
        end_ts = _parse_bound(args.end, is_end=True)
        matching = [i for i, b in enumerate(bars) if b.close_ts <= end_ts]
        if not matching:
            raise SystemExit(f"No bars found on or before --end {args.end}.")
        end_idx = matching[-1]

    if start_idx > end_idx:
        raise SystemExit(
            f"Empty backtest window: start_idx={start_idx} > end_idx={end_idx}."
        )

    store: SQLiteStore | None = None
    cache: InferenceCache | None = None
    if args.save_db:
        store = SQLiteStore(Path(cfg.storage.db_path))
        store.init_schema()
        cache = InferenceCache(store)

    calendar = EventCalendar.from_csv(Path(cfg.storage.events_csv))
    runner = KronosRunner(cfg.model, cache=cache)
    signal_engine = SignalEngine(cfg, calendar=calendar)
    engine = BacktestEngine(cfg, runner, signal_engine, calendar)

    bt_cfg = BacktestConfig(
        start_idx=start_idx,
        end_idx=end_idx,
        contract_type=contract_type,
        awake_only_entry=args.awake_only,
        slippage_pts=args.slippage,
    )
    result = engine.run(bars, bt_cfg)
    m = result.metrics

    if result.oos_leakage_warning:
        print(
            "[WARNING] OOS leakage risk: backtest start "
            f"{bars[start_idx].close_ts.date()} < training cutoff "
            f"{cfg.model.training_cutoff_date}"
        )

    print(
        f"Model={cfg.model.name} Contract={contract_type} "
        f"Bars={bars[start_idx].close_ts.isoformat()}..{bars[end_idx].close_ts.isoformat()}"
    )
    print(
        f"Trades={m.trade_count} NetPts={m.net_pts:.2f} NetTWD={m.net_twd:.0f} "
        f"WinRate={m.win_rate:.1%} PF={m.profit_factor:.2f} "
        f"Expectancy={m.expectancy_pts:.2f} MaxDD={m.max_drawdown_pts:.2f} pts "
        f"({m.max_drawdown_pct:.2%}) Sharpe={m.sharpe_ratio:.2f}"
    )

    if store is not None:
        run_id = store.save_backtest_run(
            result.config,
            result.metrics,
            result.trades,
            model_name=cfg.model.name,
            oos_leakage_warning=result.oos_leakage_warning,
        )
        print(f"Saved backtest run_id={run_id} to {cfg.storage.db_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
