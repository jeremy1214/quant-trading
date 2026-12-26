from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from txf_kronos.core.types import CONTRACT_MULTIPLIERS, ContractType

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "default.yaml"


def _default_awake_windows() -> list[list[str]]:
    return [["08:45", "13:45"], ["15:00", "23:00"]]


def _default_fees_twd() -> dict[str, int]:
    return {"TXF": 50, "MXF": 25, "TMF": 12}


@dataclass(slots=True)
class ModelConfig:
    name: str = "Kronos-small"
    pred_len: int = 6
    sample_count: int = 30
    temperature: float = 1.0
    top_p: float = 0.9
    seed: int = 42
    training_cutoff_date: str = "2025-07-01"
    device: str = "auto"

    def __post_init__(self) -> None:
        if not 4 <= self.pred_len <= 6:
            raise ValueError(f"pred_len must be between 4 and 6, got {self.pred_len}")
        if not 10 <= self.sample_count <= 100:
            raise ValueError(f"sample_count must be between 10 and 100, got {self.sample_count}")


@dataclass(slots=True)
class SessionConfig:
    timezone: str = "Asia/Taipei"
    awake_windows: list[list[str]] = field(default_factory=_default_awake_windows)


@dataclass(slots=True)
class SignalConfig:
    min_net_expected_pts: float = 25.0
    min_win_prob: float = 0.60
    max_dispersion_ratio: float = 1.8
    min_rr_ratio: float = 1.0
    entry_tolerance_pts: float = 15.0
    sl_atr_min: float = 0.8
    sl_atr_max: float = 2.5
    sl_mae_quantile: float = 0.80
    tp_mfe_quantile: float = 0.60
    expiry_minutes: int = 15
    chase_limit_pts: float = 30.0

    def __post_init__(self) -> None:
        if not 0 < self.min_win_prob < 1:
            raise ValueError(f"min_win_prob must be between 0 and 1, got {self.min_win_prob}")


@dataclass(slots=True)
class CostsConfig:
    tax_rate: float = 0.00002
    slippage_pts: float = 2.0
    fees_twd: dict[str, int] = field(default_factory=_default_fees_twd)

    def __post_init__(self) -> None:
        unknown = [k for k in self.fees_twd if k not in CONTRACT_MULTIPLIERS]
        if unknown:
            raise ValueError(f"Unknown contract keys in fees_twd: {unknown}")


@dataclass(slots=True)
class RiskConfig:
    account_equity_twd: float | None = None
    risk_per_trade_pct: float = 0.01
    default_contract: ContractType = "TMF"
    max_contracts: int = 10

    def __post_init__(self) -> None:
        if self.default_contract not in CONTRACT_MULTIPLIERS:
            raise ValueError(
                f"default_contract must be one of {tuple(CONTRACT_MULTIPLIERS)}, "
                f"got {self.default_contract!r}"
            )


@dataclass(slots=True)
class StorageConfig:
    db_path: str = "data/txf_kronos.db"
    events_csv: str = "config/events.csv"


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    costs: CostsConfig = field(default_factory=CostsConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key) or {}
    if not isinstance(val, dict):
        raise ValueError(f"Config section '{key}' must be a mapping")
    return val


def load_config(path: Path | None = None) -> AppConfig:
    if path is None:
        if not _DEFAULT_CONFIG_PATH.exists():
            return AppConfig()
        target = _DEFAULT_CONFIG_PATH
    else:
        target = Path(path)

    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {target} must contain a YAML mapping")

    return AppConfig(
        model=ModelConfig(**_section(raw, "model")),
        session=SessionConfig(**_section(raw, "session")),
        signal=SignalConfig(**_section(raw, "signal")),
        costs=CostsConfig(**_section(raw, "costs")),
        risk=RiskConfig(**_section(raw, "risk")),
        storage=StorageConfig(**_section(raw, "storage")),
    )


def save_config(cfg: AppConfig, path: Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(asdict(cfg), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
