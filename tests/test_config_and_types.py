from pathlib import Path
import pytest
import yaml

from txf_kronos.core.config import (
    AppConfig,
    CostsConfig,
    ModelConfig,
    RiskConfig,
    SessionConfig,
    SignalConfig,
    StorageConfig,
    load_config,
    save_config,
)
from txf_kronos.core.types import (
    CONTRACT_MULTIPLIERS,
    BacktestConfig,
    BacktestMetrics,
    BacktestTrade,
    Bar,
    ConfidenceTier,
    ContractType,
    DataQualityReport,
    DecisionCard,
    EventWarning,
    ForecastPaths,
    JournalEntry,
    PositionSizing,
    SignalDirection,
    SignalStatus,
)


def test_load_default_config_matches_spec() -> None:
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
    assert load_config() == cfg


def test_config_rejects_out_of_range_pred_len(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml.safe_dump({"model": {"pred_len": 12}}), encoding="utf-8")
    with pytest.raises(ValueError, match="pred_len"):
        load_config(bad_yaml)


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.risk.account_equity_twd = 300_000.0
    out_path = tmp_path / "roundtrip.yaml"
    save_config(cfg, out_path)
    reloaded = load_config(out_path)
    assert reloaded == cfg
    assert reloaded.risk.account_equity_twd == 300_000.0


def test_partial_config_construction_and_validation() -> None:
    m = ModelConfig(name="Kronos-small", pred_len=6, sample_count=15, seed=7)
    assert m.temperature == 1.0
    assert AppConfig().risk.default_contract == "TMF"

    with pytest.raises(ValueError, match="sample_count"):
        ModelConfig(sample_count=5)
    with pytest.raises(ValueError, match="min_win_prob"):
        SignalConfig(min_win_prob=1.0)
    with pytest.raises(ValueError, match="default_contract"):
        RiskConfig(default_contract="XYZ")  # type: ignore[arg-type]


def test_shared_types_defaults() -> None:
    bt = BacktestConfig()
    assert bt.contract_type == "TMF"
    assert bt.awake_only_entry is True
    assert bt.allow_reverse_exit is False
