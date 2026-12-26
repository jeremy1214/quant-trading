from __future__ import annotations

from txf_kronos.core.types import CONTRACT_MULTIPLIERS, ContractType, PositionSizing


def calculate_position_sizing(
    equity_twd: float | None,
    risk_pct: float,
    sl_pts: float,
    contract_type: ContractType,
    max_contracts: int,
) -> PositionSizing:
    """Compute risk-budgeted contract count and warnings for a stop distance."""
    if contract_type not in CONTRACT_MULTIPLIERS:
        raise ValueError(f"Unknown contract_type: {contract_type!r}")
    mult = CONTRACT_MULTIPLIERS[contract_type]

    if equity_twd is None or equity_twd <= 0:
        return PositionSizing(
            contract_type=contract_type,
            recommended_contracts=0,
            risk_budget_twd=0.0,
            per_contract_risk_twd=sl_pts * mult,
            warning="未設定帳戶資金，僅顯示點數風控",
        )

    risk_budget = equity_twd * risk_pct
    if sl_pts <= 0:
        return PositionSizing(
            contract_type=contract_type,
            recommended_contracts=0,
            risk_budget_twd=risk_budget,
            per_contract_risk_twd=0.0,
            warning="停損點數無效，無法計算口數",
        )

    per_contract_risk = sl_pts * mult
    raw_lots = max(0, int(risk_budget // per_contract_risk))
    lots = min(max(0, max_contracts), raw_lots)
    warning = "風險超出單口上限，建議觀望或改用微台" if lots == 0 else None
    return PositionSizing(
        contract_type=contract_type,
        recommended_contracts=lots,
        risk_budget_twd=risk_budget,
        per_contract_risk_twd=per_contract_risk,
        warning=warning,
    )
