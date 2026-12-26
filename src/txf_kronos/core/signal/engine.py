from __future__ import annotations

import math

import numpy as np

from txf_kronos.core.config import AppConfig
from txf_kronos.core.data.rollover import build_local_context_window
from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.events.calendar import EventCalendar
from txf_kronos.core.signal.filters import AwakeWindowMarker, SignalFilter
from txf_kronos.core.signal.sizing import calculate_position_sizing
from txf_kronos.core.types import (
    CONTRACT_MULTIPLIERS,
    Bar,
    ConfidenceTier,
    ContractType,
    DecisionCard,
    ForecastPaths,
    SignalDirection,
)


def _compute_atr14(bars: list[Bar], end_idx: int) -> float:
    ctx = build_local_context_window(bars, end_idx, max_len=20)
    highs = ctx["high"].to_numpy(dtype=float)
    lows = ctx["low"].to_numpy(dtype=float)
    closes = ctx["close"].to_numpy(dtype=float)
    if len(closes) == 1:
        return float(highs[0] - lows[0])
    tr = np.maximum.reduce(
        [
            highs[1:] - lows[1:],
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:] - closes[:-1]),
        ]
    )
    return float(np.mean(tr[-14:]))


class SignalEngine:
    """Evaluates Monte Carlo forecast paths into a gated, sized DecisionCard."""

    def __init__(
        self,
        config: AppConfig,
        calendar: EventCalendar | None = None,
        filters: list[SignalFilter] | None = None,
    ) -> None:
        self.config = config
        self.calendar = calendar
        self.filters = list(filters) if filters is not None else []

    def estimate_roundtrip_cost_pts(
        self,
        price: float,
        contract_type: ContractType | None = None,
        slippage_pts: float | None = None,
    ) -> float:
        ct = contract_type or self.config.risk.default_contract
        if ct not in CONTRACT_MULTIPLIERS:
            raise ValueError(f"Unknown contract_type: {ct!r}")
        mult = CONTRACT_MULTIPLIERS[ct]
        slip = self.config.costs.slippage_pts if slippage_pts is None else slippage_pts
        fee_twd = float(self.config.costs.fees_twd.get(ct, 0))
        tax_rate = self.config.costs.tax_rate
        return float(2.0 * slip + (2.0 * fee_twd + 2.0 * price * mult * tax_rate) / mult)

    def evaluate(
        self, bars: list[Bar], end_idx: int, forecast: ForecastPaths
    ) -> DecisionCard:
        if not bars or not (0 <= end_idx < len(bars)):
            raise IndexError(f"end_idx {end_idx} out of range for {len(bars)} bars")
        paths = np.asarray(forecast.ohlc_paths, dtype=float)
        if paths.ndim != 3 or paths.shape[0] == 0 or paths.shape[1] == 0 or paths.shape[2] != 4:
            raise ValueError(f"ohlc_paths must have shape (N, H, 4), got {paths.shape}")

        bar = bars[end_idx]
        bar_ts = to_taipei_ts(bar.close_ts)
        p0 = float(bar.raw_close)
        horizon = int(paths.shape[1])

        c_h = paths[:, -1, 3]
        returns = c_h - p0
        median_ret = float(np.median(returns))
        mean_ret = float(np.mean(returns))

        cand_dir: SignalDirection
        if median_ret > 0:
            cand_dir = "LONG"
        elif median_ret < 0:
            cand_dir = "SHORT"
        else:
            cand_dir = "FLAT"

        est_cost_pts = self.estimate_roundtrip_cost_pts(p0)
        net_expected_pts = 0.0 if cand_dir == "FLAT" else abs(median_ret) - est_cost_pts
        if cand_dir == "LONG":
            win_prob = float(np.mean(returns > 0))
        elif cand_dir == "SHORT":
            win_prob = float(np.mean(returns < 0))
        else:
            win_prob = 0.0

        dispersion_iqr = float(np.percentile(c_h, 75) - np.percentile(c_h, 25))
        atr = _compute_atr14(bars, end_idx)
        sig_cfg = self.config.signal
        rejection_reasons: list[str] = []

        if atr <= 1e-6:
            dispersion_ratio = 0.0 if dispersion_iqr == 0.0 else float("inf")
            rejection_reasons.append("低波動/ATR為零")
        else:
            dispersion_ratio = dispersion_iqr / (atr * math.sqrt(horizon))

        if cand_dir == "FLAT" or atr <= 1e-6:
            sl_pts = 0.0
            tp_pts = 0.0
            rr_ratio = 0.0
        else:
            path_highs = paths[:, :, 1]
            path_lows = paths[:, :, 2]
            if cand_dir == "LONG":
                mae = np.maximum(0.0, p0 - np.min(path_lows, axis=1))
                mfe = np.maximum(0.0, np.max(path_highs, axis=1) - p0)
            else:
                mae = np.maximum(0.0, np.max(path_highs, axis=1) - p0)
                mfe = np.maximum(0.0, p0 - np.min(path_lows, axis=1))

            raw_sl = float(np.quantile(mae, sig_cfg.sl_mae_quantile))
            sl_pts = min(sig_cfg.sl_atr_max * atr, max(sig_cfg.sl_atr_min * atr, raw_sl))
            raw_tp = float(np.quantile(mfe, sig_cfg.tp_mfe_quantile))
            tp_pts = max(0.0, raw_tp, abs(median_ret))
            rr_ratio = tp_pts / sl_pts if sl_pts > 0 else 0.0

        if net_expected_pts < sig_cfg.min_net_expected_pts:
            rejection_reasons.append(
                f"淨期望報酬不足 ({net_expected_pts:.1f} < {sig_cfg.min_net_expected_pts:.1f} pts)"
            )
        if win_prob < sig_cfg.min_win_prob:
            rejection_reasons.append(
                f"方向勝率不足 ({win_prob:.1%} < {sig_cfg.min_win_prob:.1%})"
            )
        if dispersion_ratio > sig_cfg.max_dispersion_ratio:
            rejection_reasons.append(
                f"路徑離散度過高 ({dispersion_ratio:.2f} > {sig_cfg.max_dispersion_ratio:.2f})"
            )
        if rr_ratio < sig_cfg.min_rr_ratio:
            rejection_reasons.append(
                f"風險報酬比不足 ({rr_ratio:.2f} < {sig_cfg.min_rr_ratio:.2f})"
            )

        if rejection_reasons or cand_dir == "FLAT":
            direction: SignalDirection = "FLAT"
            confidence_tier: ConfidenceTier = "NONE"
            stop_loss_price = p0
            take_profit_price = p0
        else:
            direction = cand_dir
            if (
                win_prob >= 0.72
                and net_expected_pts >= 2.0 * sig_cfg.min_net_expected_pts
                and dispersion_ratio <= 1.2
            ):
                confidence_tier = "A"
            elif win_prob >= 0.65 and dispersion_ratio <= 1.5:
                confidence_tier = "B"
            else:
                confidence_tier = "C"

            if direction == "LONG":
                stop_loss_price = p0 - sl_pts
                take_profit_price = p0 + tp_pts
            else:
                stop_loss_price = p0 + sl_pts
                take_profit_price = p0 - tp_pts

        window_end = (
            forecast.future_timestamps[-1] if forecast.future_timestamps else bar_ts
        )
        event_warnings = (
            self.calendar.warnings_for_window(bar_ts, window_end)
            if self.calendar is not None
            else []
        )

        risk_cfg = self.config.risk
        sizing = (
            calculate_position_sizing(
                risk_cfg.account_equity_twd,
                risk_cfg.risk_per_trade_pct,
                sl_pts,
                risk_cfg.default_contract,
                risk_cfg.max_contracts,
            )
            if (direction != "FLAT" or risk_cfg.account_equity_twd is not None)
            else None
        )

        card = DecisionCard(
            signal_id=f"sig_{bar_ts.strftime('%Y%m%d%H%M')}_{forecast.model_name}",
            model_name=forecast.model_name,
            bar_close_ts=bar_ts,
            direction=direction,
            status="ACTIVE",
            confidence_tier=confidence_tier,
            current_price=p0,
            expected_return_pts=median_ret,
            mean_return_pts=mean_ret,
            net_expected_pts=net_expected_pts,
            win_prob=win_prob,
            dispersion_iqr=dispersion_iqr,
            dispersion_ratio=dispersion_ratio,
            entry_low=p0 - sig_cfg.entry_tolerance_pts,
            entry_high=p0 + sig_cfg.entry_tolerance_pts,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            sl_pts=sl_pts,
            tp_pts=tp_pts,
            rr_ratio=rr_ratio,
            expiry_minutes=sig_cfg.expiry_minutes,
            chase_limit_pts=sig_cfg.chase_limit_pts,
            rejection_reasons=rejection_reasons,
            event_warnings=event_warnings,
            sizing=sizing,
        )

        card = AwakeWindowMarker(self.config.session.awake_windows).apply(
            card, bars, end_idx
        )
        for flt in self.filters:
            card = flt.apply(card, bars, end_idx)
        return card
