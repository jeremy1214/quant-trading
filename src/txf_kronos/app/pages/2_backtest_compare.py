from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date

import pandas as pd
import streamlit as st

from txf_kronos.app._shared import (
    CONTRACT_TYPES,
    MODEL_CHOICES,
    build_runner,
    load_runtime,
    probe_gpu_status,
)
from txf_kronos.app.charts import build_equity_and_drawdown_chart
from txf_kronos.core.backtest.simulator import BacktestEngine
from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.signal.engine import SignalEngine
from txf_kronos.core.types import BacktestConfig

st.set_page_config(page_title="樣本外回測與模型比較", layout="wide")
st.title("樣本外回測與模型比較")

cfg, store, calendar = load_runtime()
bars = store.load_bars()
if not bars:
    st.warning("尚未匯入 K 線資料，請先前往「資料與設定中心」匯入 CSV。")
    st.stop()

gpu_ok, _ = probe_gpu_status()
bar_dates = [to_taipei_ts(b.close_ts).date() for b in bars]
min_date, max_date = bar_dates[0], bar_dates[-1]
cutoff_date = date.fromisoformat(cfg.model.training_cutoff_date)

with st.container(border=True):
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    model_idx = MODEL_CHOICES.index(cfg.model.name) if cfg.model.name in MODEL_CHOICES else 1
    model_name = r1c1.selectbox("模型", MODEL_CHOICES, index=model_idx)
    use_demo = r1c2.toggle("使用本地示範模擬後端 (Demo)", value=not gpu_ok)
    contract_type = r1c3.selectbox(
        "合約規格",
        CONTRACT_TYPES,
        index=CONTRACT_TYPES.index(cfg.risk.default_contract),
    )
    slippage_pts = r1c4.number_input(
        "單邊滑價 (pts)", min_value=0.0, value=float(cfg.costs.slippage_pts), step=0.5
    )

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    start_d = r2c1.date_input("開始日期", value=min_date, min_value=min_date, max_value=max_date)
    end_d = r2c2.date_input("結束日期", value=max_date, min_value=min_date, max_value=max_date)
    awake_only = r2c3.toggle("僅限清醒時段進場", value=True)
    allow_reverse = r2c4.toggle("允許反向訊號出場", value=False)

    if start_d < cutoff_date:
        st.error(
            f"樣本外洩漏警告 (OOS Leakage)：開始日期 {start_d} 早於訓練截止日 {cutoff_date}，回測績效可能高估。"
        )

    r3c1, r3c2, r3c3, r3c4 = st.columns(4)
    min_net_pts = r3c1.number_input(
        "最低淨期望報酬 (pts)", min_value=0.0, value=float(cfg.signal.min_net_expected_pts), step=5.0
    )
    min_win_prob = r3c2.number_input(
        "最低方向勝率", min_value=0.05, max_value=0.95, value=float(cfg.signal.min_win_prob), step=0.05
    )
    max_disp = r3c3.number_input(
        "最大離散度比", min_value=0.1, value=float(cfg.signal.max_dispersion_ratio), step=0.1
    )
    min_rr = r3c4.number_input(
        "最低風報比", min_value=0.1, value=float(cfg.signal.min_rr_ratio), step=0.1
    )

    run_bt = st.button("執行並儲存回測", type="primary")

if run_bt:
    matching = [i for i, d in enumerate(bar_dates) if start_d <= d <= end_d]
    if not matching:
        st.warning("選定日期範圍內沒有任何 K 線資料。")
    else:
        run_cfg = replace(
            cfg,
            model=replace(cfg.model, name=model_name),
            costs=replace(cfg.costs, slippage_pts=float(slippage_pts)),
            risk=replace(cfg.risk, default_contract=contract_type),
            signal=replace(
                cfg.signal,
                min_net_expected_pts=float(min_net_pts),
                min_win_prob=float(min_win_prob),
                max_dispersion_ratio=float(max_disp),
                min_rr_ratio=float(min_rr),
            ),
        )
        bt_cfg = BacktestConfig(
            start_idx=matching[0],
            end_idx=matching[-1],
            contract_type=contract_type,
            awake_only_entry=awake_only,
            allow_reverse_exit=allow_reverse,
            slippage_pts=float(slippage_pts),
        )
        try:
            runner = build_runner(run_cfg, store, model_name=model_name, use_demo=use_demo)
            engine = BacktestEngine(
                config=run_cfg,
                runner=runner,
                signal_engine=SignalEngine(run_cfg, calendar=calendar),
                calendar=calendar,
            )
            with st.spinner("回測執行中…"):
                result = engine.run(bars, bt_cfg)
            label_name = f"{model_name} (Demo)" if use_demo else model_name
            run_id = store.save_backtest_run(
                bt_cfg,
                result.metrics,
                result.trades,
                model_name=label_name,
                oos_leakage_warning=result.oos_leakage_warning,
            )
            st.session_state["last_backtest"] = (run_id, label_name, result)
            st.success(f"回測完成並已儲存為 Run #{run_id} ({label_name})")
        except (RuntimeError, ValueError, ImportError) as exc:
            st.error(f"回測執行失敗：{exc}\n\n若尚未安裝 PyTorch/Kronos，可切換至 Demo 模式。")

last = st.session_state.get("last_backtest")
if last is not None:
    run_id, label_name, result = last
    m = result.metrics
    st.subheader(f"最新回測結果：Run #{run_id} — {label_name}")
    if result.oos_leakage_warning:
        st.error("此回測包含早於 training_cutoff_date 的資料，請留意樣本內洩漏風險。")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("交易筆數", m.trade_count)
    k2.metric("淨損益 (點)", f"{m.net_pts:+.1f}")
    k3.metric("淨損益 (TWD)", f"{m.net_twd:+,.0f}")
    k4.metric("勝率", f"{m.win_rate:.1%}")
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Profit Factor", f"{m.profit_factor:.2f}")
    k6.metric("期望值 (pts)", f"{m.expectancy_pts:+.1f}")
    k7.metric("最大回撤", f"{m.max_drawdown_pts:.1f} pts ({m.max_drawdown_pct:.2%})")
    k8.metric("Sharpe", f"{m.sharpe_ratio:.2f}")

    st.plotly_chart(
        build_equity_and_drawdown_chart(result.equity_curve_df, result.benchmark_curve_df),
        use_container_width=True,
    )

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**信心等級拆解**")
        if m.by_confidence:
            st.dataframe(pd.DataFrame.from_dict(m.by_confidence, orient="index"), use_container_width=True)
        else:
            st.caption("無成交紀錄")
    with b2:
        st.markdown("**日盤 / 夜盤拆解**")
        if m.by_session:
            st.dataframe(pd.DataFrame.from_dict(m.by_session, orient="index"), use_container_width=True)
        else:
            st.caption("無成交紀錄")

    st.markdown("**成交明細**")
    if result.trades:
        st.dataframe(pd.DataFrame([asdict(t) for t in result.trades]), use_container_width=True)
    else:
        st.caption("無成交紀錄")

st.subheader("已儲存回測比較 (mini / small / base)")
runs = store.list_backtest_runs()
if not runs:
    st.caption("尚無已儲存的回測紀錄。")
else:
    rows = [
        {
            "run_id": r["run_id"],
            "created_at": to_taipei_ts(r["created_at"]).strftime("%Y-%m-%d %H:%M"),
            "model_name": r["model_name"],
            "contract": r["config"].contract_type,
            "slippage": r["config"].slippage_pts,
            "awake_only": r["config"].awake_only_entry,
            "oos_warning": "⚠️" if r["oos_leakage_warning"] else "OK",
            "trades": r["metrics"].trade_count,
            "net_pts": round(r["metrics"].net_pts, 1),
            "net_twd": round(r["metrics"].net_twd, 0),
            "win_rate": round(r["metrics"].win_rate * 100, 1),
            "pf": round(r["metrics"].profit_factor, 2),
            "mdd_pts": round(r["metrics"].max_drawdown_pts, 1),
            "sharpe": round(r["metrics"].sharpe_ratio, 2),
        }
        for r in runs
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    inspect_id = st.selectbox(
        "檢視特定回測成交明細",
        options=[r["run_id"] for r in runs],
        format_func=lambda rid: f"Run #{rid}",
    )
    saved_trades = store.load_backtest_trades(int(inspect_id))
    if saved_trades:
        st.dataframe(pd.DataFrame([asdict(t) for t in saved_trades]), use_container_width=True)
    else:
        st.caption("此回測無成交紀錄。")
