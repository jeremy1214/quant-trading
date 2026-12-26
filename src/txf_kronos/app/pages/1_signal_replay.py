from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import streamlit as st

from txf_kronos.app._shared import (
    MODEL_CHOICES,
    build_runner,
    load_runtime,
    probe_gpu_status,
)
from txf_kronos.app.charts import build_signal_fan_chart
from txf_kronos.core.data.txf_session import to_taipei_ts
from txf_kronos.core.signal.engine import SignalEngine

st.set_page_config(page_title="訊號檢視與回放", layout="wide")
st.title("訊號檢視與回放")

cfg, store, calendar = load_runtime()
bars = store.load_bars()
if not bars:
    st.warning("尚未匯入 K 線資料，請先前往「資料與設定中心」匯入 CSV。")
    st.stop()

gpu_ok, gpu_msg = probe_gpu_status()

with st.sidebar:
    st.header("回放參數")
    model_idx = MODEL_CHOICES.index(cfg.model.name) if cfg.model.name in MODEL_CHOICES else 1
    model_name = st.selectbox("模型", MODEL_CHOICES, index=model_idx)
    use_demo = st.toggle(
        "使用本地示範模擬後端 (免 PyTorch/GPU)",
        value=not gpu_ok,
        help="開啟時使用確定性模擬路徑供介面測試，且不會寫入真實推論快取。",
    )
    if not gpu_ok and not use_demo:
        st.caption(gpu_msg)

    labels = [to_taipei_ts(b.close_ts).strftime("%Y-%m-%d %H:%M") + f" ({b.session})" for b in bars]
    selected_idx = st.selectbox(
        "K 線收盤時間",
        options=list(range(len(bars))),
        index=len(bars) - 1,
        format_func=lambda i: labels[i],
    )

    with st.expander("推論採樣設定"):
        pred_len = st.slider("預測根數 (pred_len)", 4, 6, int(cfg.model.pred_len))
        sample_count = st.slider("樣本路徑數", 10, 100, int(cfg.model.sample_count))
        temperature = st.number_input("temperature", min_value=0.1, max_value=2.0, value=float(cfg.model.temperature), step=0.1)
        top_p = st.number_input("top_p", min_value=0.1, max_value=1.0, value=float(cfg.model.top_p), step=0.05)
        seed = st.number_input("seed", value=int(cfg.model.seed), step=1)

    run_btn = st.button("產生 / 檢視訊號", type="primary", use_container_width=True)

cfg_fp = hashlib.blake2b(
    json.dumps(asdict(cfg), sort_keys=True, default=str).encode("utf-8"),
    digest_size=8,
).hexdigest()
events_fp = hashlib.blake2b(
    json.dumps(calendar.custom_events, sort_keys=True, default=str).encode("utf-8"),
    digest_size=8,
).hexdigest()
run_key = (
    selected_idx,
    len(bars),
    bars[selected_idx].close_ts.isoformat(),
    model_name,
    use_demo,
    pred_len,
    sample_count,
    temperature,
    top_p,
    int(seed),
    cfg_fp,
    events_fp,
)
if run_btn or st.session_state.get("replay_key") != run_key:
    try:
        runner = build_runner(
            cfg,
            store,
            model_name=model_name,
            use_demo=use_demo,
            pred_len=pred_len,
            sample_count=sample_count,
            temperature=temperature,
            top_p=top_p,
            seed=int(seed),
        )
        with st.spinner("正在推論機率路徑…"):
            forecast = runner.forecast_at(bars, selected_idx)
        card = SignalEngine(cfg, calendar=calendar).evaluate(bars, selected_idx, forecast)
        leakage = runner.is_before_training_cutoff(bars[selected_idx].close_ts)
        st.session_state["replay_key"] = run_key
        st.session_state["replay_payload"] = (forecast, card, leakage, use_demo)
    except (RuntimeError, ValueError, ImportError) as exc:
        st.error(f"無法執行推論：{exc}\n\n可切換左側「使用本地示範模擬後端」先體驗儀表板。")
        st.stop()

forecast, card, is_leakage, payload_demo = st.session_state["replay_payload"]

if payload_demo:
    st.info("目前顯示的是 **本地示範模擬 (Demo)** 結果，並非真實 Kronos 權重推論。")
if is_leakage:
    st.error(
        f"樣本外洩漏警告：所選 K 線早於模型訓練截止日 ({cfg.model.training_cutoff_date})，結果僅供除錯參考。"
    )

for warn in card.event_warnings:
    ts_str = to_taipei_ts(warn.event_time).strftime("%Y-%m-%d %H:%M")
    st.warning(f"[{warn.severity}] {warn.source} 事件警告 ({ts_str})：{warn.title}")

st.subheader("決策卡")
h1, h2, h3, h4 = st.columns(4)
h1.metric("方向", card.direction)
h2.metric("狀態", card.status)
h3.metric("信心等級", card.confidence_tier)
h4.metric("現價", f"{card.current_price:,.1f}")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("淨期望報酬 (pts)", f"{card.net_expected_pts:+.1f}")
m2.metric("方向勝率", f"{card.win_prob:.1%}")
m3.metric("IQR / 離散度比", f"{card.dispersion_iqr:.1f} / {card.dispersion_ratio:.2f}")
m4.metric("風報比 (R:R)", f"{card.rr_ratio:.2f}")
m5.metric("有效期限 / 追價上限", f"{card.expiry_minutes} 分 / {card.chase_limit_pts:.0f} 點")

with st.container(border=True):
    d1, d2, d3 = st.columns(3)
    d1.write(f"**建議進場區間：** {card.entry_low:,.1f} ~ {card.entry_high:,.1f}")
    d2.write(f"**停損 (SL)：** {card.stop_loss_price:,.1f} ({card.sl_pts:.1f} pts)")
    d3.write(f"**停利 (TP)：** {card.take_profit_price:,.1f} ({card.tp_pts:.1f} pts)")
    if card.sizing is not None:
        sizing = card.sizing
        st.write(
            f"**口數建議 ({sizing.contract_type})：** {sizing.recommended_contracts} 口"
            f"（單口風險 {sizing.per_contract_risk_twd:,.0f} TWD）"
        )
        if sizing.warning:
            st.caption(f"風控提示：{sizing.warning}")

if card.direction == "FLAT" and card.rejection_reasons:
    st.error("觀望原因：" + "；".join(card.rejection_reasons))

if st.button("儲存此訊號至資料庫"):
    row_id = store.save_signal(card)
    st.success(f"已儲存訊號 #{row_id}（{card.signal_id}）")

c_opt1, c_opt2 = st.columns(2)
show_sample_paths = c_opt1.checkbox("顯示個別模擬路徑", value=False)
future_bars = bars[selected_idx + 1 : selected_idx + 1 + len(forecast.future_timestamps)]
show_actual = c_opt2.checkbox(
    "疊加實際後續 K 線",
    value=bool(future_bars),
    disabled=not future_bars,
)

fig = build_signal_fan_chart(
    history_bars=bars[: selected_idx + 1],
    forecast=forecast,
    card=card,
    actual_future_bars=future_bars if show_actual else None,
    show_sample_paths=show_sample_paths,
)
st.plotly_chart(fig, use_container_width=True)
