from __future__ import annotations

import importlib.util
import os
import tempfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from txf_kronos.app._shared import (
    CONTRACT_TYPES,
    DEFAULT_CONFIG_PATH,
    MODEL_CHOICES,
    load_runtime,
    probe_gpu_status,
    resolve_repo_path,
)
from txf_kronos.core.config import save_config
from txf_kronos.core.data.csv_provider import CsvDataProvider
from txf_kronos.core.data.validator import validate_bars

st.set_page_config(page_title="資料與設定中心", layout="wide")
st.title("資料與設定中心")

cfg, store, _ = load_runtime()
events_path = resolve_repo_path(cfg.storage.events_csv)

# --- 1. CSV Import ---
st.header("1. CSV 匯入與資料品質報告")
u1, u2 = st.columns([2, 1])
uploaded_csv = u1.file_uploader("上傳 TXF CSV (1H 或 1m)", type=["csv"])
local_csv_str = u1.text_input("或輸入本地 CSV 路徑")
timeframe = u2.selectbox("時間週期", ("auto", "1H", "1m"))

if st.button("匯入 CSV 至 SQLite", type="primary"):
    try:
        if uploaded_csv is not None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir) / uploaded_csv.name
                tmp_path.write_bytes(uploaded_csv.getvalue())
                bars = CsvDataProvider(tmp_path, timeframe=timeframe).fetch_bars()
        elif local_csv_str.strip():
            csv_path = resolve_repo_path(local_csv_str.strip())
            if not csv_path.exists():
                raise FileNotFoundError(f"找不到 CSV 檔案：{csv_path}")
            bars = CsvDataProvider(csv_path, timeframe=timeframe).fetch_bars()
        else:
            st.warning("請先上傳 CSV 或輸入本地路徑。")
            bars = None

        if bars is not None:
            report = validate_bars(bars)
            count = store.upsert_bars(bars)
            st.success(f"成功匯入 {count:,} 筆 K 線至 {store.db_path}")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("總筆數", report.total_bars)
            q2.metric("重複時間戳", len(report.duplicate_timestamps))
            q3.metric("OHLC 異常", report.invalid_ohlc_count)
            q4.metric("缺失 K 線", report.missing_bar_count)
            q5, q6 = st.columns(2)
            q5.metric("換月次數", report.rollover_count)
            q6.metric("急漲急跌異常", len(report.spike_bar_timestamps))
    except (ValueError, FileNotFoundError, OSError) as exc:
        st.error(f"匯入失敗：{exc}")

# --- 2. events.csv Editor ---
st.header("2. 重大事件表 (events.csv)")
event_cols = [
    "event_time_taipei",
    "title",
    "severity",
    "window_before_hours",
    "window_after_hours",
]
if events_path.exists():
    events_df = pd.read_csv(events_path, encoding="utf-8-sig")
    for col in event_cols:
        if col not in events_df.columns:
            events_df[col] = ""
    events_df = events_df[event_cols]
else:
    events_df = pd.DataFrame(columns=event_cols)

edited_events = st.data_editor(
    events_df,
    num_rows="dynamic",
    use_container_width=True,
    key="events_editor",
)
if st.button("儲存重大事件表"):
    events_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = edited_events.copy()
    cleaned["event_time_taipei"] = cleaned["event_time_taipei"].fillna("").astype(str).str.strip()
    cleaned["title"] = cleaned["title"].fillna("").astype(str).str.strip()
    cleaned["severity"] = cleaned["severity"].fillna("MEDIUM").astype(str).str.strip()
    cleaned["window_before_hours"] = pd.to_numeric(cleaned["window_before_hours"], errors="coerce").fillna(0.0)
    cleaned["window_after_hours"] = pd.to_numeric(cleaned["window_after_hours"], errors="coerce").fillna(0.0)
    cleaned = cleaned[(cleaned["event_time_taipei"] != "") & (cleaned["title"] != "")]
    cleaned.to_csv(events_path, index=False, encoding="utf-8")
    store.save_events(cleaned.to_dict(orient="records"))
    st.success(f"已更新 {events_path} 並同步至 SQLite。")

# --- 3. config/default.yaml Editor ---
st.header("3. 風控 / 成本 / 清醒時段設定 (default.yaml)")
with st.form("config_form"):
    st.subheader("模型設定")
    mc1, mc2, mc3, mc4 = st.columns(4)
    model_name = mc1.selectbox(
        "預設模型",
        MODEL_CHOICES,
        index=MODEL_CHOICES.index(cfg.model.name) if cfg.model.name in MODEL_CHOICES else 1,
    )
    pred_len = mc2.number_input("pred_len", min_value=4, max_value=6, value=int(cfg.model.pred_len))
    sample_count = mc3.number_input(
        "sample_count", min_value=10, max_value=100, value=int(cfg.model.sample_count)
    )
    cutoff_str = mc4.text_input("training_cutoff_date", value=cfg.model.training_cutoff_date)

    st.subheader("交易成本與風險")
    cc1, cc2, cc3, cc4 = st.columns(4)
    tax_rate = cc1.number_input("期交稅率", value=float(cfg.costs.tax_rate), format="%.6f")
    slippage_pts = cc2.number_input("預設滑價 (pts)", value=float(cfg.costs.slippage_pts), step=0.5)
    default_contract = cc3.selectbox(
        "預設合約",
        CONTRACT_TYPES,
        index=CONTRACT_TYPES.index(cfg.risk.default_contract),
    )
    max_contracts = cc4.number_input("最大口數", min_value=1, value=int(cfg.risk.max_contracts))

    fc1, fc2, fc3 = st.columns(3)
    fee_txf = fc1.number_input("大台手續費 (TWD/口)", min_value=0, value=int(cfg.costs.fees_twd.get("TXF", 50)))
    fee_mxf = fc2.number_input("小台手續費 (TWD/口)", min_value=0, value=int(cfg.costs.fees_twd.get("MXF", 25)))
    fee_tmf = fc3.number_input("微台手續費 (TWD/口)", min_value=0, value=int(cfg.costs.fees_twd.get("TMF", 12)))

    rc1, rc2 = st.columns(2)
    eq_raw = rc1.text_input(
        "帳戶資金 TWD (留空表示不啟用口數建議)",
        value="" if cfg.risk.account_equity_twd is None else str(cfg.risk.account_equity_twd),
    )
    risk_pct = rc2.number_input(
        "單筆風險比例", min_value=0.001, max_value=0.2, value=float(cfg.risk.risk_per_trade_pct), step=0.005, format="%.3f"
    )

    st.subheader("清醒可下單時段 (每行 HH:MM-HH:MM)")
    awake_text = st.text_area(
        "awake_windows",
        value="\n".join(f"{w[0]}-{w[1]}" for w in cfg.session.awake_windows),
        height=90,
    )
    save_cfg_btn = st.form_submit_button("儲存設定至 default.yaml", type="primary")

if save_cfg_btn:
    try:
        parsed_windows = [
            [part.strip() for part in line.split("-", 1)]
            for line in awake_text.splitlines()
            if line.strip()
        ]
        if any(len(w) != 2 or not w[0] or not w[1] for w in parsed_windows):
            raise ValueError("每個清醒時段必須符合 HH:MM-HH:MM 格式。")
        date.fromisoformat(cutoff_str.strip())
        equity_val = float(eq_raw.strip()) if eq_raw.strip() else None
        new_cfg = replace(
            cfg,
            model=replace(
                cfg.model,
                name=model_name,
                pred_len=int(pred_len),
                sample_count=int(sample_count),
                training_cutoff_date=cutoff_str.strip(),
            ),
            session=replace(cfg.session, awake_windows=parsed_windows),
            costs=replace(
                cfg.costs,
                tax_rate=float(tax_rate),
                slippage_pts=float(slippage_pts),
                fees_twd={"TXF": int(fee_txf), "MXF": int(fee_mxf), "TMF": int(fee_tmf)},
            ),
            risk=replace(
                cfg.risk,
                account_equity_twd=equity_val,
                risk_per_trade_pct=float(risk_pct),
                default_contract=default_contract,
                max_contracts=int(max_contracts),
            ),
        )
        save_config(new_cfg, DEFAULT_CONFIG_PATH)
        st.success(f"設定已寫入 {DEFAULT_CONFIG_PATH}")
    except ValueError as exc:
        st.error(f"設定驗證失敗：{exc}")

# --- 4. V2 Readiness Panel ---
st.header("4. V2 擴充與環境就緒狀態")
gpu_ok, gpu_msg = probe_gpu_status()
has_shioaji = importlib.util.find_spec("shioaji") is not None
has_tg = bool(os.getenv("TELEGRAM_BOT_TOKEN"))
has_discord = bool(os.getenv("DISCORD_WEBHOOK_URL"))

status_rows = [
    {"元件": "PyTorch / CUDA / Kronos", "狀態": "就緒" if gpu_ok else "未就緒", "說明": gpu_msg},
    {
        "元件": "Shioaji 券商即時行情 (V2)",
        "狀態": "已安裝套件" if has_shioaji else "未啟用 (V2 預留)",
        "說明": "透過 LiveDataProvider Protocol 擴充，目前僅使用 CSV。",
    },
    {
        "元件": "Telegram / Discord 推播 (V2)",
        "狀態": "已偵測環境變數" if (has_tg or has_discord) else "未啟用 (V2 預留)",
        "說明": "透過 Notifier Protocol 擴充（需設定 TELEGRAM_BOT_TOKEN 或 DISCORD_WEBHOOK_URL）。",
    },
]
st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)
