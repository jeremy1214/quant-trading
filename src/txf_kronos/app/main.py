from __future__ import annotations

import streamlit as st

from txf_kronos.app._shared import load_runtime, probe_gpu_status
from txf_kronos.core.data.txf_session import to_taipei_ts

st.set_page_config(page_title="TXF Kronos 機率訊號儀表板", layout="wide")
st.title("TXF Kronos 機率訊號與回測儀表板")
st.caption("台指期 1H 機率路徑推論、零前視偏誤回測、人工覆盤與本地資料管理（V1）")

cfg, store, _ = load_runtime()
bars = store.load_bars()
gpu_ok, gpu_msg = probe_gpu_status()

c1, c2, c3 = st.columns(3)
c1.metric("已載入 K 線數", f"{len(bars):,}")
if bars:
    start_s = to_taipei_ts(bars[0].close_ts).strftime("%Y-%m-%d %H:%M")
    end_s = to_taipei_ts(bars[-1].close_ts).strftime("%Y-%m-%d %H:%M")
    c2.metric("資料期間", f"{start_s} ~ {end_s}")
else:
    c2.metric("資料期間", "尚未匯入")
c3.metric("SQLite 資料庫", store.db_path.name)

st.text(f"資料庫完整路徑：{store.db_path}")
if gpu_ok:
    st.success(f"推論環境：{gpu_msg}")
else:
    st.info(f"推論環境：{gpu_msg}")

if not bars:
    st.warning("目前資料庫尚無 TXF K 線資料，請先前往「資料與設定中心」匯入 CSV。")

st.subheader("功能導覽")
nav_items = [
    ("pages/1_signal_replay.py", "訊號檢視與回放", "檢視單筆決策卡、扇形機率分布與實際後續 K 線對照"),
    ("pages/2_backtest_compare.py", "樣本外回測與模型比較", "設定門檻與滑價執行零前視回測並比較已存模型結果"),
    ("pages/3_trade_journal.py", "人工覆盤日誌", "比較系統全跟理論績效與實際跟單績效、紀錄偏差標籤"),
    ("pages/4_data_settings.py", "資料與設定中心", "匯入 CSV、編輯重大事件表與 default.yaml 風控參數"),
]
cols = st.columns(2)
for idx, (page_path, title, desc) in enumerate(nav_items):
    with cols[idx % 2]:
        with st.container(border=True):
            st.page_link(page_path, label=f"**{title}**")
            st.caption(desc)
