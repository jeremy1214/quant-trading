from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime

import pandas as pd
import streamlit as st

from txf_kronos.app._shared import CONTRACT_TYPES, DEVIATION_TAGS, load_runtime
from txf_kronos.core.data.txf_session import TAIPEI_TZ
from txf_kronos.core.storage.journal_analytics import compute_journal_comparison
from txf_kronos.core.types import CONTRACT_MULTIPLIERS, JournalEntry

st.set_page_config(page_title="人工覆盤日誌", layout="wide")
st.title("人工覆盤日誌")

cfg, store, _ = load_runtime()
runs = store.list_backtest_runs()
entries = store.list_journal_entries()

c_top1, c_top2 = st.columns([2, 1])
if runs:
    run_id = c_top1.selectbox(
        "基準回測 Run",
        options=[r["run_id"] for r in runs],
        format_func=lambda rid: next(
            f"Run #{r['run_id']} | {r['model_name']} | 淨點數 {r['metrics'].net_pts:+.1f}"
            for r in runs
            if r["run_id"] == rid
        ),
    )
    canonical_trades = store.load_backtest_trades(int(run_id))
else:
    c_top1.info("尚無回測紀錄，目前僅顯示手動/自主交易日誌。")
    canonical_trades = []

ref_contract = c_top2.selectbox(
    "理論績效換算合約",
    CONTRACT_TYPES,
    index=CONTRACT_TYPES.index(cfg.risk.default_contract),
)

canonical_signal_ids = {t.signal_id for t in canonical_trades}
scoped_entries = [
    e
    for e in entries
    if not (e.signal_id or "").strip() or e.signal_id in canonical_signal_ids
]
summary = compute_journal_comparison(canonical_trades, scoped_entries, ref_contract=ref_contract)

st.subheader("系統全跟理論績效 vs. 實際跟單績效")
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "系統理論淨損益 (點)",
    f"{summary.system_net_pts:+.1f}",
    delta=f"{summary.system_trade_count} 筆 / 勝率 {summary.system_win_rate:.1%}",
)
k2.metric("系統理論淨損益 (TWD)", f"{summary.system_ref_twd:+,.0f} ({ref_contract})")
k3.metric(
    "實際跟單淨損益 (點)",
    f"{summary.actual_net_pts:+.1f}",
    delta=f"{summary.actual_followed_count} 筆 / 勝率 {summary.actual_win_rate:.1%}",
)
k4.metric("實際跟單淨損益 (TWD)", f"{summary.actual_net_twd:+,.0f}")

m1, m2, m3 = st.columns(3)
m1.metric("漏掉的好單", f"{summary.missed_good_count} 筆", delta=f"{summary.missed_good_pts:.1f} pts")
m2.metric("躲掉的壞單", f"{summary.dodged_bad_count} 筆", delta=f"{summary.dodged_bad_pts:.1f} pts")
m3.metric("自主單筆數", summary.discretionary_count)

if summary.deviation_breakdown:
    st.markdown("**執行偏差標籤統計**")
    st.dataframe(
        pd.DataFrame(
            [{"標籤": k, "次數": v} for k, v in summary.deviation_breakdown.items()]
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("新增 / 更新覆盤紀錄")
signal_options = [""] + [t.signal_id for t in canonical_trades]
with st.form("journal_form", clear_on_submit=True):
    f1, f2, f3, f4 = st.columns(4)
    selected_sig = f1.selectbox(
        "關聯系統訊號",
        options=signal_options,
        format_func=lambda sid: "自主單 (無系統訊號)" if sid == "" else sid,
    )
    followed = f2.checkbox("已跟單（自主單自動設為否）", value=True)
    direction = f3.selectbox("方向", ("LONG", "SHORT", "FLAT"))
    contract_type = f4.selectbox(
        "合約", CONTRACT_TYPES, index=CONTRACT_TYPES.index(cfg.risk.default_contract)
    )

    g1, g2, g3, g4 = st.columns(4)
    contracts = g1.number_input("口數", min_value=1, value=1, step=1)
    entry_px_raw = g2.text_input("實際進場價 (選填)")
    exit_px_raw = g3.text_input("實際出場價 (選填)")
    deviation_tag = g4.selectbox("偏差標籤", DEVIATION_TAGS)

    notes = st.text_area("覆盤備註", placeholder="記錄進出場理由、情緒或與訊號差異")
    submitted = st.form_submit_button("儲存覆盤紀錄", type="primary")

if submitted:
    try:
        actual_entry = float(entry_px_raw) if entry_px_raw.strip() else None
        actual_exit = float(exit_px_raw) if exit_px_raw.strip() else None
    except ValueError:
        st.error("進場價與出場價必須為有效數字或留空。")
    else:
        pnl_pts: float | None = None
        pnl_twd: float | None = None
        if actual_entry is not None and actual_exit is not None and direction in ("LONG", "SHORT"):
            pnl_pts = (
                actual_exit - actual_entry
                if direction == "LONG"
                else actual_entry - actual_exit
            )
            pnl_twd = pnl_pts * CONTRACT_MULTIPLIERS[contract_type] * int(contracts)

        existing_by_sig = {
            e.signal_id: e.entry_id
            for e in reversed(entries)
            if (e.signal_id or "").strip()
        }
        is_discretionary = not selected_sig.strip()
        entry_id = (
            f"j_{uuid.uuid4().hex[:10]}"
            if is_discretionary
            else existing_by_sig.get(selected_sig, f"j_{uuid.uuid4().hex[:10]}")
        )
        entry = JournalEntry(
            entry_id=entry_id,
            signal_id=selected_sig,
            entry_ts=datetime.now(TAIPEI_TZ),
            followed=False if is_discretionary else bool(followed),
            direction=direction,
            contract_type=contract_type,
            contracts=int(contracts),
            actual_entry_price=actual_entry,
            actual_exit_price=actual_exit,
            actual_pnl_pts=pnl_pts,
            actual_pnl_twd=pnl_twd,
            deviation_tag=deviation_tag,
            notes=notes.strip(),
        )
        store.upsert_journal_entry(entry)
        st.success("已儲存覆盤紀錄。")
        st.rerun()

st.subheader("已記錄覆盤日誌")
if entries:
    st.dataframe(pd.DataFrame([asdict(e) for e in entries]), use_container_width=True)
else:
    st.caption("尚無覆盤紀錄。")
