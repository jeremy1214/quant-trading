# TXF Kronos — 台指期小時線機率訊號與人工決策輔助工具

一套專為**台指期（大台 TXF／小台 MXF／微台 TMF）**設計的本地量化研究與交易輔助工具。以開源金融 K 線基礎模型 [Kronos](https://github.com/shiyu-coder/Kronos) 產生未來 4～6 小時的蒙地卡羅機率路徑，轉譯為清楚可執行的「**決策卡**」，並搭配零前視偏差樣本外回測與人工覆盤日誌——**由工具判斷訊號與風險邊界，由你保留最終下單決定權**。

> 本工具 V1 專注於離線驗證、訊號回放與人工覆盤，**不會自動連接券商下單**。

---

## 核心功能

- **台指期全盤 1H 資料管線**：支援匯入 1H 或 1m CSV（含 Windows UTF-8 BOM），自動依台指期時段切桶（日盤 5 根 `09:45–13:45`、夜盤 14 根 `16:00–05:00`，時區 `Asia/Taipei`），並以 **Point-in-Time 雙軌換月調整**避免新月份匯入導致歷史價位與快取偏移。
- **多模型 Zero-shot 機率推論**：支援切換 `Kronos-mini`（ctx 2048）、`Kronos-small`（ctx 512）與 `Kronos-base`（ctx 512），保留全部 `N` 條未平均蒙地卡羅路徑，並以本地 SQLite 壓縮快取推論結果（重調門檻不需重跑 GPU）。
- **可執行決策卡（Decision Card）**：輸出方向（`LONG / SHORT / FLAT`）、信心分級（`A / B / C`）、扣成本淨期望點數、方向勝率、路徑分歧度（IQR）、ATR 夾限停損／停利、進場失效條件（15 分鐘／跳空 30 點）、事件黃牌提醒，以及可選的微台／小台／大台建議口數試算。
- **人機真實樣本外回測（OOS Backtest）**：固定單口基準、零前視偏差、滑價與稅費敏感度測試、預訓練截點防資料洩漏警告、同根 SL/TP 最差原則，以及貼近真實作息的**深夜 OCO 停損停利＋隔日 08:45 延後時間停損**。
- **本地互動儀表板（Streamlit + Plotly）**：四分頁整合訊號扇形圖回放、多模型回測比較、人工跟單覆盤日誌（點數／金額對照與漏掉的好單／躲掉的壞單）與資料設定中心。

---

## 環境需求與安裝（Windows）

- **作業系統**：Windows（Python `3.12+`）
- **硬體建議**：NVIDIA GPU（已於 RTX 5060 Laptop GPU 8 GB VRAM / Blackwell `sm_120` 實測通過）；無 GPU 時仍可使用儀表板內建 Demo 模式或 CPU 測試。

### 1. 建立虛擬環境並安裝本專案

```powershell
git clone https://github.com/jeremy1214/quant-trading.git
cd quant-trading

python -m venv .venv
.\.venv\Scripts\pip.exe install --upgrade pip
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

### 2. 安裝 PyTorch（CUDA 12.8+）與官方 `shiyu-coder/Kronos`

若使用 RTX 50 系列（Blackwell `sm_120`）或其他支援 CUDA 12.8 的顯卡：

```powershell
# 安裝 PyTorch CUDA 12.8 與 Kronos 相依套件
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip.exe install einops safetensors

# 取得官方 Kronos 模型程式碼（位於 gitignored 的 vendor/ 目錄）
git clone --depth 1 https://github.com/shiyu-coder/Kronos.git vendor\Kronos

# 寫入 .pth 讓 .venv 自動載入 model.kronos（免手動設 PYTHONPATH）
Set-Content -Path .\.venv\Lib\site-packages\kronos.pth -Value (Resolve-Path vendor\Kronos).Path
```

### 3. 驗證環境與 GPU

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
```

看到 `CUDA fp16 matmul: [OK]` 與 `shiyu-coder/Kronos (model.kronos): [OK]` 即完成就緒。首次執行真實推論時會自動從 Hugging Face 下載對應權重（可選設環境變數 `HF_TOKEN` 加速下載）。

---

## 快速開始

### Step 1：準備台指期全盤歷史 CSV

請參考 [docs/data_acquisition_guide.md](docs/data_acquisition_guide.md) 準備符合標準格式的台指期全盤（日盤＋夜盤）1H 或 1m CSV（必填欄位：`timestamp, open, high, low, close, volume`；強烈建議附帶 `contract` 月份欄位）。

> **資料量提醒**：`Kronos-small/base` 需要 512 根 1H 上下文（約 27 個交易日），`Kronos-mini` 需要 2048 根（約 108 個交易日）；期交所官網免費近 30 天資料不足以做完整回測，建議準備 `2025-07-01` 後數個月以上的連續歷史資料。

### Step 2：啟動本地網頁儀表板

```powershell
.\.venv\Scripts\streamlit.exe run src/txf_kronos/app/main.py
```

瀏覽器開啟後包含四個分頁：
1. **資料與設定中心（4_data_settings）**：先從這裡上傳或指定 CSV 匯入本地 SQLite，檢視缺值／換月報告，並編輯重大事件清單（`config/events.csv`）與風險資金／清醒時段設定（`config/default.yaml`）。
2. **訊號檢視與回放（1_signal_replay）**：選擇任意已收盤 1H 與模型版本，查看完整決策卡與 Plotly 預測扇形圖（P10–P90 / P25–P75 / P50，可疊加事後真實 K 線對照；亦支援免 GPU 的 Demo 模式）。
3. **樣本外回測與模型比較（2_backtest_compare）**：調整 OOS 區間、訊號門檻、滑價點數、合約別（`TMF / MXF / TXF`）與清醒時段規則，儲存並橫向比較 `Kronos-mini / small / base` 績效。
4. **人工覆盤日誌（3_trade_journal）**：勾選每筆系統訊號是否跟單、填寫實際進出場價與偏差標籤，對照「系統全跟理論績效 vs. 實際跟單績效」及「漏掉的好單／躲掉的壞單」。

### Step 3：命令列離線回測（Headless CLI）

不開網頁也可直接用命令列批次執行回測並存入 SQLite 供儀表板比較：

```powershell
.\.venv\Scripts\python.exe scripts\run_backtest.py `
  --csv path\to\txf_1h.csv `
  --model Kronos-small `
  --start 2025-07-01 `
  --end 2026-06-30 `
  --contract TMF `
  --slippage 2.0 `
  --awake-only `
  --save-db
```

可用參數：`--model`（`Kronos-mini | Kronos-small | Kronos-base`）、`--start`、`--end`、`--contract`（`TXF | MXF | TMF`）、`--slippage`、`--awake-only / --no-awake-only`、`--save-db`。

---

## 核心交易與風控規則說明

- **全盤上下文 vs. 清醒時段分離**：模型永遠吃日＋夜盤連續 1H 以吸收美股走勢；預設清醒時段為 `08:45–13:45` 與 `15:00–23:00`，深夜（`23:00–08:45`）標記為 `MUTED` 不進場。
- **休市前最後一根不進場**：日盤 `13:45` 與夜盤 `05:00` 收盤因緊接休市與跳空，標記為 `SESSION_CLOSE_INFO_ONLY`（僅作盤勢參考）。
- **跨夜持倉與 OCO 模擬**：晚間進場單允許透過預掛 OCO 停損／停利過夜（24 小時生效，同根同時觸及 SL/TP 採保守判停損）；若時間停損落於深夜 `MUTED` 時段，延至隔日 `08:45` 開盤平倉。
- **結算與換月保護**：自動計算每月第三個週三結算日（決策卡掛黃牌警告）；回測自動阻擋跨越 `13:30` 結算的新單，既有持倉於 `12:45` 或合約切換前強制平倉。
- **樣本外防洩漏（OOS Guard）**：回測起始日早於 `training_cutoff_date`（預設 `2025-07-01`）時會顯示顯眼資料洩漏警告。

---

## 設定檔與測試

- **預設設定**：[config/default.yaml](config/default.yaml)（模型參數、訊號門檻、稅費／滑價、清醒時段、帳戶風險資金）
- **自訂事件表**：[config/events.csv](config/events.csv)（FOMC、美國 CPI、非農等，支援介面線上編輯）
- **執行單元測試**（不依賴 GPU 或網路）：

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 專案結構與階段二預留

```text
├── config/                    # default.yaml 與 events.csv
├── docs/                      # 指南、設計規格書與實作計畫
├── scripts/                   # check_env.py（GPU檢查）、run_backtest.py（CLI回測）
├── src/txf_kronos/
│   ├── core/                  # 純領域核心（零 streamlit 依賴）
│   │   ├── data/              # DataProvider 介面、1H切桶、換月調整、驗證器、CSV匯入
│   │   ├── model/             # KronosRunner 多路徑抽樣、SQLite推論快取
│   │   ├── events/            # 月結算日計算與事件風險日曆
│   │   ├── signal/            # 機率決策卡引擎、微台/小台口數試算、SignalFilter插槽
│   │   ├── backtest/          # 零前視 OOS 回測狀態機
│   │   ├── storage/           # SQLite 儲存層與覆盤歸因分析
│   │   └── notify/            # V2 Notifier 介面（預留 Telegram / Discord）
│   └── app/                   # Streamlit + Plotly 四分頁儀表板
└── tests/                     # 完整單元與回歸測試套件
```

未來升級階段二盤中即時推播時，只需實作 `core/data/provider.py` 的 `DataProvider`（如永豐 Shioaji）與 `core/notify/base.py` 的 `Notifier`（Telegram／Discord），核心推論與訊號引擎無需重寫。

---

## 免責聲明

本專案僅供量化研究、歷史回測與人工決策輔助使用，**不構成任何投資建議或獲利保證**。期貨交易具高槓桿與隔夜跳空風險，任何實際下單與風控決策請自行評估並承擔責任。
