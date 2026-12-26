# 台指期（TXF）歷史資料取得與 CSV 格式轉換指南

本指南說明如何準備符合 `txf-kronos` 標準格式的台指期全盤（日盤＋夜盤）歷史資料，並匯入本工具進行 Kronos 推論與樣本外回測。

---

## 1. 標準 CSV 欄位規格

系統支援兩種時間週期輸入（`CsvDataProvider` 預設 `timeframe="auto"` 自動偵測）：

### 1.1 必填欄位
| 欄位名稱 | 型別 | 說明 |
| :--- | :--- | :--- |
| `timestamp` | 字串（ISO 或 `YYYY-MM-DD HH:MM:SS`） | 建議為 `Asia/Taipei` 本地時間（無時區後綴亦會自動視為 `Asia/Taipei`）。<br>• **1H 格式**：必須為該根 K 線的**收盤時間**（日盤 `09:45–13:45`；夜盤 `16:00–05:00`）。<br>• **1m 格式**：一般看盤軟體的開盤/分K時間戳（如 `08:45`～`13:44`、`15:00`～`04:59`），匯入時會自動聚合為台指期標準 1H 桶。 |
| `open` | float | 開盤價（真實合約點數） |
| `high` | float | 最高價 |
| `low` | float | 最低價 |
| `close` | float | 收盤價 |
| `volume` | float | 成交量（口數） |

### 1.2 選填欄位
| 欄位名稱 | 型別 | 說明 |
| :--- | :--- | :--- |
| `amount` | float | 成交金額（若無可省略；系統會以 `NaN` 安全處理） |
| `contract` | string | 實際合約月份代碼（例如 `TXF202606`、`TXF202607`）。<br>**強烈建議提供**（或使用分段合約拼接）：系統會自動計算 **Point-in-Time 累計換月價差（`cum_roll_offset`）**，在不更動真實合約價位的前提下，動態對齊 Kronos 上下文視窗。 |

> **1H 範例：**
> ```csv
> timestamp,open,high,low,close,volume,contract
> 2026-06-16 12:45:00,22000,22020,21980,22000,500,TXF202606
> 2026-06-16 13:45:00,22000,22030,21990,22010,600,TXF202606
> 2026-06-16 16:00:00,21710,21730,21700,21720,400,TXF202607
> ```

---

## 2. 常見資料來源匯出步驟

### 2.1 永豐金證券 Shioaji（V2 即時 API 預留來源）
若已開通永豐期貨與 API 權限，可用 Python 呼叫 `api.kbars` 下載 1m 歷史 K 線後直接交由 `CsvDataProvider(..., timeframe="1m")` 聚合：
1. 登入 `shioaji` 並確認商品合約（`api.Contracts.Futures.TXF` 各月份或近月連續 `TXFR1`）。
2. 呼叫 `api.kbars(contract, start="YYYY-MM-DD", end="YYYY-MM-DD")`。
3. 將回傳物件轉為 `pandas.DataFrame`，把 `ts` 欄轉為 `timestamp`（台北時間），保留 `open, high, low, close, volume`（如有 `Amount` 轉小寫 `amount`），若逐月抓取可加上 `contract` 欄位（如 `TXF202607`）後存成 UTF-8 CSV。

### 2.2 XQ 全球贏家
1. 開啟「台指期全盤連續」或指定月份合約技術分析圖，將週期設為 **1 分線**（推薦，可由本工具精準依 `08:45` / `15:00` 切桶）或 **60 分線**。
2. 確認包含日盤與夜盤（全盤資料，每天合計應有 19 根 1H）。
3. 右鍵選單 →「匯出資料 / 匯出 Excel (CSV)」。
4. 將欄位標題重新命名為 `timestamp, open, high, low, close, volume`（日期與時間若分兩欄，請先合併為 `YYYY-MM-DD HH:MM:SS`）。

### 2.3 MultiCharts
1. 於 QuoteManager 確認 TXF 商品設定為 **Taiwan Futures Exchange (TAIFEX)** 全盤時段（`08:45–13:45` 與 `15:00–05:00`）。
2. 開啟 1 分鐘或 60 分鐘圖表（建議匯出 **1 分鐘**，避免不同軟體 60 分線對齊基準不同）。
3. 點選 `File → Export Data (ASCII)`，時間格式選 `YYYY-MM-DD HH:MM:SS`，欄位順序對應 `timestamp,open,high,low,close,volume` 輸出為 `.csv`。

### 2.4 TradingView
1. 搜尋 `TAIFEX:TX1!`（近月連續全盤）或指定月份合約，切換為 **1 分鐘** 或 **1 小時** 圖表。
2. 確認圖表設定中「交易時段（Session）」設為 **延伸盤／電子盤（全盤）**，時區設為 **UTC+8 (Taipei)**。
3. 右上角「匯出圖表資料（Export chart data）」（需付費方案；免費方案可用上述軟體或券商資料）。
4. 將 `time` 欄轉換為 `YYYY-MM-DD HH:MM:SS` 的 `timestamp`（若 TradingView 匯出為 Unix epoch 秒數，先轉成 `Asia/Taipei` 時間字串），並檢查 1H 時間戳是否為**收盤時間**（若為開盤時間，請改匯出 1m 由本系統聚合）。

---

## 3. 期交所免費資料限制與最低資料量警告

> [!WARNING]
> **期交所（TAIFEX）官網免費每日成交明細僅保留近 30 個交易日（Rolling 30-day window），絕對不足以支撐 Kronos 推論與樣本外回測！**

請務必注意以下資料長度需求（台指期全盤每日共 **19 根 1H K 線**）：

1. **模型上下文（Context Window）最低需求**：
   - `Kronos-small` / `Kronos-base`（`max_context = 512` 根）：約需 **27 個交易日** 的連續全盤 1H。若僅用期交所近 30 天免費資料，剛好只夠餵出最後 **1～3 天** 的訊號，無法進行任何有效回測。
   - `Kronos-mini`（`max_context = 2048` 根）：約需 **108 個交易日（約 5 個多月）** 的連續全盤 1H 才能填滿上下文視窗。
2. **嚴格樣本外（OOS）回測需求**：
   - 依 `config/default.yaml` 設定，預訓練截點 `training_cutoff_date` 預設為 `2025-07-01`。
   - 若要進行具統計意義的 OOS 回測（避開預訓練資料洩漏，並讓各模型完整暖機 `512` 或 `2048` 根上下文），建議至少準備 **2025-07-01 之後連續 6～12 個月以上（約 2,300～4,600+ 根全盤 1H K 線）** 的歷史資料（或至少截點前含暖機上下文＋截點後數百至上千根 OOS K 線）。
3. **換月提醒**：
   - 若使用看盤軟體匯出的「已調整連續合約」（無 `contract` 欄位），本工具仍會於載入時透過 `validate_bars()` 檢查單根異常跳空；建議優先匯出含 `contract` 月份標記的原始價格序列，以確保 Point-in-Time 換月調整與稅費計算完全精準。
