# SensorMotion v0.9.0 — 第15階段網站整合

保留原有首頁、檔案辨識、辨識結果比較、即時感測器、感測器分析與原配色。無 Activity、研究結果頁、真實交通工具輸入欄位。整合第13、14c階段的 A1/G6 模型、A2 啟動就緒與 S1 累積多數決。新版本與研究腳本分開，不覆蓋歷史輸出。

## Windows / VS Code 啟動

完整版本已附你本機第14c階段模型，不必重新訓練。若使用輕量程式碼版，先在專案根目錄執行：

```powershell
python install_models.py "C:\path\to\14c_update_final_models.zip"
```

使用原本 Python 3.11.9 `transport_env`；若無環境，可建立：

```powershell
py -3.11 -m venv transport_env
.\transport_env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python backend/app.py
```

開啟 `http://127.0.0.1:5000`。`/api/health` 只檢查模型檔是否存在，不代表模型已驗證載入。Smoke Test 會查驗模型 SHA-256 與預測輸出。**不要載入外來不可信的 joblib**。

### 手機使用

手機瀏覽器必須透過 HTTPS（例如既有 cloudflared 隧道）；電腦的 localhost 不等於手機的 localhost。保持頁面前景，允許動作感測器。錄製前會告知線性加速度、角速度及衍生重力向量傳至伺服器；停止後可下載 CSV，再上傳分析。頁面離開前景時自動停止。先用 SVM 測試，再切換全部比較。

## 辨識規格

- RF H3、SVM H3、kNN H4：採用本機第14c階段選定的 Pipeline（RF T0、SVM T5、kNN T0；僅 SVM 訓練時頭尾各裁5秒）（70項 G6，Median imputer；SVM/kNN PowerTransformer），不再額外標準化。以 model_manifest.json 定義特徵順序。模型延遲載入，RF/分類器執行緒限制為1。
- A1 共同時間網格、50 Hz、每窗100點、2秒、每1秒更新、無裁切。使用第13階段 replay 函式；單次視窗僅使用其截止前資料，不外插，跨越>0.5秒插值中斷的視窗拒絕。
- A2 首窗：以最早必要感測器事件為起點，等兩種必要感測器皆有資料，再計時2秒。網站另顯示按下開始後就緒時間與請求耗時。10秒未就緒停止；必要感測器3秒無新資料提示結果過時。A2後持續累積的整體成功率尚未另行驗證。這不是按下開始後保證2秒回傳結果。
- S1：有效視窗累積投票，平手取平手類別中最近一次有效預測。投票一致比例不是信心機率或泛化準確率。無效最新視窗時標示舊結果；停止後使用相同因果視窗規則，不重新改寫歷史結果。上傳檔案同樣以 A2 首窗 + 後續嚴格截止回放進行完整行程分析，與研究第13階段的全行程共同網格（整段插值）評估不同。
- 線性加速度 `DeviceMotionEvent.acceleration`（m/s²），角速度 `rotationRate` beta/gamma/alpha 對應 X/Y/Z，deg/s→rad/s。含重力加速度不可直接代替線性加速度。瀏覽器 Gravity 是 `accelerationIncludingGravity - acceleration` 的衍生向量，方向/符號/單位需與 Sensor Logger 實機校準；不可將衍生重力視為已驗證同源感測器。缺失/不完整重力視窗以十項 NaN 送入模型內 median imputer。畫面運動指標不以填補值當量測值。網站原始事件頻率不一定達50 Hz，插值不會創造新的物理訊號。
- 六項運動指標：加速度 IQR、向量變化率 P95、垂直中心化 RMS、水平 RMS、角速度中位數、角速度向量變化率 P95；即時畫面顯示最新有效視窗，完整行程畫面顯示各有效視窗中位數。預期單位 m/s²、m/s³、rad/s、rad/s²，原始上傳資料的單位須自行確認。非駕駛技術或舒適度評分。
- 檔案上傳不需提供真實標籤，原本11類資料分析/GPS圖與三模型比較保留。Plotly/Leaflet CDN及地圖需網路。JSON/ZIP/CSV 視訊號欄位完整性決定是否可辨識。上傳100 MB，ZIP解壓限制240 MB；瀏覽器最多180,000事件，後端最多2小時視窗。原始資料不落地，但單一行程快取可能在程序記憶體中保留到下次請求；即時請求重傳累積快照，長時間及多人高併發尚未優化。

## 模型驗證與部署

研究階段14b所選定的 RF T0、SVM T5、kNN T0 全部視窗 Accuracy 分別為71.63%、66.85%、62.57%；完整行程 Accuracy 為71.01%、84.02%、80.47%。A2首窗成功率56.21%、51.48%、54.44%；A1最初30秒成功率67.46%、80.47%、78.70%。裁切選擇屬探索性，尚未納入T30比較。網站辨識資料仍全部不裁切。這些是歷史交叉驗證結果，不是本網站實測或最終全資料模型的獨立驗證。A1的累積30秒研究成果不可直接當作A2網站效能。

完整包使用本機第14c階段模型與 smoke fixtures；不含原始感測資料、舊15秒模型、研究輸出、大型 tools/features.csv 或 .git 歷史。舊研究程式保留；歷史測試移到 tests/legacy。若要合併至現有專案，先備份；保留自己的 data/、outputs/ 和 Git 設定。

RF 已從原本 zlib 壓縮的 132,017,685 bytes 無損轉為 XZ 壓縮的 103,051,196 bytes（98.28 MiB），低於 GitHub 一般 Git 的 100 MiB 單檔限制，但仍屬大型檔案，須使用 Git 命令列而非網頁上傳。Manifest 已更新 RF 檔案 SHA-256；原始序列化內容未變，無須重訓。載入解壓後記憶體不會因檔案壓縮而變小。Render 請先測量記憶體，必要時先使用本機隧道；部署不保證適合免費記憶體額度。建議單 worker，避免多份模型常駐。模型資料夾目前仍加入 .gitignore，未自動開放公開上傳；確認研究資料及模型發布權限後再調整規則。kNN 包含轉換後訓練特徵，smoke_features.csv 也可能包含研究特徵。部署可用環境變數 `SENSORMOTION_MODEL_DIR` 指定模型目錄。Linux 可使用 `gunicorn backend.app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180`。此命令尚未在 Render 實測。

## 驗收清單

1. 執行 unittest，預期17個測試（含6個歷史研究測試、9個第15階段測試及2個真實標籤移除測試），其中3個需要 Flask。若缺套件請先安裝 requirements.txt。
2. 開啟首頁/各頁，確認沒有15秒或裁切30秒的舊說明，三模型結果、時間軸、感測器分析可切換。
3. 用一趟新的 Sensor Logger ZIP（Accelerometer/Gyroscope/Gravity）上傳，確認三模型有效視窗、運動指標及辨識結果；也測試沒有Gravity與資料中斷。
4. 手機HTTPS：在靜止與移動情境測試線性加速度、角速度、衍生重力方向、事件取樣率，與同手機 Sensor Logger 配對確認。不同平台/裝置各測一次。
5. 實際搭乘三種運具各做新行程，記錄開始、就緒、首個回傳、10/21/30秒、模型結果及實際標籤（另行記錄，不在網站輸入）。測試中斷、切換模型、停止/清除/CSV重新上傳。避免駕駛時操作手機。
6. 觀察全三模型載入時記憶體與每次請求耗時，確認長行程時仍能更新。不要用投票比例當準確率。

先前第15階段容器已完成模型載入30/30 smoke predictions、研究函式AST一致性、合成原始資料的共同網格與截止隔離、缺Gravity、資料中斷、平票規則測試。Chromium隔離DOM使用模擬事件與直接Python推論橋接，成功SVM→全部模型→停止後三模型與六指標，無JS錯誤。**環境缺少Flask且安裝未成功，3個Flask HTTP測試跳過；Chromium網路導覽遭環境限制，因此不宣稱實際HTTP或手機實測通過。** 尚待驗收實際瀏覽器感測器、CDN圖表、GPS、HTTP、網站延遲與部署資源。

## Render 512 MB 低記憶體推論修補（14c）

- RF-H3 的300棵原始樹轉換成 `backend/models/a1_g6/RF-H3.compact.npz`，保留所有分裂門檻、葉節點類別與 median imputer。不是重新訓練；SVM、kNN 與70項特徵皆不變。
- `model_manifest.json` 新增 `compact_rf` 欄位，記錄精簡檔案及來源模型的 SHA-256。網站優先使用精簡 RF，不載入原本的 `.joblib`。原始 RF 可留在本機備份；不要從本機刪除。
- ZIP 只索引檔案成員，逐感測器串流讀取、摘要後釋放，不再一次展開所有 CSV。瀏覽器 CSV 也使用檔案串流；JSON 與部分大型 CSV 仍可能占用大量記憶體。保留現有 API 與前端。
- Render Start Command 維持 `gunicorn --chdir backend app:app --bind 0.0.0.0:$PORT --workers 1 --threads 1 --timeout 120`。建議 Environment 設 `SENSORMOTION_REQUIRE_COMPACT_RF=1`、`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。`/api/health` 顯示 `rf_backend: compact`。
- 本機先執行 `python -m unittest discover -s tests -v` 再 `python backend/app.py`。既有 `install_models.py` 若重新匯入第14c原始模型包，會覆蓋 Manifest；要再執行 `python tools/export_compact_rf.py`（僅本機、有足夠RAM）重建精簡 RF，或重套本修補包。不要在 Render 512 MB 服務中進行轉換。
- 性能參考及測試限制見 `docs/render_optimization_test_log.txt`。正式 Render 效能、實際手機與大檔案仍須實測。
