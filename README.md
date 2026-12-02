# SensorMotion v0.9.1

手機交通工具辨識研究平台。RF H3 T0、SVM H3 T5、kNN H4 T0（原14c模型），2秒視窗、每秒一窗、50 Hz共同網格、70項G6特徵、S1累積多數決。僅SVM訓練頭尾各裁5秒；網站不裁切。RF為保留300棵樹的精簡推論格式，不重新訓練模型。

## 啟動與更新

Python 3.11.9，使用既有 transport_env。從網站根目錄執行：

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python backend/app.py
```

預期28項 Python 測試通過（需 Flask 才能執行全部HTTP測試）。可選 Node.js 測試：`node tests/live_frontend_mock.cjs`（模擬感測器與回應，不是實機）。本機網址 http://127.0.0.1:5000；手機須 HTTPS。完整包已包含精簡 RF、SVM、kNN、Manifest 與 smoke fixtures，不必重新訓練或執行 install_models.py。後者匯入原14c大型RF包會覆寫精簡Manifest，若確實需重建，請在足夠RAM的本機執行 tools/export_compact_rf.py，不要在 Render 上轉換。

修補包是覆蓋目前已套用 Render 最佳化與固定共同網格修正的 v0.9.0。若不確定是否完整，使用新版完整包；不要覆蓋原始研究資料、outputs、.git、虛擬環境。舊版 test_v063.py 若仍在 tests/ 內，移到 tests/legacy 並改副檔名 .txt，避免自動執行過期測試。

## v0.9.1 即時錄製

- 自動模式優先啟動 LinearAccelerationSensor、Gyroscope，選用 GravitySensor。要求60 Hz、device frame；實際頻率與精度由硬體及瀏覽器決定。Generic Sensor 不支援、必要感測器初始化失敗或3秒未取得必要讀數時，使用 DeviceMotionEvent 備援並重置未就緒資料。已就緒後必要感測器故障則停止，避免混合兩種來源。可在開始前手動選相容模式，方便配對測試。備援本身最多10秒初始化等待。
- 各感測器獨立時間戳（毫秒轉秒，盡量使用感測器/事件時間戳；不合理時間戳改用接收時間並計數；開始前的舊讀數不使用）。重複或倒退時間戳不傳入模型。Generic gyro 已是 rad/s；DeviceMotion rotationRate beta/gamma/alpha 對應 XYZ 並從 deg/s 轉 rad/s。GravitySensor 若不支援或失敗，重力特徵交由原模型填補；DeviceMotion 的重力是總加速度減線性加速度。不同API與Sensor Logger的方向、符號、濾波、數值精度仍需實機配對校驗；不能用含重力加速度替代線性加速度。
- 固定共同網格 `fixed-a1-observed-brackets-v1`，每窗100點；只有必要感測器的已觀測時間均達到2秒截止才分析。待邊界資料抵達，不外插，>0.5秒插值間隔仍拒絕。等待中的視窗不加入已完成視窗分母；歷史有效視窗可能因遲到的可選Gravity樣本重新計算。停止時未滿2秒的尾窗不計入。這是部署規則，並非原第13階段嚴格截止回放實驗。
- 每秒一窗；前端100ms檢查有無新完成窗、圖表最多每秒更新一次且只繪最近20秒。每格代表共同網格起始後一秒，灰色僅表示已完成但無有效預測的視窗，完整水平滑動，不抽樣。保留全三模型與運動平穩性指標、交通工具動畫、檔案分析與GPS頁面，不要求真實交通工具標籤。
- `/api/live/delta` 使用 session、base索引及reset快照重傳協定，伺服器確認各流筆數後才更新客戶端索引。伺服器重啟、另一錄製占用快取、逾時等情況可自動重傳快照。舊 `/api/live/predict` 保留。伺服器每程序只有一個增量會話快取；錄製結束清除；閒置超過5分鐘於下次增量請求清除，非主動定時刪除。多人同時使用可能頻繁重同步，不保證高併發效能；原始資料不由此程式寫入磁碟。錄製前告知會傳送動作感測資料。前端每流180,000筆上限，原始CSV可下載；Generic三流獨立記錄，CSV允許部分欄位空白，同一時間戳不同感測器的資料由讀取器分流處理。事件列數不等於單一感測器取樣率。避免駕駛時操作手機。
- 顯示每流最近5秒實際頻率、間隔中位數及P95、0.1 m/s²刻度比例（最多前30,000個軸值）、時間戳異常計數；這些不是硬體校準或精度保證。取樣品質與有效窗比例不同於辨識準確率。

## Render

Start Command:

```bash
gunicorn --chdir backend app:app --bind 0.0.0.0:$PORT --workers 1 --threads 1 --timeout 120
```

Environment：`SENSORMOTION_REQUIRE_COMPACT_RF=1`、`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。`/api/health` 應顯示 version 0.9.1、live_transport delta-v1、rf_backend compact、grid_policy fixed-a1-observed-brackets-v1。health僅確認檔案存在與格式設定，非完整模型推論驗證。

保留既有 .gitignore 白名單及原始RF本機備份；不要再次上傳大型RF joblib、CSV原始資料或研究outputs。確認kNN及smoke特徵的發布權限。先測試再git add、commit、push。已追蹤的舊模型須用git rm --cached取消追蹤（保留本機）。

## 研究限制及驗收

原169趟研究LORO的全部視窗Accuracy：RF 71.63%、SVM 66.85%、kNN 62.57%；完整行程Accuracy：71.01%、84.02%、80.47%。這些是歷史交叉驗證，非網站實測。T0/T5/T30裁切比較後保持原14c設定。60 Hz與較高精度不是保證；不宣稱已改善公車辨識或網站真實準確率。需同手機、同位置、同路段實測兩種API並與Sensor Logger比對。有效視窗率目標≥95%，需記錄首個有效視窗、請求耗時、資料間隔異常、完整行程正確性與三模型票數；錄製較長及多人同時使用的Render記憶體仍需驗證。

本版測試結果見 docs/v091_validation.md。原始感測資料、研究輸出與Git歷史不在完整版內。六項運動指標是客觀手機運動指標，不等同駕駛評分或乘坐舒適度。投票一致比例不是機率或準確率。
