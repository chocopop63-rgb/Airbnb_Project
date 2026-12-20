# Airbnb_ModelPrediction：Step 7 推論服務（FastAPI）

依據 `VibeCode_Info/08_Airbnb_Step7_網頁應用Pipeline流程框架`。這個服務只載入 Step 6 已經核准的模型，不重新訓練。它提供單筆推論、批次推論、條件模擬和 SHAP 解釋，供 `Airbnb_Web`（ASP.NET Core MVC）呼叫。

## 架構

| 位置 | 內容 |
|---|---|
| `config/inference.json` | 固定 `run_id`、預設模型、路徑、資源限制、警示範圍、監聽位址（127.0.0.1:8001） |
| `config/model_registry.json` | 4 個候選模型的 SHA256 白名單，以 `model_manifest.json` 為準 |
| `services/` | 設定、錯誤、輸入驗證、模型載入、推論、模擬、SHAP |
| `schemas/` | Pydantic 請求與回應模型（14 個業務欄位，禁止額外欄位） |
| `api/` | `/health/*`、`/api/v1/models`、`predict`、`predict/batch`、`simulate`、`explain` |
| `tests/` | pytest（QC7-01～QC7-04、QC7-06、錯誤代碼） |

前處理與推論沿用 `Airbnb_DataCleaning` 的 `ModelPrediction.load_bundle`、`SelectedBundle` 和 `AirbnbFeatureTransformer`。`SearchPath` 指向 `..\Airbnb_DataCleaning`，Step 1–6 的程式不會被修改。

## 安裝

```powershell
uv venv env --python 3.15
uv pip install --python env\Scripts\python.exe -r requirements.txt
```

機器學習套件的版本必須和訓練環境一致，否則 joblib 模型可能無法還原，或推論結果會不同。

## 啟動

```powershell
env\Scripts\python.exe main.py
```

- 健康檢查：<http://127.0.0.1:8001/health/ready>（4 個模型都通過 SHA 與 schema 檢查才回 200）
- API 文件：<http://127.0.0.1:8001/docs>

之後再啟動網站：

```powershell
cd ..\Airbnb_Web
dotnet run
```

網址為 <http://localhost:5214>。

## 測試

```powershell
env\Scripts\python.exe -m pytest -q
```

QC7-03 會用 Step 6 的 `predict.csv` 重新推論，並與 `predict_results.csv` 比對：機率誤差必須 ≤ 1e-8，類別必須完全相同。

## 安全與限制

- 只載入 `model_registry.json` 列出、且 SHA256 相符的本機檔案，不接受使用者上傳的 pickle 或 joblib。
- 指定的模型或版本失敗時直接回錯誤，不會自動改用其他模型。
- 錯誤訊息不包含伺服器路徑。服務只監聽 127.0.0.1，對外部署時要另外加上反向代理和驗證機制。
- 條件模擬和 SHAP 說明的是模型怎麼反應，不代表因果關係。

## 環境變數（選用）

| 變數 | 用途 |
|---|---|
| `AIRBNB_INFERENCE_CONFIG` | 改用其他 `inference.json` |
| `AIRBNB_MODEL_REGISTRY` | 改用其他 `model_registry.json` |
| `AIRBNB_TRAINING_ROOT` | 指定訓練專案根目錄 |
