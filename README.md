# NYC Airbnb 評分高低預測

這個專案使用 New York Airbnb 2024 的房源資料，預測房源評分是高分（rating > 4.49）還是低分。內容從資料清洗一路到網頁應用，整個 solution 以 Visual Studio 2026 管理（`Airbnb_Project.slnx`）。

| 專案 | 內容 |
|---|---|
| `Airbnb_DataCleaning` | Step 1–6：資料清洗、EDA、資料切分、特徵工程、模型訓練、調參、校準、選模（Python） |
| `Airbnb_ModelPrediction` | Step 7 推論服務：FastAPI，載入 Step 6 已核准的模型，提供預測、批次預測、模擬、SHAP 解釋 |
| `Airbnb_Web` | Step 7 網站：ASP.NET Core MVC（.NET 10），資料以 CSV 保存，不使用資料庫；`Tests/` 為 xUnit 測試 |
| `Dockerfile`、`render.yaml`、`deploy/` | 部署檔：Render（免費方案）、啟動腳本；`deploy/huggingface` 是 Hugging Face Docker Space 的版本（需付費方案） |

## 線上 Demo

Render：<https://airbnb-rating-prediction.onrender.com>

- 免費方案閒置 15 分鐘會休眠，休眠後第一次開啟要等 1–3 分鐘喚醒。
- 為了放進 512 MB 記憶體，部署版沒有安裝 `shap`，SHAP 解釋改用 LightGBM／XGBoost 內建的 TreeSHAP（`pred_contrib`），兩者算出的值相同。
- 容器重新啟動時，歷史紀錄（`App_Data`）會清空。

## 本機執行

```powershell
# 1. 推論服務
cd Airbnb_ModelPrediction
uv venv env --python 3.15
uv pip install --python env\Scripts\python.exe -r requirements.txt
env\Scripts\python.exe main.py
# 2. 開另一個視窗啟動網站（http://localhost:5214）
cd Airbnb_Web
dotnet run
```

## 模型

- 選定模型：A1-M03-A（LightGBM，未校準，低分閾值 0.22），模型版本 run_id 為 `20261220_211228`。
- Validation：Macro F1 0.634。Test：Macro F1 0.604，低分 Recall 0.376。Test 集在前一次批次已經用過，這次是重用。
- 預測結果是模型估計的機率，不代表因果關係。

資料來源：[Inside Airbnb](https://insideairbnb.com/)（CC BY 4.0）。
