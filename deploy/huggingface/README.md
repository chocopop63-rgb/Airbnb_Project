---
title: NYC Airbnb Rating Prediction
emoji: 🏠
colorFrom: red
colorTo: indigo
sdk: docker
app_port: 7860
startup_duration_timeout: 30m
pinned: false
short_description: 預測 NYC Airbnb 房源評分高低（ASP.NET MVC + FastAPI）
---

# NYC Airbnb 評分高低預測（Step 7 網頁應用）

這是一個 Demo 用的 Space。程式碼和已核准的模型都放在 GitHub：<https://github.com/chocopop63-rgb/Airbnb_Project>。

- 網站：ASP.NET Core MVC（.NET 10），對外埠 7860。資料以 CSV 保存，不使用資料庫。
- 推論：Python FastAPI，只在容器內部的 127.0.0.1:8001 執行。載入 Step 6 選定的模型（A1-M03-A，LightGBM），以及 3 個候選模型。
- 功能：單筆預測、批次 CSV 預測、房源地圖、條件模擬、SHAP 解釋、推論歷史、模型效能儀表板。

注意事項：

- Space 重新啟動時，`App_Data` 裡的歷史紀錄會清空。這是 Demo 環境，不會永久保存資料。
- 預測結果是模型估計的機率，不代表因果關係。
- 資料來源為 Inside Airbnb（CC BY 4.0）。
