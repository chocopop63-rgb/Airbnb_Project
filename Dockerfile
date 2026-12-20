# =============================================================================
# Dockerfile（Render 等可從 GitHub repo 直接建置的平台；建置內容 = 本 repo）
# 用途：單一容器執行 Python 推論 API（127.0.0.1:8001，僅內部）＋ ASP.NET Core MVC 網站（0.0.0.0:$PORT，對外）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.12 部署；不重新訓練、只用受信任的本地 artifacts）
# 原則：針對 512 MB 免費方案精簡記憶體：
#       - 不安裝 shap（推論服務自動改用 LightGBM / XGBoost 內建 TreeSHAP pred_contrib，數值與 tree_path_dependent 相同）
#       - 不安裝測試套件（pytest、httpx）
#       - BLAS / OpenMP 單執行緒、限制 glibc malloc arena；.NET 使用工作站 GC 並限制堆積上限
# =============================================================================

# ---- 階段 1：建置 ASP.NET Core 網站 ----
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
# 只複製網站專案（測試專案已由 csproj 排除）
COPY Airbnb_Web /src/Airbnb_Web
# 發布 Release 版本到 /out
RUN dotnet publish /src/Airbnb_Web/Airbnb_Web.csproj -c Release -o /out

# ---- 階段 2：執行環境（ASP.NET Core Runtime + uv 管理的 Python 3.15） ----
FROM mcr.microsoft.com/dotnet/aspnet:10.0
# 取得 uv（與本機建立 env 的工具相同）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
# LightGBM 需要 OpenMP 執行庫；ca-certificates 供 uv 下載 Python
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
# uv 下載的 Python 放在所有使用者可讀的位置；不產生位元組碼以減少映像大小
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy UV_COMPILE_BYTECODE=0
# 先只複製套件清單：清單未變時沿用套件安裝層快取
COPY Airbnb_ModelPrediction/requirements.txt /tmp/requirements.txt
# 排除 shap 與測試套件後安裝（其餘版本與訓練環境一致，模型才能正確還原）
RUN grep -v -E '^(shap|pytest|httpx)==' /tmp/requirements.txt > /tmp/requirements.deploy.txt \
 && uv venv /app/Airbnb_ModelPrediction/env --python 3.15 \
 && uv pip install --python /app/Airbnb_ModelPrediction/env/bin/python -r /tmp/requirements.deploy.txt
# 複製 Step 1–6 程式與 Datas（含 Step 6 已核准模型、Step 5 前處理器、報表）
COPY Airbnb_DataCleaning /app/Airbnb_DataCleaning
# 複製推論服務程式（env 已於上方建立；.dockerignore 排除本機 env）
COPY Airbnb_ModelPrediction /app/Airbnb_ModelPrediction
# 複製發布後的網站
COPY --from=build /out /app/Airbnb_Web
# 複製啟動腳本
COPY deploy/start.sh /app/deploy/start.sh
# 使用 .NET 映像內建的非 root 使用者 app（UID 由 $APP_UID 提供；Ubuntu 映像的 UID 1000 已被 ubuntu 使用者占用），並讓其可寫入 App_Data
RUN mkdir -p /app/Airbnb_Web/App_Data && chown -R ${APP_UID}:${APP_UID} /app && chmod -R a+rX /opt/uv-python
# 切換為非 root 使用者
USER ${APP_UID}
# Python：單執行緒數值運算、限制 malloc arena、繪圖後端不需視窗
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
# .NET：工作站 GC、節省記憶體模式、堆積上限 160 MB；正式環境（不顯示例外細節）
ENV DOTNET_gcServer=0 DOTNET_GCConserveMemory=7 DOTNET_GCHeapHardLimit=0xA000000 DOTNET_TieredPGO=0 ASPNETCORE_ENVIRONMENT=Production HOME=/home/app
# 預設對外埠（Render 會以 PORT 環境變數覆寫）
ENV PORT=7860
# 宣告對外埠
EXPOSE 7860
# 啟動：先推論 API、就緒後再啟動網站
CMD ["bash", "/app/deploy/start.sh"]
