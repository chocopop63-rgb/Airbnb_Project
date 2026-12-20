# =============================================================================
# Dockerfile（Hugging Face Spaces，sdk: docker）
# 用途：從 GitHub 公開 repo 取得程式與已核准模型，於單一容器內執行
#       Python 推論 API（127.0.0.1:8001，僅內部）＋ ASP.NET Core MVC 網站（0.0.0.0:7860，對外）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.12 部署；不重新訓練、只用受信任的本地 artifacts）
# 說明：Space repo 只放本檔與 README.md；模型與程式以 GitHub 為唯一來源（避免 Space 需要 Git LFS）
# =============================================================================

# ---- 參數：GitHub repo 位置（owner/name）與分支 ----
ARG GH_REPO=chocopop63-rgb/Airbnb_Project
ARG GH_BRANCH=main

# ---- 階段 1：取得原始碼 ----
FROM alpine/git:latest AS source
# 重新宣告參數（每個階段需各自宣告）
ARG GH_REPO
ARG GH_BRANCH
# 下載最新 commit 資訊：GitHub 有新 commit 時內容改變，使下方 clone 不沿用舊快取
ADD https://api.github.com/repos/${GH_REPO}/commits/${GH_BRANCH} /tmp/head.json
# 淺層複製指定分支
RUN git clone --depth 1 --branch ${GH_BRANCH} https://github.com/${GH_REPO}.git /repo

# ---- 階段 2：建置 ASP.NET Core 網站 ----
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
# 只複製網站專案
COPY --from=source /repo/Airbnb_Web /src/Airbnb_Web
# 發布 Release 版本到 /out（測試專案已由 csproj 排除）
RUN dotnet publish /src/Airbnb_Web/Airbnb_Web.csproj -c Release -o /out

# ---- 階段 3：執行環境（ASP.NET Core Runtime + uv 管理的 Python 3.15） ----
FROM mcr.microsoft.com/dotnet/aspnet:10.0
# 取得 uv（與本機建立 env 的工具相同）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
# LightGBM 需要 OpenMP 執行庫；ca-certificates 供 uv 下載 Python
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
# uv 下載的 Python 放在所有使用者可讀的位置；不建立位元組碼快取以減少映像大小
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy UV_COMPILE_BYTECODE=0
# 先只複製套件清單：清單未變時可沿用套件安裝層快取
COPY --from=source /repo/Airbnb_ModelPrediction/requirements.txt /tmp/requirements.txt
# 建立與本機相同版本的虛擬環境並安裝固定版本套件（版本須與訓練環境一致，模型才能正確還原）
RUN uv venv /app/Airbnb_ModelPrediction/env --python 3.15 \
 && uv pip install --python /app/Airbnb_ModelPrediction/env/bin/python -r /tmp/requirements.txt
# 複製 Step 1–6 程式與 Datas（含 Step 6 已核准模型、Step 5 前處理器、報表）
COPY --from=source /repo/Airbnb_DataCleaning /app/Airbnb_DataCleaning
# 複製推論服務程式（env 已於上方建立，不會被覆蓋）
COPY --from=source /repo/Airbnb_ModelPrediction /app/Airbnb_ModelPrediction
# 複製發布後的網站
COPY --from=build /out /app/Airbnb_Web
# 複製啟動腳本
COPY --from=source /repo/deploy/start.sh /app/deploy/start.sh
# Spaces 以 UID 1000 執行：建立使用者並讓其可寫入 App_Data 與資料保護金鑰目錄
RUN useradd -m -u 1000 user && mkdir -p /app/Airbnb_Web/App_Data && chown -R 1000:1000 /app && chmod -R a+rX /opt/uv-python
# 切換為非 root 使用者
USER 1000
# 網站監聽 Spaces 預設埠 7860；正式環境設定（不顯示例外細節）
ENV HOME=/home/user ASPNETCORE_URLS=http://0.0.0.0:7860 ASPNETCORE_ENVIRONMENT=Production DOTNET_RUNNING_IN_CONTAINER=true
# 宣告對外埠
EXPOSE 7860
# 啟動：先推論 API、就緒後再啟動網站
CMD ["bash", "/app/deploy/start.sh"]
