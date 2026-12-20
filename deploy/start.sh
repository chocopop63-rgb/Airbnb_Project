#!/usr/bin/env bash
# =============================================================================
# start.sh
# 用途：容器啟動腳本：先啟動 Python 推論 API（127.0.0.1:8001，只供容器內部使用），
#       等待 /health/ready 通過（4 個模型 SHA 與 schema 驗證完成）後，再啟動 ASP.NET Core 網站（0.0.0.0:7860）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.12 部署：推論服務不對外公開）
# =============================================================================
set -euo pipefail                                              # 任一指令失敗即中止

APP_ROOT=/app                                                   # 專案根目錄（與本機資料夾結構相同）
PY="$APP_ROOT/Airbnb_ModelPrediction/env/bin/python"            # 推論服務的虛擬環境 Python

cd "$APP_ROOT/Airbnb_ModelPrediction"                           # 切換到推論專案（設定檔以此為基準解析路徑）
"$PY" main.py &                                                 # 背景啟動 FastAPI（uvicorn）
API_PID=$!                                                      # 記錄程序 ID

echo "[start] 等待推論服務就緒…"                                  # 提示訊息
for i in $(seq 1 450); do                                       # 最多等待 450 × 2 秒（免費方案 CPU 很少，載入套件與模型較慢）
    if "$PY" -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health/ready', timeout=2).status == 200 else 1)" 2>/dev/null; then  # 呼叫就緒檢查
        echo "[start] 推論服務已就緒（${i}）"                     # 就緒
        break                                                   # 離開迴圈
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then                   # 推論程序已結束
        echo "[start] 推論服務啟動失敗" >&2                        # 錯誤訊息
        exit 1                                                  # 中止（不在模型不可用時啟動網站）
    fi
    sleep 2                                                     # 稍候再試
done

cd "$APP_ROOT/Airbnb_Web"                                       # 切換到網站發布目錄（ContentRoot，TrainingRoot 以此解析）
export ASPNETCORE_URLS="http://0.0.0.0:${PORT:-7860}"           # 監聽平台指定的埠（Render 提供 PORT；未提供時用 7860）
exec dotnet Airbnb_Web.dll                                      # 以前景程序啟動網站（接收容器停止訊號）
