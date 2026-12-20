# -*- coding: utf-8 -*-
# =============================================================================
# main.py
# 用途：Airbnb Step 7 Python 模型推論服務（FastAPI 內部 API）入口
#       啟動：python main.py   或   uvicorn main:app --host 127.0.0.1 --port 8001
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.4 Python 模型預測專案、7.8 REST API）
# 流程：lifespan 載入 ModelRegistry（核對 SHA256 / schema / run_id）→ 註冊路由 → 統一錯誤格式
# 原則：只供 MVC 以 typed HttpClient 呼叫；不重新訓練、不接受上傳模型；錯誤不外洩伺服器路徑
# =============================================================================

# 匯入 uuid，用於產生 request_id
import uuid
# 匯入 asynccontextmanager，用於 lifespan
from contextlib import asynccontextmanager

# 匯入 FastAPI 與 Request
from fastapi import FastAPI, Request
# 匯入請求驗證錯誤類別
from fastapi.exceptions import RequestValidationError
# 匯入 JSONResponse
from fastapi.responses import JSONResponse

# 匯入設定（匯入時即把 TrainingRoot 加入 sys.path，必須最先匯入）
from services.Settings import SETTINGS
# 匯入路由
from api import explanations, health, models, prediction
# 匯入 API 錯誤類別
from services.Errors import ApiError
# 匯入解釋服務
from services.ExplanationService import ExplanationService
# 匯入模型註冊表
from services.ModelRegistry import ModelRegistry


@asynccontextmanager
async def lifespan(app):
    """啟動時預載並校驗模型；關閉時不需額外清理。"""
    # 建立並載入註冊表
    app.state.registry = ModelRegistry(SETTINGS).load()
    # 建立解釋服務（含快取）
    app.state.explainer = ExplanationService()
    # 啟動摘要
    print(f"[Airbnb_ModelPrediction] run_id={SETTINGS.run_id}｜ready={app.state.registry.is_ready()}｜"
          + "｜".join(f"{m['experiment_id']}:{m['status']}" for m in app.state.registry.list_models()))  # 各模型狀態
    # 交出控制權給應用程式
    yield


# 建立 FastAPI 應用程式
app = FastAPI(title="Airbnb Model Prediction API", version="1.0.0", lifespan=lifespan)


def request_id_of(request):
    """取得本次請求的 request_id（中介層已設定）。"""
    # 讀取 state，沒有時產生新的
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def error_response(request, status_code, error_code, message, field_errors=None):
    """建立統一錯誤回應。"""
    # 回傳 JSON
    return JSONResponse(status_code=status_code,
                        content={"error_code": error_code, "message": message,
                                 "field_errors": field_errors or [], "request_id": request_id_of(request)})  # 結束內容


@app.middleware("http")
async def request_context(request: Request, call_next):
    """設定 request_id 並限制請求大小（超過 → 413）。"""
    # 沿用呼叫端 X-Request-ID，否則產生
    request.state.request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    # 宣告的內容長度
    length = request.headers.get("content-length")
    # 超過上限
    if length and length.isdigit() and int(length) > SETTINGS.limit("max_body_bytes"):
        # 413
        return error_response(request, 413, "PAYLOAD_TOO_LARGE", "請求內容超過大小限制")
    # 執行下一層
    response = await call_next(request)
    # 回應標頭帶回 request_id
    response.headers["X-Request-ID"] = request.state.request_id
    # 回傳
    return response


@app.exception_handler(ApiError)
async def handle_api_error(request: Request, exc: ApiError):
    """服務層錯誤 → 對應狀態碼。"""
    # 回傳統一格式
    return error_response(request, exc.status_code, exc.error_code, exc.message, exc.field_errors)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    """JSON 格式錯誤 → 400；欄位不合法 → 422。"""
    # 錯誤清單
    errors = exc.errors()
    # JSON 無法解析
    if any(e.get("type") == "json_invalid" for e in errors):
        # 400
        return error_response(request, 400, "BAD_REQUEST", "JSON 格式錯誤")
    # 轉為欄位錯誤（去掉 body 前綴）
    field_errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"], "type": e["type"]} for e in errors]
    # 422
    return error_response(request, 422, "VALIDATION_ERROR", "欄位不合法", field_errors)


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception):
    """未預期錯誤 → 500（不外洩堆疊與路徑）。"""
    # 伺服器端記錄類型
    print(f"[Airbnb_ModelPrediction] 未預期錯誤 {type(exc).__name__}（request_id={request_id_of(request)}）")
    # 500
    return error_response(request, 500, "INTERNAL_ERROR", "伺服器內部錯誤")


# 註冊 health 路由
app.include_router(health.router)
# 註冊模型清單路由
app.include_router(models.router)
# 註冊推論與模擬路由
app.include_router(prediction.router)
# 註冊解釋路由
app.include_router(explanations.router)


# 直接執行本檔（Visual Studio F5 或 python main.py）時啟動 Uvicorn
if __name__ == "__main__":
    # 匯入 uvicorn
    import uvicorn
    # 依設定的主機與連接埠啟動（只綁定本機）
    uvicorn.run(app, host=SETTINGS.config["server"]["host"], port=SETTINGS.config["server"]["port"])
