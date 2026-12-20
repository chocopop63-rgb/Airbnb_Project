# -*- coding: utf-8 -*-
# =============================================================================
# health.py
# 用途：GET /health/live（程序存活）與 GET /health/ready（模型註冊、schema、artifact 檢核）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8 REST API）
# =============================================================================

# 匯入 APIRouter 與 Request
from fastapi import APIRouter, Request
# 匯入 JSONResponse，用於回傳 503
from fastapi.responses import JSONResponse

# 建立路由器
router = APIRouter(tags=["health"])


@router.get("/health/live")
def live():
    """程序存活。"""
    # 回傳狀態
    return {"status": "alive"}


@router.get("/health/ready")
def ready(request: Request):
    """模型就緒狀態；預設模型不可用時回 503。"""
    # 取得註冊表
    registry = request.app.state.registry
    # 是否就緒
    ok = registry.is_ready()
    # 組合內容（不含路徑）
    body = {"status": "ready" if ok else "not_ready", "run_id": registry.registry["run_id"],
            "default_experiment": registry.default_id, "schema_hash": registry.registry["schema_hash"],
            "models": [{"experiment_id": m["experiment_id"], "status": m["status"], "error": m["error"]} for m in registry.list_models()],
            "startup_error": registry.startup_error}  # 結束內容
    # 就緒 200，否則 503
    return JSONResponse(body, status_code=200 if ok else 503)
