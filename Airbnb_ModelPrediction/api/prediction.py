# -*- coding: utf-8 -*-
# =============================================================================
# prediction.py
# 用途：POST /api/v1/predict、/api/v1/predict/batch、/api/v1/simulate
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8 REST API 與整合契約）
# 原則：路由只處理 HTTP；推論流程由 services 負責
# =============================================================================

# 匯入 APIRouter 與 Request
from fastapi import APIRouter, Request

# 匯入請求 / 回應模型
from schemas.prediction import BatchRequest, PredictRequest, PredictResponse, SimulateRequest
# 匯入推論服務
from services.InferencePipeline import predict_batch, predict_single
# 匯入模擬服務
from services.SimulationService import simulate

# 建立路由器（版本前綴 /api/v1）
router = APIRouter(prefix="/api/v1", tags=["prediction"])


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    """單筆推論。"""
    # 呼叫服務
    return predict_single(request.app.state.registry, req)


@router.post("/predict/batch")
def predict_rows(req: BatchRequest, request: Request):
    """批次推論（同模型，逐列回傳成功 / 錯誤）。"""
    # 呼叫服務
    return predict_batch(request.app.state.registry, req)


@router.post("/simulate")
def simulate_scenarios(req: SimulateRequest, request: Request):
    """條件模擬（同模型與版本）。"""
    # 呼叫服務
    return simulate(request.app.state.registry, req)
