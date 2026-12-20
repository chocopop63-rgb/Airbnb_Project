# -*- coding: utf-8 -*-
# =============================================================================
# explanations.py
# 用途：POST /api/v1/explain：top_features、contribution、output_space、base_value
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8、7.10 XAI）
# =============================================================================

# 匯入 APIRouter 與 Request
from fastapi import APIRouter, Request

# 匯入請求模型
from schemas.prediction import ExplainRequest

# 建立路由器（版本前綴 /api/v1）
router = APIRouter(prefix="/api/v1", tags=["explain"])


@router.post("/explain")
def explain(req: ExplainRequest, request: Request):
    """單筆 SHAP 解釋。"""
    # 呼叫應用程式層級的解釋服務（含快取）
    return request.app.state.explainer.explain(request.app.state.registry, req)
