# -*- coding: utf-8 -*-
# =============================================================================
# models.py
# 用途：GET /api/v1/models：可用模型、預設模型、run_id、calibration、threshold_low、schema_hash，
#       以及表單下拉選單所需的行政區 → 社區對照
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.5、7.8）
# =============================================================================

# 匯入 APIRouter 與 Request
from fastapi import APIRouter, Request

# 匯入選項常數
from schemas.listing import INPUT_FEATURES, LICENSES, NEIGHBOURHOOD_GROUPS, ROOM_TYPES
# 匯入錯誤建構函式
from services.Errors import not_ready

# 建立路由器（版本前綴 /api/v1）
router = APIRouter(prefix="/api/v1", tags=["models"])


@router.get("/models")
def list_models(request: Request):
    """回傳模型清單與輸入選項。"""
    # 取得註冊表
    registry = request.app.state.registry
    # 參考資料未建立代表服務未就緒
    if registry.profile is None:
        # 503
        raise not_ready("模型參考資料未就緒")
    # 組合回應
    return {
        "run_id": registry.registry["run_id"],                          # 版本
        "variant": registry.registry["variant"],                        # 特徵方案
        "default_experiment": registry.default_id,                      # 預設模型
        "schema_hash": registry.registry["schema_hash"],                # schema 指紋
        "n_features": registry.registry["n_features"],                  # 特徵數
        "models": registry.list_models(),                               # 模型清單
        "input_features": INPUT_FEATURES,                               # 14 欄順序
        "options": {                                                    # 下拉選單
            "neighbourhood_group": NEIGHBOURHOOD_GROUPS,                 # 行政區
            "room_type": ROOM_TYPES,                                     # 房型
            "license": LICENSES,                                         # 許可
            "neighbourhood_by_group": registry.profile.neighbourhoods_by_group,  # 行政區 → 社區
        },  # 結束選項
    }  # 結束回應
