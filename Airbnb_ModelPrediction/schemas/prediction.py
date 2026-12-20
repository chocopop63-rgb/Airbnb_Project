# -*- coding: utf-8 -*-
# =============================================================================
# prediction.py
# 用途：REST API 的請求、回應與錯誤格式（JSON 欄名固定 snake_case）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8 REST API 與整合契約）
# 原則：模型由每次請求的 experiment_id 指定，不使用全站共用的可變「目前模型」
# =============================================================================

# 匯入 Any、Optional，用於型別註記
from typing import Any, Optional

# 匯入 Pydantic 基底類別、欄位定義與設定
from pydantic import BaseModel, ConfigDict, Field

# 匯入 14 欄輸入契約
from schemas.listing import ListingInput


class ApiModel(BaseModel):
    """所有請求模型的共同設定：禁止額外欄位。"""

    # 未定義的欄位一律拒絕（避免目標欄位混入）
    model_config = ConfigDict(extra="forbid")


class PredictRequest(ApiModel):
    """POST /api/v1/predict 請求。"""

    # 模型 ID（省略時使用預設模型）
    experiment_id: Optional[str] = Field(None, max_length=40)
    # 版本（省略時使用服務固定 run_id；不符回 409）
    run_id: Optional[str] = Field(None, max_length=40)
    # 呼叫端追蹤用 request_id（省略時由服務產生）
    request_id: Optional[str] = Field(None, max_length=64)
    # 14 欄房源輸入
    listing: ListingInput


class BatchRow(ApiModel):
    """批次中的單列：row_number 與選填識別欄 + 原始 listing（逐列驗證，錯誤不影響其他列）。"""

    # 原始列序（必填，用於回傳對應）
    row_number: int = Field(..., ge=0)
    # 房源 id（選填，只供追溯，不進入 X）
    id: Optional[int] = None
    # 房東 id（選填，只供追溯，不進入 X）
    host_id: Optional[int] = None
    # 原始 14 欄（以字典接收，交由服務逐列驗證）
    listing: dict[str, Any]


class BatchRequest(ApiModel):
    """POST /api/v1/predict/batch 請求：同一模型的多列。"""

    # 模型 ID（省略時使用預設模型）
    experiment_id: Optional[str] = Field(None, max_length=40)
    # 版本
    run_id: Optional[str] = Field(None, max_length=40)
    # MVC 端任務編號（選填，只供追溯）
    job_id: Optional[str] = Field(None, max_length=64)
    # 批次列
    rows: list[BatchRow]


class Scenario(ApiModel):
    """條件模擬的單一情境：名稱與要調整的欄位。"""

    # 情境名稱（例如「情境 A」）
    name: str = Field(..., min_length=1, max_length=40)
    # 調整欄位（鍵必須是 14 欄之一）
    changes: dict[str, Any]


class SimulateRequest(ApiModel):
    """POST /api/v1/simulate 請求：同模型與版本、基準與多個情境。"""

    # 模型 ID
    experiment_id: Optional[str] = Field(None, max_length=40)
    # 版本
    run_id: Optional[str] = Field(None, max_length=40)
    # 基準房源
    baseline: ListingInput
    # 情境清單
    scenarios: list[Scenario]


class ExplainRequest(ApiModel):
    """POST /api/v1/explain 請求：同推論輸入及版本。"""

    # 模型 ID
    experiment_id: Optional[str] = Field(None, max_length=40)
    # 版本
    run_id: Optional[str] = Field(None, max_length=40)
    # 回傳前幾個特徵（省略時使用設定值）
    top_k: Optional[int] = Field(None, ge=1, le=30)
    # 14 欄房源輸入
    listing: ListingInput


class PredictionWarning(BaseModel):
    """推論警示（不阻擋推論）。"""

    # 警示代碼
    code: str
    # 相關欄位
    field: Optional[str] = None
    # 說明
    message: str


class PredictResponse(BaseModel):
    """單筆推論回應。"""

    # 請求追蹤 ID
    request_id: str
    # 模型 ID
    experiment_id: str
    # 版本
    run_id: str
    # 校準方式（raw / sigmoid）
    calibration: str
    # 低分閾值
    threshold_low: float
    # 低分機率（模型估計）
    prob_low: float
    # 高分機率 = 1 − prob_low
    prob_high: float
    # 預測類別（0 低分 / 1 高分，不是實際評分）
    predicted_rating_label: int
    # 類別名稱（low / high）
    predicted_class: str
    # Step 5 schema hash
    schema_hash: str
    # 警示清單
    warnings: list[PredictionWarning]


class ErrorResponse(BaseModel):
    """統一錯誤回應。"""

    # 錯誤代碼
    error_code: str
    # 說明（不含伺服器路徑）
    message: str
    # 欄位錯誤
    field_errors: list[dict[str, Any]]
    # 請求追蹤 ID
    request_id: str
