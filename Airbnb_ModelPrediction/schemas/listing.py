# -*- coding: utf-8 -*-
# =============================================================================
# listing.py
# 用途：A1 schema 的 14 欄原始輸入契約（型別、範圍與下拉選項）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.6 單筆及批次輸入資料契約）
# 原則：每欄都必須出現（允許的空值由凍結轉換器補值）；禁止額外欄位，
#       rating、rating_status、rating_label、dataset_split 等不得當成特徵送入
# =============================================================================

# 匯入 Literal、Optional，用於定義下拉選項與可空欄位
from typing import Literal, Optional

# 匯入 Pydantic 的基底類別、欄位定義與設定
from pydantic import BaseModel, ConfigDict, Field

# 14 個輸入欄位的固定順序（與 Step 5 A1 schema.input_features 相同）
INPUT_FEATURES = [
    "latitude", "longitude", "price", "baths", "minimum_nights",          # 位置、價格、浴室、最低晚數
    "calculated_host_listings_count", "availability_365", "bedrooms",      # 房東房源數、可訂天數、臥室
    "beds", "neighbourhood_group", "neighbourhood", "room_type",           # 床數、行政區、社區、房型
    "license", "is_Studio",                                                # 許可、Studio
]  # 結束欄位清單
# 數值欄位（送入轉換器前轉為 float64）
NUMERIC_FEATURES = INPUT_FEATURES[:9]
# 類別欄位（字串）
CATEGORICAL_FEATURES = ["neighbourhood_group", "neighbourhood", "room_type", "license"]
# 行政區選項
NEIGHBOURHOOD_GROUPS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
# 房型選項
ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]
# 許可選項
LICENSES = ["License", "Exempt", "No License"]


class ListingInput(BaseModel):
    """單筆房源的 14 欄業務原始輸入（不含 One Hot 或衍生欄位）。"""

    # 禁止額外欄位、禁止 NaN / Inf、禁止字串自動轉數字以外的寬鬆轉型
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    # 緯度：必填，-90 至 90
    latitude: float = Field(..., ge=-90, le=90, description="緯度")
    # 經度：必填，-180 至 180
    longitude: float = Field(..., ge=-180, le=180, description="經度")
    # 每晚價格（USD）：必填、非負
    price: float = Field(..., ge=0, description="每晚價格 USD")
    # 浴室數：可空、非負（允許半套）
    baths: Optional[float] = Field(..., ge=0, description="浴室數")
    # 最低入住晚數：整數、至少 1
    minimum_nights: int = Field(..., ge=1, description="最低入住晚數")
    # 房東房源數：整數、至少 1
    calculated_host_listings_count: int = Field(..., ge=1, description="房東房源數")
    # 365 天可出租天數：0 至 365
    availability_365: int = Field(..., ge=0, le=365, description="可出租天數")
    # 臥室數：可空（Studio 為空）、非負
    bedrooms: Optional[int] = Field(..., ge=0, description="臥室數")
    # 床數：可空、非負
    beds: Optional[int] = Field(..., ge=0, description="床數")
    # 行政區：固定五區
    neighbourhood_group: Literal["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"] = Field(..., description="行政區")
    # 社區名稱：非空字串
    neighbourhood: str = Field(..., min_length=1, max_length=100, description="社區")
    # 房型：固定四類
    room_type: Literal["Entire home/apt", "Private room", "Shared room", "Hotel room"] = Field(..., description="房型")
    # 許可：固定三類
    license: Literal["License", "Exempt", "No License"] = Field(..., description="營業許可")
    # Studio 標記：0 或 1
    is_Studio: Literal[0, 1] = Field(..., description="1 為 Studio")
