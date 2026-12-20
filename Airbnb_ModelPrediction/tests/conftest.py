# -*- coding: utf-8 -*-
# =============================================================================
# conftest.py
# 用途：pytest 共用 fixture：啟動一次 FastAPI（含 lifespan 模型載入）、範例房源、Predict 原始資料
# =============================================================================

# 匯入 sys，用於加入專案根目錄
import sys
# 匯入 warnings，用於關閉 TestClient 的套件棄用提示
import warnings
# 匯入 Path，用於組合路徑
from pathlib import Path

# 匯入 pandas，用於讀取 Predict 原始資料
import pandas as pd
# 匯入 pytest
import pytest

# 推論專案根目錄加入搜尋路徑（讓 main、services 可被匯入）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# 關閉 starlette TestClient 的 httpx 棄用提示
warnings.filterwarnings("ignore", message=".*httpx.*")

# 匯入 TestClient
from fastapi.testclient import TestClient  # noqa: E402
# 匯入應用程式
from main import app  # noqa: E402
# 匯入設定
from services.Settings import SETTINGS  # noqa: E402

# 08 文件 7.8 的單筆 API 範例房源
SAMPLE_LISTING = {
    "latitude": 40.76068, "longitude": -73.90926, "price": 120, "baths": 1, "minimum_nights": 30,   # 位置、價格、浴室、晚數
    "calculated_host_listings_count": 1, "availability_365": 365, "bedrooms": 1, "beds": 2,        # 房東房源數、可訂、臥室、床
    "neighbourhood_group": "Queens", "neighbourhood": "Astoria", "room_type": "Private room",      # 地區與房型
    "license": "No License", "is_Studio": 0,                                                      # 許可與 Studio
}  # 結束範例


@pytest.fixture(scope="session")
def client():
    """整個測試期間共用一個已載入模型的 TestClient。"""
    # 進入 lifespan（載入模型）
    with TestClient(app) as c:
        # 提供給測試
        yield c


@pytest.fixture()
def listing():
    """每個測試取得範例房源的複本。"""
    # 回傳複本
    return dict(SAMPLE_LISTING)


@pytest.fixture(scope="session")
def predict_rows():
    """讀取 Step 3 Predict 原始資料（14 欄 + id / host_id）。"""
    # 讀取 CSV（id、host_id 保留整數；空字串視為缺失）
    df = pd.read_csv(SETTINGS.path("predict_split"), dtype={"id": "int64", "host_id": "int64"}, keep_default_na=False, na_values=[""])
    # 回傳
    return df


def to_listing(row):
    """DataFrame 列 → API 的 listing 字典（NaN 轉 None、整數欄轉 int）。"""
    # 整數欄位
    ints = {"minimum_nights", "calculated_host_listings_count", "availability_365", "bedrooms", "beds", "is_Studio"}
    # 結果字典
    out = {}
    # 逐一欄位
    for col in SAMPLE_LISTING:
        # 取值
        value = row[col]
        # 缺失值轉 None
        if pd.isna(value):
            # 設為 None
            out[col] = None
        # 整數欄
        elif col in ints:
            # 轉 int
            out[col] = int(value)
        # 浮點欄
        elif isinstance(value, (int, float)):
            # 轉 float
            out[col] = float(value)
        # 字串欄
        else:
            # 原值
            out[col] = value
    # 回傳
    return out
