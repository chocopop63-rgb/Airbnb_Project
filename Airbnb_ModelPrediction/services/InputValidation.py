# -*- coding: utf-8 -*-
# =============================================================================
# InputValidation.py
# 用途：14 欄輸入的跨欄位驗證、分布警示與 DataFrame 轉換
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.6 輸入契約、7.10 模擬提示）
# 原則：參考統計只讀 Train（類別詞彙、範圍）與 cleaned.csv（合法行政區對照）；不 fit 任何模型參數
# =============================================================================

# 匯入 numpy，用於數值判斷
import numpy as np
# 匯入 pandas，用於讀取 CSV 與建立 DataFrame
import pandas as pd
# 匯入 Pydantic 驗證錯誤類別
from pydantic import ValidationError

# 匯入輸入契約與欄位清單
from schemas.listing import CATEGORICAL_FEATURES, INPUT_FEATURES, NUMERIC_FEATURES, ListingInput


class ReferenceProfile:
    """推論參考資料：合法社區對照、Train 類別次數、Train 數值範圍、轉換器截尾上界。"""

    def __init__(self, train_csv, cleaned_csv, cap_upper, warn_cfg):
        """train_csv：Step 3 Train；cleaned_csv：清洗後 20,758 筆；cap_upper：轉換器 P99 上界；warn_cfg：警示設定。"""
        # 讀取 Train（只讀需要的欄位）
        train = pd.read_csv(train_csv, usecols=INPUT_FEATURES, keep_default_na=False, na_values=[""])
        # 讀取清洗後資料的地區欄位（建立合法行政區對照）
        cleaned = pd.read_csv(cleaned_csv, usecols=["neighbourhood_group", "neighbourhood"], keep_default_na=False, na_values=[""])
        # 社區 → 行政區集合（同名社區理論上只屬一區）
        self.group_of = cleaned.groupby("neighbourhood")["neighbourhood_group"].agg(lambda s: set(s)).to_dict()
        # 行政區 → 社區排序清單（供下拉選單）
        self.neighbourhoods_by_group = {g: sorted(s["neighbourhood"].unique().tolist()) for g, s in cleaned.groupby("neighbourhood_group")}
        # Train 各類別欄位的出現次數
        self.train_counts = {c: train[c].value_counts().to_dict() for c in CATEGORICAL_FEATURES}
        # Train 數值欄位最小值
        self.train_min = {c: float(train[c].min()) for c in NUMERIC_FEATURES}
        # Train 數值欄位最大值
        self.train_max = {c: float(train[c].max()) for c in NUMERIC_FEATURES}
        # 轉換器的截尾上界（P99，由 Train 擬合）
        self.cap_upper = dict(cap_upper)
        # 警示設定（紐約範圍、罕見門檻）
        self.warn_cfg = dict(warn_cfg)


def _warning(code, field, message):
    """建立警示字典。"""
    # 回傳固定格式
    return {"code": code, "field": field, "message": message}


def _field_error(field, message, error_type="value_error"):
    """建立欄位錯誤字典。"""
    # 回傳固定格式
    return {"field": field, "message": message, "type": error_type}


def check_listing(listing, profile):
    """跨欄位檢查與分布警示；回傳 (field_errors, warnings)。"""
    # 欄位錯誤清單
    errors = []
    # 警示清單
    warnings = []
    # Studio 一致性：Studio 的臥室數依清洗規則必須為空
    if listing.is_Studio == 1 and listing.bedrooms is not None:
        # 記錄錯誤
        errors.append(_field_error("bedrooms", "is_Studio=1 時 bedrooms 必須為空（Studio 以 is_Studio 表示）"))
    # 非 Studio 卻沒有臥室數：交由轉換器補值並提示
    if listing.is_Studio == 0 and listing.bedrooms is None:
        # 記錄警示
        warnings.append(_warning("IMPUTED_VALUE", "bedrooms", "非 Studio 的 bedrooms 為空，將以 Train 中位數補值"))
    # 社區曾出現在清洗資料中的行政區集合
    groups = profile.group_of.get(listing.neighbourhood)
    # 社區存在但不屬於所選行政區 → 不合法組合
    if groups is not None and listing.neighbourhood_group not in groups:
        # 記錄錯誤
        errors.append(_field_error("neighbourhood", f"{listing.neighbourhood} 不屬於 {listing.neighbourhood_group}"))
    # 社區完全未知 → 警示（轉換器歸入 infrequent）
    if groups is None:
        # 記錄警示
        warnings.append(_warning("UNKNOWN_CATEGORY", "neighbourhood", f"未知社區 {listing.neighbourhood}，模型將視為罕見類別"))
    # 逐一類別欄位檢查 Train 次數
    for col in CATEGORICAL_FEATURES:
        # 取得 Train 出現次數
        n = profile.train_counts[col].get(getattr(listing, col), 0)
        # 已知但罕見（低於 OHE min_frequency）
        if 0 < n < profile.warn_cfg["rare_category_count"]:
            # 記錄警示
            warnings.append(_warning("RARE_CATEGORY", col, f"{getattr(listing, col)} 在 Train 僅 {n} 筆，模型將歸入罕見類別"))
        # 社區以外的類別在 Train 未出現（社區已在上面處理）
        if n == 0 and col != "neighbourhood":
            # 記錄警示
            warnings.append(_warning("UNSEEN_CATEGORY", col, f"{getattr(listing, col)} 未出現在 Train"))
    # 紐約緯度範圍
    lat_lo, lat_hi = profile.warn_cfg["nyc_latitude"]
    # 紐約經度範圍
    lon_lo, lon_hi = profile.warn_cfg["nyc_longitude"]
    # 座標超出紐約資料範圍
    if not (lat_lo <= listing.latitude <= lat_hi and lon_lo <= listing.longitude <= lon_hi):
        # 記錄警示
        warnings.append(_warning("OUT_OF_NYC", "latitude", "座標超出紐約資料範圍，預測可信度降低"))
    # 逐一數值欄位
    for col in NUMERIC_FEATURES:
        # 取得值
        value = getattr(listing, col)
        # 空值交由轉換器補值
        if value is None:
            # bedrooms 已在 Studio 一致性檢查處理，不重複提示
            if col != "bedrooms":
                # 記錄警示
                warnings.append(_warning("IMPUTED_VALUE", col, f"{col} 為空，將以 Train 中位數補值"))
            # 下一欄
            continue
        # 超過截尾上界（P99）
        if col in profile.cap_upper and value > profile.cap_upper[col]:
            # 記錄警示
            warnings.append(_warning("CAPPED_VALUE", col, f"{col}={value:g} 超過 Train P99 上界 {profile.cap_upper[col]:g}，將被截尾"))
        # 超出 Train 範圍
        elif value < profile.train_min[col] or value > profile.train_max[col]:
            # 記錄警示
            warnings.append(_warning("OUT_OF_TRAIN_RANGE", col, f"{col}={value:g} 超出 Train 範圍 [{profile.train_min[col]:g}, {profile.train_max[col]:g}]"))
    # 回傳兩份清單
    return errors, warnings


def parse_listing(data):
    """把字典驗證為 ListingInput；回傳 (listing, field_errors)。"""
    # 嘗試驗證
    try:
        # 通過即回傳物件
        return ListingInput.model_validate(data), []
    # 驗證失敗
    except ValidationError as err:
        # 轉為欄位錯誤清單
        return None, [_field_error(".".join(str(p) for p in e["loc"]), e["msg"], e["type"]) for e in err.errors()]


def to_frame(listings):
    """ListingInput 清單 → 符合 A1 input_features 順序與型態的 DataFrame。"""
    # 逐筆轉字典
    records = [item.model_dump() for item in listings]
    # 建立 DataFrame 並固定欄序
    df = pd.DataFrame.from_records(records, columns=INPUT_FEATURES)
    # 逐一數值欄位轉 float64（None → NaN）
    for col in NUMERIC_FEATURES:
        # 轉型
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    # 逐一類別欄位轉為字串物件
    for col in CATEGORICAL_FEATURES:
        # 轉型
        df[col] = df[col].astype(object)
    # Studio 標記轉 int64
    df["is_Studio"] = df["is_Studio"].astype("int64")
    # 數值欄位不可有無限值（Pydantic 已阻擋，這裡再保護一次）
    if np.isinf(df[NUMERIC_FEATURES].to_numpy(dtype="float64")).any():
        # 拋出錯誤
        raise ValueError("數值欄位含無限值")
    # 回傳
    return df
