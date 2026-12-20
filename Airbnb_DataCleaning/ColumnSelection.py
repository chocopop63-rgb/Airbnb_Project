# -*- coding: utf-8 -*-
# =============================================================================
# ColumnSelection.py
# 用途：Step 1 欄位篩選（完整 22 欄 → 16 欄）
# 依據：01_欄位篩選報告、03_Airbnb_Step2_10_Pipeline（新增設計：column_selection）
# =============================================================================

# 從清洗模組匯入 16 欄契約、品質關卡函式與讀檔函式
from DataCleaning import RAW_COLUMNS, require, read_raw_csv

# Step 1 決定排除的 6 個欄位
DROP_COLUMNS = [
    "name",                   # 房源名稱：暫不進行文字分析
    "host_name",              # 房東姓名：識別性文字
    "number_of_reviews",      # 累計評論數：新房源可能沒有歷史評論
    "last_review",            # 最後評論日期：新房源可能沒有最後評論日期
    "reviews_per_month",      # 每月評論數：新房源可能沒有歷史評論頻率
    "number_of_reviews_ltm",  # 近一年評論數：新房源可能沒有近一年評論紀錄
]  # 結束 DROP_COLUMNS 清單

# 6 個排除欄位在原始 CSV 中的型態（讀取完整 22 欄時一併指定）
DROP_DTYPES = {
    "name": "str",                    # 字串
    "host_name": "str",               # 字串
    "number_of_reviews": "int64",     # 整數
    "last_review": "str",             # 日期字串（不轉換，直接排除）
    "reviews_per_month": "float64",   # 浮點數
    "number_of_reviews_ltm": "int64", # 整數
}  # 結束 DROP_DTYPES 字典

# 完整原始 CSV 應有的欄位總數（16 + 6 = 22）
FULL_COLUMN_COUNT = len(RAW_COLUMNS) + len(DROP_COLUMNS)  # 22 欄


def read_full_csv(path):
    """讀取完整 22 欄原始 CSV，保留 id 精度（int64）並驗證欄位結構。"""
    # 呼叫共用讀檔函式，並補上 6 個排除欄位的型態
    df_full = read_raw_csv(path, extra_dtypes=DROP_DTYPES)
    # 欄位數必須為 22
    require(df_full.shape[1] == FULL_COLUMN_COUNT, f"原始 CSV 應為 {FULL_COLUMN_COUNT} 欄，實際為 {df_full.shape[1]}")
    # 回傳完整 DataFrame
    return df_full


def ColumnSelection(df):
    """依 Step 1 決策剔除 6 欄，回傳依 16 欄契約排序的新 DataFrame（不修改原始 df）。"""
    # 預期欄位集合 = 16 個保留欄位 + 6 個排除欄位
    expected = set(RAW_COLUMNS) | set(DROP_COLUMNS)
    # 欄位名稱不可重複，且必須剛好是 22 欄（不可缺少、不可多出）
    require(df.columns.is_unique and set(df.columns) == expected, "Expected 22 raw columns（輸入欄位與完整 22 欄契約不符）")
    # 剔除指定 6 欄（drop 會回傳新物件，不影響原始 df）
    filtered = df.drop(columns=DROP_COLUMNS)
    # 篩選前後筆數必須相同
    require(len(filtered) == len(df), "Row count changed（篩選後筆數改變）")
    # 篩選後必須剩下 16 欄
    require(filtered.shape[1] == len(RAW_COLUMNS), f"篩選後應為 {len(RAW_COLUMNS)} 欄，實際為 {filtered.shape[1]}")
    # 依 16 欄契約排序並複製，回傳獨立的 DataFrame
    return filtered.loc[:, RAW_COLUMNS].copy()
