# -*- coding: utf-8 -*-
# =============================================================================
# DataCleaning.py
# 用途：Step 2.10 資料清洗 Pipeline（篩選後 16 欄 → 清洗後 18 欄）
# 依據：02_Airbnb_資料清洗檢查結果報告_Step2.1-2.9、03_Airbnb_Step2_10_Pipeline
# 設計邊界：只執行固定（確定性）清洗與驗證；不建立 rating_label、不補值、不縮尾、不標準化
# =============================================================================

# 匯入 numpy，用於 NaN、無限值判斷與條件選擇
import numpy as np
# 匯入 pandas，用於 DataFrame 資料處理
import pandas as pd

# -----------------------------------------------------------------------------
# 一、資料契約常數（欄位、型態、合法類別、固定基準）
# -----------------------------------------------------------------------------

# 篩選後 16 欄的欄位順序（既有清洗模組的輸入契約）
RAW_COLUMNS = [
    "id",                              # 房源編號（輔助保留，唯一識別）
    "host_id",                         # 房東編號（輔助保留，可重複）
    "neighbourhood_group",             # 行政區域
    "neighbourhood",                   # 社區名稱
    "latitude",                        # 緯度
    "longitude",                       # 經度
    "room_type",                       # 房間類型
    "price",                           # 每晚價格
    "minimum_nights",                  # 最少入住天數
    "calculated_host_listings_count",  # 房東房源數量
    "availability_365",                # 可預訂天數（條件式保留）
    "license",                         # 營業許可
    "rating",                          # 房源評分（目標欄位來源）
    "bedrooms",                        # 臥室數
    "beds",                            # 床位數
    "baths",                           # 浴室數
]  # 結束 RAW_COLUMNS 清單

# 清洗後新增的 2 個衍生欄位（附加在原有 16 欄之後）
NEW_COLUMNS = ["rating_status", "is_Studio"]  # 評分狀態、是否為 Studio
# 清洗後完整 18 欄的欄位順序
CLEAN_COLUMNS = RAW_COLUMNS + NEW_COLUMNS  # 16 欄 + 2 欄 = 18 欄

# 篩選後 16 欄在原始 CSV 中應有的型態（Step 2.1：6 個 int64、3 個 float64、7 個 str）
RAW_DTYPES = {
    "id": "int64",                              # 大整數 id 必須維持 int64，不可轉 float
    "host_id": "int64",                         # 房東編號 int64
    "neighbourhood_group": "str",               # 字串
    "neighbourhood": "str",                     # 字串
    "latitude": "float64",                      # 浮點數
    "longitude": "float64",                     # 浮點數
    "room_type": "str",                         # 字串
    "price": "float64",                         # 浮點數
    "minimum_nights": "int64",                  # 整數
    "calculated_host_listings_count": "int64",  # 整數
    "availability_365": "int64",                # 整數
    "license": "str",                           # 字串（尚未歸併）
    "rating": "str",                            # 字串（含 New / No rating）
    "bedrooms": "str",                          # 字串（含 Studio）
    "beds": "int64",                            # 整數
    "baths": "str",                             # 字串（含 Not specified）
}  # 結束 RAW_DTYPES 字典

# 清洗後 18 欄的預期型態（資料契約）
CLEAN_DTYPES = {
    "id": "int64",                              # 保持原值
    "host_id": "int64",                         # 保持原值
    "neighbourhood_group": "str",               # 去除首尾空白
    "neighbourhood": "str",                     # 去除首尾空白
    "latitude": "float64",                      # 保持原值
    "longitude": "float64",                     # 保持原值
    "room_type": "str",                         # 去除首尾空白
    "price": "float64",                         # 保持原值
    "minimum_nights": "int64",                  # 保持原值
    "calculated_host_listings_count": "int64",  # 保持原值
    "availability_365": "int64",                # 保持原值
    "license": "str",                           # 歸併為三類
    "rating": "float64",                        # 轉為數值，特殊狀態為 NaN
    "bedrooms": "Int64",                        # nullable 整數，Studio 為 <NA>
    "beds": "int64",                            # 保持原值
    "baths": "float64",                         # 轉為數值，Not specified 為 NaN
    "rating_status": "str",                     # 新增：Rated / New / No rating
    "is_Studio": "int64",                       # 新增：1 = Studio、0 = 非 Studio
}  # 結束 CLEAN_DTYPES 字典

# 需要做首尾空白清洗的字串欄位
STRING_COLUMNS = [col for col, dt in RAW_DTYPES.items() if dt == "str"]  # 自動挑出 7 個字串欄位

# rating 欄位的特殊狀態字串（保留狀態，不視為錯誤）
RATING_SPECIAL = ["New", "No rating"]  # 新房源、未評分
# rating_status 的合法類別
RATING_STATUS_VALUES = ["Rated", "New", "No rating"]  # 三種評分狀態
# bedrooms 的結構性缺失字串
BEDROOMS_STUDIO = "Studio"  # Studio 沒有獨立臥室
# baths 的一般數值缺失字串
BATHS_MISSING = "Not specified"  # 未標示浴室數
# license 歸併後的合法類別
LICENSE_VALUES = ["License", "No License", "Exempt"]  # 三種許可類別
# 合法登記編號格式（不區分大小寫）：OSE-STRREG-數字
LICENSE_PATTERN = r"(?i)^OSE-STRREG-\d+$"  # 正規表示式
# neighbourhood_group 的合法類別（紐約五大行政區）
NEIGHBOURHOOD_GROUPS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]  # 5 類
# room_type 的合法類別
ROOM_TYPES = ["Entire home/apt", "Hotel room", "Private room", "Shared room"]  # 4 類
# 紐約市的經緯度合理範圍（寬鬆邊界，只用來攔截明顯錯誤座標）
LAT_RANGE = (40.40, 41.00)  # 緯度下限、上限
LON_RANGE = (-74.30, -73.60)  # 經度下限、上限

# 本次資料集（new_york_listings_2024.csv）的固定驗收基準（來自 03 文件第 9 節）
CURRENT_DATASET_BASELINE = {
    "rows": 20758,                                                            # 資料筆數
    "rating_status": {"Rated": 17006, "New": 159, "No rating": 3593},         # 評分狀態筆數
    "is_Studio": {0: 18943, 1: 1815},                                         # Studio 標記筆數
    "license": {"License": 1054, "No License": 17569, "Exempt": 2135},        # License 類別筆數
    "missing": {"rating": 3752, "bedrooms": 1815, "baths": 13},               # 既定缺失（其餘欄位為 0）
    "host_id_nunique": 12449,                                                 # 不同房東數
}  # 結束 CURRENT_DATASET_BASELINE 字典


# -----------------------------------------------------------------------------
# 二、共用工具函式
# -----------------------------------------------------------------------------

def require(condition, message):
    """品質關卡：條件不成立時拋出 ValueError，停止本次流程。"""
    # 將條件轉成 Python 布林值後判斷（避免 numpy.bool_ 的歧義）
    if not bool(condition):
        # 拋出 ValueError，提示對應的錯誤訊息；不自動刪除或猜測修正
        raise ValueError(f"[DataCleaning FAIL] {message}")


def dtype_name(series):
    """回傳欄位型態的字串名稱（例如 'int64'、'str'、'Int64'）。"""
    # pandas 3 的預設字串型態轉成字串後為 'str'
    return str(series.dtype)


def read_raw_csv(path, usecols=None, extra_dtypes=None):
    """讀取 UTF-8 原始 CSV，並明確指定保留欄位的 int64、float64 與字串型態。"""
    # 先複製型態對照表，避免修改全域常數
    dtype_map = dict(RAW_DTYPES)
    # 若有額外欄位（例如完整 22 欄中的 6 個排除欄位），一併指定型態
    if extra_dtypes:
        # 合併額外的型態對照
        dtype_map.update(extra_dtypes)
    # 讀取 CSV：指定編碼與型態；keep_default_na=False 避免把特殊字串誤判為缺失
    df = pd.read_csv(path, encoding="utf-8", dtype=dtype_map, usecols=usecols, keep_default_na=False, na_values=[""])
    # 回傳讀入的 DataFrame
    return df


def read_clean_csv(path):
    """重新載入已清洗的 18 欄 CSV，並恢復約定型態（CSV 不保存 pandas dtype）。"""
    # 讀取 CSV 並依清洗後契約指定型態；空字串視為缺失
    df = pd.read_csv(path, encoding="utf-8", dtype=CLEAN_DTYPES, keep_default_na=False, na_values=[""])
    # 回傳恢復型態後的 DataFrame
    return df


# -----------------------------------------------------------------------------
# 三、輸入驗證（對應 Step 2.1 品質、2.2 缺失、2.4 重複）
# -----------------------------------------------------------------------------

def validate_raw(df):
    """確認篩選後 16 欄的契約：欄位、型態、非空與唯一性。"""
    # 檢查欄位名稱不可重複
    require(df.columns.is_unique, "輸入欄位名稱重複")
    # 檢查欄位必須剛好是 16 欄契約（不可缺少、不可多出）
    require(list(df.columns) == RAW_COLUMNS, f"輸入欄位與 16 欄契約不符：{list(df.columns)}")
    # 檢查至少要有一筆資料
    require(len(df) > 0, "輸入資料為空")
    # 逐欄檢查型態是否符合原始契約
    for col, expected in RAW_DTYPES.items():
        # 取得實際型態名稱
        actual = dtype_name(df[col])
        # 型態不符就停止
        require(actual == expected, f"欄位 {col} 型態應為 {expected}，實際為 {actual}")
    # 檢查 16 欄原始資料不可有 Pandas 可識別的缺失值（Step 2.2：isna() 均為 0）
    na_counts = df.isna().sum()
    # 若任何欄位有缺失，列出欄位名稱
    require(na_counts.sum() == 0, f"輸入資料有非預期缺失：{na_counts[na_counts > 0].to_dict()}")
    # 檢查房源 id 必須唯一（房源識別鍵有效）
    require(df["id"].is_unique, "房源 id 重複")
    # 檢查不可有完全重複的資料列
    require(df.duplicated().sum() == 0, "存在完全重複的資料列")
    # 驗證通過，原樣回傳 DataFrame 以便繼續 pipe()
    return df


# -----------------------------------------------------------------------------
# 四、確定性清洗（對應 Step 2.3 型態轉換、2.5 字串清洗）
# -----------------------------------------------------------------------------

def clean_strings(df):
    """去除所有字串欄位的首尾空白（例如 rating 的 '5.0 '）。"""
    # 逐一處理 7 個字串欄位
    for col in STRING_COLUMNS:
        # 使用 .str.strip() 去除前後空白，並維持 str 型態
        df[col] = df[col].str.strip()
    # 回傳清洗後的 DataFrame
    return df


def convert_rating(df):
    """rating：先區分特殊狀態，再轉為 float64；新增 rating_status。"""
    # 取出 rating 字串欄位
    raw_rating = df["rating"]
    # 判斷是否為特殊狀態（New / No rating）
    is_special = raw_rating.isin(RATING_SPECIAL)
    # 非特殊狀態才轉數值；無法轉換的值會變成 NaN（後面再檢查）
    numeric = pd.to_numeric(raw_rating.where(~is_special), errors="coerce")
    # 找出「不是特殊狀態、但又無法轉成數值」的未知字串
    unknown = (~is_special) & numeric.isna()
    # 未知字串 → FAIL
    require(not unknown.any(), f"rating 出現未知字串：{raw_rating[unknown].unique()[:10].tolist()}")
    # 找出超出 1～5 範圍的評分
    out_of_range = numeric.notna() & ~numeric.between(1, 5)
    # 非法分數 → FAIL
    require(not out_of_range.any(), f"rating 超出 1～5 範圍：{numeric[out_of_range].unique()[:10].tolist()}")
    # 建立 rating_status：特殊狀態保留原字串，其餘為 Rated
    df["rating_status"] = raw_rating.where(is_special, "Rated").astype("str")
    # rating 轉為 float64，特殊狀態為 NaN
    df["rating"] = numeric.astype("float64")
    # 回傳 DataFrame
    return df


def convert_bedrooms(df):
    """bedrooms：Studio → <NA> 並新增 is_Studio=1；其餘轉 nullable Int64。"""
    # 取出 bedrooms 字串欄位
    raw_bedrooms = df["bedrooms"]
    # 判斷是否為 Studio（結構性缺失）
    is_studio = raw_bedrooms.eq(BEDROOMS_STUDIO)
    # 非 Studio 的值必須是純數字（非負整數）
    not_integer = (~is_studio) & ~raw_bedrooms.str.fullmatch(r"\d+")
    # 未知字串或非整數 → FAIL
    require(not not_integer.any(), f"bedrooms 出現非整數值：{raw_bedrooms[not_integer].unique()[:10].tolist()}")
    # 非 Studio 轉為數值，Studio 先變 NaN
    numeric = pd.to_numeric(raw_bedrooms.where(~is_studio), errors="coerce")
    # 非 Studio 的臥室數必須 ≥ 1
    require(not ((~is_studio) & (numeric < 1)).any(), "bedrooms 非 Studio 卻小於 1")
    # 轉為 nullable Int64，Studio 保留 <NA>（不轉成 0）
    df["bedrooms"] = numeric.astype("Int64")
    # 新增 is_Studio 標記（int64：1 / 0）
    df["is_Studio"] = is_studio.astype("int64")
    # 回傳 DataFrame
    return df


def convert_baths(df):
    """baths：Not specified → NaN；其餘轉 float64，保留 0。"""
    # 取出 baths 字串欄位
    raw_baths = df["baths"]
    # 判斷是否為 Not specified（一般數值缺失）
    is_missing = raw_baths.eq(BATHS_MISSING)
    # 其餘值轉為數值
    numeric = pd.to_numeric(raw_baths.where(~is_missing), errors="coerce")
    # 找出不是 Not specified 卻無法轉換的未知值
    unknown = (~is_missing) & numeric.isna()
    # 未知非數值 → FAIL
    require(not unknown.any(), f"baths 出現未知非數值：{raw_baths[unknown].unique()[:10].tolist()}")
    # 浴室數不可為負數（0 保留）
    require(not (numeric < 0).any(), "baths 出現負數")
    # 轉為 float64，Not specified 為 NaN
    df["baths"] = numeric.astype("float64")
    # 回傳 DataFrame
    return df


def group_license(df):
    """license：符合 OSE-STRREG-數字 → License；No License / Exempt 保留（不區分大小寫）。"""
    # 取出 license 字串欄位
    raw_license = df["license"]
    # 判斷是否符合合法登記編號格式
    is_registered = raw_license.str.match(LICENSE_PATTERN)
    # 轉為小寫以便不區分大小寫比對
    lowered = raw_license.str.lower()
    # 依序設定三種條件
    conditions = [is_registered, lowered.eq("no license"), lowered.eq("exempt")]
    # 對應的歸併結果；不符合任何條件者先標為 Unknown
    grouped = np.select(conditions, LICENSE_VALUES, default="Unknown")
    # 轉回 pandas Series（保留原索引），型態為 str
    grouped = pd.Series(grouped, index=df.index).astype("str")
    # 找出未知類別
    unknown = grouped.eq("Unknown")
    # 未知類別 → FAIL；不任意歸為 No License
    require(not unknown.any(), f"license 出現未知類別：{raw_license[unknown].unique()[:10].tolist()}")
    # 寫回歸併後的三類 License
    df["license"] = grouped
    # 回傳 DataFrame
    return df


# -----------------------------------------------------------------------------
# 五、結果驗證（對應 Step 2.6 無效資料、2.7 缺失處理、2.8 異常值保留）
# -----------------------------------------------------------------------------

def validate_clean(df_clean, raw):
    """通用品質關卡：結構、型態、範圍、類別、跨欄位邏輯及未修改欄位一致性。"""
    # 欄位必須剛好是 18 欄契約
    require(list(df_clean.columns) == CLEAN_COLUMNS, f"清洗後欄位與 18 欄契約不符：{list(df_clean.columns)}")
    # 筆數不可改變（不刪除資料列）
    require(len(df_clean) == len(raw), "清洗後筆數改變")
    # id 的值與順序不可改變
    require(df_clean["id"].reset_index(drop=True).equals(raw["id"].reset_index(drop=True)), "id 或順序被修改")
    # id 仍須唯一
    require(df_clean["id"].is_unique, "清洗後 id 重複")
    # 逐欄檢查型態是否符合清洗後契約
    for col, expected in CLEAN_DTYPES.items():
        # 取得實際型態名稱
        actual = dtype_name(df_clean[col])
        # 型態不符就停止
        require(actual == expected, f"清洗後欄位 {col} 型態應為 {expected}，實際為 {actual}")
    # 只允許 rating、bedrooms、baths 有缺失（Step 2.7 既定缺失）
    allowed_missing = {"rating", "bedrooms", "baths"}
    # 計算各欄缺失數
    na_counts = df_clean.isna().sum()
    # 找出不允許缺失卻有缺失的欄位
    unexpected = na_counts[(na_counts > 0) & ~na_counts.index.isin(allowed_missing)]
    # 有非預期缺失就停止
    require(unexpected.empty, f"清洗後出現非預期缺失：{unexpected.to_dict()}")
    # 合法類別：neighbourhood_group
    require(df_clean["neighbourhood_group"].isin(NEIGHBOURHOOD_GROUPS).all(), "neighbourhood_group 出現非法類別")
    # 合法類別：room_type
    require(df_clean["room_type"].isin(ROOM_TYPES).all(), "room_type 出現非法類別")
    # 合法類別：license
    require(df_clean["license"].isin(LICENSE_VALUES).all(), "license 出現非法類別")
    # 合法類別：rating_status
    require(df_clean["rating_status"].isin(RATING_STATUS_VALUES).all(), "rating_status 出現非法類別")
    # 合法類別：is_Studio 只能是 0 / 1
    require(df_clean["is_Studio"].isin([0, 1]).all(), "is_Studio 出現 0/1 以外的值")
    # 跨欄位邏輯：rating 為 NaN ⇔ rating_status 不是 Rated
    require((df_clean["rating"].isna() == df_clean["rating_status"].ne("Rated")).all(), "rating 與 rating_status 邏輯不一致")
    # 跨欄位邏輯：bedrooms 為 <NA> ⇔ is_Studio = 1
    require((df_clean["bedrooms"].isna() == df_clean["is_Studio"].eq(1)).all(), "bedrooms 與 is_Studio 邏輯不一致")
    # 數值範圍：rating 介於 1～5
    require(df_clean["rating"].dropna().between(1, 5).all(), "rating 超出 1～5")
    # 數值範圍：price 必須大於 0（保留極端值，不以 IQR 判定錯誤）
    require((df_clean["price"] > 0).all(), "price 出現 0 或負數")
    # 數值範圍：minimum_nights 至少 1 天
    require((df_clean["minimum_nights"] >= 1).all(), "minimum_nights 小於 1")
    # 數值範圍：房東房源數量至少 1
    require((df_clean["calculated_host_listings_count"] >= 1).all(), "calculated_host_listings_count 小於 1")
    # 數值範圍：availability_365 介於 0～365（0 保留）
    require(df_clean["availability_365"].between(0, 365).all(), "availability_365 超出 0～365")
    # 數值範圍：beds 不可為負
    require((df_clean["beds"] >= 0).all(), "beds 出現負數")
    # 數值範圍：baths 不可為負（0 保留）
    require((df_clean["baths"].dropna() >= 0).all(), "baths 出現負數")
    # 數值範圍：緯度在紐約合理範圍內
    require(df_clean["latitude"].between(*LAT_RANGE).all(), "latitude 超出紐約範圍")
    # 數值範圍：經度在紐約合理範圍內
    require(df_clean["longitude"].between(*LON_RANGE).all(), "longitude 超出紐約範圍")
    # 取出所有浮點數欄位
    float_cols = [c for c, t in CLEAN_DTYPES.items() if t == "float64"]
    # 浮點數欄位不可有正負無限值
    require(not np.isinf(df_clean[float_cols].to_numpy()).any(), "數值欄位出現無限值")
    # 只做固定轉換、不應被修改的數值欄位
    untouched = ["id", "host_id", "latitude", "longitude", "price", "minimum_nights",
                 "calculated_host_listings_count", "availability_365", "beds"]  # 9 個保持原值的欄位
    # 逐欄確認與原始資料完全一致（保留合法極端值）
    for col in untouched:
        # 重設索引後逐筆比較
        same = df_clean[col].reset_index(drop=True).equals(raw[col].reset_index(drop=True))
        # 不一致就停止
        require(same, f"欄位 {col} 被非預期修改")
    # 驗證通過，原樣回傳
    return df_clean


def validate_current_dataset(df_clean):
    """固定資料集核對：確認本次 new_york_listings_2024.csv 的固定統計與基準一致。"""
    # 取得基準字典
    base = CURRENT_DATASET_BASELINE
    # 筆數必須為 20,758
    require(len(df_clean) == base["rows"], f"筆數應為 {base['rows']}，實際為 {len(df_clean)}")
    # rating_status 各類筆數
    require(df_clean["rating_status"].value_counts().to_dict() == base["rating_status"], "rating_status 筆數與基準不符")
    # is_Studio 各類筆數
    require(df_clean["is_Studio"].value_counts().to_dict() == base["is_Studio"], "is_Studio 筆數與基準不符")
    # license 各類筆數
    require(df_clean["license"].value_counts().to_dict() == base["license"], "license 筆數與基準不符")
    # 計算各欄缺失數
    na_counts = df_clean.isna().sum()
    # 預期缺失：既定三欄以外皆為 0
    expected_na = {col: base["missing"].get(col, 0) for col in CLEAN_COLUMNS}
    # 缺失數需與預期完全一致
    require(na_counts.to_dict() == expected_na, f"缺失值與基準不符：{na_counts[na_counts > 0].to_dict()}")
    # 不同房東數必須為 12,449（host_id 可重複、不刪除）
    require(df_clean["host_id"].nunique() == base["host_id_nunique"], "host_id 不同值數量與基準不符")
    # 驗證通過，原樣回傳
    return df_clean


# -----------------------------------------------------------------------------
# 六、Pipeline 核心函式
# -----------------------------------------------------------------------------

def clean_airbnb(df, verify_current=False):
    """串接固定清洗規則：保護原始 df、逐步清洗、驗證後回傳 18 欄結果。"""
    # 以 pipe() 串接各步驟；先 deep copy 保護原始 df 不被修改
    df_clean = (
        df.copy(deep=True)                 # 深層複製，原始 df 保持不變
        .pipe(validate_raw)                # 03 輸入驗證：16 欄契約
        .pipe(clean_strings)               # 04-1 字串清洗：去除首尾空白
        .pipe(convert_rating)              # 04-2 rating 轉換 + rating_status
        .pipe(convert_bedrooms)            # 04-3 bedrooms 轉換 + is_Studio
        .pipe(convert_baths)               # 04-4 baths 轉換
        .pipe(group_license)               # 04-5 license 歸併為三類
        .loc[:, CLEAN_COLUMNS]             # 固定輸出欄位順序為 18 欄契約
        .pipe(validate_clean, raw=df)      # 05 通用品質關卡
    )  # 結束 pipe 串接
    # 若指定核對本次資料集，再執行固定統計驗證
    if verify_current:
        # 固定資料集核對
        df_clean = df_clean.pipe(validate_current_dataset)
    # 回傳清洗後的 DataFrame
    return df_clean


# -----------------------------------------------------------------------------
# 七、Step 2.9 完整回歸驗收（69 項）
# -----------------------------------------------------------------------------

def run_step29_regression(raw, df_clean, raw_snapshot):
    """重現 Step 2.9 的 69 項驗收：raw 為篩選後 16 欄、raw_snapshot 為清洗前的深層複本。"""
    # 收集每一項檢查結果：(類別, 名稱, 是否通過)
    results = []

    # 內部小工具：登記一項檢查結果
    def check(category, name, passed):
        # 加入結果清單，passed 轉為 Python 布林值
        results.append((category, name, bool(passed)))

    # 取得固定基準
    base = CURRENT_DATASET_BASELINE

    # ---- A. 欄位及資料規模（4 項）----
    # A1：清洗前規模為 20,758 × 16
    check("A.欄位及資料規模", "清洗前 shape = (20758, 16)", raw.shape == (base["rows"], 16))
    # A2：清洗後規模為 20,758 × 18
    check("A.欄位及資料規模", "清洗後 shape = (20758, 18)", df_clean.shape == (base["rows"], 18))
    # A3：清洗後欄位順序符合 18 欄契約
    check("A.欄位及資料規模", "清洗後欄位 = 18 欄契約", list(df_clean.columns) == CLEAN_COLUMNS)
    # A4：只新增 rating_status、is_Studio，沒有移除原始欄位
    check("A.欄位及資料規模", "僅新增 2 欄、未移除原欄位",
          set(df_clean.columns) - set(raw.columns) == set(NEW_COLUMNS) and set(raw.columns) <= set(df_clean.columns))

    # ---- B. 資料型態（18 項）----
    # 逐欄檢查清洗後型態
    for col, expected in CLEAN_DTYPES.items():
        # B1～B18：每一欄型態符合預期
        check("B.資料型態", f"{col} 型態 = {expected}", dtype_name(df_clean[col]) == expected)

    # ---- C. 缺失值（1 項）----
    # 預期缺失數（既定三欄以外為 0）
    expected_na = pd.Series({col: base["missing"].get(col, 0) for col in CLEAN_COLUMNS})
    # C1：各欄缺失數與預期差異皆為 0
    check("C.缺失值", "各欄缺失差異均為 0", (df_clean.isna().sum() - expected_na).abs().sum() == 0)

    # ---- D. 唯一性及完整性（4 項）----
    # D1：id 唯一
    check("D.唯一性及完整性", "id 唯一", df_clean["id"].is_unique)
    # D2：id 無缺失
    check("D.唯一性及完整性", "id 缺失 = 0", df_clean["id"].isna().sum() == 0)
    # D3：完全重複列為 0
    check("D.唯一性及完整性", "完全重複列 = 0", df_clean.duplicated().sum() == 0)
    # D4：原始與清洗後 id 集合相同
    check("D.唯一性及完整性", "id 集合與原始一致", set(df_clean["id"]) == set(raw["id"]))

    # ---- E. 原始資料逐筆對照（17 項，以 id 對齊，用獨立方法重算預期值）----
    # 以 id 為索引對齊原始資料（不轉 float，維持 int64）
    r = raw.set_index("id")
    # 以 id 為索引對齊清洗結果，並依原始 id 順序排列
    c = df_clean.set_index("id").loc[r.index]
    # 預期值字典：用與清洗函式不同的寫法重算，作為交叉驗證
    expected = {}
    # 保持原值的數值欄位，預期值即原始值
    for col in ["host_id", "latitude", "longitude", "price", "minimum_nights",
                "calculated_host_listings_count", "availability_365", "beds"]:
        # 直接使用原始欄位
        expected[col] = r[col]
    # 文字欄位：預期為去除首尾空白後的原始值
    for col in ["neighbourhood_group", "neighbourhood", "room_type"]:
        # 去除首尾空白
        expected[col] = r[col].str.strip()
    # rating 預期：特殊狀態以對照表換成 NaN，其餘轉 float
    rating_txt = r["rating"].str.strip()
    # 使用 replace 對照表（與清洗函式的 where 寫法不同）
    expected["rating"] = pd.to_numeric(rating_txt.replace({"New": None, "No rating": None}), errors="coerce").astype("float64")
    # rating_status 預期：以 map 對照，對照不到者為 Rated
    expected["rating_status"] = rating_txt.map({"New": "New", "No rating": "No rating"}).fillna("Rated").astype("str")
    # bedrooms 預期：Studio 換成 NaN 後轉 Int64
    bed_txt = r["bedrooms"].str.strip()
    # 用 mask 寫法重算
    expected["bedrooms"] = pd.to_numeric(bed_txt.mask(bed_txt == "Studio"), errors="coerce").astype("Int64")
    # is_Studio 預期：比對字串後轉 int64
    expected["is_Studio"] = (bed_txt == "Studio").astype("int64")
    # baths 預期：Not specified 換成 NaN 後轉 float64
    bath_txt = r["baths"].str.strip()
    # 用 mask 寫法重算
    expected["baths"] = pd.to_numeric(bath_txt.mask(bath_txt == "Not specified"), errors="coerce").astype("float64")
    # license 預期：逐筆套用規則函式
    lic_txt = r["license"].str.strip()
    # 以 lambda 判斷三種類別
    expected["license"] = lic_txt.map(
        lambda v: "License" if pd.Series([v]).str.match(LICENSE_PATTERN).iloc[0]
        else ("No License" if v.lower() == "no license" else ("Exempt" if v.lower() == "exempt" else "Unknown"))
    ).astype("str")
    # 依 18 欄契約順序（扣除對齊鍵 id）逐欄比對，共 17 項
    for col in [x for x in CLEAN_COLUMNS if x != "id"]:
        # 嘗試以 pandas 測試工具嚴格比對（含型態）
        try:
            # 比對清洗結果與預期值
            pd.testing.assert_series_equal(c[col], expected[col], check_names=False)
            # 比對成功
            ok = True
        # 比對失敗會拋出 AssertionError
        except AssertionError:
            # 記為不一致
            ok = False
        # E1～E17：逐筆對照無不一致
        check("E.原始資料逐筆對照", f"{col} 逐筆一致", ok)

    # ---- F. 合法類別、邏輯及筆數（10 項）----
    # F1：neighbourhood_group 屬於 5 類
    check("F.合法類別、邏輯及筆數", "neighbourhood_group ∈ 5 類", df_clean["neighbourhood_group"].isin(NEIGHBOURHOOD_GROUPS).all())
    # F2：room_type 屬於 4 類
    check("F.合法類別、邏輯及筆數", "room_type ∈ 4 類", df_clean["room_type"].isin(ROOM_TYPES).all())
    # F3：license 屬於 3 類
    check("F.合法類別、邏輯及筆數", "license ∈ 3 類", df_clean["license"].isin(LICENSE_VALUES).all())
    # F4：rating_status 屬於 3 類
    check("F.合法類別、邏輯及筆數", "rating_status ∈ 3 類", df_clean["rating_status"].isin(RATING_STATUS_VALUES).all())
    # F5：is_Studio 只能是 0 / 1
    check("F.合法類別、邏輯及筆數", "is_Studio ∈ {0, 1}", df_clean["is_Studio"].isin([0, 1]).all())
    # F6：rating 缺失 ⇔ 狀態非 Rated
    check("F.合法類別、邏輯及筆數", "rating 缺失 ⇔ rating_status ≠ Rated",
          (df_clean["rating"].isna() == df_clean["rating_status"].ne("Rated")).all())
    # F7：bedrooms 缺失 ⇔ is_Studio = 1
    check("F.合法類別、邏輯及筆數", "bedrooms 缺失 ⇔ is_Studio = 1",
          (df_clean["bedrooms"].isna() == df_clean["is_Studio"].eq(1)).all())
    # F8：rating_status 筆數符合基準
    check("F.合法類別、邏輯及筆數", "rating_status 筆數 = 17006/159/3593",
          df_clean["rating_status"].value_counts().to_dict() == base["rating_status"])
    # F9：is_Studio 筆數符合基準
    check("F.合法類別、邏輯及筆數", "is_Studio 筆數 = 18943/1815",
          df_clean["is_Studio"].value_counts().to_dict() == base["is_Studio"])
    # F10：license 筆數符合基準
    check("F.合法類別、邏輯及筆數", "license 筆數 = 1054/17569/2135",
          df_clean["license"].value_counts().to_dict() == base["license"])

    # ---- G. 合法數值範圍、無限值、非空白、資料不變（15 項）----
    # G1：rating 介於 1～5
    check("G.範圍/無限值/非空白/不變", "rating ∈ [1, 5]", df_clean["rating"].dropna().between(1, 5).all())
    # G2：price > 0
    check("G.範圍/無限值/非空白/不變", "price > 0", (df_clean["price"] > 0).all())
    # G3：minimum_nights ≥ 1
    check("G.範圍/無限值/非空白/不變", "minimum_nights ≥ 1", (df_clean["minimum_nights"] >= 1).all())
    # G4：房東房源數量 ≥ 1
    check("G.範圍/無限值/非空白/不變", "calculated_host_listings_count ≥ 1", (df_clean["calculated_host_listings_count"] >= 1).all())
    # G5：availability_365 介於 0～365
    check("G.範圍/無限值/非空白/不變", "availability_365 ∈ [0, 365]", df_clean["availability_365"].between(0, 365).all())
    # G6：bedrooms（非 Studio）≥ 1
    check("G.範圍/無限值/非空白/不變", "bedrooms ≥ 1（非 Studio）", (df_clean["bedrooms"].dropna() >= 1).all())
    # G7：beds ≥ 0
    check("G.範圍/無限值/非空白/不變", "beds ≥ 0", (df_clean["beds"] >= 0).all())
    # G8：baths ≥ 0
    check("G.範圍/無限值/非空白/不變", "baths ≥ 0", (df_clean["baths"].dropna() >= 0).all())
    # G9：緯度在紐約範圍
    check("G.範圍/無限值/非空白/不變", f"latitude ∈ {LAT_RANGE}", df_clean["latitude"].between(*LAT_RANGE).all())
    # G10：經度在紐約範圍
    check("G.範圍/無限值/非空白/不變", f"longitude ∈ {LON_RANGE}", df_clean["longitude"].between(*LON_RANGE).all())
    # G11：id、host_id 為正整數
    check("G.範圍/無限值/非空白/不變", "id、host_id > 0", ((df_clean["id"] > 0) & (df_clean["host_id"] > 0)).all())
    # 取出浮點數欄位清單
    float_cols = [col for col, t in CLEAN_DTYPES.items() if t == "float64"]
    # G12：浮點數欄位無正負無限值
    check("G.範圍/無限值/非空白/不變", "數值欄位無無限值", not np.isinf(df_clean[float_cols].to_numpy()).any())
    # 取出清洗後的字串欄位清單
    str_cols = [col for col, t in CLEAN_DTYPES.items() if t == "str"]
    # G13：字串欄位沒有空字串
    check("G.範圍/無限值/非空白/不變", "字串欄位非空白", (df_clean[str_cols] != "").all().all())
    # G14：字串欄位沒有首尾空白
    check("G.範圍/無限值/非空白/不變", "字串欄位無首尾空白",
          all((df_clean[col] == df_clean[col].str.strip()).all() for col in str_cols))
    # 嘗試比對清洗前後的原始 df 是否完全相同
    try:
        # 嚴格比對（含型態、順序）
        pd.testing.assert_frame_equal(raw, raw_snapshot)
        # 原始 df 未被修改
        unchanged = True
    # 比對失敗
    except AssertionError:
        # 原始 df 被修改
        unchanged = False
    # G15：原始 df 在清洗後保持不變
    check("G.範圍/無限值/非空白/不變", "原始 df 未被修改", unchanged)

    # 將結果整理為 DataFrame，方便輸出報表
    report = pd.DataFrame(results, columns=["category", "check", "passed"])
    # 回傳驗收報表
    return report
