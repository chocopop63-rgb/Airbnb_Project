# -*- coding: utf-8 -*-
# =============================================================================
# DatasetSplitting.py
# 用途：Step 3 建立 rating_label、分離有標籤／無標籤資料、定義 X / y / groups，
#       並以 StratifiedGroupKFold 進行分層群組切分（產生尚未發布的候選結果）
# 依據：04_Airbnb_Step3_分層群組切分Pipeline流程框架
# 設計邊界：不補值、不編碼、不標準化；所有參數集中由 config/dataset_split.json 提供
# =============================================================================

# 匯入 hashlib，用於計算資料指紋（SHA-256）
import hashlib
# 匯入 json，用於讀取切分設定檔
import json
# 匯入 Path，用於處理設定檔路徑
from pathlib import Path

# 匯入 numpy，用於位置索引與陣列運算
import numpy as np
# 匯入 pandas，用於 DataFrame 資料處理
import pandas as pd
# 匯入 scikit-learn 的四種切分器（正式使用 StratifiedGroupKFold，其餘供方法比較實驗）
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

# 從清洗模組匯入 18 欄契約、型態契約與品質關卡函式（沿用既有規則，不重複定義）
from DataCleaning import CLEAN_COLUMNS, CLEAN_DTYPES, RATING_STATUS_VALUES, require

# -----------------------------------------------------------------------------
# 一、常數（集合名稱、19 / 20 欄契約）
# -----------------------------------------------------------------------------

# 訓練集名稱
TRAIN = "Train"
# 驗證集名稱
VALIDATION = "Validation"
# 測試集名稱
TEST = "Test"
# 待預測集名稱（無標籤資料）
PREDICT = "Predict"
# 參與 20 折切分的有標籤集合（依序）
LABELED_SPLITS = [TRAIN, VALIDATION, TEST]
# 所有輸出集合（依序）
ALL_SPLITS = LABELED_SPLITS + [PREDICT]

# 目標欄位名稱（與設定檔 target_column 一致，作為欄位契約使用）
LABEL_COLUMN = "rating_label"
# 集合標記欄位名稱（輸出 CSV 的第 20 欄）
SPLIT_COLUMN = "dataset_split"
# 建立標籤後的 19 欄契約 = 清洗後 18 欄 + rating_label
LABELED_COLUMNS = CLEAN_COLUMNS + [LABEL_COLUMN]
# 19 欄型態契約：沿用清洗後型態，rating_label 為 nullable Int64（保留 <NA>）
LABELED_DTYPES = {**CLEAN_DTYPES, LABEL_COLUMN: "Int64"}
# 正式輸出 CSV 的 20 欄契約 = 19 欄 + dataset_split
OUTPUT_COLUMNS = LABELED_COLUMNS + [SPLIT_COLUMN]
# 20 欄型態契約：dataset_split 為字串
OUTPUT_DTYPES = {**LABELED_DTYPES, SPLIT_COLUMN: "str"}

# 設定檔必須具備的鍵（缺少任一鍵即停止）
REQUIRED_CONFIG_KEYS = [
    "split_method",          # 切分方法
    "target_column",         # 目標欄位
    "group_column",          # 群組欄位
    "id_column",             # 房源識別欄位
    "rating_column",         # 評分欄位
    "rating_status_column",  # 評分狀態欄位
    "rating_threshold",      # 高低評分門檻
    "rating_range",          # 合法評分範圍
    "labeled_status",        # 有標籤的評分狀態
    "unlabeled_status",      # 無標籤的評分狀態
    "random_state",          # 固定隨機種子
    "n_splits",              # 折數
    "fold_allocation",       # 各集合分配的折編號
    "target_ratio",          # 目標房源比例
    "split_tolerance_pp",    # 房源比例容許偏差（百分點）
    "label_tolerance_pp",    # 標籤比例容許偏差（百分點）
    "numeric_features",      # 數值特徵
    "categorical_features",  # 類別特徵
    "binary_features",       # 二元特徵
    "excluded_from_X",       # 排除於 X 的欄位
]  # 結束 REQUIRED_CONFIG_KEYS 清單


# -----------------------------------------------------------------------------
# 二、設定檔與共用工具
# -----------------------------------------------------------------------------

def load_split_config(path):
    """讀取 config/dataset_split.json，檢查必要鍵與折數分配是否合理。"""
    # 將路徑統一轉為 Path 物件
    path = Path(path)
    # 設定檔必須存在
    require(path.exists(), f"找不到切分設定檔：{path}")
    # 以 UTF-8 讀取並解析 JSON
    config = json.loads(path.read_text(encoding="utf-8"))
    # 找出缺少的必要鍵
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    # 缺少必要鍵就停止
    require(not missing, f"切分設定缺少必要鍵：{missing}")
    # 正式切分方法必須是 stratified_group
    require(config["split_method"] == "stratified_group", f"split_method 應為 stratified_group，實際為 {config['split_method']}")
    # 目標欄位必須與本模組欄位契約一致
    require(config["target_column"] == LABEL_COLUMN, f"target_column 應為 {LABEL_COLUMN}")
    # 取出所有被分配的折編號
    assigned = [fold for name in LABELED_SPLITS for fold in config["fold_allocation"][name]]
    # 0 ~ n_splits-1 每一折必須剛好被分配一次（不可遺漏、不可重複）
    require(sorted(assigned) == list(range(config["n_splits"])), f"fold_allocation 未完整且唯一地涵蓋 0～{config['n_splits'] - 1}")
    # 三個集合的目標比例合計必須為 1
    require(abs(sum(config["target_ratio"][name] for name in LABELED_SPLITS) - 1.0) < 1e-9, "target_ratio 合計不等於 1")
    # 回傳設定字典
    return config


def get_feature_columns(config):
    """依設定回傳固定順序的 14 個原始特徵（數值 9 + 類別 4 + 二元 1）。"""
    # 依「數值 → 類別 → 二元」的固定順序串接
    return list(config["numeric_features"]) + list(config["categorical_features"]) + list(config["binary_features"])


def data_fingerprint(df):
    """計算 DataFrame 的資料指紋（含欄位名稱、型態與逐列雜湊），用於重現性比對。"""
    # 建立 SHA-256 雜湊物件
    hasher = hashlib.sha256()
    # 納入欄位名稱與順序
    hasher.update("|".join(map(str, df.columns)).encode("utf-8"))
    # 納入每個欄位的型態
    hasher.update("|".join(str(t) for t in df.dtypes).encode("utf-8"))
    # 逐列計算雜湊（不含索引），再納入整體雜湊
    hasher.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    # 回傳十六進位字串
    return hasher.hexdigest()


# -----------------------------------------------------------------------------
# 三、標籤建立與資料分離
# -----------------------------------------------------------------------------

def create_rating_labels(df_cleaned, config):
    """新增 rating_label（Int64）：Rated 依門檻轉 0 / 1，未評分狀態保留 <NA>。"""
    # 深層複製，避免修改清洗後資料
    df = df_cleaned.copy(deep=True)
    # 輸入必須是清洗後 18 欄契約
    require(list(df.columns) == CLEAN_COLUMNS, "create_rating_labels 輸入不是清洗後 18 欄契約")
    # 取出評分欄位
    rating = df[config["rating_column"]]
    # 取出評分狀態欄位
    status = df[config["rating_status_column"]]
    # 合法狀態 = 有標籤狀態 + 無標籤狀態
    allowed_status = set(config["labeled_status"]) | set(config["unlabeled_status"])
    # 設定中的合法狀態必須與 DataCleaning.py 的實際規則一致
    require(allowed_status == set(RATING_STATUS_VALUES), f"設定的評分狀態 {sorted(allowed_status)} 與 DataCleaning 規則 {RATING_STATUS_VALUES} 不一致")
    # 找出無法辨識的評分狀態
    unknown_status = ~status.isin(allowed_status)
    # 有不明狀態就阻擋輸出（回查原始資料與 rating_status）
    require(not unknown_status.any(), f"rating_status 出現不明狀態：{status[unknown_status].unique()[:10].tolist()}")
    # 判斷哪些列屬於有標籤狀態
    is_labeled_status = status.isin(config["labeled_status"])
    # 有標籤狀態卻沒有評分 → 無效評分，阻擋輸出
    require(not (is_labeled_status & rating.isna()).any(), "Rated 狀態卻缺少 rating（無效評分）")
    # 未評分狀態卻有評分 → 轉換錯誤，阻擋輸出
    require(not (~is_labeled_status & rating.notna()).any(), "未評分狀態卻有 rating（不明轉換錯誤）")
    # 取出合法評分範圍
    low, high = config["rating_range"]
    # 有評分的值必須在合法範圍內
    require(rating.dropna().between(low, high).all(), f"rating 超出 {low}～{high}")
    # 先建立全部為 <NA> 的 nullable Int64 欄位（不得把缺失填成 0 或 1）
    label = pd.Series(pd.NA, index=df.index, dtype="Int64")
    # 有標籤列：rating > 門檻為 1，否則為 0
    label[is_labeled_status] = (rating[is_labeled_status] > config["rating_threshold"]).astype("int64")
    # 寫入 rating_label 欄位
    df[LABEL_COLUMN] = label.astype("Int64")
    # 固定為 19 欄契約順序後回傳
    return df.loc[:, LABELED_COLUMNS]


def separate_datasets(df_labeled_all, config):
    """依 rating_label 是否缺失，分離為有標籤（Labeled）與無標籤（Predict）兩份資料。"""
    # 判斷哪些列有標籤
    has_label = df_labeled_all[config["target_column"]].notna()
    # 有標籤資料：重設為 0..n-1 的位置索引，方便以 iloc 同步取 X / y / groups（id 欄位保留供回查）
    labeled = df_labeled_all.loc[has_label].reset_index(drop=True)
    # 無標籤資料：同樣重設索引
    unlabeled = df_labeled_all.loc[~has_label].reset_index(drop=True)
    # 回傳兩份資料
    return labeled, unlabeled


def build_features_target(labeled, unlabeled, config):
    """由同一份 feature_columns 建立 X、y、groups 與 X_predict。"""
    # 取得固定順序的 14 個特徵
    feature_columns = get_feature_columns(config)
    # 特徵不可包含任何排除欄位（避免洩漏）
    require(not set(feature_columns) & set(config["excluded_from_X"]), "特徵清單包含排除欄位")
    # 有標籤資料的特徵矩陣
    X = labeled.loc[:, feature_columns].copy()
    # 目標向量：有標籤資料已無缺失，轉為 int64 供 scikit-learn 使用
    y = labeled[config["target_column"]].astype("int64")
    # 群組向量：host_id 只用於切分與稽核，不進入 X
    groups = labeled[config["group_column"]].copy()
    # 無標籤資料的特徵矩陣（使用同一份 feature_columns，確保欄位與順序一致）
    X_predict = unlabeled.loc[:, feature_columns].copy()
    # 回傳四個物件
    return X, y, groups, X_predict


# -----------------------------------------------------------------------------
# 四、分層群組切分
# -----------------------------------------------------------------------------

def folds_from_splitter(splitter, X, y, groups):
    """通用工具：逐折取保留索引，建立每筆資料唯一的 fold 編號（-1 代表未分配）。"""
    # 先全部設為 -1（未分配）
    fold = np.full(len(X), -1, dtype="int64")
    # 只有群組型切分器才傳入 groups（避免 KFold / StratifiedKFold 發出「groups 被忽略」警告）
    split_groups = groups if isinstance(splitter, (GroupKFold, StratifiedGroupKFold)) else None
    # 逐折取得保留（held-out）的位置索引
    for fold_id, (_, held_out) in enumerate(splitter.split(X, y, split_groups)):
        # 同一筆資料若已被分配過，代表切分器異常
        require((fold[held_out] == -1).all(), f"第 {fold_id} 折出現重複分配的資料")
        # 寫入折編號
        fold[held_out] = fold_id
    # 每一筆都必須被分配到某一折
    require((fold >= 0).all(), "有資料未被分配到任何 fold")
    # 轉為與 X 相同索引的 Series 後回傳
    return pd.Series(fold, index=X.index, name="fold_id")


def create_stratified_group_folds(X, y, groups, config):
    """使用 StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42) 建立 fold_assignment。"""
    # 建立分層群組切分器：以 y 分層、以 host_id 為群組
    splitter = StratifiedGroupKFold(n_splits=config["n_splits"], shuffle=True, random_state=config["random_state"])
    # 透過通用工具取得 fold 編號
    return folds_from_splitter(splitter, X, y, groups)


def folds_to_split_names(fold_assignment, config):
    """依 fold_allocation 將折編號轉成集合名稱（Train / Validation / Test）。"""
    # 建立「折編號 → 集合名稱」對照表
    fold_to_name = {fold: name for name in LABELED_SPLITS for fold in config["fold_allocation"][name]}
    # 逐筆轉換並設為字串型態
    return fold_assignment.map(fold_to_name).astype("str").rename(SPLIT_COLUMN)


def split_datasets(labeled, unlabeled, fold_assignment, config):
    """依折編號組合 Train / Validation / Test，並加入 Predict；以相同位置索引用 iloc 同步取得 X / y / groups。"""
    # 取得固定順序的 14 個特徵
    feature_columns = get_feature_columns(config)
    # 將每筆有標籤資料的折編號轉成集合名稱
    split_names = folds_to_split_names(fold_assignment, config)
    # 儲存各集合結果的字典
    datasets = {}
    # 逐一處理三個有標籤集合
    for name in LABELED_SPLITS:
        # 取得屬於此集合的位置索引
        positions = np.flatnonzero(split_names.to_numpy() == name)
        # 以 iloc 取出完整資料（19 欄）並加上集合標記
        data = labeled.iloc[positions].assign(**{SPLIT_COLUMN: name})
        # 將集合標記設為字串型態
        data[SPLIT_COLUMN] = data[SPLIT_COLUMN].astype("str")
        # 用相同位置索引同步取得 X、y、groups 與 fold
        datasets[name] = {
            "data": data,                                                                      # 完整 20 欄資料
            "X": labeled.iloc[positions][feature_columns],                                     # 14 個特徵
            "y": labeled.iloc[positions][config["target_column"]].astype("int64"),            # 目標 0 / 1
            "groups": labeled.iloc[positions][config["group_column"]],                         # host_id
            "fold": fold_assignment.iloc[positions],                                           # 折編號
        }  # 結束此集合的字典
    # Predict：無標籤資料全部歸入，不參與 20 折切分
    predict_data = unlabeled.assign(**{SPLIT_COLUMN: PREDICT})
    # 將集合標記設為字串型態
    predict_data[SPLIT_COLUMN] = predict_data[SPLIT_COLUMN].astype("str")
    # Predict 的資料與 X_predict（沒有 y 與 fold）
    datasets[PREDICT] = {
        "data": predict_data,                              # 完整 20 欄資料
        "X": unlabeled[feature_columns],                   # 14 個特徵
        "y": None,                                         # 無真實標籤
        "groups": unlabeled[config["group_column"]],       # host_id（稽核用）
        "fold": None,                                      # 不參與切分
    }  # 結束 Predict 字典
    # 回傳四組候選資料
    return datasets


def run_splitting_pipeline(df_cleaned, config):
    """Step 3 切分主流程：建立標籤 → 分離 → X/y/groups → 20 折 → 組合四組候選資料（尚未發布）。"""
    # 計算清洗後輸入資料的指紋，供報告與重現性比對
    fingerprint = data_fingerprint(df_cleaned)
    # 建立 rating_label，得到 19 欄完整標籤資料
    df_labeled_all = create_rating_labels(df_cleaned, config)
    # 分離有標籤與無標籤資料
    labeled, unlabeled = separate_datasets(df_labeled_all, config)
    # 建立 X、y、groups、X_predict
    X, y, groups, X_predict = build_features_target(labeled, unlabeled, config)
    # 以分層群組切分建立唯一的 fold_assignment
    fold_assignment = create_stratified_group_folds(X, y, groups, config)
    # 依折編號組合四組資料
    datasets = split_datasets(labeled, unlabeled, fold_assignment, config)
    # 將所有中間與最終結果整理為結構化字典後回傳
    return {
        "input_fingerprint": fingerprint,               # 清洗後資料指紋
        "feature_columns": get_feature_columns(config), # 14 個特徵（固定順序）
        "labeled_all": df_labeled_all,                  # 19 欄完整標籤資料
        "labeled": labeled,                             # 有標籤資料
        "unlabeled": unlabeled,                         # 無標籤資料
        "X": X,                                         # 有標籤特徵
        "y": y,                                         # 有標籤目標
        "groups": groups,                               # 有標籤群組
        "X_predict": X_predict,                         # 待預測特徵
        "fold_assignment": fold_assignment,             # 每筆有標籤資料的折編號
        "datasets": datasets,                           # 四組候選資料
    }  # 結束結果字典


# -----------------------------------------------------------------------------
# 五、切分方法比較（選用學習實驗，不影響正式切分）
# -----------------------------------------------------------------------------

def compare_split_methods(result, config):
    """以相同的 20 折與 14/3/3 分配，比較四種切分方法的比例偏差、標籤偏差與房東重疊。"""
    # 取出有標籤的 X、y、groups
    X, y, groups = result["X"], result["y"], result["groups"]
    # 取出折數
    n_splits = config["n_splits"]
    # 取出隨機種子
    seed = config["random_state"]
    # 四種切分器（皆打亂並固定種子，讓比較只反映方法差異）
    splitters = {
        "random": KFold(n_splits=n_splits, shuffle=True, random_state=seed),                          # 純隨機
        "stratified": StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed),            # 只分層
        "group": GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed),                      # 只群組
        "stratified_group": StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed), # 分層 + 群組（正式）
    }  # 結束切分器字典
    # 全體有標籤資料的高評分比例（作為標籤比例基準）
    overall_high = y.mean()
    # 收集每種方法的結果列
    rows = []
    # 逐一執行每種方法
    for method, splitter in splitters.items():
        # 取得 fold 編號
        fold = folds_from_splitter(splitter, X, y, groups)
        # 轉成集合名稱
        names = folds_to_split_names(fold, config)
        # 此方法的結果列
        row = {"method": method, "is_official": method == config["split_method"]}
        # 各集合的房東集合（計算重疊用）
        host_sets = {}
        # 逐一計算三個集合的指標
        for name in LABELED_SPLITS:
            # 此集合的布林遮罩
            mask = names.eq(name)
            # 房源比例（百分比）
            row[f"{name}_ratio_pct"] = mask.mean() * 100
            # 房源比例偏差（百分點）
            row[f"{name}_ratio_dev_pp"] = abs(mask.mean() - config["target_ratio"][name]) * 100
            # 高評分比例偏差（百分點）
            row[f"{name}_label_dev_pp"] = abs(y[mask].mean() - overall_high) * 100
            # 記錄此集合的房東集合
            host_sets[name] = set(groups[mask])
        # 最大房源比例偏差
        row["max_ratio_dev_pp"] = max(row[f"{n}_ratio_dev_pp"] for n in LABELED_SPLITS)
        # 最大標籤比例偏差
        row["max_label_dev_pp"] = max(row[f"{n}_label_dev_pp"] for n in LABELED_SPLITS)
        # 任兩集合的房東重疊數合計
        row["host_overlap"] = (len(host_sets[TRAIN] & host_sets[VALIDATION]) + len(host_sets[TRAIN] & host_sets[TEST])
                               + len(host_sets[VALIDATION] & host_sets[TEST]))  # 三組兩兩交集數相加
        # 是否同時符合三項規格（比例、標籤、房東隔離）
        row["meets_spec"] = (row["max_ratio_dev_pp"] <= config["split_tolerance_pp"]
                             and row["max_label_dev_pp"] <= config["label_tolerance_pp"]
                             and row["host_overlap"] == 0)  # 三項皆通過才為 True
        # 加入結果清單
        rows.append(row)
    # 整理為 DataFrame 後回傳
    return pd.DataFrame(rows)
