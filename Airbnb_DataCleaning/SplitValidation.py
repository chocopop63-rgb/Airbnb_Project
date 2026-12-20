# -*- coding: utf-8 -*-
# =============================================================================
# SplitValidation.py
# 用途：Step 3 品質閘門，檢查標籤、分離、群組隔離、比例、目標洩漏及重現性
# 依據：04_Airbnb_Step3_分層群組切分Pipeline流程框架（04 品質閘門、05 模組介面）
# 範圍：QC01～QC07（標籤建立）、QC08～QC15（資料分離與特徵）、QC29～QC47（正式切分 QC）
#       QC16～QC28 屬切分方法比較實驗，結果另見 method_comparison.csv，不列入正式閘門
# 失敗處理：每一項檢查獨立執行；檢查本身發生例外時記為 FAIL 並保留錯誤訊息，不中斷其他檢查
# =============================================================================

# 匯入 pandas，用於比對與整理 QC 報告
import pandas as pd

# 從切分模組匯入集合名稱、欄位契約與需重跑的函式（重現性檢查用）
from DatasetSplitting import (LABEL_COLUMN, LABELED_COLUMNS, LABELED_DTYPES, LABELED_SPLITS, OUTPUT_COLUMNS, PREDICT,
                              SPLIT_COLUMN, create_stratified_group_folds, data_fingerprint, run_splitting_pipeline)
# 從清洗模組匯入合法評分狀態（與既有清洗規則保持一致）
from DataCleaning import RATING_STATUS_VALUES


def frames_equal(left, right):
    """以 pandas 嚴格比對兩個 DataFrame / Series（含型態與索引），回傳布林值。"""
    # 嘗試進行嚴格比對
    try:
        # 依物件種類選擇對應的比對工具
        if isinstance(left, pd.DataFrame):
            # DataFrame 比對
            pd.testing.assert_frame_equal(left, right)
        # 否則視為 Series
        else:
            # Series 比對
            pd.testing.assert_series_equal(left, right)
        # 比對成功
        return True
    # 比對失敗會拋出 AssertionError
    except AssertionError:
        # 回傳不一致
        return False


def validate_split(result, df_cleaned, config):
    """執行全部正式 QC，回傳 (qc_report, all_passed)。"""
    # 收集每一項 QC 結果
    records = []

    # 內部工具：執行一項檢查並登記結果
    def qc(qc_id, stage, description, func):
        # 嘗試執行檢查函式；函式回傳 (是否通過, 實際值說明)
        try:
            # 執行檢查
            passed, actual = func()
            # 空白錯誤訊息
            error = ""
        # 檢查過程發生任何例外都視為 FAIL（失敗處理，不中斷其他檢查）
        except Exception as err:  # noqa: BLE001 - 需要攔截所有例外以產生完整報告
            # 記為未通過
            passed, actual = False, "檢查執行失敗"
            # 保留例外類型與訊息，方便回查
            error = f"{type(err).__name__}: {err}"
        # 登記一列結果
        records.append({
            "qc_id": qc_id,                         # QC 編號
            "stage": stage,                         # 所屬階段
            "check": description,                   # 檢查內容
            "actual": str(actual),                  # 實際值
            "passed": bool(passed),                 # 是否通過
            "result": "PASS" if passed else "FAIL", # 文字判定
            "error": error,                         # 例外訊息（若有）
        })  # 結束結果字典

    # ---- 取出常用物件 ----
    # 19 欄完整標籤資料
    labeled_all = result["labeled_all"]
    # 有標籤資料
    labeled = result["labeled"]
    # 無標籤資料
    unlabeled = result["unlabeled"]
    # 有標籤 X、y、groups
    X, y, groups = result["X"], result["y"], result["groups"]
    # 待預測 X
    X_predict = result["X_predict"]
    # 折編號
    fold = result["fold_assignment"]
    # 四組候選資料
    ds = result["datasets"]
    # 14 個特徵（固定順序）
    features = result["feature_columns"]
    # 預期筆數基準
    expected = config["expected_counts"]
    # 欄位名稱
    id_col, host_col = config["id_column"], config["group_column"]
    # 評分與狀態欄位名稱
    rating_col, status_col = config["rating_column"], config["rating_status_column"]
    # 評分門檻
    threshold = config["rating_threshold"]
    # 有標籤資料筆數
    n_labeled = len(labeled)
    # 全體有標籤資料的高評分比例
    overall_high = y.mean()

    # =========================================================================
    # QC01～QC07：標籤建立
    # =========================================================================
    # QC01：rating_label 存在且為 nullable Int64
    qc("QC01", "標籤建立", "rating_label 存在且型態為 Int64",
       lambda: (LABEL_COLUMN in labeled_all and str(labeled_all[LABEL_COLUMN].dtype) == "Int64",
                str(labeled_all[LABEL_COLUMN].dtype)))
    # QC02：完整標籤資料為 20,758 × 19 且欄位順序符合契約
    qc("QC02", "標籤建立", f"完整標籤資料 shape = ({expected['total']}, 19) 且欄位符合 19 欄契約",
       lambda: (labeled_all.shape == (expected["total"], len(LABELED_COLUMNS)) and list(labeled_all.columns) == LABELED_COLUMNS,
                labeled_all.shape))
    # QC03：19 欄型態全部符合契約
    qc("QC03", "標籤建立", "19 欄型態符合契約（id、host_id 為 int64，rating_label 為 Int64）",
       lambda: (all(str(labeled_all[c].dtype) == t for c, t in LABELED_DTYPES.items()),
                {c: str(labeled_all[c].dtype) for c, t in LABELED_DTYPES.items() if str(labeled_all[c].dtype) != t} or "全部符合"))
    # QC04：rating_status 只含 DataCleaning 定義的合法狀態
    qc("QC04", "標籤建立", f"rating_status ∈ {RATING_STATUS_VALUES}",
       lambda: (labeled_all[status_col].isin(RATING_STATUS_VALUES).all(), labeled_all[status_col].value_counts().to_dict()))
    # QC05：rating 有值 ⇔ rating_label 有值 ⇔ 狀態為 Rated
    qc("QC05", "標籤建立", "rating 有值 ⇔ rating_label 有值 ⇔ rating_status ∈ labeled_status",
       lambda: (((labeled_all[rating_col].notna() == labeled_all[LABEL_COLUMN].notna())
                 & (labeled_all[LABEL_COLUMN].notna() == labeled_all[status_col].isin(config["labeled_status"]))).all(),
                f"有標籤 {int(labeled_all[LABEL_COLUMN].notna().sum())} 筆"))
    # QC06：標籤只含 0 / 1，且以獨立寫法重算門檻規則結果一致
    qc("QC06", "標籤建立", f"rating_label ∈ {{0, 1}} 且符合門檻（≤{threshold} 為 0；>{threshold} 為 1）",
       lambda: (labeled_all[LABEL_COLUMN].dropna().isin([0, 1]).all()
                and labeled_all[LABEL_COLUMN].dropna().astype("int64").equals(
                    labeled_all[rating_col].dropna().le(threshold).map({True: 0, False: 1}).astype("int64")),  # 以「≤ 門檻 → 0」獨立重算
                labeled_all[LABEL_COLUMN].value_counts(dropna=False).to_dict()))
    # QC07：建立標籤沒有修改清洗後 18 欄
    qc("QC07", "標籤建立", "建立標籤未修改清洗後 18 欄資料",
       lambda: (frames_equal(labeled_all.drop(columns=[LABEL_COLUMN]), df_cleaned), "與清洗結果逐欄比對"))

    # =========================================================================
    # QC08～QC15：資料分離與特徵定義
    # =========================================================================
    # QC08：有標籤 / 無標籤筆數符合基準且合計完整
    qc("QC08", "資料分離", f"有標籤 {expected['labeled']}、無標籤 {expected['unlabeled']}，合計 {expected['total']}",
       lambda: (n_labeled == expected["labeled"] and len(unlabeled) == expected["unlabeled"]
                and n_labeled + len(unlabeled) == len(df_cleaned) == expected["total"],
                f"有標籤 {n_labeled}、無標籤 {len(unlabeled)}"))
    # QC09：有標籤與無標籤 id 不重疊，聯集等於全部 id
    qc("QC09", "資料分離", "有標籤 / 無標籤 id 不重疊且聯集 = 全部 id",
       lambda: (not set(labeled[id_col]) & set(unlabeled[id_col])
                and set(labeled[id_col]) | set(unlabeled[id_col]) == set(df_cleaned[id_col]),
                f"重疊 {len(set(labeled[id_col]) & set(unlabeled[id_col]))} 筆"))
    # QC10：有標籤資料無缺失標籤；無標籤資料的 rating 與 rating_label 全部缺失
    qc("QC10", "資料分離", "Labeled 標籤無缺失；Unlabeled 的 rating 與 rating_label 全為缺失",
       lambda: (labeled[LABEL_COLUMN].notna().all() and unlabeled[LABEL_COLUMN].isna().all() and unlabeled[rating_col].isna().all(),
                f"Labeled 缺失 {int(labeled[LABEL_COLUMN].isna().sum())}、Unlabeled 有值 {int(unlabeled[LABEL_COLUMN].notna().sum())}"))
    # QC11：14 個特徵、無重複、順序依設定
    qc("QC11", "特徵定義", "feature_columns = 9 數值 + 4 類別 + 1 二元，共 14 欄且無重複",
       lambda: (len(features) == 14 and len(set(features)) == 14
                and features == config["numeric_features"] + config["categorical_features"] + config["binary_features"],
                f"{len(features)} 欄"))
    # QC12：X 與 X_predict 欄位、順序、型態一致
    qc("QC12", "特徵定義", "X 與 X_predict 欄位、順序及型態一致",
       lambda: (list(X.columns) == list(X_predict.columns) == features and X.dtypes.equals(X_predict.dtypes), "比對 dtypes"))
    # QC13：X、y、groups 長度與索引一致
    qc("QC13", "特徵定義", "X、y、groups 長度與索引一致",
       lambda: (len(X) == len(y) == len(groups) == n_labeled and X.index.equals(y.index) and X.index.equals(groups.index),
                f"X {len(X)}、y {len(y)}、groups {len(groups)}"))
    # QC14：groups 等於 host_id，y 等於 rating_label
    qc("QC14", "特徵定義", "groups = labeled.host_id；y = labeled.rating_label（int64）",
       lambda: (groups.equals(labeled[host_col]) and y.equals(labeled[LABEL_COLUMN].astype("int64")) and str(y.dtype) == "int64",
                f"y dtype {y.dtype}"))
    # QC15：y 同時包含兩類
    qc("QC15", "特徵定義", "y 同時包含 0 與 1 兩類",
       lambda: (set(y.unique()) == {0, 1}, y.value_counts().to_dict()))

    # =========================================================================
    # QC29～QC33：筆數完整、索引一致、房源無重疊、完整涵蓋
    # =========================================================================
    # 三組有標籤集合的筆數
    sizes = {name: len(ds[name]["data"]) for name in LABELED_SPLITS}
    # QC29：四組筆數合計完整
    qc("QC29", "筆數完整", "Train + Validation + Test = 有標籤筆數；Predict = 無標籤筆數；四組合計 = 全部",
       lambda: (sum(sizes.values()) == n_labeled and len(ds[PREDICT]["data"]) == len(unlabeled)
                and sum(sizes.values()) + len(ds[PREDICT]["data"]) == len(df_cleaned),
                {**sizes, PREDICT: len(ds[PREDICT]["data"])}))
    # QC30：每組 X / y / groups 索引一致
    qc("QC30", "索引一致", "各組 data、X、y、groups 索引完全一致",
       lambda: (all(ds[n]["data"].index.equals(ds[n]["X"].index) and ds[n]["X"].index.equals(ds[n]["y"].index)
                    and ds[n]["X"].index.equals(ds[n]["groups"].index) for n in LABELED_SPLITS)
                and ds[PREDICT]["data"].index.equals(ds[PREDICT]["X"].index), "逐組比對索引"))
    # 各組 id 集合
    id_sets = {name: set(ds[name]["data"][id_col]) for name in LABELED_SPLITS}
    # QC31：三組房源 id 兩兩無重疊
    qc("QC31", "房源無重疊", "Train / Validation / Test 房源 id 兩兩無交集",
       lambda: (all(not id_sets[a] & id_sets[b] for i, a in enumerate(LABELED_SPLITS) for b in LABELED_SPLITS[i + 1:]),
                "兩兩交集 = 0"))
    # QC32：三組 id 聯集完整涵蓋原始有標籤資料
    qc("QC32", "完整涵蓋", "三組 id 聯集 = 原始有標籤 id",
       lambda: (set().union(*id_sets.values()) == set(labeled[id_col]), f"聯集 {len(set().union(*id_sets.values()))} 筆"))
    # QC33：fold_assignment 每筆唯一、範圍正確、每折皆非空
    qc("QC33", "完整涵蓋", f"fold_id ∈ 0～{config['n_splits'] - 1}，每筆一個 fold，且 {config['n_splits']} 折皆非空",
       lambda: (len(fold) == n_labeled and fold.between(0, config["n_splits"] - 1).all()
                and fold.nunique() == config["n_splits"], f"{fold.nunique()} 折"))

    # =========================================================================
    # QC34～QC35：房東群組隔離
    # =========================================================================
    # 各組房東集合
    host_sets = {name: set(ds[name]["groups"]) for name in LABELED_SPLITS}
    # 三組兩兩房東交集數
    host_overlap = {f"{a}∩{b}": len(host_sets[a] & host_sets[b])
                    for i, a in enumerate(LABELED_SPLITS) for b in LABELED_SPLITS[i + 1:]}  # 兩兩組合
    # QC34：host_id 交集皆為空
    qc("QC34", "群組隔離", "Train、Validation、Test 的 host_id 兩兩交集皆為空",
       lambda: (sum(host_overlap.values()) == 0, host_overlap))
    # QC35：房東合計涵蓋全部有標籤房東
    qc("QC35", "群組隔離", "三組房東數合計 = 有標籤房東總數，且聯集完整",
       lambda: (sum(len(s) for s in host_sets.values()) == labeled[host_col].nunique()
                and set().union(*host_sets.values()) == set(labeled[host_col]),
                {**{n: len(s) for n, s in host_sets.items()}, "labeled_hosts": labeled[host_col].nunique()}))

    # =========================================================================
    # QC36～QC37：比例偏差
    # =========================================================================
    # 各組房源比例偏差（百分點）
    ratio_dev = {n: abs(sizes[n] / n_labeled - config["target_ratio"][n]) * 100 for n in LABELED_SPLITS}
    # QC36：房源比例最大絕對偏差 ≤ 2.0 百分點
    qc("QC36", "比例偏差", f"房源比例最大絕對偏差 ≤ {config['split_tolerance_pp']} 百分點",
       lambda: (max(ratio_dev.values()) <= config["split_tolerance_pp"], f"{max(ratio_dev.values()):.4f} pp"))
    # 各組高評分比例偏差（百分點）
    label_dev = {n: abs(ds[n]["y"].mean() - overall_high) * 100 for n in LABELED_SPLITS}
    # QC37：標籤比例最大絕對偏差 ≤ 0.5 百分點
    qc("QC37", "比例偏差", f"標籤比例最大絕對偏差 ≤ {config['label_tolerance_pp']} 百分點",
       lambda: (max(label_dev.values()) <= config["label_tolerance_pp"], f"{max(label_dev.values()):.6f} pp"))

    # =========================================================================
    # QC38～QC41：標籤完整、特徵一致、Predict 正確
    # =========================================================================
    # QC38：三組標籤無缺失且各組皆有兩類
    qc("QC38", "標籤完整", "Train / Validation / Test 標籤無缺失且各組皆有 0 與 1",
       lambda: (all(ds[n]["y"].notna().all() and set(ds[n]["y"].unique()) == {0, 1} for n in LABELED_SPLITS),
                {n: ds[n]["y"].value_counts().sort_index().to_dict() for n in LABELED_SPLITS}))
    # QC39：四組 X 皆為 14 個特徵且順序一致
    qc("QC39", "特徵一致", "四組 X 皆為相同的 14 個特徵與欄位順序",
       lambda: (all(list(ds[n]["X"].columns) == features for n in LABELED_SPLITS + [PREDICT]), f"{len(features)} 欄"))
    # QC40：四組 X 的型態一致，且完整資料欄位符合 20 欄契約
    qc("QC40", "特徵一致", "四組 X 型態一致；四組完整資料欄位符合 20 欄契約",
       lambda: (all(ds[n]["X"].dtypes.equals(X.dtypes) for n in LABELED_SPLITS + [PREDICT])
                and all(list(ds[n]["data"].columns) == OUTPUT_COLUMNS for n in LABELED_SPLITS + [PREDICT]),
                "比對 dtypes 與欄位"))
    # Predict 的 id 集合
    predict_ids = set(ds[PREDICT]["data"][id_col])
    # QC41：Predict id 不與有標籤集合重疊，且 rating 與 rating_label 仍缺失
    qc("QC41", "Predict", "Predict id 不與有標籤集合重疊、id 唯一，rating 與 rating_label 仍為缺失",
       lambda: (not predict_ids & set().union(*id_sets.values()) and ds[PREDICT]["data"][id_col].is_unique
                and ds[PREDICT]["data"][LABEL_COLUMN].isna().all() and ds[PREDICT]["data"][rating_col].isna().all(),
                f"Predict {len(predict_ids)} 筆、房東 {ds[PREDICT]['data'][host_col].nunique()} 位"))

    # =========================================================================
    # QC42～QC44：目標洩漏與配對正確
    # =========================================================================
    # QC42：已知洩漏欄位未進入任何一組 X
    qc("QC42", "目標洩漏", f"排除欄位 {config['excluded_from_X']} 未進入任何 X",
       lambda: (all(not set(ds[n]["X"].columns) & set(config["excluded_from_X"]) for n in LABELED_SPLITS + [PREDICT]),
                "交集 = 0"))
    # QC43：各組評分與標籤一致
    qc("QC43", "目標洩漏", "各組 rating_label 與 rating 門檻規則一致",
       lambda: (all(ds[n]["data"][LABEL_COLUMN].astype("int64").equals((ds[n]["data"][rating_col] > threshold).astype("int64"))
                    for n in LABELED_SPLITS), "逐組重算"))

    # 內部工具：以 id 對回來源資料，確認 X、y、groups 配對正確
    def pairing_ok():
        # 以 id 為索引的來源資料（19 欄完整標籤資料）
        source = labeled_all.set_index(id_col)
        # 逐組檢查
        for n in LABELED_SPLITS:
            # 此組的 id（依此組順序）
            ids = ds[n]["data"][id_col].to_numpy()
            # 依 id 取出來源資料
            src = source.loc[ids]
            # X 必須與來源特徵完全一致（忽略索引）
            if not frames_equal(ds[n]["X"].reset_index(drop=True), src[features].reset_index(drop=True)):
                # 不一致即回傳失敗
                return False, f"{n} 的 X 配對錯誤"
            # y 必須與來源標籤一致
            if not (ds[n]["y"].to_numpy() == src[LABEL_COLUMN].astype("int64").to_numpy()).all():
                # 不一致即回傳失敗
                return False, f"{n} 的 y 配對錯誤"
            # groups 必須與來源 host_id 一致
            if not (ds[n]["groups"].to_numpy() == src[host_col].to_numpy()).all():
                # 不一致即回傳失敗
                return False, f"{n} 的 groups 配對錯誤"
        # 全部通過
        return True, "以 id 對回來源逐筆一致"

    # QC44：X、y、groups 與來源資料配對正確
    qc("QC44", "配對正確", "X、y、groups 以 id 對回來源資料逐筆一致", pairing_ok)

    # =========================================================================
    # QC45～QC47：房東唯一 Fold 與重現性
    # =========================================================================
    # QC45：每位房東只屬於單一 Fold
    qc("QC45", "重現性", "每位房東只屬於單一 Fold",
       lambda: (fold.groupby(groups).nunique().max() == 1, f"最多 {fold.groupby(groups).nunique().max()} 個 fold"))
    # QC46：相同 X / y / groups / 設定重跑 fold_assignment 完全相同
    qc("QC46", "重現性", "相同資料與設定重跑，fold_assignment 完全相同",
       lambda: (frames_equal(create_stratified_group_folds(X.copy(), y.copy(), groups.copy(), config), fold), "重跑比對"))

    # 內部工具：從清洗後資料完整重跑切分流程並比對
    def rerun_ok():
        # 以深層複本重跑（同時確認流程不修改輸入）
        rerun = run_splitting_pipeline(df_cleaned.copy(deep=True), config)
        # 資料指紋必須相同
        same_fp = rerun["input_fingerprint"] == result["input_fingerprint"] == data_fingerprint(df_cleaned)
        # 四組完整資料必須完全相同
        same_data = all(frames_equal(rerun["datasets"][n]["data"], ds[n]["data"]) for n in LABELED_SPLITS + [PREDICT])
        # 回傳結果與說明
        return same_fp and same_data, f"指紋 {result['input_fingerprint'][:12]}…"

    # QC47：相同資料、順序、設定可重現完整資料切分
    qc("QC47", "重現性", "相同資料、順序、設定重跑整條 Pipeline，指紋與四組資料完全相同", rerun_ok)

    # 整理為 DataFrame
    qc_report = pd.DataFrame(records)
    # 全部通過才為 True
    all_passed = bool(qc_report["passed"].all())
    # 回傳 QC 報告與通過旗標
    return qc_report, all_passed
