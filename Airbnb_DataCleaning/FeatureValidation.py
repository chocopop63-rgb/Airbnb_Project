# -*- coding: utf-8 -*-
# =============================================================================
# FeatureValidation.py
# 用途：Step 5 品質驗證：輸入檢查（IN01–IN12）、單步檢查（QC01–QC72）、
#       最終驗證（QC73–QC88，含 QC87 重現性）
# 依據：06_Airbnb_Step5_特徵工程Pipeline流程框架（第 9 節品質驗證與失敗處理）
# 欄位：check_id、step、experiment、dataset、status、actual、expected、message
# 原則：FAIL → 停止發布正式矩陣與 artifact；WARN → 記錄送人工評估，不自動刪資料
# =============================================================================

# 匯入 Path，用於重現性測試的暫存路徑
from pathlib import Path

# 匯入 joblib，用於保存並重新載入轉換器（重現性測試）
import joblib
# 匯入 numpy，用於數值比較
import numpy as np
# 匯入 pandas，用於整理報表
import pandas as pd

# 從特徵工程模組匯入常數與工具
from FeatureEngineering import LABELED_SPLITS, SPLITS, VARIANTS, input_features
# 從轉換器模組匯入衍生特徵名稱與工具
from FeatureTransformers import (AVAILABILITY_RATIO, DERIVED_RATIOS, IS_MULTI_LISTING_HOST, fit_upper,
                                 infrequent_categories, log_name)  # 匯入清單結束

# 三種檢查狀態
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
# 全部方案 / 全部 split 的標記
ALL = "ALL"


class QCReport:
    """品質檢查紀錄（06 文件第 9 節要求的 8 個欄位 + stage）。"""

    def __init__(self, stage):
        """建立空紀錄；stage 為 input / output / replay。"""
        # 階段名稱
        self.stage = stage
        # 檢查列清單
        self.rows = []

    def add(self, check_id, step, status, actual, expected, message, experiment=ALL, dataset=ALL):
        """新增一筆檢查結果。"""
        # actual、expected 一律轉為字串以利輸出
        self.rows.append({"check_id": check_id, "stage": self.stage, "step": step, "experiment": experiment, "dataset": dataset,
                          "status": status, "actual": str(actual), "expected": str(expected), "message": message})  # 檢查列

    def check(self, check_id, step, condition, actual, expected, message, experiment=ALL, dataset=ALL, fail_status=FAIL):
        """條件成立為 PASS，否則為 fail_status（FAIL 或 WARN）；回傳條件結果。"""
        # 依條件新增
        self.add(check_id, step, PASS if bool(condition) else fail_status, actual, expected, message, experiment, dataset)
        # 回傳布林
        return bool(condition)

    def extend(self, other):
        """合併另一份紀錄。"""
        # 加入全部列
        self.rows.extend(other.rows)
        # 回傳自身
        return self

    def has_fatal_error(self):
        """是否存在 FAIL。"""
        # 任一 FAIL 即為致命錯誤
        return any(r["status"] == FAIL for r in self.rows)

    def to_frame(self):
        """轉為固定欄序的 DataFrame。"""
        # 回傳 DataFrame
        return pd.DataFrame(self.rows, columns=["check_id", "stage", "step", "experiment", "dataset", "status", "actual", "expected", "message"])

    def counts(self):
        """PASS / WARN / FAIL 數量。"""
        # 逐一計數
        return {s: sum(1 for r in self.rows if r["status"] == s) for s in (PASS, WARN, FAIL)}


def _close(a, b, tol):
    """兩組數值是否在容許誤差內相等（同時考慮絕對與相對誤差）。"""
    # 轉為 float 陣列比較
    return bool(np.allclose(np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64"), rtol=tol, atol=tol, equal_nan=True))


def _ref(qc, check_id, step, actual, expected, message, tol=1e-9, **kw):
    """與本次資料版本回歸參考值比較；不符只記錄 WARN（參考值缺少時 PASS 並註記）。"""
    # 無參考值時直接 PASS
    if expected is None:
        # 記錄
        return qc.add(check_id, step, PASS, actual, "n/a", message + "（無參考值）", **kw)
    # 數值型比較
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        # 數值相近即可
        ok = _close(actual, expected, tol)
    # 其他型態直接比較
    else:
        # 相等判定
        ok = actual == expected
    # 不符記為 WARN
    qc.check(check_id, step, ok, actual, expected, message, fail_status=WARN, **kw)


# -----------------------------------------------------------------------------
# 一、輸入驗證（IN01–IN12）
# -----------------------------------------------------------------------------

def validate_input(splits, manifest, cfg, step3_qc=None):
    """檢查 Step 3 四個 split、manifest、Step 3 QC、欄位與型態；回傳 QCReport。"""
    # 建立紀錄
    qc = QCReport("input")
    # 常用欄名
    id_col, host_col, split_col, target = cfg["id_column"], cfg["group_column"], cfg["split_column"], cfg["target"]
    # 參考值
    ref = cfg.get("reference_values", {})
    # IN01：Step 3 QC 全部通過
    if step3_qc is None or step3_qc.empty:
        # 缺少 QC 報告即 FAIL
        qc.add("IN01", "input", FAIL, "missing", "qc_report.csv all PASS", "找不到 Step 3 qc_report.csv")
    # 有報告時檢查結果
    else:
        # 未通過項目
        failed = step3_qc.loc[step3_qc["result"].astype("str") != "PASS", "qc_id"].tolist()
        # 檢查
        qc.check("IN01", "input", not failed, f"{len(step3_qc) - len(failed)}/{len(step3_qc)} PASS; failed={failed}", "all PASS", "Step 3 QC 已驗證")
    # 必要欄位
    required = [id_col, host_col, split_col, target, cfg["rating_column"]] + input_features(cfg)
    # 逐一 split
    for name in SPLITS:
        # 取出資料
        df = splits[name]
        # 缺少欄位
        missing = [c for c in required if c not in df.columns]
        # IN02：必要欄位齊全
        if not qc.check("IN02", "input", not missing, f"missing={missing}", "[]", "必要欄位齊全", dataset=name):
            # 缺欄時後續無意義
            continue
        # IN03：id、host_id 為 int64（不經浮點轉換）
        dtypes = {c: str(df[c].dtype) for c in (id_col, host_col)}
        # 檢查
        qc.check("IN03", "input", all(v == "int64" for v in dtypes.values()), dtypes, "int64", "id、host_id 保留整數精度", dataset=name)
        # IN04：rating_label 為 nullable Int64
        qc.check("IN04", "input", str(df[target].dtype) == "Int64", str(df[target].dtype), "Int64", "rating_label 為 nullable Int64", dataset=name)
        # IN05：dataset_split 與檔案一致
        values = sorted(df[split_col].astype("str").unique().tolist())
        # 檢查
        qc.check("IN05", "input", values == [name], values, [name], "dataset_split 與檔案集合一致", dataset=name)
        # IN06：id 唯一
        dup = int(df[id_col].duplicated().sum())
        # 檢查
        qc.check("IN06", "input", dup == 0, dup, 0, "split 內 id 唯一", dataset=name)
        # IN07：筆數與參考值一致（WARN）
        _ref(qc, "IN07", "input", len(df), ref.get("rows", {}).get(name), "筆數與回歸參考值一致", dataset=name)
    # 欄位不齊時直接回傳
    if qc.has_fatal_error():
        # 回傳紀錄
        return qc
    # IN08：manifest 與四個 split 的 id / host_id / dataset_split 完全一致
    combined = pd.concat([splits[n][[id_col, host_col, split_col]] for n in SPLITS], ignore_index=True)
    # 以 id 合併 manifest
    merged = combined.merge(manifest[["id", "host_id", "dataset_split"]], left_on=id_col, right_on="id", how="outer",
                            suffixes=("", "_m"), indicator=True)  # 外部合併，找出兩邊缺漏
    # 只在單邊出現的列數
    n_unmatched = int((merged["_merge"] != "both").sum())
    # 房東或集合不符的列數
    both = merged[merged["_merge"] == "both"]
    # host_id 欄名（manifest 端）
    host_m = "host_id_m" if host_col == "host_id" else "host_id"
    # 集合欄名（manifest 端）
    split_m = "dataset_split_m" if split_col == "dataset_split" else "dataset_split"
    # 不一致筆數
    n_diff = int(((both[host_col] != both[host_m]) | (both[split_col].astype("str") != both[split_m].astype("str"))).sum())
    # 檢查
    qc.check("IN08", "input", n_unmatched == 0 and n_diff == 0, f"unmatched={n_unmatched}, mismatched={n_diff}", "0, 0",
             "split 與 split_manifest 的 id / host_id / 集合一致")  # 說明
    # IN09：四個 split 的 id 互斥且總數正確
    total = len(combined)
    # 唯一 id 數
    unique = int(combined[id_col].nunique())
    # 檢查
    qc.check("IN09", "input", total == unique, f"rows={total}, unique_id={unique}", "rows == unique_id", "四個 split 的房源互不重複")
    # IN10：Train/Validation/Test 房東互斥
    hosts = {n: set(splits[n][host_col]) for n in SPLITS}
    # 兩兩重疊數
    overlaps = {f"{a}-{b}": len(hosts[a] & hosts[b]) for i, a in enumerate(LABELED_SPLITS) for b in LABELED_SPLITS[i + 1:]}
    # 檢查
    qc.check("IN10", "input", all(v == 0 for v in overlaps.values()), overlaps, "all 0", "有標籤集合房東群組互斥")
    # IN11：Predict 與其他集合的房東重疊（群組重疊而非房源重複 → WARN）
    p_overlap = {n: len(hosts["Predict"] & hosts[n]) for n in LABELED_SPLITS}
    # 合計（不重複計算）
    p_overlap["total"] = len(hosts["Predict"] & (hosts["Train"] | hosts["Validation"] | hosts["Test"]))
    # 有重疊即記為 WARN
    qc.check("IN11", "input", p_overlap["total"] == 0, p_overlap, f"reference {ref.get('predict_host_overlap')}",
             "Predict 與 Train/Validation/Test 有房東群組重疊（非房源重複；部署限定未見房東時需額外限制）", fail_status=WARN)  # 警告
    # IN12：有標籤集合的 rating_label 與評分規則一致（> 門檻為 1）
    for name in LABELED_SPLITS:
        # 取出資料
        df = splits[name]
        # 依規則重算
        expected = (df[cfg["rating_column"]] > cfg["rating_threshold"]).astype("int64")
        # 不一致筆數
        n_bad = int((df[target].astype("Int64").fillna(-1).astype("int64") != expected).sum())
        # 檢查
        qc.check("IN12", "input", n_bad == 0, n_bad, 0, f"rating_label 與規則（> {cfg['rating_threshold']} → 1）一致", dataset=name)
    # 回傳紀錄
    return qc


# -----------------------------------------------------------------------------
# 二、輸出驗證（QC01–QC86、QC88）
# -----------------------------------------------------------------------------

def validate_output(result, splits, cfg):
    """依 Step 5.1–5.10 逐項驗證 16 組矩陣與已擬合參數；回傳 QCReport。"""
    # 建立紀錄
    qc = QCReport("output")
    # 參考值
    ref = cfg.get("reference_values", {})
    # 容許誤差
    tol = float(cfg["qc"].get("tolerance", 1e-9))
    # 已擬合集合
    bundle = result.fitted_artifacts
    # 原始 X
    X = result.X_input
    # y
    y = result.y_by_split
    # Rows
    rows = result.row_metadata
    # 16 組矩陣
    M = result.X_by_variant
    # 四方案轉換器
    T = bundle.transformers
    # A1 轉換器（共用參數的代表）
    a1 = T["A1"]
    # 各方案各 split 的中間結果（只使用已擬合參數）
    S = {v: {s: T[v].transform_steps(X[s]) for s in SPLITS} for v in bundle.variants}
    # 常用欄名
    bed, studio, host = cfg["bedrooms_column"], cfg["studio_column"], cfg["host_column"]
    # 排除欄位
    exclude = list(cfg["exclude_input"])
    # 預期最終欄數
    expected_n = int(cfg["qc"]["regression_expected_features"])
    # 嚴格回歸：欄數不符 FAIL，否則 WARN
    strict = WARN if not cfg["qc"].get("strict_regression", True) else FAIL

    # ================= 5.1 選欄（QC01–QC06）=================
    for s in SPLITS:
        # QC01：X 恰為 14 個 allowlist 特徵
        qc.check("QC01", "5.1", list(X[s].columns) == input_features(cfg), len(X[s].columns), 14, "X 僅含 14 個 allowlist 特徵", dataset=s)
        # QC02：排除欄位不在 X
        leaked = [c for c in exclude if c in X[s].columns]
        # 檢查
        qc.check("QC02", "5.1", not leaked, leaked, "[]", "識別、目標與 dataset_split 不進 X", dataset=s)
        # QC04：X 筆數與 split 相同
        qc.check("QC04", "5.1", len(X[s]) == len(splits[s]), len(X[s]), len(splits[s]), "X 筆數與 split 一致（不刪除房源）", dataset=s)
        # QC05：X 索引與 Rows 索引一致
        qc.check("QC05", "5.1", X[s].index.equals(rows[s].index), "aligned" if X[s].index.equals(rows[s].index) else "misaligned",
                 "aligned", "X 與 Rows 列順序一致", dataset=s)  # 說明
    # QC03：有標籤 y 僅 0/1 且無缺失
    for s in LABELED_SPLITS:
        # 值集合
        vals = sorted(int(v) for v in y[s].dropna().unique())
        # 缺失數
        n_na = int(y[s].isna().sum())
        # 檢查
        qc.check("QC03", "5.1", vals == [0, 1] and n_na == 0, f"values={vals}, missing={n_na}", "[0, 1], 0", "y = rating_label 僅 0/1", dataset=s)
    # QC06：Predict y 全為未知
    qc.check("QC06", "5.1", bool(y["Predict"].isna().all()), int(y["Predict"].notna().sum()), 0, "Predict 無已知 y", dataset="Predict")

    # ================= 5.2 型態（QC07–QC12）=================
    for s in SPLITS:
        # 檢查後的 14 欄
        P = S["A1"][s]["prepared"]
        # QC07：數值欄位為 float64
        bad = [c for c in cfg["numeric_features"] if str(P[c].dtype) != "float64"]
        # 檢查
        qc.check("QC07", "5.2", not bad, bad, "[]", "9 個數值特徵轉為 float64", dataset=s)
        # QC08：數值欄位無無限值
        n_inf = int(np.isinf(P[cfg["numeric_features"]].to_numpy()).sum())
        # 檢查
        qc.check("QC08", "5.2", n_inf == 0, n_inf, 0, "數值特徵皆為有限值", dataset=s)
        # QC09：類別欄位為 object
        bad = [c for c in cfg["categorical_features"] if str(P[c].dtype) != "object"]
        # 檢查
        qc.check("QC09", "5.2", not bad, bad, "[]", "4 個類別特徵為字串（缺失交由填補器）", dataset=s)
        # QC10：is_Studio 僅 0/1
        vals = sorted(int(v) for v in P[studio].unique())
        # 檢查
        qc.check("QC10", "5.2", set(vals) <= {0, 1}, vals, "{0, 1}", "is_Studio 僅 0/1 且無缺失", dataset=s)
        # QC12：原始 id、host_id 為 int64
        dt = {c: str(splits[s][c].dtype) for c in (cfg["id_column"], cfg["group_column"])}
        # 檢查
        qc.check("QC12", "5.2", all(v == "int64" for v in dt.values()), dt, "int64", "識別欄位保留整數精度", dataset=s)
    # QC11：特徵類型數量
    counts = (len(cfg["numeric_features"]), len(cfg["categorical_features"]), len(cfg["binary_features"]))
    # 檢查
    qc.check("QC11", "5.2", counts == (9, 4, 1), counts, (9, 4, 1), "數值 9、名目 4、二元 1")

    # ================= 5.3 缺失值（QC13–QC19）=================
    for s in SPLITS:
        # 填補後資料
        I = S["A1"][s]["imputed"]
        # 原始 X
        R = X[s]
        # QC13：填補後無缺失
        n_na = int(I.isna().sum().sum())
        # 檢查
        qc.check("QC13", "5.3", n_na == 0, n_na, 0, "填補後 14 欄無缺失", dataset=s)
        # Studio 缺臥室遮罩
        m_studio = R[bed].isna() & (R[studio] == 1)
        # QC14：Studio 缺臥室 → 0
        qc.check("QC14", "5.3", bool((I.loc[m_studio, bed] == cfg["imputation"]["studio_bedrooms"]).all()), int(m_studio.sum()),
                 "all filled with 0", "Studio 缺失臥室填 0", dataset=s)  # 說明
        # 非 Studio 缺臥室遮罩
        m_ns = R[bed].isna() & (R[studio] != 1)
        # QC15（逐 split）：非 Studio 缺臥室 → Train 非 Studio 中位數
        qc.check("QC15", "5.3", bool((I.loc[m_ns, bed] == a1.bedrooms_non_studio_median_).all()), int(m_ns.sum()),
                 a1.bedrooms_non_studio_median_, "非 Studio 缺失臥室填 Train 非 Studio 中位數", dataset=s)  # 說明
        # QC17：類別缺失 → __MISSING__，且類別欄無缺失
        n_cat_na = int(I[cfg["categorical_features"]].isna().sum().sum())
        # 原始類別缺失數
        n_cat_raw = int(R[cfg["categorical_features"]].isna().sum().sum())
        # 填補為 __MISSING__ 的數量
        n_missing_lbl = int((I[cfg["categorical_features"]] == cfg["imputation"]["category_missing"]).sum().sum())
        # 檢查
        qc.check("QC17", "5.3", n_cat_na == 0 and n_missing_lbl >= n_cat_raw, f"raw_missing={n_cat_raw}, __MISSING__={n_missing_lbl}",
                 "remaining NaN = 0", "類別缺失固定填 __MISSING__", dataset=s)  # 說明
        # QC19：非缺失值未被改變、筆數不變
        num = cfg["numeric_features"]
        # 原始有值遮罩
        mask = R[num].notna().to_numpy()
        # 原始數值
        raw = R[num].apply(pd.to_numeric).astype("float64").to_numpy()
        # 有值處是否相同
        same = bool(np.array_equal(raw[mask], I[num].to_numpy()[mask])) and len(I) == len(R)
        # 檢查
        qc.check("QC19", "5.3", same, "unchanged" if same else "changed", "unchanged", "填補只改缺失值，房源全數保留", dataset=s)
    # Train 原始 X
    tr = X["Train"]
    # 重算 Train 非 Studio 臥室中位數
    med_ns = float(tr.loc[(tr[studio] == 0) & tr[bed].notna(), bed].astype("float64").median())
    # QC15（參數）：與 Train 重算一致
    qc.check("QC15", "5.3", _close(a1.bedrooms_non_studio_median_, med_ns, tol), a1.bedrooms_non_studio_median_, med_ns, "非 Studio 臥室中位數 = Train 重算")
    # 參考值比較
    _ref(qc, "QC15", "5.3", a1.bedrooms_non_studio_median_, ref.get("bedrooms_non_studio_median"), "非 Studio 臥室中位數與參考值一致")
    # QC16：其餘數值中位數與 Train 重算一致
    meds = {c: float(tr[c].astype("float64").median()) for c in cfg["numeric_features"]}
    # 比對
    ok = all(_close(a1.numeric_medians_[c], meds[c], tol) for c in meds)
    # 檢查
    qc.check("QC16", "5.3", ok, {c: a1.numeric_medians_[c] for c in ("baths", "beds", "price")}, "Train recomputed", "數值中位數 = Train 重算")
    # baths 中位數參考值
    _ref(qc, "QC16", "5.3", a1.numeric_medians_["baths"], ref.get("baths_median"), "baths 中位數與參考值一致")
    # QC18：填補總數與參考值
    imp = result.tables["imputation_stats"]
    # 臥室填補數
    n_bed = int(imp.loc[imp["feature"] == bed, "filled_total"].sum())
    # 浴室填補數
    n_bath = int(imp.loc[imp["feature"] == "baths", "filled_total"].sum())
    # 總填補數
    n_all = int(imp["filled_total"].sum())
    # 參考值比較
    _ref(qc, "QC18", "5.3", n_all, ref.get("imputed_total"), f"總填補數（bedrooms {n_bed}、baths {n_bath}）與參考值一致")
    # 四方案填補參數一致
    same_imp = all(T[v].numeric_medians_ == a1.numeric_medians_ and T[v].bedrooms_non_studio_median_ == a1.bedrooms_non_studio_median_ for v in T)
    # 檢查
    qc.check("QC18", "5.3", same_imp, "identical" if same_imp else "different", "identical", "四方案填補參數一致")

    # ================= 5.4 類別編碼（QC20–QC28）=================
    neigh = cfg["neighbourhood_column"]
    # 一般 OHE 欄數
    n_regular = sum(len(a1.encoders_[c].get_feature_names_out([c])) for c in cfg["categorical_features"] if c != neigh)
    # QC20：一般 OHE 欄數 = Train 類別數總和
    n_regular_cat = sum(int(tr[c].fillna(cfg["imputation"]["category_missing"]).nunique()) for c in cfg["categorical_features"] if c != neigh)
    # 檢查
    qc.check("QC20", "5.4", n_regular == n_regular_cat, n_regular, n_regular_cat, "一般 OHE 欄數 = Train 類別數（drop=None）")
    # 參考值
    _ref(qc, "QC20", "5.4", n_regular, ref.get("regular_ohe_columns"), "一般 OHE 欄數與參考值一致")
    # QC21：neighbourhood Train 類別數
    n_neigh_cat = len(a1.encoders_[neigh].categories_[0])
    # 參考值
    _ref(qc, "QC21", "5.4", n_neigh_cat, ref.get("neighbourhood_train_categories"), "neighbourhood Train 類別數與參考值一致")
    # QC22：neighbourhood 輸出 = 高頻類別 + 1 個 infrequent
    vc = tr[neigh].value_counts()
    # 高頻類別數（≥ min_frequency）
    n_freq = int((vc >= cfg["encoding"]["min_frequency"]).sum())
    # 輸出欄數
    n_neigh_out = len(a1.encoders_[neigh].get_feature_names_out([neigh]))
    # 是否有低頻類別
    has_inf = int(len(infrequent_categories(a1.encoders_[neigh])) > 0)
    # 檢查
    qc.check("QC22", "5.4", n_neigh_out == n_freq + has_inf, n_neigh_out, f"{n_freq} + {has_inf}", "neighbourhood 高頻獨立 + 稀有合併 1 欄")
    # 參考值
    _ref(qc, "QC22", "5.4", n_freq, ref.get("neighbourhood_frequent_categories"), "neighbourhood 高頻類別數與參考值一致")
    # QC23：OHE 總欄數
    n_ohe = n_regular + n_neigh_out
    # 參考值
    _ref(qc, "QC23", "5.4", n_ohe, ref.get("ohe_columns"), "OHE 總欄數與參考值一致")
    # 檢查與 encoded 寬度一致
    qc.check("QC23", "5.4", S["A1"]["Train"]["encoded"].shape[1] == n_ohe, S["A1"]["Train"]["encoded"].shape[1], n_ohe, "OHE 輸出寬度一致")
    # 逐一 split
    for s in SPLITS:
        # OHE 結果
        E = S["A1"][s]["encoded"]
        # QC24：OHE 僅 0/1 且為 int8
        ok = bool(np.isin(E.to_numpy(), [0, 1]).all()) and all(str(t) == "int8" for t in E.dtypes)
        # 檢查
        qc.check("QC24", "5.4", ok, sorted(np.unique(E.to_numpy()).tolist()), "[0, 1] int8", "OHE 值僅 0/1、dtype=int8", dataset=s)
        # QC25：一般類別每列至多 1 個 1（未知類別全 0）
        bad = {}
        # 逐一一般類別
        for c in cfg["categorical_features"]:
            # neighbourhood 另行檢查
            if c == neigh:
                # 下一個
                continue
            # 該類別的欄位
            cols = list(a1.encoders_[c].get_feature_names_out([c]))
            # 列總和
            rs = E[cols].sum(axis=1)
            # Train 必須恰為 1；其他 split 可為 0（未知）
            bad[c] = int((rs != 1).sum()) if s == "Train" else int((rs > 1).sum())
        # 檢查
        qc.check("QC25", "5.4", all(v == 0 for v in bad.values()), bad, "all 0", "一般 OHE 每列 one-hot（未知類別全 0）", dataset=s)
        # QC26：neighbourhood 每列恰為 1（未知歸入 infrequent）
        cols = list(a1.encoders_[neigh].get_feature_names_out([neigh]))
        # 不為 1 的列數
        n_bad = int((E[cols].sum(axis=1) != 1).sum())
        # 檢查
        qc.check("QC26", "5.4", n_bad == 0, n_bad, 0, "neighbourhood 每列恰一個 1（infrequent_if_exist）", dataset=s)
    # QC27：未知類別比例（一般類別有未知值 → WARN）
    unk = result.tables["unknown_categories"]
    # 逐列
    for _, r in unk.iterrows():
        # 一般類別有未知值則 WARN；neighbourhood 未知值歸入 infrequent → PASS 但記錄
        cond = r["unknown_rows"] == 0 or r["feature"] == neigh
        # 檢查
        qc.check("QC27", "5.4", cond, f"{r['unknown_rows']} ({r['unknown_pct']}%)", 0, f"{r['feature']} 未知類別（{r['handling']}）",
                 dataset=r["dataset"], fail_status=WARN)  # 警告
    # QC28：編碼後基礎欄數 = OHE + 9 數值 + is_Studio
    n_base = n_ohe + len(cfg["numeric_features"]) + len(cfg["binary_features"])
    # 參考值
    _ref(qc, "QC28", "5.4", n_base, ref.get("base_columns"), "編碼後基礎欄數與參考值一致")

    # ================= 5.5 離群值截尾（QC29–QC36）=================
    imp_tr = S["A1"]["Train"]["imputed"]
    # 重算 P99 上界
    recomputed = {c: fit_upper(imp_tr[c], cfg["capping"]["percentile"], cfg["capping"]["interpolation"]) for c in cfg["capping"]["features"]}
    # QC29：上界 = Train 重算
    ok = all(_close(a1.cap_upper_[c], recomputed[c], tol) for c in recomputed)
    # 檢查
    qc.check("QC29", "5.5", ok, a1.cap_upper_, recomputed, "截尾上界 = Train P99（higher）重算")
    # QC30：上界與參考值
    for c, v in ref.get("cap_upper", {}).items():
        # 參考值比較
        _ref(qc, "QC30", "5.5", a1.cap_upper_.get(c), float(v), f"{c} 截尾上界與參考值一致")
    # 逐一 split
    for s in SPLITS:
        # 截尾後
        C = S["A1"][s]["capped"]
        # 填補後
        I = S["A1"][s]["imputed"]
        # QC31：截尾後不超過上界
        over = {c: int((C[c] > a1.cap_upper_[c]).sum()) for c in a1.cap_upper_}
        # 檢查
        qc.check("QC31", "5.5", all(v == 0 for v in over.values()), over, "all 0", "截尾後最大值 ≤ 上界", dataset=s)
        # QC32：不刪除房源
        qc.check("QC32", "5.5", len(C) == len(I), len(C), len(I), "截尾不刪除房源", dataset=s)
        # QC33：上界以下的值不變
        changed = {c: int(((I[c] <= a1.cap_upper_[c]) & (C[c] != I[c])).sum()) for c in a1.cap_upper_}
        # 檢查
        qc.check("QC33", "5.5", all(v == 0 for v in changed.values()), changed, "all 0", "上界以下數值未改變", dataset=s)
        # QC35：未截尾特徵不變
        others = [c for c in cfg["numeric_features"] if c not in a1.cap_upper_]
        # 是否相同
        same = bool(C[others].equals(I[others]))
        # 檢查
        qc.check("QC35", "5.5", same, others, "unchanged", "非截尾特徵（緯度、經度、可訂天數、臥室）未改變", dataset=s)
        # QC36：索引不變
        qc.check("QC36", "5.5", C.index.equals(X[s].index), "same" if C.index.equals(X[s].index) else "changed", "same", "截尾後索引不變", dataset=s)
    # QC34：IQR=0 特徵（WARN）
    iqr = result.tables["outlier_iqr"]
    # IQR=0 的欄位
    zero = iqr.loc[iqr["iqr_zero"], "feature"].tolist()
    # 檢查
    qc.check("QC34", "5.5", not zero, zero, "[]", "IQR=0 的特徵不做 IQR 截尾（以 P99 截尾）", fail_status=WARN)

    # ================= 5.6 Log 轉換（QC37–QC44）=================
    logs = cfg["log_features"]
    # 逐一方案
    for v in bundle.variants:
        # 最終欄名
        cols = T[v].selected_features_
        # QC37：log_* 存在、原欄名不在輸出
        ok = all(log_name(c) in cols and c not in cols for c in logs)
        # 檢查
        qc.check("QC37", "5.6", ok, [log_name(c) for c in logs], "log_* present, raw absent", "log1p 欄位改名為 log_*", experiment=v)
    # 逐一 split
    for s in SPLITS:
        # A1 截尾後
        C = S["A1"][s]["capped"]
        # A1 log 後
        N = S["A1"][s]["numeric_unscaled"]
        # QC38：A 方案 expm1(log) = 截尾值
        ok = all(_close(np.expm1(N[log_name(c)]), C[c], 1e-9) for c in logs)
        # 檢查
        qc.check("QC38", "5.6", ok, "reversible" if ok else "mismatch", "expm1(log) == capped", "A：log1p 可還原為截尾後數值", experiment="A1", dataset=s)
        # B1 log 後
        NB = S["B1"][s]["numeric_unscaled"]
        # QC39：B 方案 expm1(log_host) = 未截尾房東數
        ok = _close(np.expm1(NB[log_name(host)]), S["B1"][s]["imputed"][host], 1e-9)
        # 檢查
        qc.check("QC39", "5.6", ok, "reversible" if ok else "mismatch", "expm1(log_host) == uncapped", "B：房東數使用未截尾值", experiment="B1", dataset=s)
        # QC40：A1 與 B1 只差 log_host
        diff = [c for c in M["A1"][s].columns if not np.array_equal(M["A1"][s][c].to_numpy(), M["B1"][s][c].to_numpy())]
        # 允許的差異欄
        allowed = {log_name(host)}
        # 檢查
        qc.check("QC40", "5.6", set(diff) <= allowed, diff, sorted(allowed), "A1/B1 除 log_host 外其餘一致", experiment="A1/B1", dataset=s)
        # QC41：log 值有限且 ≥ 0
        vals = N[[log_name(c) for c in logs]].to_numpy()
        # 檢查
        qc.check("QC41", "5.6", bool(np.isfinite(vals).all() and (vals >= 0).all()), float(vals.min()), ">= 0, finite", "log 值有限且非負", dataset=s)
        # QC42：minimum_nights 不取 log，等於截尾值
        ok = "minimum_nights" in N.columns and _close(N["minimum_nights"], C["minimum_nights"], 0)
        # 檢查
        qc.check("QC42", "5.6", ok, "kept" if ok else "changed", "kept as capped value", "minimum_nights 等其他特徵保留原尺度", dataset=s)
    # QC43：Train price 偏態下降
    lc = result.tables["log_comparison"]
    # A1 price 列
    r = lc[(lc["variant"] == "A1") & (lc["feature"] == "price")].iloc[0]
    # 檢查
    qc.check("QC43", "5.6", abs(r["skew_after"]) < abs(r["skew_before"]), f"{r['skew_before']:.4f} → {r['skew_after']:.4f}", "|skew| 下降",
             "price log1p 後偏態下降", experiment="A1", dataset="Train", fail_status=WARN)  # 警告
    # QC44：Predict 超過 Train 房東數上界（截尾資訊損失警告）
    pred = X["Predict"].join(rows["Predict"][["host_id"]])
    # 超過上界遮罩
    m = pred[host] > a1.cap_upper_[host]
    # 筆數與房東數
    n_rows, n_hosts = int(m.sum()), int(pred.loc[m, "host_id"].nunique())
    # 檢查（有超過即 WARN；不可用 Predict 重算上界）
    qc.check("QC44", "5.6", n_rows == 0, f"rows={n_rows}, hosts={n_hosts}",
             f"reference rows={ref.get('predict_host_over_cap_rows')}, hosts={ref.get('predict_host_over_cap_hosts')}",
             "Predict 房東數超過 Train 上界（分布差異；不得以 Predict 重算上界）", dataset="Predict", fail_status=WARN)  # 警告

    # ================= 5.7 縮放（QC45–QC54）=================
    base_num = [c for c in T["A1"]._base_numeric_names()]
    # 二元欄位（113）中不含衍生旗標的 112 欄
    keep112 = [c for c in a1.binary_output_features() if c != IS_MULTI_LISTING_HOST]
    # 逐一方案
    for v in bundle.variants:
        # 轉換器
        tf = T[v]
        # 未縮放方案
        if not tf.scale:
            # QC45：未縮放方案不含 scaler，數值等於未縮放結果
            ok = tf.scaler_ is None and all(_close(M[v][s][base_num], S[v][s]["numeric_unscaled"], 0) for s in SPLITS)
            # 檢查
            qc.check("QC45", "5.7", ok, "no scaler", "no scaler; numeric unscaled", "A1/B1 不縮放", experiment=v)
            # 下一個方案
            continue
        # QC46：scaler 擬合 9 個基礎數值欄
        qc.check("QC46", "5.7", list(tf.scaler_.feature_names_in_) == base_num, len(tf.scaler_.feature_names_in_), 9, "scaler 擬合 9 個數值欄", experiment=v)
        # Train 未縮放數值
        U = S[v]["Train"]["numeric_unscaled"]
        # QC47：mean = Train 重算
        qc.check("QC47", "5.7", _close(tf.scaler_.mean_, U.mean().to_numpy(), tol), "matched", "Train mean", "scaler mean = Train 重算", experiment=v)
        # QC48：scale = Train 標準差（ddof=0）
        qc.check("QC48", "5.7", _close(tf.scaler_.scale_, U.std(ddof=0).to_numpy(), tol), "matched", "Train std (ddof=0)", "scaler scale = Train 重算", experiment=v)
        # Train 縮放後
        Z = M[v]["Train"][base_num]
        # QC49：Train 縮放後 mean≈0、std≈1
        ok = _close(Z.mean().to_numpy(), 0, 1e-8) and _close(Z.std(ddof=0).to_numpy(), 1, 1e-8)
        # 檢查
        qc.check("QC49", "5.7", ok, f"max|mean|={Z.mean().abs().max():.2e}", "mean≈0, std≈1", "Train 縮放後標準化", experiment=v, dataset="Train")
        # 對應未縮放方案
        base_v = v[0] + "1"
        # 逐一 split
        for s in SPLITS:
            # QC50：112 個二元欄不受縮放影響
            ok = M[v][s][keep112].equals(M[base_v][s][keep112])
            # 檢查
            qc.check("QC50", "5.7", ok, len(keep112), "112 unchanged", "OHE 與 is_Studio（112 欄）不縮放", experiment=f"{base_v}/{v}", dataset=s)
            # QC52：縮放後有限
            qc.check("QC52", "5.7", bool(np.isfinite(M[v][s].to_numpy(dtype="float64")).all()), "finite", "finite", "縮放後皆為有限值", experiment=v, dataset=s)
            # QC53：inverse_transform 可還原未縮放值
            inv = tf.scaler_.inverse_transform(M[v][s][base_num])
            # 檢查
            qc.check("QC53", "5.7", _close(inv, S[v][s]["numeric_unscaled"].to_numpy(), 1e-8), "reversible", "inverse == unscaled",
                     "inverse_transform 可還原", experiment=v, dataset=s)  # 說明
    # QC51：A2/B2 只差 log_host
    for s in SPLITS:
        # 差異欄位
        diff = [c for c in M["A2"][s].columns if not np.array_equal(M["A2"][s][c].to_numpy(), M["B2"][s][c].to_numpy())]
        # 檢查
        qc.check("QC51", "5.7", set(diff) <= {log_name(host)}, diff, [log_name(host)], "A2/B2 除 log_host 外其餘一致", experiment="A2/B2", dataset=s)
    # QC54：MinMax / Robust 比較只在 Train 產生，不作正式轉換
    sc = result.tables["scaler_comparison"]
    # 檢查
    qc.check("QC54", "5.7", set(sc["scaler"]) == {"StandardScaler", "MinMaxScaler", "RobustScaler"} and sc.loc[sc["formal"], "scaler"].unique().tolist() == ["StandardScaler"],
             sorted(set(sc["scaler"])), "3 scalers, formal=StandardScaler", "保留 MinMax、Robust 的 Train 比較報表")  # 說明

    # ================= 5.8 衍生特徵（QC55–QC63）=================
    for s in SPLITS:
        # 填補後資料
        I = S["A1"][s]["imputed"]
        # 原始比率
        Rt = S["A1"][s]["ratios"]
        # QC55：比率由未截尾、未 log、未縮放資料計算
        exp_ppb = I[cfg["price_column"]] / I[cfg["beds_column"]]
        # 每有效臥室價格
        exp_ppe = I[cfg["price_column"]] / I[bed].clip(lower=1)
        # 檢查
        ok = _close(Rt["price_per_bed"], exp_ppb, 1e-12) and _close(Rt["price_per_effective_bedroom"], exp_ppe, 1e-12)
        # 記錄
        qc.check("QC55", "5.8", ok, "matched", "price/beds, price/max(bedrooms,1)", "衍生比率由填補後原始尺度計算", dataset=s)
        # QC56：is_multi_listing_host = host > 1
        ok = M["A1"][s][IS_MULTI_LISTING_HOST].equals((I[host] > 1).astype("int8").rename(IS_MULTI_LISTING_HOST))
        # 檢查
        qc.check("QC56", "5.8", ok, int(M["A1"][s][IS_MULTI_LISTING_HOST].sum()), "host > 1", "is_multi_listing_host 規則正確", dataset=s)
        # QC57：beds > 0
        n_bad = int((I[cfg["beds_column"]] <= 0).sum())
        # 檢查
        qc.check("QC57", "5.8", n_bad == 0, n_bad, 0, "beds 必須 > 0", dataset=s)
        # QC60：log 比率可還原為截尾後比率
        D = S["A1"][s]["derived_unscaled"]
        # 逐一比率
        ok = all(_close(np.expm1(D[log_name(c)]), Rt[c].clip(upper=a1.derived_upper_[c]), 1e-9) for c in DERIVED_RATIOS)
        # 檢查
        qc.check("QC60", "5.8", ok, "reversible", "expm1(log) == capped ratio", "衍生比率 P99 截尾後 log1p", dataset=s)
        # QC62：availability_ratio = availability_365 / 365
        ok = _close(S["A1"][s]["full"][AVAILABILITY_RATIO], I[cfg["availability_column"]] / 365.0, 1e-12)
        # 檢查
        qc.check("QC62", "5.8", ok, "matched", "availability_365 / 365", "availability_ratio 已建立（後續排除）", dataset=s)
    # Train 原始比率
    rt = S["A1"]["Train"]["ratios"]
    # 衍生參考上界
    dref = ref.get("derived_upper", {})
    # QC58 / QC59：比率上界 = Train 重算，並與參考值比較
    for cid, c in [("QC58", "price_per_bed"), ("QC59", "price_per_effective_bedroom")]:
        # 重算上界
        up = fit_upper(rt[c], cfg["derived"]["percentile"], cfg["derived"]["interpolation"])
        # 檢查
        qc.check(cid, "5.8", _close(a1.derived_upper_[c], up, tol), a1.derived_upper_[c], up, f"{c} 上界 = Train P99 重算")
        # 參考值
        _ref(qc, cid, "5.8", a1.derived_upper_[c], dref.get(c), f"{c} 上界與參考值一致")
    # QC61：衍生 scaler 參數 = Train 重算
    for v in bundle.variants:
        # 未縮放方案略過
        if not T[v].scale:
            # 下一個
            continue
        # Train 衍生未縮放
        D = S[v]["Train"]["derived_unscaled"]
        # 比對 mean 與 scale
        ok = _close(T[v].derived_scaler_.mean_, D.mean().to_numpy(), tol) and _close(T[v].derived_scaler_.scale_, D.std(ddof=0).to_numpy(), tol)
        # 檢查
        qc.check("QC61", "5.8", ok, list(T[v].derived_scaler_.feature_names_in_), "Train recomputed", "derived_scaler 擬合 3 個衍生數值欄", experiment=v)
    # QC63：中間欄數 125
    for v in bundle.variants:
        # 參考值
        _ref(qc, "QC63", "5.8", len(T[v].intermediate_features_), ref.get("intermediate_columns"), "衍生後中間欄數與參考值一致", experiment=v)

    # ================= 5.9 特徵選擇（QC64–QC72）=================
    for v in bundle.variants:
        # 轉換器
        tf = T[v]
        # QC64：availability_ratio 已排除
        qc.check("QC64", "5.9", AVAILABILITY_RATIO not in tf.selected_features_ and AVAILABILITY_RATIO in tf.excluded_features_,
                 tf.excluded_features_, [AVAILABILITY_RATIO], "正式排除 availability_ratio", experiment=v)  # 說明
        # QC65：Train 變異數篩選無移除欄位（記錄）
        qc.check("QC65", "5.9", not tf.variance_removed_, tf.variance_removed_, "[]", "VarianceThreshold=0 無定值欄", experiment=v, fail_status=WARN)
        # QC66：最終欄數
        qc.check("QC66", "5.9", len(tf.selected_features_) == expected_n, len(tf.selected_features_), expected_n, "最終特徵數（回歸基準）",
                 experiment=v, fail_status=strict)  # 嚴格模式 FAIL
        # QC72：數值 11 / 二元 113
        nn, nb = len(tf.numeric_output_features()), len(tf.binary_output_features())
        # 檢查
        qc.check("QC72", "5.9", (nn, nb) == (11, 113), (nn, nb), (11, 113), "數值 11 欄、二元 113 欄", experiment=v, fail_status=strict)
    # 變異數表
    var = result.tables["variance_summary"]
    # QC67：低頻二元欄（只記錄）
    qc.add("QC67", "5.9", PASS, int(var["rare_binary"].sum()), "recorded", "低頻（<1%）二元候選已記錄，不自動剔除", experiment="A1", dataset="Train")
    # QC68：高相關配對（只記錄）
    qc.add("QC68", "5.9", PASS, len(result.tables["correlation_pairs"]), "recorded", "Pearson |r|≥0.8 配對已記錄，不自動剔除", experiment="A1", dataset="Train")
    # QC69：MI 排名（MI=0 → WARN）
    mi = result.tables["mi_ranking"]
    # MI=0 欄位
    zero = mi.loc[mi["mi_zero"], "feature"].tolist()
    # 檢查
    qc.check("QC69", "5.9", len(mi) == len(a1.selected_features_) and not zero, f"rows={len(mi)}, MI=0: {zero}", "MI>0 for all",
             f"MI（random_state={cfg['selection']['mi_random_state']}、n_neighbors={cfg['selection']['mi_neighbors']}）", experiment="A1",
             dataset="Train", fail_status=WARN)  # 警告
    # QC70：y 與 X 對齊
    for s in SPLITS:
        # 長度與索引一致
        ok = len(y[s]) == len(M["A1"][s]) and y[s].index.equals(M["A1"][s].index)
        # 檢查
        qc.check("QC70", "5.9", ok, len(y[s]), len(M["A1"][s]), "y 與 X 列對齊", dataset=s)
    # QC71：四方案最終欄位一致
    same = all(T[v].selected_features_ == a1.selected_features_ for v in T)
    # 檢查
    qc.check("QC71", "5.9", same, "identical" if same else "different", "identical", "四方案 selected_features 一致")

    # ================= 5.10 最終驗證（QC73–QC86、QC88）=================
    ref_cols = list(M["A1"]["Train"].columns)
    # 逐一方案、split
    for v in bundle.variants:
        # 逐一 split
        for s in SPLITS:
            # 矩陣
            m = M[v][s]
            # QC73：形狀
            qc.check("QC73", "5.10", m.shape == (len(splits[s]), expected_n), m.shape, (len(splits[s]), expected_n), "矩陣形狀", experiment=v, dataset=s, fail_status=strict)
            # QC74：schema 一致（欄名與順序）
            qc.check("QC74", "5.10", list(m.columns) == ref_cols and list(m.columns) == [c["name"] for c in result.feature_schema[v]["columns"]],
                     "same" if list(m.columns) == ref_cols else "different", "same as schema", "16 組矩陣同一 schema", experiment=v, dataset=s)  # 說明
            # 數值陣列
            arr = m.to_numpy(dtype="float64")
            # 缺失數
            n_na = int(np.isnan(arr).sum())
            # 無限值數
            n_inf = int(np.isinf(arr).sum())
            # 重複欄名數
            n_dup = int(m.columns.duplicated().sum())
            # QC75：無缺失、無 Inf、無重名
            qc.check("QC75", "5.10", n_na == 0 and n_inf == 0 and n_dup == 0, f"NaN={n_na}, Inf={n_inf}, dup={n_dup}", "0, 0, 0", "有限值且無重名", experiment=v, dataset=s)
            # QC76：原始 row index 不改
            qc.check("QC76", "5.10", m.index.equals(rows[s].index) and m.index.equals(splits[s].index), "same", "same", "row index 未改變", experiment=v, dataset=s)
            # QC82：排除欄位不在 X
            leaked = [c for c in exclude + [AVAILABILITY_RATIO] if c in m.columns]
            # 檢查
            qc.check("QC82", "5.10", not leaked, leaked, "[]", "X 無識別、目標、availability_ratio", experiment=v, dataset=s)
            # QC83：113 個二元欄僅 0/1
            b = m[T[v].binary_output_features()].to_numpy()
            # 檢查
            qc.check("QC83", "5.10", b.shape[1] == 113 and bool(np.isin(b, [0, 1]).all()), b.shape[1], "113 columns, values {0,1}", "二元欄僅 0/1",
                     experiment=v, dataset=s, fail_status=strict)  # 嚴格模式
    # QC77：y 0/1
    ok = all(set(int(v) for v in y[s].dropna().unique()) == {0, 1} for s in LABELED_SPLITS)
    # 檢查
    qc.check("QC77", "5.10", ok, {s: y[s].value_counts().sort_index().to_dict() for s in LABELED_SPLITS}, "{0,1}", "y 為二元")
    # 參考標籤數
    for s in LABELED_SPLITS:
        # 實際 [0, 1] 數
        actual = [int((y[s] == 0).sum()), int((y[s] == 1).sum())]
        # 參考值
        _ref(qc, "QC77", "5.10", actual, ref.get("labels", {}).get(s), "標籤分布與參考值一致", dataset=s)
    # QC78：評分規則
    n_bad = 0
    # 逐一有標籤 split
    for s in LABELED_SPLITS:
        # 依規則重算
        exp = (splits[s][cfg["rating_column"]] > cfg["rating_threshold"]).astype("int64")
        # 累計不一致
        n_bad += int((y[s].astype("int64").to_numpy() != exp.to_numpy()).sum())
    # 檢查
    qc.check("QC78", "5.10", n_bad == 0, n_bad, 0, f"rating > {cfg['rating_threshold']} ⇔ y = 1")
    # QC79：房源完整性
    all_ids = pd.concat([rows[s]["id"] for s in SPLITS], ignore_index=True)
    # 檢查
    qc.check("QC79", "5.10", all_ids.is_unique and len(all_ids) == ref.get("total_rows", len(all_ids)), f"rows={len(all_ids)}, unique={all_ids.is_unique}",
             f"{ref.get('total_rows')} unique", "房源 id 唯一且完整")  # 說明
    # QC80：Train/Val/Test 房東互斥
    hosts = {s: set(rows[s]["host_id"]) for s in SPLITS}
    # 兩兩重疊
    ov = {f"{a}-{b}": len(hosts[a] & hosts[b]) for i, a in enumerate(LABELED_SPLITS) for b in LABELED_SPLITS[i + 1:]}
    # 檢查
    qc.check("QC80", "5.10", all(v == 0 for v in ov.values()), ov, "all 0", "Train/Validation/Test host_id 互斥")
    # QC81：Predict 標籤未知
    qc.check("QC81", "5.10", bool(rows["Predict"]["rating_label"].isna().all()), int(rows["Predict"]["rating_label"].notna().sum()), 0,
             "Predict rating_label 均未知", dataset="Predict")  # 說明
    # QC84：填補參數 = Train 重算（四方案）
    ok = all(_close(T[v].bedrooms_non_studio_median_, med_ns, tol) and all(_close(T[v].numeric_medians_[c], meds[c], tol) for c in meds) for v in T)
    # 檢查
    qc.check("QC84", "5.10", ok, "matched" if ok else "mismatch", "Train recomputed", "填補參數與 Train 重算一致")
    # QC85：OHE 類別 = Train 重算
    ok = True
    # 逐一方案、類別
    for v in T:
        # 逐一類別
        for c in cfg["categorical_features"]:
            # Train 類別（排序）
            expected = sorted(tr[c].fillna(cfg["imputation"]["category_missing"]).astype("str").unique().tolist())
            # 編碼器類別
            actual = sorted(str(x) for x in T[v].encoders_[c].categories_[0])
            # 累積結果
            ok = ok and expected == actual
    # 檢查
    qc.check("QC85", "5.10", ok, "matched" if ok else "mismatch", "Train categories", "OHE 類別與 Train 一致")
    # QC86：P99 與 scaler 參數 = Train 重算（四方案）
    ok = True
    # 逐一方案
    for v in T:
        # 截尾上界
        ok = ok and all(_close(T[v].cap_upper_[c], recomputed[c], tol) for c in recomputed)
        # 衍生上界
        ok = ok and all(_close(T[v].derived_upper_[c], fit_upper(rt[c], cfg["derived"]["percentile"], cfg["derived"]["interpolation"]), tol) for c in DERIVED_RATIOS)
        # 縮放參數
        if T[v].scale:
            # Train 未縮放數值
            U = S[v]["Train"]["numeric_unscaled"]
            # 比對
            ok = ok and _close(T[v].scaler_.mean_, U.mean().to_numpy(), tol) and _close(T[v].scaler_.scale_, U.std(ddof=0).to_numpy(), tol)
    # 檢查
    qc.check("QC86", "5.10", ok, "matched" if ok else "mismatch", "Train recomputed", "P99 與 scaler 參數與 Train 重算一致")
    # QC88：實驗變因控制（同縮放類型 A/B 只差 log_host）
    for a, b in [("A1", "B1"), ("A2", "B2")]:
        # 各 split 差異欄位聯集
        diff = sorted({c for s in SPLITS for c in M[a][s].columns if not np.array_equal(M[a][s][c].to_numpy(), M[b][s][c].to_numpy())})
        # 檢查
        qc.check("QC88", "5.10", set(diff) <= {log_name(host)}, diff, [log_name(host)], "同縮放類型 A/B 除 log_host 外其餘一致", experiment=f"{a}/{b}")
    # 回傳紀錄
    return qc


# -----------------------------------------------------------------------------
# 三、重現性驗證（QC87）
# -----------------------------------------------------------------------------

def validate_replay(bundle, X, matrices, work_dir):
    """保存 → 重新載入已擬合轉換器，只用 transform 重建 16 組矩陣並逐一比對；回傳 (QCReport, replay_summary)。"""
    # 建立紀錄
    qc = QCReport("replay")
    # 暫存資料夾
    work_dir = Path(work_dir)
    # 建立資料夾
    work_dir.mkdir(parents=True, exist_ok=True)
    # 收集比對結果
    rows = []
    # 逐一方案
    for v in bundle.variants:
        # 暫存檔路徑
        path = work_dir / f"{v}_preprocessor.joblib"
        # 保存轉換器
        joblib.dump(bundle.transformers[v], path)
        # 重新載入（僅載入本次產生的可信本機物件）
        loaded = joblib.load(path)
        # 逐一 split
        for s in SPLITS:
            # 只使用已擬合轉換器 transform
            replay = loaded.transform(X[s])
            # 原始矩陣
            original = matrices[v][s]
            # 比對（欄名、型態、數值完全相同）
            try:
                # 嚴格比對
                pd.testing.assert_frame_equal(original, replay, check_exact=True)
                # 相同
                same = True
            # 不同時記錄
            except AssertionError:
                # 不同
                same = False
            # 最大絕對差
            max_diff = float(np.nanmax(np.abs(original.to_numpy(dtype="float64") - replay.to_numpy(dtype="float64")))) if original.shape == replay.shape else float("inf")
            # 加入比對列
            rows.append({"experiment": v, "dataset": s, "rows": len(replay), "columns": replay.shape[1], "identical": same, "max_abs_diff": max_diff})
            # QC87：重現一致
            qc.check("QC87", "5.10", same, f"max_abs_diff={max_diff}", "identical", "重新載入 artifact 只 transform，結果一致", experiment=v, dataset=s)
    # 回傳紀錄與摘要
    return qc, pd.DataFrame(rows)
