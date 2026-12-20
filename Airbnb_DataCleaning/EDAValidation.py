# -*- coding: utf-8 -*-
# =============================================================================
# EDAValidation.py
# 用途：Step 4 輸入與輸出品質驗證，逐項記錄 PASS / WARN / FAIL
# 依據：05_Airbnb_Step4_EDA_Pipeline流程框架（第 7 節輸入及分析品質檢查、第 8 節驗收標準）
# 原則：FAIL 代表必須停止；WARN 代表統計例外或與參考值不同，只記錄不模擬數值
# =============================================================================

# 匯入 Path，用於檢查檔案路徑
from pathlib import Path

# 匯入 numpy，用於數值比較
import numpy as np
# 匯入 pandas，用於整理報表
import pandas as pd

# 從 EDA 模組匯入預期產出清單與雜湊函式
from ExploratoryDataAnalysis import EXPECTED_FIGURES, EXPECTED_TABLES, STEP_NAMES

# 三種檢查狀態
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


class QCReport:
    """品質檢查紀錄：check_id、step、status、actual、expected、message。"""

    def __init__(self, stage):
        """建立空的檢查紀錄；stage 為 input 或 output。"""
        # 紀錄階段名稱
        self.stage = stage
        # 檢查列清單
        self.rows = []

    def add(self, check_id, step, status, actual, expected, message):
        """新增一筆檢查結果。"""
        # 加入一列（actual、expected 一律轉為字串以利輸出）
        self.rows.append({"check_id": check_id, "stage": self.stage, "step": step, "status": status,
                          "actual": str(actual), "expected": str(expected), "message": message})  # 檢查列

    def check(self, check_id, step, condition, actual, expected, message, fail_status=FAIL):
        """依條件新增檢查：條件成立為 PASS，否則為 fail_status（FAIL 或 WARN）。"""
        # 依條件決定狀態
        self.add(check_id, step, PASS if bool(condition) else fail_status, actual, expected, message)
        # 回傳條件結果，方便呼叫端判斷
        return bool(condition)

    def has_fatal_error(self):
        """是否存在 FAIL。"""
        # 任一列為 FAIL 即為致命錯誤
        return any(r["status"] == FAIL for r in self.rows)

    def to_frame(self):
        """轉為 DataFrame。"""
        # 依固定欄位順序回傳
        return pd.DataFrame(self.rows, columns=["check_id", "stage", "step", "status", "actual", "expected", "message"])

    def counts(self):
        """回傳 PASS / WARN / FAIL 的數量。"""
        # 逐一計數
        return {s: sum(1 for r in self.rows if r["status"] == s) for s in (PASS, WARN, FAIL)}


# -----------------------------------------------------------------------------
# 一、輸入驗證
# -----------------------------------------------------------------------------

def validate_input(df, manifest, cfg, step3_qc=None, train_path=None):
    """檢查 Train、split_manifest、Step 3 QC 與 schema；回傳 QCReport。"""
    # 建立輸入驗證紀錄
    qc = QCReport("input")
    # 常用欄位名稱
    id_col, host_col, split_col, target = cfg["id_column"], cfg["group_column"], cfg["split_column"], cfg["target"]
    # Train 集合名稱
    train_name = cfg["train_split_name"]

    # ---- I01 檔案存在 ----
    # Train 檔案存在
    qc.check("I01", "file", train_path is None or Path(train_path).exists(), train_path, "exists", "Train CSV 存在")

    # ---- I02 Step 3 QC ----
    # 未提供 Step 3 QC 時直接 FAIL
    if step3_qc is None or step3_qc.empty:
        # 記錄失敗
        qc.add("I02", "step3_qc", FAIL, "missing", "qc_report.csv with all PASS", "找不到 Step 3 qc_report.csv")
    # 有 QC 報告時檢查是否全數通過
    else:
        # 未通過的項目
        failed = step3_qc.loc[step3_qc["result"].astype("str") != "PASS", "qc_id"].tolist()
        # 全部通過才 PASS
        qc.check("I02", "step3_qc", not failed, f"{len(step3_qc) - len(failed)}/{len(step3_qc)} PASS; failed={failed}",
                 "all PASS", "Step 3 QC 無重大品質錯誤")  # 檢查說明

    # ---- I03 必要欄位 ----
    # 必要欄位：識別、群組、切分、目標與全部特徵
    required = [id_col, host_col, split_col, target] + cfg["numeric_features"] + cfg["categorical_features"]
    # 缺少的欄位
    missing_cols = [c for c in required if c not in df.columns]
    # 缺欄即 FAIL
    ok_cols = qc.check("I03", "schema", not missing_cols, f"missing={missing_cols}", "all required columns", "必要欄位齊全")
    # 欄位不齊時後續檢查無意義，直接回傳
    if not ok_cols:
        # 回傳紀錄
        return qc

    # ---- I04 識別欄位型態（id、host_id 必須為 int64，不經浮點轉換）----
    # 實際型態
    dtypes = {c: str(df[c].dtype) for c in (id_col, host_col)}
    # 檢查型態
    qc.check("I04", "schema", all(v == "int64" for v in dtypes.values()), dtypes, "int64", "id、host_id 保留整數精度")

    # ---- I05 id 唯一 ----
    # 重複 id 數
    dup = int(df[id_col].duplicated().sum())
    # 檢查唯一性
    qc.check("I05", "schema", dup == 0, f"duplicates={dup}", "0", "id 唯一")

    # ---- I06 dataset_split 全為 Train ----
    # 實際集合分布
    splits = df[split_col].astype("str").value_counts().to_dict()
    # 檢查
    qc.check("I06", "schema", set(splits) == {train_name}, splits, f"{{'{train_name}': n}}", "dataset_split 全為 Train（不讀 Test 選擇策略）")

    # ---- I07 目標標籤 ----
    # 目標缺失數
    n_missing = int(df[target].isna().sum())
    # 目標值集合
    values = sorted(int(v) for v in df[target].dropna().unique())
    # 檢查只有 0/1 且無缺失
    qc.check("I07", "target", n_missing == 0 and values == sorted(cfg["class_labels"]),
             f"values={values}, missing={n_missing}", f"{cfg['class_labels']}, missing=0", "rating_label 僅 0/1 且無缺失")  # 檢查說明

    # ---- I08 數值特徵型態 ----
    # 非數值的數值特徵
    non_numeric = [c for c in cfg["numeric_features"] if not pd.api.types.is_numeric_dtype(df[c])]
    # 檢查
    qc.check("I08", "schema", not non_numeric, f"non_numeric={non_numeric}", "[]", "數值特徵皆為數值型態")

    # ---- I09 筆數 ----
    # 檢查資料非空
    qc.check("I09", "schema", len(df) > 0, len(df), "> 0", "Train 非空")

    # ---- I10 manifest 一致性 ----
    # manifest 中的 Train 部分
    m_train = manifest[manifest[split_col].astype("str") == train_name]
    # id 集合是否一致
    same_ids = set(m_train["id"]) == set(df[id_col])
    # 以 id 對應的 host_id 是否一致
    merged = df[[id_col, host_col]].merge(m_train[["id", "host_id"]], left_on=id_col, right_on="id", how="left", suffixes=("", "_m"))
    # host_id 不一致筆數
    host_mismatch = int((merged[host_col] != merged["host_id_m" if host_col == "host_id" else "host_id"]).sum())
    # 檢查
    qc.check("I10", "manifest", same_ids and host_mismatch == 0 and len(m_train) == len(df),
             f"manifest_train={len(m_train)}, train={len(df)}, same_ids={same_ids}, host_mismatch={host_mismatch}",
             "identical id/host_id", "Train 與 split_manifest 一致")  # 檢查說明

    # ---- I11 切分隔離（只用 manifest 的 id / host_id，不讀 Validation / Test 內容）----
    # 有標籤三集合
    labeled = ["Train", "Validation", "Test"]
    # 各集合 id 集合
    ids = {s: set(manifest.loc[manifest[split_col] == s, "id"]) for s in labeled + ["Predict"]}
    # 各集合 host 集合
    hosts = {s: set(manifest.loc[manifest[split_col] == s, "host_id"]) for s in labeled}
    # 兩兩 id 重疊數
    id_overlap = sum(len(ids[a] & ids[b]) for i, a in enumerate(labeled) for b in labeled[i + 1:])
    # 兩兩 host 重疊數
    host_overlap = sum(len(hosts[a] & hosts[b]) for i, a in enumerate(labeled) for b in labeled[i + 1:])
    # 檢查三集合 id 與 host_id 皆不重疊
    qc.check("I11", "isolation", id_overlap == 0 and host_overlap == 0, f"id_overlap={id_overlap}, host_overlap={host_overlap}",
             "0, 0", "Train / Validation / Test 的 id 與 host_id 不重疊")  # 檢查說明
    # Predict 依 Step 3 定義：id 不與有標籤集合重疊（房東可重疊）
    p_overlap = len(ids["Predict"] & set().union(*(ids[s] for s in labeled)))
    # 檢查
    qc.check("I12", "isolation", p_overlap == 0, f"predict_id_overlap={p_overlap}", "0", "Predict id 不與有標籤集合重疊（依 Step 3 規則）")

    # ---- I13 類別兩類皆存在 ----
    # 各類別筆數
    vc = df[target].value_counts().to_dict()
    # 檢查兩類皆存在
    qc.check("I13", "target", all(vc.get(l, 0) > 0 for l in cfg["class_labels"]), vc, "both classes > 0", "兩個類別皆存在")
    # 回傳輸入驗證紀錄
    return qc


# -----------------------------------------------------------------------------
# 二、輸出驗證
# -----------------------------------------------------------------------------

def _compare_reference(qc, idx, name, actual, ref, tol_rel):
    """與參考值比較：相對誤差在容許範圍內為 PASS，否則 WARN（新資料重跑可能不同）。"""
    # 絕對誤差
    diff = abs(actual - ref)
    # 整數參考值（筆數、類別數）必須完全一致
    if float(ref).is_integer():
        # 完全一致才通過
        ok = diff < 1e-9
    # 小數參考值允許四捨五入誤差（半個末位單位）或相對容許誤差，取較大者
    else:
        # 判斷是否在容許範圍內
        ok = diff <= max(0.5 * 10 ** (-_decimals(ref)) + 1e-12, tol_rel * abs(ref))
    # 記錄結果
    qc.check(f"R{idx:02d}", "reference", ok, round(actual, 6), ref, f"參考值回歸：{name}", fail_status=WARN)


def _decimals(value):
    """回傳數值的小數位數（用於判斷四捨五入容許誤差）。"""
    # 轉為字串
    text = repr(float(value))
    # 計算小數點後位數（整數值為 0）
    return 0 if float(value).is_integer() else len(text.split(".")[1])


def validate_output(result, cfg, df_train=None):
    """檢查 EDA 完整性、資料未被修改、統計例外與參考值回歸；回傳 QCReport。"""
    # 建立輸出驗證紀錄
    qc = QCReport("output")

    # ---- O01 4.1 ～ 4.8 均執行 ----
    # 未完成的步驟
    missing_steps = [s for s in STEP_NAMES if s not in result.steps_completed]
    # 檢查
    qc.check("O01", "4.1-4.8", not missing_steps, f"completed={result.steps_completed}", list(STEP_NAMES), "4.1–4.8 均已執行")

    # ---- O02 預期統計表 ----
    # 逐步檢查
    for step, names in EXPECTED_TABLES.items():
        # 缺少的表
        missing = [n for n in names if n not in result.tables]
        # 空表
        empty = [n for n in names if n in result.tables and result.tables[n].empty]
        # 檢查
        qc.check(f"O02_{step}", step, not missing and not empty, f"missing={missing}, empty={empty}", f"{len(names)} tables", f"{step} 統計表完整且非空")

    # ---- O03 預期圖表 ----
    # 是否輸出圖表
    if cfg.get("save_figures", True):
        # 逐步檢查
        for step, names in EXPECTED_FIGURES.items():
            # 沒有預期圖表的步驟略過
            if not names:
                # 繼續下一步
                continue
            # 缺少的圖
            missing = [n for n in names if n not in result.figures]
            # 檢查
            qc.check(f"O03_{step}", step, not missing, f"missing={missing}", f"{len(names)} figures", f"{step} 圖表完整")
        # 高相關配對圖：有高相關配對時必須產圖；沒有時允許不產圖
        n_high = len(result.metrics.get("high_corr_pairs", []))
        # 實際高相關圖數
        n_fig = sum(1 for k in result.figures if k.startswith("08_high_corr_"))
        # 檢查
        qc.check("O03_4.8_high", "4.8", n_fig == n_high, f"figures={n_fig}", f"high pairs={n_high}", "高相關配對圖與配對數一致（無高相關允許不產圖）")

    # ---- O04 原始 Train 未被修改 ----
    # 分析前後雜湊必須相同
    qc.check("O04", "protection", result.input_hash == result.output_hash, result.output_hash[:16], result.input_hash[:16], "Train DataFrame 分析前後內容雜湊一致")
    # 有提供原始 DataFrame 時，再確認目前內容仍與分析前一致
    if df_train is not None:
        # 匯入雜湊函式
        from ExploratoryDataAnalysis import frame_sha256
        # 目前雜湊
        now = frame_sha256(df_train)
        # 檢查
        qc.check("O05", "protection", now == result.input_hash, now[:16], result.input_hash[:16], "驗證時 Train 內容仍未變更")

    # ---- O06 候選決策 ----
    # 候選表
    cand = result.feature_candidates
    # 預期 14 個原始特徵
    expected = set(cfg["numeric_features"]) | set(cfg["categorical_features"])
    # 實際候選特徵
    actual = set(cand["feature"]) if cand is not None else set()
    # 檢查涵蓋全部特徵
    qc.check("O06", "4.9", actual == expected, f"{len(actual)} features", f"{len(expected)} features", "候選決策涵蓋全部原始特徵")
    # 排除欄位不得出現在候選表
    leaked = sorted(actual & set(cfg["excluded_from_X"]))
    # 檢查
    qc.check("O07", "4.9", not leaked, f"leaked={leaked}", "[]", "id、host_id、rating、rating_status、rating_label、dataset_split 不作為模型輸入")

    # ---- O08 區間比率分母完整 ----
    # 分箱表
    bins = result.tables.get("06_bin_target_rates")
    # 各特徵分箱總筆數
    sums = bins.groupby("feature")["n"].sum() if bins is not None else pd.Series(dtype="int64")
    # 不等於 Train 筆數的特徵
    bad = sums[sums != result.metrics.get("train_rows")].index.tolist()
    # 檢查
    qc.check("O08", "4.6", not bad, f"mismatch={bad}", "sum(n) = train rows", "區間低評分率分母涵蓋全部 Train（含 Missing）")

    # ---- O09 統計表無無限值 ----
    # 含無限值的表
    inf_tables = [n for n, t in result.tables.items() if np.isinf(t.select_dtypes("number").to_numpy(dtype="float64", na_value=np.nan)).any()]
    # 檢查（無限值為統計例外 → WARN）
    qc.check("O09", "all", not inf_tables, f"inf_tables={inf_tables}", "[]", "統計表不含無限值", fail_status=WARN)

    # ---- O10 統計例外（IQR/MAD=0、卡方期望次數、VIF、無高相關）----
    # 逐筆記錄分析警告
    for i, w in enumerate(result.warnings, start=1):
        # 統計例外一律記錄為 WARN
        qc.add(f"W{i:02d}", w["step"], WARN, w["feature"], "-", w["message"])

    # ---- R 參考值回歸（目前資料版本）----
    # 參考值設定
    ref = cfg.get("reference_values", {})
    # 相對容許誤差
    tol = ref.get("tolerance_rel", 0.001)
    # 逐項比較
    for i, (k, v) in enumerate(((k, v) for k, v in ref.items() if not k.startswith("_") and k != "tolerance_rel"), start=1):
        # 指標不存在時記錄 WARN
        if k not in result.metrics:
            # 記錄
            qc.add(f"R{i:02d}", "reference", WARN, "missing", v, f"參考值回歸：{k}（指標不存在）")
            # 繼續下一項
            continue
        # 比較
        _compare_reference(qc, i, k, float(result.metrics[k]), float(v), tol)
    # 回傳輸出驗證紀錄
    return qc
