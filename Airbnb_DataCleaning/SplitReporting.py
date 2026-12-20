# -*- coding: utf-8 -*-
# =============================================================================
# SplitReporting.py
# 用途：Step 3 統計報告、split_manifest、設定快照，以及通過 QC 後的正式資料集發布
# 依據：04_Airbnb_Step3_分層群組切分Pipeline流程框架（05 模組介面與輸出規格）
# 發布原則：先寫入暫存資料夾，讀回驗證無誤後才搬移到正式位置，避免新舊檔混用
# =============================================================================

# 匯入 json，用於輸出設定快照
import json
# 匯入 platform，用於記錄執行環境
import platform
# 匯入 shutil，用於刪除暫存資料夾
import shutil
# 匯入 datetime，用於產生批次編號與時間戳記
from datetime import datetime
# 匯入 Path，用於處理輸出路徑
from pathlib import Path

# 匯入 matplotlib，並在匯入 pyplot 前指定不開視窗的 Agg 後端（正式批次不顯示視窗）
import matplotlib
# 設定為非互動式後端，只輸出圖檔
matplotlib.use("Agg")
# 匯入 pyplot，用於繪製方法比較圖
import matplotlib.pyplot as plt
# 匯入 numpy，用於記錄版本與繪圖位置
import numpy as np
# 匯入 pandas，用於整理報表
import pandas as pd
# 匯入 sklearn，用於記錄版本
import sklearn

# 從切分模組匯入集合名稱與欄位契約
from DatasetSplitting import ALL_SPLITS, LABEL_COLUMN, LABELED_SPLITS, OUTPUT_COLUMNS, OUTPUT_DTYPES, PREDICT, SPLIT_COLUMN
# 從清洗模組匯入品質關卡函式
from DataCleaning import require

# 正式資料集檔名（集合名稱 → 檔名）
DATASET_FILES = {"Train": "train.csv", "Validation": "validation.csv", "Test": "test.csv", "Predict": "predict.csv"}
# split_manifest 檔名
MANIFEST_FILE = "split_manifest.csv"
# QC 報告檔名
QC_FILE = "qc_report.csv"
# 報告檔名（報告名稱 → 檔名）
REPORT_FILES = {
    "split_summary": "split_summary.csv",           # 各集合筆數、房東、比例與偏差
    "label_distribution": "label_distribution.csv", # 各集合標籤分布
    "fold_summary": "fold_summary.csv",             # 各 Fold 分配
    "method_comparison": "method_comparison.csv",   # 選用：切分方法比較實驗
}  # 結束 REPORT_FILES 字典
# 設定快照檔名
CONFIG_SNAPSHOT_FILE = "split_config.json"
# 方法比較圖檔名
COMPARISON_PLOT_FILE = "method_comparison.png"


# -----------------------------------------------------------------------------
# 一、讀檔工具
# -----------------------------------------------------------------------------

def read_split_csv(path):
    """讀取已發布的 20 欄資料集 CSV，並依契約還原型態（id、host_id 為 int64，rating_label 為 Int64）。"""
    # 依 20 欄型態契約讀取；空字串視為缺失，其他字串不自動轉為缺失
    return pd.read_csv(path, encoding="utf-8", dtype=OUTPUT_DTYPES, keep_default_na=False, na_values=[""])


# -----------------------------------------------------------------------------
# 二、統計報告
# -----------------------------------------------------------------------------

def build_split_summary(result, config):
    """計算各集合的房源數、房東數、房源比例、標籤分布與偏差。"""
    # 取出四組資料
    ds = result["datasets"]
    # 有標籤總筆數（房源比例基準）
    n_labeled = len(result["labeled"])
    # 全體有標籤的高評分比例（標籤偏差基準）
    overall_high = result["y"].mean()
    # 收集結果列
    rows = []
    # 逐一處理四個集合
    for name in ALL_SPLITS:
        # 此集合的完整資料
        data = ds[name]["data"]
        # 是否為有標籤集合
        is_labeled = name in LABELED_SPLITS
        # 此集合的高評分比例（Predict 不適用）
        high_ratio = ds[name]["y"].mean() if is_labeled else np.nan
        # 加入一列統計
        rows.append({
            "dataset": name,                                                                              # 集合名稱
            "rows": len(data),                                                                            # 房源數
            "hosts": data[config["group_column"]].nunique(),                                              # 房東數
            "folds": ",".join(map(str, config["fold_allocation"][name])) if is_labeled else "",          # 分配的折編號
            "row_ratio_pct": len(data) / n_labeled * 100 if is_labeled else np.nan,                       # 房源比例（%）
            "target_ratio_pct": config["target_ratio"][name] * 100 if is_labeled else np.nan,             # 目標比例（%）
            "ratio_dev_pp": abs(len(data) / n_labeled - config["target_ratio"][name]) * 100 if is_labeled else np.nan,  # 比例偏差
            "low_rating_0": int((ds[name]["y"] == 0).sum()) if is_labeled else pd.NA,                    # 低評分筆數
            "high_rating_1": int((ds[name]["y"] == 1).sum()) if is_labeled else pd.NA,                   # 高評分筆數
            "high_ratio_pct": high_ratio * 100,                                                           # 高評分比例（%）
            "label_dev_pp": abs(high_ratio - overall_high) * 100 if is_labeled else np.nan,               # 標籤比例偏差
        })  # 結束此列
    # 整理為 DataFrame
    summary = pd.DataFrame(rows)
    # 低／高評分欄位使用 nullable 整數，Predict 顯示為空
    summary[["low_rating_0", "high_rating_1"]] = summary[["low_rating_0", "high_rating_1"]].astype("Int64")
    # 回傳統計表
    return summary


def build_label_distribution(result):
    """產生各集合（含全體有標籤與 Predict）的 rating_label 分布。"""
    # 取出四組資料
    ds = result["datasets"]
    # 待統計的資料：全體有標籤 + 四個集合
    sources = {"Labeled(All)": result["labeled"], **{name: ds[name]["data"] for name in ALL_SPLITS}}
    # 收集結果列
    rows = []
    # 逐一統計
    for name, data in sources.items():
        # 計算標籤分布（含缺失），依 0、1、<NA> 排序
        counts = data[LABEL_COLUMN].value_counts(dropna=False).sort_index()
        # 逐一輸出每個標籤值
        for label, count in counts.items():
            # 加入一列
            rows.append({
                "dataset": name,                                         # 集合名稱
                "rating_label": "NA" if pd.isna(label) else int(label),  # 標籤值（缺失以 NA 表示）
                "count": int(count),                                     # 筆數
                "pct": count / len(data) * 100,                          # 集合內占比（%）
            })  # 結束此列
    # 整理為 DataFrame 後回傳
    return pd.DataFrame(rows)


def build_fold_summary(result, config):
    """產生每個 Fold 的房源數、房東數、標籤分布與所屬集合。"""
    # 取出折編號
    fold = result["fold_assignment"]
    # 取出目標
    y = result["y"]
    # 取出群組
    groups = result["groups"]
    # 建立「折編號 → 集合名稱」對照
    fold_to_name = {f: name for name in LABELED_SPLITS for f in config["fold_allocation"][name]}
    # 收集結果列
    rows = []
    # 逐折統計
    for fold_id in range(config["n_splits"]):
        # 此折的布林遮罩
        mask = fold.eq(fold_id)
        # 加入一列
        rows.append({
            "fold_id": fold_id,                              # 折編號
            "dataset_split": fold_to_name[fold_id],          # 所屬集合
            "rows": int(mask.sum()),                         # 房源數
            "hosts": int(groups[mask].nunique()),            # 房東數
            "low_rating_0": int((y[mask] == 0).sum()),       # 低評分筆數
            "high_rating_1": int((y[mask] == 1).sum()),      # 高評分筆數
            "high_ratio_pct": y[mask].mean() * 100,          # 高評分比例（%）
        })  # 結束此列
    # 整理為 DataFrame 後回傳
    return pd.DataFrame(rows)


def build_split_manifest(result, config):
    """建立 split_manifest：id、host_id、fold_id、dataset_split；Predict 的 fold_id 為空。"""
    # 取出四組資料
    ds = result["datasets"]
    # 有標籤部分：id、host_id、fold_id、dataset_split（依原始有標籤順序）
    labeled_part = pd.DataFrame({
        "id": result["labeled"][config["id_column"]],                                # 房源編號
        "host_id": result["labeled"][config["group_column"]],                        # 房東編號
        "fold_id": result["fold_assignment"].astype("Int64"),                        # 折編號（nullable）
        SPLIT_COLUMN: pd.concat([ds[n]["data"][SPLIT_COLUMN] for n in LABELED_SPLITS]).sort_index(),  # 所屬集合
    })  # 結束有標籤部分
    # 無標籤部分：fold_id 為空
    predict_part = pd.DataFrame({
        "id": ds[PREDICT]["data"][config["id_column"]],                              # 房源編號
        "host_id": ds[PREDICT]["data"][config["group_column"]],                      # 房東編號
        "fold_id": pd.Series(pd.NA, index=ds[PREDICT]["data"].index, dtype="Int64"), # 不參與切分
        SPLIT_COLUMN: ds[PREDICT]["data"][SPLIT_COLUMN],                             # Predict
    })  # 結束無標籤部分
    # 上下合併並重設索引
    manifest = pd.concat([labeled_part, predict_part], ignore_index=True)
    # 集合欄位維持字串型態
    manifest[SPLIT_COLUMN] = manifest[SPLIT_COLUMN].astype("str")
    # 回傳 manifest
    return manifest


def build_config_snapshot(result, qc_report, config, batch_id):
    """產生設定快照：設定值、套件版本、資料指紋、批次編號與 QC 摘要。"""
    # 組合快照字典
    return {
        "batch_id": batch_id,                                                     # 批次編號（報告與資料集對應同一批次）
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),               # 建立時間
        "input_fingerprint_sha256": result["input_fingerprint"],                  # 清洗後資料指紋
        "environment": {                                                          # 執行環境
            "python": platform.python_version(),                                  # Python 版本
            "pandas": pd.__version__,                                             # pandas 版本
            "numpy": np.__version__,                                              # numpy 版本
            "scikit-learn": sklearn.__version__,                                  # scikit-learn 版本
            "matplotlib": matplotlib.__version__,                                 # matplotlib 版本
            "platform": platform.platform(),                                      # 作業系統
        },  # 結束環境字典
        "qc": {                                                                   # QC 摘要
            "passed": int(qc_report["passed"].sum()),                             # 通過數
            "total": int(len(qc_report)),                                         # 總項數
            "all_passed": bool(qc_report["passed"].all()),                        # 是否全數通過
        },  # 結束 QC 字典
        "feature_columns": result["feature_columns"],                             # 14 個特徵
        "config": {k: v for k, v in config.items() if not k.startswith("_")},     # 設定值（去除說明鍵）
    }  # 結束快照字典


def build_split_report(result, qc_report, config, method_comparison=None, batch_id=None):
    """彙整所有報告：split_summary、label_distribution、fold_summary、manifest、設定快照（與選用的方法比較）。"""
    # 若未指定批次編號，以目前時間產生
    batch_id = batch_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    # 組合報告字典
    reports = {
        "batch_id": batch_id,                                                       # 批次編號
        "split_summary": build_split_summary(result, config),                       # 集合統計
        "label_distribution": build_label_distribution(result),                     # 標籤分布
        "fold_summary": build_fold_summary(result, config),                         # Fold 統計
        "split_manifest": build_split_manifest(result, config),                     # 切分清單
        "config_snapshot": build_config_snapshot(result, qc_report, config, batch_id),  # 設定快照
    }  # 結束報告字典
    # 若有執行方法比較實驗，一併納入
    if method_comparison is not None:
        # 加入方法比較表
        reports["method_comparison"] = method_comparison
    # 回傳報告字典
    return reports


# -----------------------------------------------------------------------------
# 三、輸出
# -----------------------------------------------------------------------------

def save_qc_report(qc_report, reports_dir, batch_id):
    """輸出 qc_report.csv（成功或失敗均保留，方便回查）。"""
    # 確保報告資料夾存在
    reports_dir = Path(reports_dir)
    # 建立資料夾（含上層）
    reports_dir.mkdir(parents=True, exist_ok=True)
    # 輸出路徑
    path = reports_dir / QC_FILE
    # 加上批次編號欄位後輸出（utf-8-sig 讓 Excel 正確顯示中文）
    qc_report.assign(batch_id=batch_id).to_csv(path, index=False, encoding="utf-8-sig")
    # 回傳輸出路徑
    return path


def plot_method_comparison(method_comparison, config, path):
    """繪製切分方法比較圖（房源比例偏差、標籤比例偏差、房東重疊），輸出 PNG。"""
    # 建立 1 列 3 欄的子圖
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # 方法名稱
    methods = method_comparison["method"].tolist()
    # x 軸位置
    x = np.arange(len(methods))
    # 正式方法以深色表示，其餘為淺色
    colors = ["#2b6cb0" if official else "#a0aec0" for official in method_comparison["is_official"]]
    # 三張子圖的設定：欄位、標題、門檻
    panels = [
        ("max_ratio_dev_pp", "Max split-ratio deviation (pp)", config["split_tolerance_pp"]),  # 房源比例偏差
        ("max_label_dev_pp", "Max label-ratio deviation (pp)", config["label_tolerance_pp"]),  # 標籤比例偏差
        ("host_overlap", "Host overlap across sets", 0),                                       # 房東重疊
    ]  # 結束子圖設定
    # 逐一繪製
    for ax, (col, title, limit) in zip(axes, panels):
        # 繪製長條圖
        ax.bar(x, method_comparison[col], color=colors)
        # 畫出門檻虛線
        ax.axhline(limit, color="#c53030", linestyle="--", linewidth=1, label=f"limit = {limit}")
        # 設定 x 軸刻度
        ax.set_xticks(x)
        # 設定 x 軸標籤
        ax.set_xticklabels(methods, rotation=15)
        # 設定標題
        ax.set_title(title)
        # 顯示圖例
        ax.legend(loc="upper right", fontsize=8)
        # 在每根長條上方標示數值
        for xi, value in zip(x, method_comparison[col]):
            # 加上文字標籤
            ax.annotate(f"{value:.3f}" if col != "host_overlap" else f"{int(value)}", (xi, value),
                        ha="center", va="bottom", fontsize=8)  # 置中、貼齊長條頂端
    # 設定總標題
    fig.suptitle("Step 3 split method comparison (20 folds, 14/3/3 allocation)")
    # 自動調整版面
    fig.tight_layout()
    # 輸出圖檔
    fig.savefig(path, dpi=120)
    # 關閉圖表釋放記憶體
    plt.close(fig)


def export_split_results(result, reports, split_dir, reports_dir, all_passed):
    """只在 all_passed=True 時發布正式 CSV；先寫入暫存資料夾、讀回驗證後再搬移到正式位置。"""
    # QC 未全數通過時不得發布任何正式切分檔案
    require(all_passed, "Step 3 QC 未全數通過，不發布正式切分檔案")
    # 統一轉為 Path
    split_dir, reports_dir = Path(split_dir), Path(reports_dir)
    # 取得批次編號
    batch_id = reports["batch_id"]
    # 暫存根目錄（放在 Split 資料夾的上一層，與正式檔案位於同一磁碟，搬移為原子操作）
    staging = split_dir.parent / f"_staging_step3_{batch_id}"
    # 暫存的資料集資料夾
    staging_split = staging / "Split"
    # 暫存的報告資料夾
    staging_reports = staging / "Reports"
    # 建立暫存資料夾
    staging_split.mkdir(parents=True, exist_ok=True)
    # 建立暫存報告資料夾
    staging_reports.mkdir(parents=True, exist_ok=True)
    # 嘗試寫入、驗證並發布；任何錯誤都會清除暫存，不留下部分檔案
    try:
        # ---- 寫入四份資料集 ----
        for name, filename in DATASET_FILES.items():
            # 依 20 欄契約排序後輸出（UTF-8、不含索引）
            result["datasets"][name]["data"].loc[:, OUTPUT_COLUMNS].to_csv(staging_split / filename, index=False, encoding="utf-8")
        # 寫入 split_manifest
        reports["split_manifest"].to_csv(staging_split / MANIFEST_FILE, index=False, encoding="utf-8")
        # ---- 寫入統計報告 ----
        for key, filename in REPORT_FILES.items():
            # 選用報告（方法比較）可能不存在
            if key in reports:
                # 輸出 CSV（utf-8-sig 讓 Excel 正確顯示）
                reports[key].to_csv(staging_reports / filename, index=False, encoding="utf-8-sig")
        # 有方法比較時，另外輸出比較圖
        if "method_comparison" in reports:
            # 繪製並輸出 PNG
            plot_method_comparison(reports["method_comparison"], reports["config_snapshot"]["config"], staging_reports / COMPARISON_PLOT_FILE)
        # 寫入設定快照 JSON（保留中文、縮排 2）
        (staging_reports / CONFIG_SNAPSHOT_FILE).write_text(
            json.dumps(reports["config_snapshot"], ensure_ascii=False, indent=2), encoding="utf-8")  # UTF-8 輸出
        # ---- 讀回驗證：資料集必須能依契約還原並與記憶體結果一致 ----
        for name, filename in DATASET_FILES.items():
            # 依契約讀回
            reloaded = read_split_csv(staging_split / filename)
            # 與記憶體中的資料逐欄比對（忽略索引）
            pd.testing.assert_frame_equal(reloaded, result["datasets"][name]["data"].loc[:, OUTPUT_COLUMNS].reset_index(drop=True))
        # 讀回 manifest 並還原型態
        manifest = pd.read_csv(staging_split / MANIFEST_FILE, dtype={"id": "int64", "host_id": "int64", "fold_id": "Int64", SPLIT_COLUMN: "str"},
                               keep_default_na=False, na_values=[""])  # 空字串視為缺失
        # manifest 必須與記憶體結果一致
        pd.testing.assert_frame_equal(manifest, reports["split_manifest"])
        # ---- 發布：將暫存檔案搬移到正式位置（覆蓋舊檔）----
        published = []
        # 建立正式資料集資料夾
        split_dir.mkdir(parents=True, exist_ok=True)
        # 建立正式報告資料夾
        reports_dir.mkdir(parents=True, exist_ok=True)
        # 逐一搬移資料集與 manifest
        for file in staging_split.iterdir():
            # 原子替換到正式位置
            file.replace(split_dir / file.name)
            # 記錄已發布檔案
            published.append(split_dir / file.name)
        # 逐一搬移報告
        for file in staging_reports.iterdir():
            # 原子替換到正式位置
            file.replace(reports_dir / file.name)
            # 記錄已發布檔案
            published.append(reports_dir / file.name)
    # 無論成功或失敗都清除暫存資料夾
    finally:
        # 刪除暫存資料夾（若已不存在則忽略）
        shutil.rmtree(staging, ignore_errors=True)
    # 回傳已發布的檔案清單
    return published
