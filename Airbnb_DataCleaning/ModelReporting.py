# -*- coding: utf-8 -*-
# =============================================================================
# ModelReporting.py
# 用途：Step 6 I/O：Reports/Step6/<run_id>/（Tables、Figures、qc_report、training_config、model_manifest）
#       Artifacts/Step6/<run_id>/（Candidates/<experiment_id>/、Selected/）
#       Processed/Predictions/Step6/<run_id>/predict_results.csv
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架（第 3、12 節輸出契約）
# 原則：只負責 I/O；保存前先通過 ModelValidation；先寫入暫存資料夾再改名發布，以 run_id 隔離
#       每個階段追加 QC 後執行 QC106：重新計算全部產物大小 / SHA256 並刷新、驗證 model_manifest.json
# =============================================================================

# 匯入 hashlib，用於計算折索引指紋
import hashlib
# 匯入 json，用於輸出 metadata、selection 與 manifest
import json
# 匯入 os，用於讀取 CPU 數量
import os
# 匯入 platform，用於記錄執行環境
import platform
# 匯入 shutil，用於刪除暫存資料夾
import shutil
# 匯入 datetime，用於時間戳記
from datetime import datetime
# 匯入 Path，用於處理路徑
from pathlib import Path

# 匯入 joblib，用於保存模型
import joblib
# 匯入 lightgbm，用於記錄版本
import lightgbm
# 匯入 matplotlib，並使用非互動後端
import matplotlib
# 設定 Agg 後端（不開視窗）
matplotlib.use("Agg")
# 匯入 pyplot，用於繪圖
import matplotlib.pyplot as plt
# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於輸出 CSV
import pandas as pd
# 匯入 scipy，用於記錄版本
import scipy
# 匯入 seaborn，用於熱圖
import seaborn as sns
# 匯入 sklearn，用於記錄版本
import sklearn
# 匯入 xgboost，用於記錄版本
import xgboost
# 匯入 ROC 與 PR 曲線計算
from sklearn.metrics import precision_recall_curve, roc_curve

# 從 Step 5 模組匯入檔案雜湊
from FeatureEngineering import file_sha256
# 從 Step 5 報表模組匯入 CSV / JSON 輸出工具（含讀回驗證）
from FeatureReporting import _write_csv, _write_json
# 從評估模組匯入工具
from ModelEvaluation import LOW, calibration_points, confusion
# 從推論模組匯入檔名常數
from ModelPrediction import BUNDLE_FILE, SELECTION_FILE
# 從訓練模組匯入設定雜湊與模型名稱
from ModelTraining import MODEL_LABELS, config_hash

# 套用與 Step 4、5 相同的圖表主題
sns.set_theme(style="whitegrid", font_scale=0.9)
# 關閉開啟過多圖表的警告
plt.rcParams["figure.max_open_warning"] = 0

# QC 報告檔名
QC_FILE = "qc_report.csv"
# 設定快照檔名
CONFIG_FILE = "training_config.json"
# 清冊檔名
MANIFEST_FILE = "model_manifest.json"
# 預測輸出檔名
PREDICT_FILE = "predict_results.csv"
# 需記錄雜湊的程式檔
CODE_FILES = ["main.py", "ModelTraining.py", "ModelEvaluation.py", "ModelTuning.py", "ModelCalibration.py",
              "ModelPrediction.py", "ModelValidation.py", "ModelReporting.py", "FeatureTransformers.py"]  # 程式清單


# -----------------------------------------------------------------------------
# 一、共用工具
# -----------------------------------------------------------------------------

def versions(cfg=None):
    """Python、套件、CPU、thread 數與 random_state（manifest 使用）。"""
    # 版本字典
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,           # 基礎套件
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__,   # 機器學習套件
            "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,                               # 樹模型套件
            "matplotlib": matplotlib.__version__, "seaborn": sns.__version__,                               # 繪圖套件
            "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),  # 系統與 CPU
            "device": (cfg or {}).get("device", "cpu"), "n_jobs": (cfg or {}).get("n_jobs"),                 # 裝置與 thread 數
            "random_state": (cfg or {}).get("random_state")}                                                # 隨機種子


def overall_status(qc_frame):
    """有 FAIL 為 FAIL，有 WARN 為 PASS_WITH_WARNINGS，否則 PASS。"""
    # 狀態集合
    statuses = set(qc_frame["status"])
    # 依嚴重度回傳
    return "FAIL" if "FAIL" in statuses else "PASS_WITH_WARNINGS" if "WARN" in statuses else "PASS"


def write_qc_only(qc_frame, report_dir, run_id):
    """QC FAIL 時只輸出失敗紀錄（不發布模型與報表）；回傳路徑。"""
    # 轉為 Path
    report_dir = Path(report_dir)
    # 建立資料夾
    report_dir.mkdir(parents=True, exist_ok=True)
    # 輸出路徑（加上 run_id）
    path = report_dir / f"qc_report_FAILED_{run_id}.csv"
    # 輸出
    qc_frame.assign(run_id=run_id).to_csv(path, index=False, encoding="utf-8-sig")
    # 回傳路徑
    return path


def _save_fig(fig, path, dpi):
    """保存 PNG 並關閉圖表。"""
    # 確保資料夾存在
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 輸出
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    # 關閉釋放記憶體
    plt.close(fig)
    # 回傳路徑
    return Path(path)


def _jsonable(obj):
    """把 numpy 型態轉為 JSON 可序列化型態。"""
    # numpy 整數
    if isinstance(obj, np.integer):
        # 轉 int
        return int(obj)
    # numpy 浮點
    if isinstance(obj, np.floating):
        # 轉 float
        return float(obj)
    # 其他維持原狀
    return obj


# -----------------------------------------------------------------------------
# 二、報表表格
# -----------------------------------------------------------------------------

def build_train_tables(out):
    """train 模式的全部表格（07 文件第 12 節）。"""
    # 候選結果
    results = out["results"]
    # 收集表格
    tables = {}
    # 三種 Dummy 指標
    tables["baseline_metrics"] = out["baseline"]
    # 八組初始模型
    tables["initial_metrics"] = pd.DataFrame([r.metrics["initial"] for r in results])
    # 每折訓練 / 驗證筆數、房東交集、權重與評分
    fold_rows = []
    # 逐一候選
    for r in results:
        # 該方案折資料
        entries = out["fold_cache"][r.variant]
        # 逐一折
        for fm, e in zip(r.fold_metrics, entries):
            # 房東陣列
            groups = out["train_groups"]
            # 加入列
            fold_rows.append({"experiment_id": r.experiment_id, "variant": r.variant, "model_name": MODEL_LABELS[r.model_name],
                              "weight_strategy": r.weight_strategy, "hosts_fit": int(len(set(groups[e["fit_idx"]]))),
                              "hosts_val": int(len(set(groups[e["val_idx"]]))),
                              "host_overlap": int(len(set(groups[e["fit_idx"]]) & set(groups[e["val_idx"]]))),
                              "fit_low": int((e["y_fit"] == 0).sum()), "fit_high": int((e["y_fit"] == 1).sum()), **fm})  # 折指標
    # 每折明細表
    tables["cv_fold_metrics"] = pd.DataFrame(fold_rows)
    # 調參試驗
    tables["tuning_results"] = pd.concat([r.trials for r in results], ignore_index=True)
    # 校準比較
    tables["calibration_metrics"] = pd.concat([r.calibration["table"] for r in results], ignore_index=True)
    # 校準分箱
    tables["calibration_bins"] = pd.concat([r.calibration["bins"] for r in results], ignore_index=True)
    # 閾值掃描
    tables["threshold_sweep"] = pd.concat([r.sweep for r in results], ignore_index=True)
    # Validation 指標（0.5 與最佳 t）
    tables["validation_metrics"] = pd.DataFrame([r.metrics[k] | {"threshold_rule": k} for r in results for k in ("tuned_default", "tuned_best")])
    # 模型比較與選模
    tables["model_comparison"] = out["comparison"]
    # 回傳
    return tables


# -----------------------------------------------------------------------------
# 三、圖表
# -----------------------------------------------------------------------------

def build_train_figures(out, y_val, cfg):
    """ROC、PR、校準曲線、機率直方圖、閾值曲線、混淆矩陣與模型比較長條圖。"""
    # 收集圖表
    figs = {}
    # 候選結果
    results = out["results"]
    # 低分事件
    y_low = (np.asarray(y_val) == LOW).astype(int)
    # 選定候選
    best = out["best"]
    # 色盤（8 組）
    colors = sns.color_palette("tab10", len(results))
    # ---- 01 ROC ----
    fig, ax = plt.subplots(figsize=(7, 6))
    # 逐一候選
    for r, c in zip(results, colors):
        # ROC 曲線
        fpr, tpr, _ = roc_curve(y_low, r.validation_predictions["chosen"])
        # 繪線
        ax.plot(fpr, tpr, color=c, lw=2.2 if r is best else 1.2, label=f"{r.experiment_id} AUC={r.metrics['tuned_best']['roc_auc_low']:.3f}")
    # 隨機基準線
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Dummy (AUC=0.5)")
    # 座標軸標題
    ax.set(xlabel="False positive rate (high predicted as low)", ylabel="True positive rate (low recall)", title="Validation ROC (event = low rating)")
    # 圖例
    ax.legend(fontsize=7, loc="lower right")
    # 保存
    figs["01_roc_validation"] = fig
    # ---- 02 PR ----
    fig, ax = plt.subplots(figsize=(7, 6))
    # 逐一候選
    for r, c in zip(results, colors):
        # PR 曲線
        prec, rec, _ = precision_recall_curve(y_low, r.validation_predictions["chosen"])
        # 繪線
        ax.plot(rec, prec, color=c, lw=2.2 if r is best else 1.2, label=f"{r.experiment_id} AP={r.metrics['tuned_best']['ap_low']:.3f}")
    # 盛行率基準
    ax.axhline(y_low.mean(), color="k", ls="--", lw=1, label=f"Prevalence={y_low.mean():.3f}")
    # 座標軸標題
    ax.set(xlabel="Recall (low)", ylabel="Precision (low)", title="Validation Precision-Recall (event = low rating)")
    # 圖例
    ax.legend(fontsize=7, loc="upper right")
    # 保存
    figs["02_pr_validation"] = fig
    # ---- 03 校準曲線（raw / 選定）----
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    # 兩種機率
    for ax, key, title in [(axes[0], "raw", "Raw probability"), (axes[1], "chosen", "Selected probability (raw / sigmoid)")]:
        # 逐一候選
        for r, c in zip(results, colors):
            # 分箱點
            px, py = calibration_points(y_val, r.validation_predictions[key], cfg["calibration"]["n_bins"])
            # 標籤
            lab = r.experiment_id + ("" if key == "raw" else f" [{r.calibration['method']}]")
            # 繪線
            ax.plot(px, py, marker="o", ms=3, color=c, lw=1.2, label=lab)
        # 完美校準線
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        # 座標軸標題
        ax.set(xlabel="Mean predicted P(low)", ylabel="Observed low rate", title=f"Validation calibration – {title}")
        # 圖例
        ax.legend(fontsize=7)
    # 保存
    figs["03_calibration_validation"] = fig
    # ---- 04 選定模型機率直方圖 ----
    fig, ax = plt.subplots(figsize=(7, 5))
    # 選定機率
    p = best.validation_predictions["chosen"]
    # 實際低分
    ax.hist(p[y_low == 1], bins=40, alpha=0.6, density=True, label="actual low (0)", color="#d62728")
    # 實際高分
    ax.hist(p[y_low == 0], bins=40, alpha=0.6, density=True, label="actual high (1)", color="#1f77b4")
    # 閾值線
    ax.axvline(best.threshold, color="k", ls="--", label=f"threshold_low={best.threshold:.2f}")
    # 座標軸標題
    ax.set(xlabel="P(low)", ylabel="Density", title=f"{best.experiment_id} Validation probability histogram")
    # 圖例
    ax.legend(fontsize=8)
    # 保存
    figs["04_probability_hist_selected"] = fig
    # ---- 05 閾值曲線 ----
    fig, ax = plt.subplots(figsize=(8, 5))
    # 掃描表
    s = best.sweep
    # 逐一指標
    for col in ["macro_f1", "balanced_accuracy", "recall_low", "precision_low", "accuracy"]:
        # 繪線
        ax.plot(s["threshold_low"], s[col], label=col)
    # 選定閾值
    ax.axvline(best.threshold, color="k", ls="--", lw=1, label=f"selected t={best.threshold:.2f}")
    # 預設閾值
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="t=0.50")
    # 座標軸標題
    ax.set(xlabel="threshold_low (predict low if P(low) ≥ t)", ylabel="Score", title=f"{best.experiment_id} Validation threshold sweep")
    # 圖例
    ax.legend(fontsize=8)
    # 保存
    figs["05_threshold_curve_selected"] = fig
    # ---- 06 混淆矩陣（0.5 與最佳 t）----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # 兩個閾值
    for ax, t in zip(axes, [0.5, best.threshold]):
        # 混淆矩陣
        cm = confusion(y_val, best.validation_predictions["chosen"], t)
        # 熱圖
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["pred low 0", "pred high 1"], yticklabels=["actual low 0", "actual high 1"])
        # 標題
        ax.set_title(f"{best.experiment_id} Validation t={t:.2f}")
    # 保存
    figs["06_confusion_selected"] = fig
    # ---- 07 模型比較長條圖 ----
    comp = out["comparison"].sort_values("experiment_id")
    # 畫布
    fig, ax = plt.subplots(figsize=(11, 5))
    # x 位置
    x = np.arange(len(comp))
    # 長條寬度
    w = 0.27
    # 初始
    ax.bar(x - w, comp["initial_macro_f1"], w, label="initial (t=0.5)")
    # 調參後 0.5
    ax.bar(x, comp["tuned_macro_f1_at_0.5"], w, label="tuned (t=0.5)")
    # 調參後最佳 t
    bars = ax.bar(x + w, comp["macro_f1"], w, label="tuned (best t)")
    # 數值標籤
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in comp["macro_f1"]], padding=2, fontsize=7)
    # 最佳 Dummy
    dummy = out["baseline"].query("dataset == 'Validation'")["macro_f1"].max()
    # 基準線
    ax.axhline(dummy, color="k", ls="--", lw=1, label=f"best Dummy={dummy:.3f}")
    # x 標籤
    ax.set_xticks(x, comp["experiment_id"], rotation=30, ha="right")
    # 座標軸標題
    ax.set(ylabel="Validation Macro F1", title="Model comparison (A1 × XGBoost/LightGBM × none/balanced)")
    # 圖例放在下方中央，避免遮住數值標籤
    ax.legend(fontsize=8, loc="lower center", ncol=4, framealpha=0.95)
    # 保存
    figs["07_model_comparison"] = fig
    # 回傳
    return figs


def build_test_figures(bundle, y_test, p_test):
    """Test：混淆矩陣、ROC、PR（選定模型）。"""
    # 收集圖表
    figs = {}
    # 低分事件
    y_low = (np.asarray(y_test) == LOW).astype(int)
    # 畫布
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    # 混淆矩陣
    cm = confusion(y_test, p_test, bundle.threshold_low)
    # 熱圖
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[0], xticklabels=["pred low 0", "pred high 1"], yticklabels=["actual low 0", "actual high 1"])
    # 標題
    axes[0].set_title(f"{bundle.experiment_id} Test t={bundle.threshold_low:.2f}")
    # ROC
    fpr, tpr, _ = roc_curve(y_low, p_test)
    # 繪線
    axes[1].plot(fpr, tpr, lw=2, label=bundle.experiment_id)
    # 對角線
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    # 座標軸
    axes[1].set(xlabel="FPR", ylabel="TPR (low recall)", title="Test ROC (event = low)")
    # PR
    prec, rec, _ = precision_recall_curve(y_low, p_test)
    # 繪線
    axes[2].plot(rec, prec, lw=2, label=bundle.experiment_id)
    # 盛行率
    axes[2].axhline(y_low.mean(), color="k", ls="--", lw=1, label=f"Prevalence={y_low.mean():.3f}")
    # 座標軸
    axes[2].set(xlabel="Recall (low)", ylabel="Precision (low)", title="Test Precision-Recall")
    # 圖例
    axes[2].legend(fontsize=8)
    # 保存
    figs["08_test_selected"] = fig
    # 回傳
    return figs


# -----------------------------------------------------------------------------
# 四、artifact
# -----------------------------------------------------------------------------

def staging_dir(project_root, cfg, run_id):
    """Step 6 暫存根目錄（與 Datas 同磁碟，改名即可完成發布）。"""
    # 暫存路徑
    return Path(project_root) / Path(cfg["report_dir"]).parts[0] / f"_staging_step6_{run_id}"


def save_candidates(results, cand_dir, run_id, cfg):
    """每個候選保存 model.joblib、calibrator.joblib（sigmoid 才有）、schema.json、metadata.json；回傳檔案清單。"""
    # 收集檔案
    paths = []
    # 逐一候選
    for r in results:
        # 候選資料夾
        d = Path(cand_dir) / r.experiment_id
        # 建立資料夾
        d.mkdir(parents=True, exist_ok=True)
        # 模型
        joblib.dump(r.artifact["model"], d / "model.joblib")
        # 加入清單
        paths.append(d / "model.joblib")
        # 校準器（raw 則無）
        if r.artifact["calibrator"] is not None:
            # 保存
            joblib.dump(r.artifact["calibrator"], d / "calibrator.joblib")
            # 加入清單
            paths.append(d / "calibrator.joblib")
        # schema（Step 5 schema 加上 run_id）
        _write_json({**r.schema, "step6_run_id": run_id}, d / "schema.json")
        # metadata
        meta = {**r.spec(), "run_id": run_id, "params": r.params, "calibration": r.calibration["method"],
                "calibration_params": r.calibration["params"], "threshold_low": r.threshold, "runtime": r.runtime,
                "metrics": {k: {kk: _jsonable(vv) for kk, vv in v.items()} for k, v in r.metrics.items()},
                "warnings": r.warnings, "random_state": cfg["random_state"]}  # 中繼資料
        # 寫入
        _write_json(meta, d / "metadata.json")
        # 加入清單
        paths += [d / "schema.json", d / "metadata.json"]
    # 回傳
    return paths


def save_bundle(bundle, selected_dir, selection_info):
    """保存 Selected/model_bundle.joblib、schema.json、selection.json（含指紋與鎖定時間）；回傳 (路徑清單, sha256)。"""
    # 轉為 Path
    d = Path(selected_dir)
    # 建立資料夾
    d.mkdir(parents=True, exist_ok=True)
    # 組合路徑
    bp = d / BUNDLE_FILE
    # 保存組合
    joblib.dump(bundle, bp)
    # 指紋
    sha = file_sha256(bp)
    # schema
    _write_json(bundle.schema, d / "schema.json")
    # 選模紀錄
    selection = {**selection_info, "experiment_id": bundle.experiment_id, "variant": bundle.variant, "model_name": bundle.model_name,
                 "weight_strategy": bundle.weight_strategy, "calibration": bundle.calibration_method, "is_raw": bundle.is_raw,
                 "threshold_low": bundle.threshold_low, "class_mapping": bundle.class_mapping, "params": bundle.params,
                 "schema_hash": bundle.schema["schema_hash"], "run_id": bundle.run_id, "bundle_sha256": sha,
                 "locked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "test_read_during_train": False}  # 鎖定內容
    # 寫入
    _write_json(selection, d / SELECTION_FILE)
    # 回傳
    return [bp, d / "schema.json", d / SELECTION_FILE], sha


# -----------------------------------------------------------------------------
# 五、發布（train）
# -----------------------------------------------------------------------------

def _outputs(root, folders):
    """列出資料夾內所有檔案的相對路徑、大小與雜湊。"""
    # 收集
    out = []
    # 逐一資料夾
    for staged, final in folders:
        # 逐一檔案
        for f in sorted(p for p in Path(staged).rglob("*") if p.is_file()):
            # 加入
            out.append({"path": (Path(final) / f.relative_to(staged)).relative_to(root).as_posix(), "bytes": f.stat().st_size, "sha256": file_sha256(f)})
    # 回傳
    return out


def export_reports(out, y_val, qc_frame, cfg, report_stage, model_stage, run_id):
    """輸出 Tables、Figures、qc_report、training_config 與候選 artifact；回傳檔案清單。"""
    # 收集檔案
    paths = []
    # 表格
    for name, table in build_train_tables(out).items():
        # 輸出路徑
        p = Path(report_stage) / "Tables" / f"{name}.csv"
        # 輸出
        _write_csv(table, p)
        # 加入清單
        paths.append(p)
    # 圖表
    for name, fig in build_train_figures(out, y_val, cfg).items():
        # 保存
        paths.append(_save_fig(fig, Path(report_stage) / "Figures" / f"{name}.png", cfg.get("figure_dpi", 150)))
    # QC 報告
    _write_csv(qc_frame.assign(run_id=run_id), Path(report_stage) / QC_FILE)
    # 加入清單
    paths.append(Path(report_stage) / QC_FILE)
    # 設定快照
    _write_json(cfg, Path(report_stage) / CONFIG_FILE)
    # 加入清單
    paths.append(Path(report_stage) / CONFIG_FILE)
    # 候選 artifact
    paths += save_candidates(out["results"], Path(model_stage) / "Candidates", run_id, cfg)
    # 回傳
    return paths


def write_manifest(path, content):
    """寫入 model_manifest.json。"""
    # 寫入並讀回驗證
    _write_json(content, path)
    # 回傳路徑
    return Path(path)


def build_manifest(out, inputs, qc_frame, cfg, context, outputs, run_id):
    """model_manifest.json 內容：版本、指紋、fold indices hash、參數、QC 摘要、產物清單。"""
    # 專案根目錄
    root = Path(context["project_root"])
    # fold indices 雜湊
    fold_hash = hashlib.sha256(b"".join(np.concatenate([f, np.array([-1]), v, np.array([-2])]).astype("int64").tobytes()
                                                       for f, v in out["folds"])).hexdigest()  # 折索引指紋
    # 清冊
    return {
        "run_id": run_id,                                                                         # 執行編號
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),                                # 建立時間
        "step": "Step 6 Model Training",                                                          # 步驟
        "mode": "train",                                                                          # 模式
        "overall_status": overall_status(qc_frame),                                               # 整體狀態
        "qc_counts": qc_frame["status"].value_counts().to_dict(),                                 # QC 統計
        "versions": versions(cfg),                                                                # 版本與環境
        "code_sha256": {f: file_sha256(root / f) for f in CODE_FILES if (root / f).exists()},     # 程式雜湊
        "config_hash": config_hash(cfg),                                                          # 設定雜湊
        "inputs": inputs["fingerprints"],                                                         # 輸入指紋
        "fold_indices_sha256": fold_hash,                                                         # 折索引指紋
        "selected": {"experiment_id": out["bundle"].experiment_id, "calibration": out["bundle"].calibration_method,
                     "threshold_low": out["bundle"].threshold_low, "params": out["bundle"].params,
                     "bundle_sha256": context.get("bundle_sha256")},                              # 選定模型
        "candidates": {r.experiment_id: {"params": r.params, "calibration": r.calibration["method"], "threshold_low": r.threshold,
                                         "validation_macro_f1": r.metrics["tuned_best"]["macro_f1"],
                                         "validation_brier": r.metrics["tuned_best"]["brier_low"], "runtime": r.runtime}
                       for r in out["results"]},                                                  # 候選摘要
        "warnings": [w for r in out["results"] for w in r.warnings],                              # 警告
        "variants": cfg["variants"],                                                              # 本次唯一特徵方案（A1）
        "tuning": cfg["tuning"],                                                                  # 調參設定（AP low、20 候選、anchor）
        "historical_reference": {"run_id": cfg.get("previous_best", {}).get("source_run_id"),
                                 "note": "歷史批次僅作開發參考與 anchor 來源，不視為本次新結果"},  # 歷史參考
        "test_reuse": cfg.get("test_reuse"),                                                      # Test 重用註記
        "test": None,                                                                             # Test 尚未評估
        "predict": None,                                                                          # Predict 尚未輸出
        "outputs": outputs,                                                                       # 產物清單
    }  # 結束清冊


def publish_train(project_root, cfg, run_id, stage, out, inputs, y_val, qc_frame, bundle_sha):
    """寫入報表與候選後建立 manifest，再把暫存資料夾改名為正式 <run_id> 資料夾；回傳 (報表資料夾, 模型資料夾, 檔案數)。"""
    # 專案根目錄
    root = Path(project_root)
    # 暫存子資料夾
    report_stage, model_stage = Path(stage) / "reports", Path(stage) / "models"
    # 正式資料夾
    report_final, model_final = root / cfg["report_dir"] / run_id, root / cfg["model_dir"] / run_id
    # 嘗試發布
    try:
        # 輸出報表與候選
        export_reports(out, y_val, qc_frame, cfg, report_stage, model_stage, run_id)
        # 產物清單
        outputs = _outputs(root, [(report_stage, report_final), (model_stage, model_final)])
        # 清冊
        manifest = build_manifest(out, inputs, qc_frame, cfg, {"project_root": str(root), "bundle_sha256": bundle_sha}, outputs, run_id)
        # 寫入清冊
        write_manifest(report_stage / MANIFEST_FILE, manifest)
        # 正式資料夾不可已存在（run_id 隔離，不覆蓋其他實驗）
        if report_final.exists() or model_final.exists():
            # 拋出錯誤
            raise ValueError(f"[ModelReporting FAIL] run_id 已存在：{run_id}")
        # 建立上層資料夾
        report_final.parent.mkdir(parents=True, exist_ok=True)
        # 建立上層資料夾
        model_final.parent.mkdir(parents=True, exist_ok=True)
        # 改名發布報表
        report_stage.rename(report_final)
        # 改名發布模型
        model_stage.rename(model_final)
        # 刪除空暫存根目錄
        shutil.rmtree(stage, ignore_errors=True)
    # 任何錯誤都清除暫存
    except Exception:
        # 刪除暫存
        shutil.rmtree(stage, ignore_errors=True)
        # 重新拋出
        raise
    # QC106：發布後刷新並驗證全部產物大小與雜湊
    n_verified = finalize_manifest(root, cfg, run_id, "train")
    # 回傳（含 manifest 本身）
    return report_final, model_final, n_verified + 1


# -----------------------------------------------------------------------------
# 六、Test 與 Predict 輸出（附加到同一 run_id）
# -----------------------------------------------------------------------------

def _append_qc(report_dir, qc_frame, run_id):
    """把新階段 QC 附加到 qc_report.csv；回傳合併後 DataFrame。"""
    # 路徑
    p = Path(report_dir) / QC_FILE
    # 既有 QC
    old = pd.read_csv(p, encoding="utf-8-sig", dtype="str", keep_default_na=False) if p.exists() else pd.DataFrame()
    # 移除同階段舊紀錄（重跑時覆寫）
    if len(old):
        # 只保留其他階段
        old = old[~old["stage"].isin(qc_frame["stage"].unique())]
    # 合併
    merged = pd.concat([old, qc_frame.assign(run_id=run_id).astype(str)], ignore_index=True)
    # 輸出
    _write_csv(merged, p)
    # 回傳
    return merged


def run_dirs(project_root, cfg, run_id):
    """同一 run_id 的三個正式資料夾（報表、模型、預測），只回傳已存在者。"""
    # 根目錄
    root = Path(project_root)
    # 三個資料夾
    dirs = [root / cfg["report_dir"] / run_id, root / cfg["model_dir"] / run_id, root / cfg["prediction_dir"] / run_id]
    # 只保留存在的
    return [d for d in dirs if d.exists()]


def collect_outputs(project_root, cfg, run_id):
    """重新計算同一 run_id 全部產物（不含 model_manifest.json 本身）的大小與 SHA-256。"""
    # 根目錄
    root = Path(project_root)
    # 收集
    out = []
    # 逐一資料夾
    for d in run_dirs(root, cfg, run_id):
        # 逐一檔案（排序確保穩定）
        for f in sorted(p for p in d.rglob("*") if p.is_file() and p.name != MANIFEST_FILE):
            # 加入
            out.append({"path": f.relative_to(root).as_posix(), "bytes": f.stat().st_size, "sha256": file_sha256(f)})
    # 回傳
    return out


def verify_manifest(project_root, manifest_path):
    """比對 manifest 的 outputs 與實際檔案大小 / 雜湊；回傳不一致清單。"""
    # 根目錄
    root = Path(project_root)
    # 讀取 manifest
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    # 收集不一致
    bad = []
    # 逐一產物
    for o in manifest.get("outputs", []):
        # 實際路徑
        p = root / o["path"]
        # 不存在或大小 / 雜湊不同
        if not p.exists() or p.stat().st_size != o["bytes"] or file_sha256(p) != o["sha256"]:
            # 記錄
            bad.append(o["path"])
    # 回傳
    return bad


def finalize_manifest(project_root, cfg, run_id, label):
    """QC106：刷新 manifest → 驗證 → 追加 QC106 → 再刷新 → 最終驗證（不一致即停止）；回傳驗證檔案數。"""
    # 報表資料夾
    report_dir = Path(project_root) / cfg["report_dir"] / run_id
    # manifest 路徑
    mp = report_dir / MANIFEST_FILE
    # 第一次刷新與驗證
    bad = _refresh_manifest(project_root, cfg, run_id, mp)
    # QC106 紀錄
    qc = pd.DataFrame([{"check_id": "QC106", "stage": f"integrity_{label}", "step": "6.QC", "experiment": "ALL", "dataset": "ALL",
                        "status": "PASS" if not bad else "FAIL", "actual": f"不一致 {len(bad)} 個", "expected": "0",
                        "message": f"{label} 階段寫入 QC 後重新計算全部產物大小與 SHA256，manifest 與實際檔案一致"}])  # QC106 列
    # 追加到 qc_report（會改變 qc_report 的雜湊）
    _append_qc(report_dir, qc, run_id)
    # 再次刷新（納入最新 qc_report 大小與雜湊）
    bad_final = _refresh_manifest(project_root, cfg, run_id, mp)
    # 任何不一致即停止
    if bad or bad_final:
        # 拋出錯誤
        raise ValueError(f"[ModelReporting FAIL] QC106 manifest 與實際檔案不一致：{(bad or bad_final)[:5]}")
    # 回傳驗證檔案數
    return len(json.loads(mp.read_text(encoding="utf-8"))["outputs"])


def _refresh_manifest(project_root, cfg, run_id, mp):
    """以實際檔案重建 outputs、QC 統計與整體狀態後寫回，並回傳驗證不一致清單。"""
    # 讀取 manifest
    manifest = json.loads(Path(mp).read_text(encoding="utf-8"))
    # 讀取 QC
    qc_all = pd.read_csv(Path(mp).parent / QC_FILE, encoding="utf-8-sig", dtype="str", keep_default_na=False)
    # 更新 QC 統計
    manifest["qc_counts"] = qc_all["status"].value_counts().to_dict()
    # 更新整體狀態
    manifest["overall_status"] = overall_status(qc_all)
    # 重新計算產物清單
    manifest["outputs"] = collect_outputs(project_root, cfg, run_id)
    # 記錄刷新時間
    manifest["outputs_refreshed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 寫回
    write_manifest(mp, manifest)
    # 驗證
    return verify_manifest(project_root, mp)


def _update_manifest(report_dir, key, content, qc_all):
    """更新 model_manifest.json 的指定區段與 QC 統計。"""
    # 路徑
    p = Path(report_dir) / MANIFEST_FILE
    # 讀取
    manifest = json.loads(p.read_text(encoding="utf-8"))
    # 更新區段
    manifest[key] = content
    # 更新 QC 統計
    manifest["qc_counts"] = qc_all["status"].value_counts().to_dict()
    # 更新整體狀態
    manifest["overall_status"] = overall_status(qc_all)
    # 寫回
    write_manifest(p, manifest)
    # 回傳
    return p


def export_test(project_root, report_dir, run_id, test_table, figs, qc_frame, cfg, summary):
    """輸出 Tables/test_metrics.csv、Figures/08_test_selected.png、附加 QC、更新 manifest 並執行 QC106；回傳檔案清單。"""
    # 轉為 Path
    report_dir = Path(report_dir)
    # 表格路徑
    tp = report_dir / "Tables" / "test_metrics.csv"
    # 輸出
    _write_csv(test_table, tp)
    # 收集
    paths = [tp]
    # 圖表
    for name, fig in figs.items():
        # 保存
        paths.append(_save_fig(fig, report_dir / "Figures" / f"{name}.png", cfg.get("figure_dpi", 150)))
    # 附加 QC
    qc_all = _append_qc(report_dir, qc_frame, run_id)
    # 更新 manifest
    paths.append(_update_manifest(report_dir, "test", {**summary, "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                        "files": [p.relative_to(report_dir).as_posix() for p in paths]}, qc_all))  # Test 區段
    # QC106：刷新並驗證全部產物
    finalize_manifest(project_root, cfg, run_id, "test")
    # 回傳
    return paths


def export_predict(project_root, cfg, pred_dir, report_dir, run_id, pred, qc_frame, summary):
    """輸出 Predictions/Step6/<run_id>/predict_results.csv、附加 QC、更新 manifest 並執行 QC106；回傳檔案清單。"""
    # 輸出路徑
    pp = Path(pred_dir) / PREDICT_FILE
    # 輸出
    _write_csv(pred, pp)
    # 附加 QC
    qc_all = _append_qc(report_dir, qc_frame, run_id)
    # 更新 manifest
    mp = _update_manifest(report_dir, "predict", {**summary, "predicted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                  "output": {"path": Path(pp).relative_to(Path(project_root)).as_posix(), "rows": len(pred)}}, qc_all)  # Predict 區段
    # QC106：刷新並驗證全部產物
    finalize_manifest(project_root, cfg, run_id, "predict")
    # 回傳
    return [pp, mp]
