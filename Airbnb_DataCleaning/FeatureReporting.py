# -*- coding: utf-8 -*-
# =============================================================================
# FeatureReporting.py
# 用途：Step 5 I/O：Features/{variant}/*.csv、Rows/、Artifacts/Step5/{variant}/
#       （preprocessor.joblib、schema.json）、Reports/Step5/（Tables、Figures、
#       feature_summary、feature_decisions、qc_report、replay_summary、
#       feature_config.json、feature_manifest.json）
# 依據：06_Airbnb_Step5_特徵工程Pipeline流程框架（第 3、10 節輸出契約）
# 發布原則：全部先寫入同一個 run_id 暫存資料夾並讀回驗證，QC 通過才整批替換正式資料夾；
#           QC FAIL 時只保留 qc_report 與錯誤紀錄，不發布矩陣與 artifact
# =============================================================================

# 匯入 json，用於輸出 schema、設定快照與清冊
import json
# 匯入 platform，用於記錄執行環境
import platform
# 匯入 shutil，用於刪除暫存與舊資料夾
import shutil
# 匯入 datetime，用於 run_id 與時間戳記
from datetime import datetime
# 匯入 Path，用於處理輸出路徑
from pathlib import Path

# 匯入 joblib，用於保存與載入轉換器
import joblib
# 匯入 matplotlib，並使用非互動後端（不開視窗）
import matplotlib
# 設定 Agg 後端
matplotlib.use("Agg")
# 匯入 pyplot，用於繪圖
import matplotlib.pyplot as plt
# 匯入 numpy，用於數值運算與版本記錄
import numpy as np
# 匯入 pandas，用於輸出 CSV
import pandas as pd
# 匯入 scipy，用於記錄版本
import scipy
# 匯入 seaborn，用於熱圖與版本記錄
import seaborn as sns
# 匯入 sklearn，用於記錄版本
import sklearn

# 從特徵工程模組匯入常數與工具
from FeatureEngineering import SPLITS, config_hash, file_sha256

# 套用與 Step 4 相同的圖表主題
sns.set_theme(style="whitegrid", font_scale=0.9)
# 關閉開啟過多圖表的警告
plt.rcParams["figure.max_open_warning"] = 0

# 各 split 的輸出檔名
SPLIT_FILES = {"Train": "train.csv", "Validation": "validation.csv", "Test": "test.csv", "Predict": "predict.csv"}
# Rows 輸出檔名
ROW_FILES = {"Train": "train_rows.csv", "Validation": "validation_rows.csv", "Test": "test_rows.csv", "Predict": "predict_rows.csv"}
# 轉換器檔名
PREPROCESSOR_FILE = "preprocessor.joblib"
# schema 檔名
SCHEMA_FILE = "schema.json"
# 最終欄位清單檔名
SELECTED_FILE = "selected_features.json"
# QC 報告檔名
QC_FILE = "qc_report.csv"
# 重現性摘要檔名
REPLAY_FILE = "replay_summary.csv"
# 清冊檔名
MANIFEST_FILE = "feature_manifest.json"
# 設定快照檔名
CONFIG_FILE = "feature_config.json"
# 需記錄雜湊的程式檔
CODE_FILES = ["main.py", "FeatureEngineering.py", "FeatureTransformers.py", "FeatureValidation.py", "FeatureReporting.py"]


# -----------------------------------------------------------------------------
# 一、共用工具
# -----------------------------------------------------------------------------

def versions():
    """回傳主要套件版本（manifest 與 schema 使用）。"""
    # 版本字典
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,      # 基礎套件
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__,  # 機器學習套件
            "matplotlib": matplotlib.__version__, "seaborn": sns.__version__, "platform": platform.platform()}  # 繪圖與系統


def _write_csv(df, path, index=False):
    """以 UTF-8 BOM 輸出 CSV，並讀回確認欄名與筆數一致。"""
    # 確保資料夾存在
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 輸出 CSV
    df.to_csv(path, index=index, encoding="utf-8-sig")
    # 讀回（字串模式只比對結構）
    back = pd.read_csv(path, encoding="utf-8-sig", dtype="str", keep_default_na=False)
    # 預期欄名（含索引時加入索引欄）
    expected_cols = ([df.index.name or "Unnamed: 0"] if index else []) + [str(c) for c in df.columns]
    # 結構必須一致
    if len(back) != len(df) or list(back.columns) != expected_cols:
        # 不一致即 FAIL
        raise ValueError(f"[FeatureReporting FAIL] CSV 讀回不一致：{path}")


def _write_json(obj, path):
    """輸出 JSON（保留中文）並讀回確認格式正確。"""
    # 確保資料夾存在
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 寫入（numpy 等非標準型態以字串表示）
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    # 讀回確認
    json.loads(Path(path).read_text(encoding="utf-8"))


def _overall_status(qc_frame):
    """有 FAIL 為 FAIL，有 WARN 為 PASS_WITH_WARNINGS，否則 PASS。"""
    # 狀態集合
    statuses = set(qc_frame["status"])
    # 依嚴重度回傳
    return "FAIL" if "FAIL" in statuses else "PASS_WITH_WARNINGS" if "WARN" in statuses else "PASS"


def write_qc_only(qc_frame, report_dir, run_id):
    """QC FAIL 時只輸出 qc_report（保留錯誤紀錄），不發布矩陣與 artifact；回傳路徑。"""
    # 轉為 Path
    report_dir = Path(report_dir)
    # 建立資料夾
    report_dir.mkdir(parents=True, exist_ok=True)
    # 加入 run_id
    frame = qc_frame.assign(run_id=run_id)
    # 輸出路徑（加上 run_id，避免覆寫上一版正式報告）
    path = report_dir / f"qc_report_FAILED_{run_id}.csv"
    # 輸出
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    # 回傳路徑
    return path


# -----------------------------------------------------------------------------
# 二、圖表
# -----------------------------------------------------------------------------

def build_figures(result, cfg):
    """建立 5 張圖：離群值箱型圖、Log1p 直方圖、scaler 箱型圖、相關性熱圖、MI Top20。"""
    # 圖表字典
    figs = {}
    # A1 轉換器
    a1 = result.fitted_artifacts.transformers["A1"]
    # A1 Train 中間結果
    st = a1.transform_steps(result.X_input["Train"])
    # 截尾特徵
    cap_cols = list(a1.cap_upper_)
    # ---- 01 離群值箱型圖（截尾前 / 後）----
    fig, axes = plt.subplots(2, len(cap_cols), figsize=(3.2 * len(cap_cols), 6.4))
    # 逐一特徵
    for i, col in enumerate(cap_cols):
        # 截尾前
        axes[0, i].boxplot(st["imputed"][col], vert=True, showfliers=True)
        # 標題
        axes[0, i].set_title(f"{col}\nbefore cap", fontsize=9)
        # 截尾後
        axes[1, i].boxplot(st["capped"][col], vert=True, showfliers=True)
        # 標題（含上界）
        axes[1, i].set_title(f"after P99 cap ≤ {a1.cap_upper_[col]:g}", fontsize=9)
    # 總標題
    fig.suptitle("Step 5.5 Outlier boxplots (Train, P99 higher capping)")
    # 緊湊排版
    fig.tight_layout()
    # 加入字典
    figs["01_outlier_boxplot"] = fig
    # ---- 02 Log1p 直方圖（截尾後 vs log1p）----
    logs = list(cfg["log_features"])
    # 建立子圖
    fig, axes = plt.subplots(2, len(logs), figsize=(3.4 * len(logs), 6.4))
    # 逐一特徵
    for i, col in enumerate(logs):
        # 截尾後直方圖
        axes[0, i].hist(st["capped"][col], bins=40, color="#4a5568")
        # 標題
        axes[0, i].set_title(f"{col} (capped)", fontsize=9)
        # log1p 後直方圖
        axes[1, i].hist(st["numeric_unscaled"][f"log_{col}"], bins=40, color="#2b6cb0")
        # 標題
        axes[1, i].set_title(f"log_{col}", fontsize=9)
    # 總標題
    fig.suptitle("Step 5.6 Log1p histograms (Train, variant A)")
    # 緊湊排版
    fig.tight_layout()
    # 加入字典
    figs["02_log1p_histogram"] = fig
    # ---- 03 scaler 箱型圖（A2 Train 縮放後數值欄）----
    a2 = result.X_by_variant["A2"]["Train"]
    # 數值欄位
    num = result.fitted_artifacts.transformers["A2"].numeric_output_features()
    # 建立圖
    fig, ax = plt.subplots(figsize=(11, 4.8))
    # 箱型圖
    ax.boxplot([a2[c] for c in num], showfliers=False)
    # x 軸標籤
    ax.set_xticks(range(1, len(num) + 1), num, rotation=40, ha="right", fontsize=8)
    # 零線
    ax.axhline(0, color="#c53030", lw=0.8, ls="--")
    # 標題
    ax.set_title("Step 5.7 StandardScaler output (A2 Train, 11 numeric columns, outliers hidden)")
    # 緊湊排版
    fig.tight_layout()
    # 加入字典
    figs["03_scaler_boxplot"] = fig
    # ---- 04 相關性熱圖（A1 Train 數值欄）----
    corr = result.metrics["_corr_matrix"]
    # 建立圖
    fig, ax = plt.subplots(figsize=(9, 7.5))
    # 熱圖
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
    # 標題
    ax.set_title(f"Step 5.9 Pearson correlation (A1 Train numeric; |r| ≥ {cfg['selection']['correlation_threshold']} pairs recorded)")
    # 緊湊排版
    fig.tight_layout()
    # 加入字典
    figs["04_correlation_heatmap"] = fig
    # ---- 05 MI Top20 ----
    top = result.tables["mi_ranking"].head(cfg.get("mi_top_n", 20)).iloc[::-1]
    # 建立圖
    fig, ax = plt.subplots(figsize=(9, 6.5))
    # 依種類上色
    colors = ["#2b6cb0" if k == "numeric" else "#dd6b20" for k in top["kind"]]
    # 水平長條圖
    bars = ax.barh(top["feature"], top["mutual_info"], color=colors)
    # 數值標籤
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in top["mutual_info"]], padding=3, fontsize=7)
    # x 軸標籤
    ax.set_xlabel("mutual information with rating_label")
    # 標題
    ax.set_title(f"Step 5.9 MI Top{len(top)} (A1 Train, n_neighbors={cfg['selection']['mi_neighbors']}, random_state={cfg['selection']['mi_random_state']}; blue=numeric, orange=binary)")
    # 緊湊排版
    fig.tight_layout()
    # 加入字典
    figs["05_mi_top20"] = fig
    # 回傳圖表
    return figs


# -----------------------------------------------------------------------------
# 三、矩陣、Rows 與 artifact
# -----------------------------------------------------------------------------

def export_features(result, output_dir):
    """輸出四方案 × 四 split 的 X 與 Rows；讀回核對 schema；回傳檔案清單。"""
    # 轉為 Path
    output_dir = Path(output_dir)
    # 收集檔案
    paths = []
    # 逐一方案
    for v, by_split in result.X_by_variant.items():
        # schema 欄名
        cols = [c["name"] for c in result.feature_schema[v]["columns"]]
        # 逐一 split
        for s in SPLITS:
            # 輸出路徑
            path = output_dir / v / SPLIT_FILES[s]
            # 輸出 X（不含索引；列順序與 Rows 相同）
            _write_csv(by_split[s], path)
            # 讀回數值確認欄位與 schema 一致
            back = pd.read_csv(path, encoding="utf-8-sig")
            # 欄名、筆數與數值必須一致
            if list(back.columns) != cols or len(back) != len(by_split[s]) or not np.allclose(back.to_numpy(dtype="float64"), by_split[s].to_numpy(dtype="float64"), rtol=1e-12, atol=1e-12):
                # 不一致即 FAIL
                raise ValueError(f"[FeatureReporting FAIL] 讀回與 schema 不一致：{path}")
            # 加入清單
            paths.append(path)
    # 逐一 split 輸出 Rows
    for s in SPLITS:
        # 輸出路徑
        path = output_dir / "Rows" / ROW_FILES[s]
        # 輸出（Predict 的 rating_label 留空）
        _write_csv(result.row_metadata[s], path)
        # 加入清單
        paths.append(path)
    # 回傳清單
    return paths


def save_artifacts(bundle, artifact_dir, schemas):
    """保存各方案 preprocessor.joblib 與 schema.json，並重新載入確認可用；回傳檔案清單。"""
    # 轉為 Path
    artifact_dir = Path(artifact_dir)
    # 收集檔案
    paths = []
    # 逐一方案
    for v in bundle.variants:
        # 方案資料夾
        vdir = artifact_dir / v
        # 建立資料夾
        vdir.mkdir(parents=True, exist_ok=True)
        # 轉換器路徑
        p = vdir / PREPROCESSOR_FILE
        # 保存轉換器（自訂類別位於 FeatureTransformers，可匯入）
        joblib.dump(bundle.transformers[v], p)
        # 重新載入確認欄位一致
        if list(joblib.load(p).selected_features_) != bundle.selected_features(v):
            # 不一致即 FAIL
            raise ValueError(f"[FeatureReporting FAIL] artifact 重新載入不一致：{p}")
        # schema 路徑
        sp = vdir / SCHEMA_FILE
        # 寫入 schema
        _write_json(schemas[v], sp)
        # 加入清單
        paths += [p, sp]
    # 最終欄位清單
    sel = artifact_dir / SELECTED_FILE
    # 寫入
    _write_json({"n_features": len(bundle.selected_features("A1")), "features": bundle.selected_features("A1"),
                 "by_variant_identical": all(bundle.selected_features(v) == bundle.selected_features("A1") for v in bundle.variants)}, sel)  # 四方案一致
    # 加入清單
    paths.append(sel)
    # 回傳清單
    return paths


def load_artifact(artifact_dir, variant):
    """載入可信本機 artifact（preprocessor.joblib + schema.json）。"""
    # 方案資料夾
    vdir = Path(artifact_dir) / variant
    # 轉換器路徑
    p = vdir / PREPROCESSOR_FILE
    # 不存在即 FAIL
    if not p.exists():
        # 拋出錯誤
        raise ValueError(f"[FeatureReporting FAIL] 找不到 artifact：{p}（請先執行 --mode fit）")
    # 讀取 schema
    schema = json.loads((vdir / SCHEMA_FILE).read_text(encoding="utf-8"))
    # 載入轉換器（只載入本專案產生的可信檔案）
    return joblib.load(p), schema


# -----------------------------------------------------------------------------
# 四、報表
# -----------------------------------------------------------------------------

def export_reports(result, report_dir, qc_frame, replay_summary, cfg):
    """輸出 Tables、Figures、摘要、決策、QC、重現摘要與設定快照；回傳檔案清單。"""
    # 轉為 Path
    report_dir = Path(report_dir)
    # 收集檔案
    paths = []
    # Tables 資料夾
    tdir = report_dir / "Tables"
    # 逐一統計表
    for name, table in result.tables.items():
        # 輸出路徑
        p = tdir / f"{name}.csv"
        # 輸出
        _write_csv(table, p)
        # 加入清單
        paths.append(p)
    # final_validation：QC73–QC88 明細
    final = qc_frame[qc_frame["check_id"].isin([f"QC{i}" for i in range(73, 89)])]
    # 輸出路徑
    p = tdir / "final_validation.csv"
    # 輸出
    _write_csv(final, p)
    # 加入清單
    paths.append(p)
    # Figures 資料夾
    fdir = report_dir / "Figures"
    # 建立資料夾
    fdir.mkdir(parents=True, exist_ok=True)
    # 逐一圖表
    for name, fig in result.figures.items():
        # 輸出路徑
        p = fdir / f"{name}.png"
        # 輸出 PNG
        fig.savefig(p, dpi=cfg.get("figure_dpi", 150), bbox_inches="tight")
        # 關閉圖表釋放記憶體
        plt.close(fig)
        # 加入清單
        paths.append(p)
    # 其他報表
    for name, frame in [("feature_summary.csv", result.feature_summary), ("feature_decisions.csv", result.feature_decisions),
                        (QC_FILE, qc_frame), (REPLAY_FILE, replay_summary)]:  # 四份 CSV
        # 輸出路徑
        p = report_dir / name
        # 輸出
        _write_csv(frame, p)
        # 加入清單
        paths.append(p)
    # 設定快照
    p = report_dir / CONFIG_FILE
    # 寫入
    _write_json(cfg, p)
    # 加入清單
    paths.append(p)
    # 回傳清單
    return paths


def build_manifest(result, qc_frame, replay_summary, cfg, context, outputs, run_id):
    """建立 feature_manifest.json 內容。"""
    # 專案根目錄
    root = Path(context["project_root"])
    # 已擬合集合
    bundle = result.fitted_artifacts
    # 清冊字典
    return {
        "run_id": run_id,                                                                  # 唯一執行編號
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),                         # 建立時間
        "step": "Step 5 Feature Engineering",                                              # 步驟
        "overall_status": _overall_status(qc_frame),                                       # 整體狀態
        "qc_counts": qc_frame["status"].value_counts().to_dict(),                          # QC 統計
        "replay": {"matrices": len(replay_summary), "identical": int(replay_summary["identical"].sum()) if len(replay_summary) else 0},  # 重現結果
        "versions": versions(),                                                            # 套件版本
        "code_sha256": {f: file_sha256(root / f) for f in CODE_FILES if (root / f).exists()},  # 程式雜湊
        "config_hash": config_hash(cfg),                                                   # 設定雜湊
        "inputs": context.get("fingerprints", {}),                                         # 輸入指紋
        "train_params": {v: bundle.transformers[v].fitted_params() for v in bundle.variants},  # Train 參數快照
        "schema": {v: {"schema_hash": s["schema_hash"], "n_features": s["n_features"], "n_numeric": s["n_numeric"],
                       "n_binary": s["n_binary"]} for v, s in result.feature_schema.items()},  # schema 摘要
        "metrics": {k: v for k, v in result.metrics.items() if not k.startswith("_")},     # 關鍵指標
        "warnings": result.warnings,                                                       # 分析警告
        "outputs": outputs,                                                                # 輸出清單
    }  # 結束清冊


# -----------------------------------------------------------------------------
# 五、發布
# -----------------------------------------------------------------------------

def publish_step5(result, qc_frame, replay_summary, cfg, context):
    """先寫入 run_id 暫存資料夾並驗證，再整批替換正式 Features / Artifacts / Reports；回傳 (run_id, 檔案清單)。"""
    # 專案根目錄
    root = Path(context["project_root"])
    # run_id
    run_id = context.get("run_id") or datetime.now().strftime("%Y%m%d_%H%M%S")
    # 正式資料夾
    targets = {"features": root / cfg["feature_dir"], "artifacts": root / cfg["artifact_dir"], "reports": root / cfg["report_dir"]}
    # 暫存根目錄（與 Datas 同磁碟，改名即可完成發布）
    staging = root / Path(cfg["report_dir"]).parts[0] / f"_staging_step5_{run_id}"
    # 各暫存子資料夾
    stage = {k: staging / k for k in targets}
    # 嘗試寫入、驗證與發布
    try:
        # 建立圖表
        result.figures = build_figures(result, cfg)
        # 加入 run_id 欄
        qc_out = qc_frame.assign(run_id=run_id)
        # 輸出矩陣與 Rows
        export_features(result, stage["features"])
        # 保存 artifact（schema 加入版本）
        schemas = {v: {**s, "versions": versions(), "run_id": run_id} for v, s in result.feature_schema.items()}
        # 保存
        save_artifacts(result.fitted_artifacts, stage["artifacts"], schemas)
        # 輸出報表
        export_reports(result, stage["reports"], qc_out, replay_summary, cfg)
        # 輸出清單（以正式路徑表示）
        outputs = []
        # 逐一暫存資料夾
        for key, sdir in stage.items():
            # 逐一檔案
            for f in sorted(p for p in sdir.rglob("*") if p.is_file()):
                # 對應正式路徑
                final_path = targets[key] / f.relative_to(sdir)
                # 加入清單
                outputs.append({"path": final_path.relative_to(root).as_posix(), "bytes": f.stat().st_size, "sha256": file_sha256(f)})
        # 建立清冊
        manifest = build_manifest(result, qc_out, replay_summary, cfg, context, outputs, run_id)
        # 寫入清冊
        _write_json(manifest, stage["reports"] / MANIFEST_FILE)
        # 保存到結果物件
        result.manifest = manifest
        # 整批替換正式資料夾
        for key, target in targets.items():
            # 刪除舊版（避免新舊檔混用）
            if target.exists():
                # 刪除資料夾
                shutil.rmtree(target)
            # 建立上層資料夾
            target.parent.mkdir(parents=True, exist_ok=True)
            # 暫存改名為正式資料夾
            stage[key].rename(target)
        # 刪除空的暫存根目錄
        shutil.rmtree(staging, ignore_errors=True)
    # 任何錯誤都清除暫存
    except Exception:
        # 刪除暫存
        shutil.rmtree(staging, ignore_errors=True)
        # 重新拋出
        raise
    # 回傳 run_id 與正式檔案清單
    return run_id, [root / o["path"] for o in outputs] + [targets["reports"] / MANIFEST_FILE]


def export_transform(matrix, rows, output_dir, variant, stem):
    """transform 模式輸出：Features/Transform/{variant}/{stem}.csv 與 {stem}_rows.csv；回傳路徑清單。"""
    # 方案資料夾
    vdir = Path(output_dir) / variant
    # X 路徑
    xp = vdir / f"{stem}.csv"
    # 輸出 X
    _write_csv(matrix, xp)
    # Rows 路徑
    rp = vdir / f"{stem}_rows.csv"
    # 輸出 Rows（識別欄位，不進入模型）
    _write_csv(rows, rp)
    # 回傳路徑
    return [xp, rp]
