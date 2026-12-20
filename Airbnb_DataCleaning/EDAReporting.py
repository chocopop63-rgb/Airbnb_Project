# -*- coding: utf-8 -*-
# =============================================================================
# EDAReporting.py
# 用途：Step 4 報表輸出：Tables/（CSV）、Figures/（PNG）、eda_summary、feature_candidates、
#       eda_qc_report 與 eda_manifest.json
# 依據：05_Airbnb_Step4_EDA_Pipeline流程框架（第 8 節 EDAReporting 輸出契約）
# 發布原則：先寫入暫存資料夾並讀回驗證，再整批替換正式 Step4 資料夾，避免新舊檔混用
# =============================================================================

# 匯入 hashlib，用於計算檔案 SHA-256
import hashlib
# 匯入 json，用於輸出執行清冊
import json
# 匯入 platform，用於記錄執行環境
import platform
# 匯入 shutil，用於刪除暫存與舊資料夾
import shutil
# 匯入 datetime，用於批次編號與時間戳記
from datetime import datetime
# 匯入 Path，用於處理輸出路徑
from pathlib import Path

# 匯入 matplotlib，用於記錄版本與關閉圖表
import matplotlib
# 匯入 pyplot，用於關閉圖表釋放記憶體
import matplotlib.pyplot as plt
# 匯入 numpy，用於記錄版本
import numpy as np
# 匯入 pandas，用於輸出 CSV 與讀回驗證
import pandas as pd
# 匯入 scipy，用於記錄版本
import scipy
# 匯入 seaborn，用於記錄版本
import seaborn as sns
# 匯入 sklearn，用於記錄版本
import sklearn

# 統計表子資料夾名稱
TABLES_DIR = "Tables"
# 圖表子資料夾名稱
FIGURES_DIR = "Figures"
# 步驟摘要檔名
SUMMARY_FILE = "eda_summary.csv"
# 候選決策檔名
CANDIDATES_FILE = "feature_candidates.csv"
# QC 報告檔名
QC_FILE = "eda_qc_report.csv"
# 執行清冊檔名
MANIFEST_FILE = "eda_manifest.json"
# 需記錄雜湊的程式檔
CODE_FILES = ["main.py", "ExploratoryDataAnalysis.py", "EDAValidation.py", "EDAReporting.py"]


def file_sha256(path):
    """計算檔案的 SHA-256。"""
    # 建立雜湊器
    h = hashlib.sha256()
    # 以二進位模式開檔
    with open(path, "rb") as fh:
        # 分塊讀取，避免大檔佔用記憶體
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            # 更新雜湊
            h.update(chunk)
    # 回傳十六進位字串
    return h.hexdigest()


def _write_csv(df, path):
    """以 UTF-8 BOM 輸出 CSV（Excel 可正確顯示中文），並讀回確認筆數與欄位一致。"""
    # 輸出 CSV（不含索引）
    df.to_csv(path, index=False, encoding="utf-8-sig")
    # 讀回（全部以字串讀入，只比對結構）
    back = pd.read_csv(path, encoding="utf-8-sig", dtype="str", keep_default_na=False)
    # 筆數與欄位必須一致
    if back.shape != df.shape or list(back.columns) != [str(c) for c in df.columns]:
        # 不一致即拋出錯誤
        raise ValueError(f"[EDAReporting FAIL] CSV 讀回不一致：{path.name}")


def write_qc(qc_frames, output_dir):
    """只輸出 eda_qc_report.csv（輸入驗證失敗時使用，保留錯誤紀錄）。"""
    # 轉為 Path
    output_dir = Path(output_dir)
    # 建立資料夾
    output_dir.mkdir(parents=True, exist_ok=True)
    # 合併多份 QC 紀錄
    qc = pd.concat([q.to_frame() for q in qc_frames], ignore_index=True)
    # 輸出路徑
    path = output_dir / QC_FILE
    # 輸出 CSV
    qc.to_csv(path, index=False, encoding="utf-8-sig")
    # 回傳路徑
    return path


def _overall_status(qc_frame):
    """依 QC 狀態決定整體結果：有 FAIL 為 FAIL，有 WARN 為 PASS_WITH_WARNINGS，否則 PASS。"""
    # 所有狀態
    statuses = set(qc_frame["status"])
    # 依嚴重度回傳
    return "FAIL" if "FAIL" in statuses else "PASS_WITH_WARNINGS" if "WARN" in statuses else "PASS"


def export_eda(result, output_dir, qc_in, qc_out, cfg, context=None):
    """輸出全部 Step 4 報表；先寫暫存資料夾、驗證後再替換正式資料夾。回傳已發布的檔案清單。"""
    # 轉為 Path
    output_dir = Path(output_dir)
    # 執行情境（Train 路徑、雜湊、專案根目錄等）
    context = context or {}
    # 批次編號
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 暫存資料夾（與正式資料夾同一層，同磁碟搬移）
    staging = output_dir.parent / f"_staging_step4_{batch_id}"
    # 暫存的統計表資料夾
    tdir = staging / TABLES_DIR
    # 暫存的圖表資料夾
    fdir = staging / FIGURES_DIR
    # 建立資料夾
    tdir.mkdir(parents=True, exist_ok=True)
    # 建立資料夾
    fdir.mkdir(parents=True, exist_ok=True)
    # 嘗試寫入與驗證；任何錯誤都會清除暫存
    try:
        # ---- Tables/ ----
        for name, table in result.tables.items():
            # 輸出並讀回驗證
            _write_csv(table, tdir / f"{name}.csv")
        # ---- Figures/ ----
        if cfg.get("save_figures", True):
            # 逐一輸出圖表
            for name, fig in result.figures.items():
                # 以設定 DPI 輸出 PNG
                fig.savefig(fdir / f"{name}.png", dpi=cfg["figure_dpi"], bbox_inches="tight")
        # 關閉所有圖表釋放記憶體
        for fig in result.figures.values():
            # 關閉單一圖表
            plt.close(fig)
        # ---- eda_summary.csv ----
        _write_csv(pd.DataFrame(result.summary), staging / SUMMARY_FILE)
        # ---- feature_candidates.csv ----
        _write_csv(result.feature_candidates, staging / CANDIDATES_FILE)
        # ---- eda_qc_report.csv（輸入 + 輸出驗證）----
        qc = pd.concat([qc_in.to_frame(), qc_out.to_frame()], ignore_index=True)
        # 加入批次編號
        qc["batch_id"] = batch_id
        # 輸出並驗證
        _write_csv(qc, staging / QC_FILE)
        # ---- 產生輸出清單（相對路徑、大小、雜湊）----
        outputs = []
        # 逐一列出暫存中的檔案
        for f in sorted(p for p in staging.rglob("*") if p.is_file()):
            # 加入清單
            outputs.append({"path": f.relative_to(staging).as_posix(), "bytes": f.stat().st_size, "sha256": file_sha256(f)})
        # 專案根目錄（計算程式雜湊用）
        root = Path(context.get("project_root", "."))
        # ---- eda_manifest.json ----
        manifest = {
            "batch_id": batch_id,                                                        # 批次編號
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),                  # 執行時間
            "overall_status": _overall_status(qc),                                       # 整體狀態
            "qc_counts": qc["status"].value_counts().to_dict(),                          # QC 狀態統計
            "data": {                                                                    # 資料版本
                "train_path": context.get("train_path", cfg["train_path"]),              # Train 路徑
                "train_file_sha256": context.get("train_file_sha256", ""),               # Train 檔案 SHA-256
                "train_frame_sha256": result.input_hash,                                 # Train DataFrame 內容雜湊
                "train_rows": result.metrics.get("train_rows"),                          # 筆數
                "train_columns": result.metrics.get("train_columns"),                    # 欄數
            },  # 結束資料字典
            "environment": {                                                             # 套件版本
                "python": platform.python_version(),                                     # Python
                "pandas": pd.__version__,                                                # pandas
                "numpy": np.__version__,                                                 # numpy
                "scipy": scipy.__version__,                                              # scipy
                "matplotlib": matplotlib.__version__,                                    # matplotlib
                "seaborn": sns.__version__,                                              # seaborn
                "scikit-learn": sklearn.__version__,                                     # scikit-learn
                "platform": platform.platform(),                                         # 作業系統
            },  # 結束環境字典
            "code_sha256": {f: file_sha256(root / f) for f in CODE_FILES if (root / f).exists()},  # 程式版本（雜湊）
            "steps_completed": result.steps_completed,                                   # 已完成步驟
            "key_metrics": {k: v for k, v in result.metrics.items()},                    # 關鍵指標
            "warnings": result.warnings,                                                 # 分析警告
            "config_snapshot": {k: v for k, v in cfg.items() if not k.startswith("_")},  # 設定快照
            "outputs": outputs,                                                          # 輸出清單
        }  # 結束清冊字典
        # 寫入 JSON（保留中文；numpy 等非標準型態以字串表示）
        (staging / MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        # 讀回 JSON 確認格式正確
        json.loads((staging / MANIFEST_FILE).read_text(encoding="utf-8"))
        # ---- 發布：刪除舊的正式資料夾，再把暫存資料夾改名為正式資料夾 ----
        if output_dir.exists():
            # 刪除舊報表（避免殘留過期圖表）
            shutil.rmtree(output_dir)
        # 暫存資料夾改名為正式資料夾
        staging.rename(output_dir)
    # 失敗時清除暫存資料夾
    except Exception:
        # 刪除暫存（若存在）
        shutil.rmtree(staging, ignore_errors=True)
        # 重新拋出原始錯誤
        raise
    # 回傳已發布的檔案清單
    return [output_dir / o["path"] for o in outputs] + [output_dir / MANIFEST_FILE]
