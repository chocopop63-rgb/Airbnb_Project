# -*- coding: utf-8 -*-
# =============================================================================
# main.py
# 用途：Step 1 ～ Step 6 整合執行入口（python main.py；只跑 Step 4：python main.py --step 4）
# Step 4：EDAValidation 輸入驗證 → ExploratoryDataAnalysis 4.1–4.8 → EDAValidation 輸出驗證 → EDAReporting
# Step 5：python main.py --step 5 --mode fit --experiment all
#         python main.py --step 5 --mode transform --experiment A1 --input <cleaned.csv>
#         FeatureValidation 輸入驗證 → FeatureEngineering 擬合四方案 → QC01–QC88 → FeatureReporting 發布
# Step 6：python main.py --step 6 --mode train --experiment all
#         python main.py --step 6 --mode test --run-id <run_id>
#         python main.py --step 6 --mode predict --run-id <run_id>
#         python main.py --step 6 --mode all（train → 鎖定 → test → predict）
#         ModelValidation 輸入驗證 → ModelTraining 6.1–6.10（A1 四組）→ QC89–QC105 → ModelReporting 發布 → QC106
# 流程：01 原始輸入 → 02 欄位篩選 → 03 輸入驗證 → 04 確定性清洗
#       → 05 結果與回歸驗證 → 06 匯出與交接
#       → Step 3 建立標籤 → 分層群組切分 → QC → 報告與資料集發布
# 任一驗證關卡 FAIL → raise ValueError → 停止本次流程，不匯出（不發布）檔案
# =============================================================================

# 匯入 argparse，用於解析 --step 參數（全部流程或單獨執行 Step 4）
import argparse
# 匯入 shutil，用於刪除 Step 5 重現性測試的暫存資料夾
import shutil
# 匯入 sys，用於設定主控台輸出編碼與結束代碼
import sys
# 匯入 Path，用於組合跨平台的檔案路徑
from pathlib import Path
# 匯入 datetime，用於在報表中記錄執行時間
from datetime import datetime

# 匯入 numpy，用於記錄套件版本
import numpy as np
# 匯入 pandas，用於資料處理與比對
import pandas as pd
# 匯入 sklearn，用於記錄 scikit-learn 版本
import sklearn

# 從欄位篩選模組匯入讀檔與篩選函式
from ColumnSelection import ColumnSelection, read_full_csv
# 從清洗模組匯入清洗 Pipeline、回歸驗收、讀回函式與共用常數
from DataCleaning import CLEAN_COLUMNS, clean_airbnb, read_clean_csv, require, run_step29_regression
# 從切分模組匯入設定讀取、切分主流程與方法比較實驗
from DatasetSplitting import ALL_SPLITS, compare_split_methods, load_split_config, run_splitting_pipeline
# 從驗證模組匯入正式 QC
from SplitValidation import validate_split
# 從報告模組匯入報告建立、QC 報告輸出、正式發布函式與已發布資料集讀檔函式
from SplitReporting import build_split_report, export_split_results, read_split_csv, save_qc_report
# 從 Step 4 分析模組匯入設定讀取與 EDA 主流程
from ExploratoryDataAnalysis import load_config as load_eda_config, run_eda
# 從 Step 4 驗證模組匯入輸入與輸出驗證
from EDAValidation import validate_input, validate_output
# 從 Step 4 報表模組匯入報表輸出、QC 輸出與檔案雜湊
from EDAReporting import export_eda, file_sha256, write_qc
# 從 Step 5 特徵工程模組匯入設定讀取、輸入讀取與主流程
from FeatureEngineering import VARIANTS, load_config as load_feature_config, load_split_inputs, run_feature_engineering
# 從 Step 5 驗證模組匯入輸入、輸出與重現性驗證
from FeatureValidation import validate_input as validate_feature_input, validate_output as validate_feature_output, validate_replay
# 從 Step 5 報表模組匯入發布、失敗紀錄、artifact 載入與 transform 輸出
from FeatureReporting import export_transform, load_artifact, publish_step5, write_qc_only
# 從 Step 6 訓練模組匯入設定讀取、輸入讀取與 6.1–6.10 主流程
from ModelTraining import load_config as load_model_config, load_inputs as load_model_inputs, run_training
# 從 Step 6 評估模組匯入指標、基準評估與低分機率取值
from ModelEvaluation import evaluate, evaluate_baselines, extract_p_low
# 從 Step 6 校準模組匯入校準套用函式
from ModelCalibration import apply_calibration
# 從 Step 6 推論模組匯入組合載入與預測
from ModelPrediction import load_bundle, predict as predict_rows, predict_p_low
# 從 Step 6 驗證模組匯入 QC89–QC104
from ModelValidation import (validate_bundle, validate_folds, validate_inputs as validate_model_inputs, validate_outputs,
                             validate_predict, validate_test_direction, validate_test_lock, validate_tuning)  # 匯入清單結束
# 從 Step 6 報表模組匯入發布與輸出函式
from ModelReporting import (build_test_figures, export_predict, export_test, publish_train, save_bundle, staging_dir,
                            write_qc_only as write_model_qc_only)  # 匯入清單結束

# 專案根目錄（main.py 所在資料夾），確保在 Visual Studio 或命令列執行時路徑一致
BASE_DIR = Path(__file__).resolve().parent
# 原始資料路徑（完整 22 欄 CSV）
RAW_PATH = BASE_DIR / "Datas" / "Row" / "new_york_listings_2024.csv"
# 清洗後資料的輸出資料夾
PROCESSED_DIR = BASE_DIR / "Datas" / "Processed"
# 清洗後 18 欄 CSV 的輸出路徑
CLEAN_PATH = PROCESSED_DIR / "new_york_listings_2024_cleaned.csv"
# Step 2.9 回歸驗收（69 項）明細的輸出路徑
REGRESSION_PATH = PROCESSED_DIR / "step2_9_regression_report.csv"
# 執行摘要報告的輸出路徑
SUMMARY_PATH = PROCESSED_DIR / "pipeline_summary.txt"
# Step 3 切分設定檔路徑
CONFIG_PATH = BASE_DIR / "config" / "dataset_split.json"
# Step 3 正式資料集（train / validation / test / predict / manifest）輸出資料夾
SPLIT_DIR = PROCESSED_DIR / "Split"
# Step 3 報告輸出資料夾
REPORTS_DIR = BASE_DIR / "Datas" / "Reports" / "Step3"


def log(lines, message):
    """同時印出訊息並記錄到摘要清單中。"""
    # 輸出到主控台
    print(message)
    # 加入摘要清單，最後寫入文字檔
    lines.append(message)


def main():
    """執行完整的欄位篩選、資料清洗與 Step 3 分層群組切分流程。"""
    # 設定主控台以 UTF-8 輸出，避免 Windows 顯示中文亂碼
    sys.stdout.reconfigure(encoding="utf-8")
    # 建立摘要紀錄清單
    summary = []
    # 記錄標題
    log(summary, "=" * 70)
    # 記錄流程名稱
    log(summary, "Step 2.10 欄位篩選 & 資料清洗 Pipeline")
    # 記錄執行時間
    log(summary, f"執行時間：{datetime.now():%Y-%m-%d %H:%M:%S}")
    # 記錄套件版本（03 文件建議記錄 pandas / numpy 版本）
    log(summary, f"Python {sys.version.split()[0]}｜pandas {pd.__version__}｜numpy {np.__version__}")
    # 分隔線
    log(summary, "=" * 70)

    # ---- 01 原始輸入 ----
    # 確認原始 CSV 存在
    require(RAW_PATH.exists(), f"找不到原始資料：{RAW_PATH}")
    # 讀取完整 22 欄 CSV（保留 id 的 int64 精度）
    df_full = read_full_csv(RAW_PATH)
    # 保存完整原始 df 的深層複本，用來確認原始資料未被修改
    df_full_snapshot = df_full.copy(deep=True)
    # 記錄原始規模
    log(summary, f"[01 原始輸入] {RAW_PATH.name}：{df_full.shape[0]:,} 筆 × {df_full.shape[1]} 欄")

    # ---- 02 欄位篩選 ----
    # 依 Step 1 剔除 6 欄，得到 16 欄資料
    df_filtered = ColumnSelection(df_full)
    # 保存篩選後 16 欄的深層複本，供 Step 2.9 回歸檢查「原始 df 未被修改」
    df_filtered_snapshot = df_filtered.copy(deep=True)
    # 計算欄位保留率
    keep_rate = df_filtered.shape[1] / df_full.shape[1]
    # 記錄篩選結果
    log(summary, f"[02 欄位篩選] {df_full.shape[1]} → {df_filtered.shape[1]} 欄（保留率 {keep_rate:.2%}），筆數 {len(df_filtered):,} 不變")

    # ---- 03 輸入驗證 + 04 確定性清洗 + 05 通用品質關卡 / 固定統計核對 ----
    # 執行清洗 Pipeline（內含 validate_raw、清洗步驟、validate_clean、validate_current_dataset）
    df_clean = clean_airbnb(df_filtered, verify_current=True)
    # 記錄清洗結果
    log(summary, f"[03-04 清洗]   {df_filtered.shape[0]:,} × {df_filtered.shape[1]} → {df_clean.shape[0]:,} × {df_clean.shape[1]}（通用品質關卡、固定統計核對 PASS）")

    # ---- 05-1 重複執行一致性測試（同一 df 執行兩次結果相同）----
    # 從同一份完整原始資料再跑一次篩選與清洗
    df_clean_again = clean_airbnb(ColumnSelection(df_full), verify_current=True)
    # 兩次結果必須完全相同（含型態與順序）
    pd.testing.assert_frame_equal(df_clean, df_clean_again)
    # 完整原始 22 欄 df 必須未被修改
    pd.testing.assert_frame_equal(df_full, df_full_snapshot)
    # 記錄測試結果
    log(summary, "[05 一致性]   同一 22 欄 df 執行兩次結果一致；原始 df 未變更 → PASS")

    # ---- 05-2 Step 2.9 完整回歸驗收（69 項）----
    # 執行 69 項驗收
    regression = run_step29_regression(df_filtered, df_clean, df_filtered_snapshot)
    # 計算通過數
    n_pass = int(regression["passed"].sum())
    # 計算總項數
    n_total = len(regression)
    # 記錄回歸結果
    log(summary, f"[05 回歸驗收] Step 2.9：{n_pass} / {n_total} PASS")
    # 依類別統計通過數
    by_cat = regression.groupby("category", sort=True)["passed"].agg(["sum", "count"])
    # 逐類別輸出
    for cat, row in by_cat.iterrows():
        # 記錄每個類別的通過情形
        log(summary, f"    - {cat}：{int(row['sum'])} / {int(row['count'])}")
    # 先建立輸出資料夾（若不存在）
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # 無論成功與否都輸出驗收明細，方便回查
    regression.assign(result=regression["passed"].map({True: "PASS", False: "FAIL"})).to_csv(
        REGRESSION_PATH, index=False, encoding="utf-8-sig")  # 使用 utf-8-sig 讓 Excel 正確顯示中文
    # 取出失敗項目
    failed = regression.loc[~regression["passed"], "check"].tolist()
    # 完整回歸必須全數通過才可匯出
    require(n_total == 69 and not failed, f"Step 2.9 回歸驗收未全數通過：{failed}")

    # ---- 06 匯出與交接 ----
    # 匯出清洗後 18 欄 CSV（UTF-8，不輸出索引）
    df_clean.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
    # 重新讀回 CSV 並恢復約定型態
    df_reloaded = read_clean_csv(CLEAN_PATH)
    # 讀回的資料必須與記憶體中的結果完全相同（確認 id 未失真、型態可恢復）
    pd.testing.assert_frame_equal(df_clean.reset_index(drop=True), df_reloaded)
    # 記錄匯出結果
    log(summary, f"[06 匯出]     {CLEAN_PATH.relative_to(BASE_DIR)}（{len(df_reloaded):,} × {len(CLEAN_COLUMNS)}，讀回比對一致）")

    # ---- 交接資訊（供 Step 3 使用）----
    # 計算有標籤資料筆數（rating 有值）
    n_labeled = int(df_clean["rating"].notna().sum())
    # 計算待預測資料筆數（New / No rating）
    n_predict = int(df_clean["rating"].isna().sum())
    # 分隔線
    log(summary, "-" * 70)
    # 交接說明：有標籤與待預測筆數
    log(summary, f"交接 Step 3：有標籤 {n_labeled:,} 筆、待預測 {n_predict:,} 筆")
    # 交接說明：rating_label 規則（本階段不建立）
    log(summary, "  rating_label 於 Step 3.1 以固定門檻建立（≤4.49 為 0；>4.49 為 1）")
    # 交接說明：尚未處理事項
    log(summary, "  未處理：baths 13 筆補值、price 等 Log1p/Capping（資料切分後由訓練集學習）")
    # 記錄缺失摘要
    log(summary, f"  缺失值：{df_clean.isna().sum()[lambda s: s > 0].to_dict()}")
    # 記錄 rating_status 分布
    log(summary, f"  rating_status：{df_clean['rating_status'].value_counts().to_dict()}")
    # 記錄 license 分布
    log(summary, f"  license：{df_clean['license'].value_counts().to_dict()}")
    # 記錄 is_Studio 分布
    log(summary, f"  is_Studio：{df_clean['is_Studio'].value_counts().to_dict()}")

    # ---- Step 3 分層群組切分（使用通過驗證的清洗結果）----
    run_step3(df_clean, summary)

    # ---- Step 4 探索性資料分析（Step 1–3 全部成功後才執行）----
    run_step4(BASE_DIR, summary)

    # ---- Step 5 特徵工程（Step 1–4 全部成功後才執行）----
    run_step5(BASE_DIR, "fit", VARIANTS, summary=summary)

    # ---- Step 6 模型訓練（Step 1–5 全部成功後才執行；train → 鎖定 → test → predict）----
    run_step6(BASE_DIR, "all", summary=summary)

    # 結尾分隔線
    log(summary, "=" * 70)
    # 將摘要寫入文字檔
    SUMMARY_PATH.write_text("\n".join(summary) + "\n", encoding="utf-8-sig")
    # 提示 Step 2 輸出資料夾位置
    print(f"輸出資料夾：{PROCESSED_DIR}")
    # 提示 Step 3 報告資料夾位置
    print(f"報告資料夾：{REPORTS_DIR}")
    # 回傳清洗後資料，方便在互動環境中使用
    return df_clean


def run_step3(df_clean, summary):
    """Step 3：建立 rating_label → 分層群組切分 → QC → 報告 → 通過才發布正式資料集。"""
    # 分隔線
    log(summary, "=" * 70)
    # 記錄流程名稱
    log(summary, "Step 3 分層群組切分 Pipeline（Stratified Group Split）")
    # 記錄 scikit-learn 版本（04 文件要求記錄套件版本）
    log(summary, f"scikit-learn {sklearn.__version__}")
    # 分隔線
    log(summary, "-" * 70)
    # 讀取並檢查切分設定
    config = load_split_config(CONFIG_PATH)
    # 記錄主要設定
    log(summary, f"[3.0 設定]     {CONFIG_PATH.relative_to(BASE_DIR)}：{config['split_method']}，"
                 f"n_splits={config['n_splits']}，random_state={config['random_state']}，門檻 {config['rating_threshold']}")
    # 執行切分主流程，產生尚未發布的候選結果
    result = run_splitting_pipeline(df_clean, config)
    # 記錄標籤建立結果
    log(summary, f"[3.1 標籤]     {result['labeled_all'].shape[0]:,} × {result['labeled_all'].shape[1]}；"
                 f"rating_label {{{', '.join(f'{k}: {v:,}' for k, v in result['labeled_all']['rating_label'].value_counts(dropna=False).sort_index().items())}}}")  # 依 0、1、<NA> 排序顯示
    # 記錄資料分離結果
    log(summary, f"[3.2 分離]     有標籤 {len(result['labeled']):,} 筆、無標籤 {len(result['unlabeled']):,} 筆；"
                 f"X {result['X'].shape}、X_predict {result['X_predict'].shape}")
    # 選用：執行切分方法比較實驗（不影響正式切分）
    comparison = compare_split_methods(result, config) if config.get("run_method_comparison", False) else None
    # 執行正式 QC
    qc_report, all_passed = validate_split(result, df_clean, config)
    # 建立所有統計報告（批次編號一致）
    reports = build_split_report(result, qc_report, config, method_comparison=comparison)
    # QC 報告無論成功或失敗都保留
    qc_path = save_qc_report(qc_report, REPORTS_DIR, reports["batch_id"])
    # 記錄 QC 結果
    log(summary, f"[3.3 QC]       {int(qc_report['passed'].sum())} / {len(qc_report)} PASS → {qc_path.relative_to(BASE_DIR)}")
    # 取出未通過項目
    failed = qc_report.loc[~qc_report["passed"], ["qc_id", "check", "actual", "error"]]
    # 若有失敗，逐項記錄
    for _, row in failed.iterrows():
        # 記錄失敗項目
        log(summary, f"    FAIL {row['qc_id']}：{row['check']}（{row['actual']}）{row['error']}")
    # QC 未通過 → 停止，不發布正式切分檔案
    require(all_passed, f"Step 3 QC failed; split not published（失敗項目：{failed['qc_id'].tolist()}）")
    # 取出集合統計
    split_summary = reports["split_summary"]
    # 逐一記錄四個集合
    for _, row in split_summary.iterrows():
        # Predict 沒有比例與標籤
        if row["dataset"] == "Predict":
            # 記錄 Predict 統計
            log(summary, f"    - {row['dataset']:<10} 房源 {row['rows']:>6,}｜房東 {row['hosts']:>5,}｜不參與切分")
        # 有標籤集合
        else:
            # 記錄有標籤集合統計
            log(summary, f"    - {row['dataset']:<10} 房源 {row['rows']:>6,}｜房東 {row['hosts']:>5,}｜比例 {row['row_ratio_pct']:.4f}%"
                         f"｜低 {row['low_rating_0']:,}／高 {row['high_rating_1']:,}")
    # 記錄最大比例偏差
    log(summary, f"    最大房源比例偏差 {split_summary['ratio_dev_pp'].max():.4f} pp（≤ {config['split_tolerance_pp']}）；"
                 f"最大標籤比例偏差 {split_summary['label_dev_pp'].max():.6f} pp（≤ {config['label_tolerance_pp']}）")
    # 若有方法比較，記錄各方法是否符合規格
    if comparison is not None:
        # 逐一記錄
        for _, row in comparison.iterrows():
            # 記錄單一方法結果
            log(summary, f"    [比較] {row['method']:<17} 比例偏差 {row['max_ratio_dev_pp']:.4f} pp｜標籤偏差 {row['max_label_dev_pp']:.4f} pp"
                         f"｜房東重疊 {int(row['host_overlap']):>5}｜{'符合' if row['meets_spec'] else '不符合'}規格")
    # QC 全數通過 → 發布正式資料集與報告
    published = export_split_results(result, reports, SPLIT_DIR, REPORTS_DIR, all_passed)
    # 記錄發布結果
    log(summary, f"[3.4 發布]     批次 {reports['batch_id']}，共 {len(published)} 個檔案（讀回比對一致）")
    # 逐一記錄已發布檔案
    for path in published:
        # 以相對路徑記錄
        log(summary, f"    - {path.relative_to(BASE_DIR)}")
    # 交接說明
    log(summary, f"交接 Step 4：EDA、補值、編碼與標準化參數以 Train 為基準；集合 {ALL_SPLITS}")
    # 回傳切分結果，方便在互動環境中使用
    return result


def run_step4(project_root=BASE_DIR, summary=None):
    """Step 4：讀取 Train → 輸入驗證 → 4.1–4.8 EDA → 輸出驗證 → 匯出報表；FAIL 即停止並保留 QC 紀錄。"""
    # 未提供摘要清單時建立新清單（單獨執行 Step 4）
    summary = [] if summary is None else summary
    # 轉為 Path
    project_root = Path(project_root)
    # 分隔線
    log(summary, "=" * 70)
    # 記錄流程名稱
    log(summary, "Step 4 探索性資料分析 Pipeline（EDA，僅使用 Train）")
    # 分隔線
    log(summary, "-" * 70)
    # 讀取 EDA 設定
    cfg = load_eda_config(project_root / "config" / "eda_config.json")
    # Train 路徑
    train_path = project_root / cfg["train_path"]
    # split_manifest 路徑
    manifest_path = project_root / cfg["manifest_path"]
    # Step 3 QC 報告路徑
    step3_qc_path = project_root / cfg["step3_qc_path"]
    # Step 4 報表資料夾
    report_dir = project_root / cfg["report_dir"]
    # Train 不存在時無法進行，先寫入 QC 紀錄後停止
    require(train_path.exists(), f"找不到 Train：{train_path}（請先執行 Step 1–3）")
    # 分析前的 Train 檔案雜湊（確認報表執行不覆寫 Train）
    train_hash_before = file_sha256(train_path)
    # 依 20 欄契約讀取 Train（id、host_id 保留 int64，不經浮點轉換）
    train = read_split_csv(train_path)
    # 讀取 split_manifest 並明確指定型態
    manifest = pd.read_csv(manifest_path, dtype={"id": "int64", "host_id": "int64", "fold_id": "Int64", "dataset_split": "str"},
                           keep_default_na=False, na_values=[""])  # 空字串視為缺失
    # 讀取 Step 3 QC 報告（不存在時為 None，交由輸入驗證判定 FAIL）
    step3_qc = pd.read_csv(step3_qc_path, encoding="utf-8-sig", dtype="str") if step3_qc_path.exists() else None
    # 記錄輸入
    log(summary, f"[4.0 輸入]     {train_path.relative_to(project_root)}：{train.shape[0]:,} × {train.shape[1]}")
    # 執行輸入驗證
    qc_in = validate_input(train, manifest, cfg, step3_qc=step3_qc, train_path=train_path)
    # 記錄輸入驗證結果
    log(summary, f"[4.0 輸入驗證] {qc_in.counts()}")
    # 輸入驗證有 FAIL → 寫入 QC 後停止
    if qc_in.has_fatal_error():
        # 保留 QC 紀錄
        path = write_qc([qc_in], report_dir)
        # 拋出錯誤停止流程
        raise RuntimeError(f"Step 4 input validation failed（QC：{path}）")
    # 執行 4.1–4.8 分析
    result = run_eda(train, cfg)
    # 逐一記錄步驟摘要
    for row in result.summary:
        # 記錄單一步驟
        log(summary, f"[{row['step']}] {row['step_name']}：{row['key_results']}")
        # 記錄關鍵發現
        log(summary, f"      → {row['finding']}")
    # 執行輸出驗證（含 Train DataFrame 未變更）
    qc_out = validate_output(result, cfg, df_train=train)
    # Train 檔案內容必須未被修改
    require(file_sha256(train_path) == train_hash_before, "Step 4 執行期間 Train 檔案被修改")
    # 記錄輸出驗證結果
    log(summary, f"[4.9 輸出驗證] {qc_out.counts()}")
    # 匯出全部報表（含 QC 與清冊）
    published = export_eda(result, report_dir, qc_in, qc_out, cfg,
                           context={"project_root": str(project_root), "train_path": cfg["train_path"], "train_file_sha256": train_hash_before})  # 執行情境
    # 記錄匯出結果
    log(summary, f"[4.9 匯出]     {report_dir.relative_to(project_root)}：共 {len(published)} 個檔案")
    # 輸出驗證有 FAIL → 停止（報表與 QC 已保留供回查）
    if qc_out.has_fatal_error():
        # 拋出錯誤
        raise RuntimeError("Step 4 output validation failed")
    # 列出警告項目
    for _, row in qc_out.to_frame().query("status == 'WARN'").iterrows():
        # 記錄警告
        log(summary, f"    WARN {row['check_id']}（{row['step']}）{row['message']}：{row['actual']}")
    # 交接說明
    log(summary, "交接 Step 5：以 feature_candidates.csv 作為設計輸入；正式轉換參數由 Train 擬合後套用 Validation / Test / Predict")
    # 提示報表資料夾
    print(f"Step 4 報表資料夾：{report_dir}")
    # 回傳分析結果
    return result


def run_step5(project_root=BASE_DIR, mode="fit", experiments=None, input_path=None, summary=None):
    """Step 5：fit 模式擬合四方案並發布；transform 模式只用已保存 artifact 轉換新資料。"""
    # 未提供摘要清單時建立新清單（單獨執行 Step 5）
    summary = [] if summary is None else summary
    # 轉為 Path
    project_root = Path(project_root)
    # 預設全部方案
    experiments = list(experiments or VARIANTS)
    # 讀取 Step 5 設定
    cfg = load_feature_config(project_root / "config" / "feature_engineering.json")
    # 分隔線
    log(summary, "=" * 70)
    # 記錄流程名稱
    log(summary, f"Step 5 特徵工程 Pipeline（mode={mode}，experiment={experiments}）")
    # 分隔線
    log(summary, "-" * 70)
    # transform 模式另行處理
    if mode == "transform":
        # 呼叫 transform 流程
        return run_step5_transform(project_root, cfg, experiments, input_path, summary)
    # fit 模式只允許指定設定中存在的方案
    cfg["experiments"] = {k: v for k, v in cfg["experiments"].items() if k in experiments}
    # 執行編號（QC 失敗紀錄與發布共用）
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 正式報表資料夾
    report_dir = project_root / cfg["report_dir"]
    # ---- 5.0 讀取 Step 3 輸入 ----
    inputs = load_split_inputs(project_root, cfg)
    # 逐一記錄輸入
    for name, df in inputs["splits"].items():
        # 記錄筆數
        log(summary, f"[5.0 輸入]     {name:<10} {df.shape[0]:>6,} × {df.shape[1]}")
    # 輸入驗證
    qc_in = validate_feature_input(inputs["splits"], inputs["manifest"], cfg, step3_qc=inputs["step3_qc"])
    # 記錄結果
    log(summary, f"[5.0 輸入驗證] {qc_in.counts()}")
    # 輸入驗證 FAIL → 保留 QC 後停止
    if qc_in.has_fatal_error():
        # 寫入失敗紀錄
        path = write_qc_only(qc_in.to_frame(), report_dir, run_id)
        # 停止
        raise RuntimeError(f"Step 5 input validation failed（QC：{path}）")
    # ---- 5.1–5.9 擬合與轉換 ----
    result = run_feature_engineering(inputs, cfg)
    # 逐一記錄步驟摘要
    for _, row in result.feature_summary.iterrows():
        # 記錄單一步驟
        log(summary, f"[{row['step']:<4}] {row['step_name']}：{row['input_columns']} → {row['output_columns']} 欄｜{row['rule']}")
    # ---- 5.10 輸出驗證 ----
    qc_out = validate_feature_output(result, inputs["splits"], cfg)
    # 記錄結果
    log(summary, f"[5.10 輸出驗證] {qc_out.counts()}")
    # ---- 5.10 重現性驗證（保存 → 載入 → 只 transform）----
    qc_rep, replay_summary = validate_replay(result.fitted_artifacts, result.X_input, result.X_by_variant,
                                             project_root / "Datas" / f"_replay_step5_{run_id}")  # 暫存資料夾
    # 刪除重現性暫存資料夾
    shutil.rmtree(project_root / "Datas" / f"_replay_step5_{run_id}", ignore_errors=True)
    # 記錄結果
    log(summary, f"[5.10 重現性]   {int(replay_summary['identical'].sum())} / {len(replay_summary)} 組矩陣一致；{qc_rep.counts()}")
    # 合併三份 QC
    qc_all = pd.concat([qc_in.to_frame(), qc_out.to_frame(), qc_rep.to_frame()], ignore_index=True)
    # 有 FAIL → 不發布矩陣與 artifact，只保留 QC
    if (qc_all["status"] == "FAIL").any():
        # 失敗項目
        failed = qc_all[qc_all["status"] == "FAIL"]
        # 逐項記錄
        for _, row in failed.iterrows():
            # 記錄失敗
            log(summary, f"    FAIL {row['check_id']}（{row['step']}／{row['experiment']}／{row['dataset']}）{row['message']}：{row['actual']}")
        # 寫入失敗紀錄
        path = write_qc_only(qc_all, report_dir, run_id)
        # 停止
        raise RuntimeError(f"Step 5 QC failed（QC：{path}）")
    # ---- 發布 ----
    run_id, published = publish_step5(result, qc_all, replay_summary, cfg,
                                      context={"project_root": str(project_root), "fingerprints": inputs["fingerprints"], "run_id": run_id})  # 執行情境
    # 記錄發布結果
    log(summary, f"[5.11 發布]     run_id={run_id}，共 {len(published)} 個檔案（整體狀態 {result.manifest['overall_status']}）")
    # 逐一方案記錄矩陣形狀
    for v, by_split in result.X_by_variant.items():
        # 記錄形狀
        log(summary, f"    - {v}：" + "｜".join(f"{s} {m.shape[0]:,}×{m.shape[1]}" for s, m in by_split.items()))
    # 列出警告
    for _, row in qc_all[qc_all["status"] == "WARN"].iterrows():
        # 記錄警告
        log(summary, f"    WARN {row['check_id']}（{row['step']}／{row['experiment']}／{row['dataset']}）{row['message']}：{row['actual']}")
    # 交接說明
    log(summary, "交接 Step 6：A1/B1 → 樹模型候選；A2/B2 → 線性與距離模型候選；以 Validation 或群組 CV 選模，Test 報告，Predict 只出分數")
    # 提示輸出資料夾
    print(f"Step 5 特徵矩陣：{project_root / cfg['feature_dir']}")
    # 提示 artifact 資料夾
    print(f"Step 5 Artifacts：{project_root / cfg['artifact_dir']}")
    # 提示報表資料夾
    print(f"Step 5 報表資料夾：{report_dir}")
    # 回傳結果
    return result


def run_step5_transform(project_root, cfg, experiments, input_path, summary):
    """transform 模式：載入已擬合 artifact，對新資料只做 transform（不重新 fit），並核對 schema。"""
    # 必須提供輸入檔
    require(input_path is not None, "transform 模式需要 --input <cleaned.csv>")
    # 轉為 Path（相對路徑以專案根目錄為準）
    input_path = Path(input_path) if Path(input_path).is_absolute() else project_root / input_path
    # 檔案必須存在
    require(input_path.exists(), f"找不到輸入檔：{input_path}")
    # 先讀取欄名判斷格式
    header = pd.read_csv(input_path, nrows=0).columns.tolist()
    # 已清洗（含 is_Studio）→ 直接讀取；否則視為 Raw，先套用 Step 1–2 同一套規則
    if "is_Studio" in header:
        # 讀取（id、host_id 保留整數精度；空字串視為缺失）
        df = pd.read_csv(input_path, dtype={c: "int64" for c in ("id", "host_id") if c in header}, keep_default_na=False, na_values=[""])
    # Raw 22 欄資料
    else:
        # 讀取完整原始資料
        raw = read_full_csv(input_path)
        # 依 Step 1–2 規則篩選與清洗
        df = clean_airbnb(ColumnSelection(raw), verify_current=False)
    # 記錄輸入
    log(summary, f"[5.T 輸入]     {input_path.name}：{df.shape[0]:,} × {df.shape[1]}")
    # 輸出資料夾
    out_dir = project_root / cfg["feature_dir"] / "Transform"
    # 可附帶的識別欄位（不進入模型 X）
    id_cols = [c for c in ("id", "host_id", "dataset_split", "rating_label") if c in df.columns]
    # 逐一方案
    for v in experiments:
        # 載入 artifact 與 schema
        tf, schema = load_artifact(project_root / cfg["artifact_dir"], v)
        # 只 transform（不重新 fit）
        X = tf.transform(df)
        # 欄名與順序必須符合 schema
        require(list(X.columns) == [c["name"] for c in schema["columns"]], f"{v} 輸出與 schema 不一致")
        # 不可有缺失或無限值
        require(bool(np.isfinite(X.to_numpy(dtype="float64")).all()), f"{v} 輸出含缺失或無限值")
        # 識別欄位（含原始列位置）
        rows = df[id_cols].copy()
        # 加入原始列位置
        rows.insert(0, "row_number", np.arange(len(df), dtype="int64"))
        # 輸出
        paths = export_transform(X, rows, out_dir, v, input_path.stem)
        # 記錄結果
        log(summary, f"[5.T 轉換]     {v}：{X.shape[0]:,} × {X.shape[1]}（schema {schema['schema_hash'][:12]}…）→ {paths[0].relative_to(project_root)}")
    # 提示輸出資料夾
    print(f"Step 5 transform 輸出：{out_dir}")
    # 回傳輸出資料夾
    return out_dir


def _log_qc(summary, qc_frame, statuses=("FAIL", "WARN")):
    """逐列記錄 QC 中指定狀態的項目。"""
    # 篩選指定狀態
    for _, row in qc_frame[qc_frame["status"].isin(statuses)].iterrows():
        # 記錄單一項目
        log(summary, f"    {row['status']} {row['check_id']}（{row['step']}／{row['experiment']}／{row['dataset']}）{row['message']}：{row['actual']}")


def _stop_if_fail(summary, qc_frame, report_dir, run_id, label):
    """QC 有 FAIL → 記錄、保留失敗紀錄並停止（不發布）。"""
    # 沒有 FAIL 直接返回
    if not (qc_frame["status"] == "FAIL").any():
        # 返回
        return
    # 記錄失敗項目
    _log_qc(summary, qc_frame, ("FAIL",))
    # 寫入失敗紀錄
    path = write_model_qc_only(qc_frame, report_dir, run_id)
    # 停止
    raise RuntimeError(f"Step 6 {label} QC failed（QC：{path}）")


def latest_run_id(project_root, cfg):
    """找出最新一個已鎖定（含 Selected/selection.json）的 Step 6 run_id。"""
    # 模型根目錄
    model_root = Path(project_root) / cfg["model_dir"]
    # 已鎖定的 run 資料夾（名稱為時間戳記，可直接排序）
    runs = sorted(p.name for p in model_root.glob("*") if (p / "Selected" / "selection.json").exists()) if model_root.exists() else []
    # 沒有任何 run
    require(bool(runs), f"找不到已鎖定的 Step 6 run（請先執行 --step 6 --mode train）：{model_root}")
    # 回傳最新
    return runs[-1]


def run_step6(project_root=BASE_DIR, mode="all", experiments=None, run_id=None, summary=None):
    """Step 6：train（6.1–6.10，Test 不讀取）→ test（6.11，鎖定後）→ predict（6.12）；依步驟調度與失敗停止。"""
    # 未提供摘要清單時建立新清單（單獨執行 Step 6）
    summary = [] if summary is None else summary
    # 轉為 Path
    project_root = Path(project_root)
    # 讀取 Step 6 設定
    cfg = load_model_config(project_root / "config" / "model_training.json")
    # 分隔線
    log(summary, "=" * 70)
    # 記錄流程名稱
    log(summary, f"Step 6 模型訓練 Pipeline（mode={mode}，experiment={experiments or cfg['variants']}，run_id={run_id or '新建'}）")
    # 分隔線
    log(summary, "-" * 70)
    # train 或 all：先訓練並鎖定
    if mode in ("train", "all"):
        # 執行訓練（回傳新的 run_id）
        run_id = run_step6_train(project_root, cfg, experiments, summary)
    # test / predict 未指定 run_id 時使用最新鎖定版本
    run_id = run_id or latest_run_id(project_root, cfg)
    # test 或 all：鎖定後才讀 Test
    if mode in ("test", "all"):
        # 執行 Test 評估
        run_step6_test(project_root, cfg, run_id, summary)
    # predict 或 all：未知評分推論
    if mode in ("predict", "all"):
        # 執行 Predict 推論
        run_step6_predict(project_root, cfg, run_id, summary)
    # 提示報表資料夾
    print(f"Step 6 報表資料夾：{project_root / cfg['report_dir'] / run_id}")
    # 提示模型資料夾
    print(f"Step 6 模型資料夾：{project_root / cfg['model_dir'] / run_id}")
    # 回傳 run_id
    return run_id


def run_step6_train(project_root, cfg, experiments, summary):
    """train 模式：輸入驗證 → 6.1–6.10 → 折 / 輸出 QC → 保存並重新載入 SelectedBundle → 發布；回傳 run_id。"""
    # 執行編號（以時間戳記隔離實驗）
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 報表根目錄（失敗紀錄使用）
    report_root = project_root / cfg["report_dir"]
    # 只指定部分方案時覆寫
    variants = [v for v in cfg["variants"] if experiments is None or v in experiments]
    # ---- 6.0 讀取輸入（只讀 Train / Validation；Test 不讀取）----
    inputs = load_model_inputs(project_root, cfg, splits=("Train", "Validation"))
    # 逐一記錄輸入
    for name in inputs["splits"]:
        # 記錄筆數
        log(summary, f"[6.0 輸入]     {name:<10} 原始 {inputs['raw'][name].shape[0]:,} × {inputs['raw'][name].shape[1]}｜"
                     + "｜".join(f"{v} {inputs['features'][v][name].shape[1]} 欄" for v in cfg["variants"]))  # 各方案欄數
    # 輸入驗證（QC89–QC94）
    qc_in = validate_model_inputs(inputs, cfg)
    # 記錄結果
    log(summary, f"[6.0 輸入驗證] {qc_in.counts()}")
    # FAIL 即停止
    _stop_if_fail(summary, qc_in.to_frame(), report_root, run_id, "input")
    # ---- 6.1–6.10 ----
    out = run_training(inputs, cfg, run_id, lambda m: log(summary, m), variants)
    # 保存 Train 房東陣列（報表使用）
    out["train_groups"] = inputs["raw"]["Train"][cfg["group"]].to_numpy()
    # Train y
    y_tr = inputs["y"]["Train"].astype("int64").to_numpy()
    # Validation y
    y_va = inputs["y"]["Validation"].astype("int64").to_numpy()
    # 折驗證（QC94–QC97）
    qc_fold = validate_folds(out["folds"], out["fold_cache"], inputs["raw"]["Train"], y_tr, cfg)
    # 調參契約驗證（QC105：A1 四組、20 候選、anchor、共用五折、AP low 排序、完整記錄）
    qc_tune = validate_tuning(out["results"], out["specs"], out["folds"], cfg, project_root)
    # 記錄結果
    log(summary, f"[6.QC 調參]    QC105 {qc_tune.counts()}")
    # 輸出驗證（QC97–QC100）
    qc_out = validate_outputs(out["results"], inputs, cfg, out["baseline"].query("dataset == 'Validation'"),
                              {v: inputs["features"][v]["Validation"].to_numpy(dtype="float64") for v in cfg["variants"]})  # Validation 矩陣
    # 記錄結果
    log(summary, f"[6.QC 折/輸出] folds {qc_fold.counts()}｜output {qc_out.counts()}")
    # 合併 QC
    qc_all = pd.concat([qc_in.to_frame(), qc_fold.to_frame(), qc_tune.to_frame(), qc_out.to_frame()], ignore_index=True)
    # FAIL 即停止（不發布）
    _stop_if_fail(summary, qc_all, report_root, run_id, "train")
    # ---- 鎖定 SelectedBundle（暫存）並重新載入驗證 ----
    stage = staging_dir(project_root, cfg, run_id)
    # 選定候選
    best = out["best"]
    # 保存組合（暫存）
    _, bundle_sha = save_bundle(out["bundle"], stage / "models" / "Selected",
                                {"selection_rule": "rank_sum(macro_f1 desc, brier asc) → ap_low → balanced_accuracy → log_loss → experiment_id",
                                 "validation_metrics": {k: best.metrics["tuned_best"][k] for k in
                                                        ("macro_f1", "balanced_accuracy", "recall_low", "precision_low", "ap_low", "brier_low", "log_loss", "accuracy")},
                                 "validation_mean_p_low": float(best.validation_predictions["chosen"].mean()),
                                 "config_snapshot": "training_config.json"})  # 選模紀錄
    # 重新載入（核對指紋）
    reloaded, _, _ = load_bundle(stage / "models" / "Selected")
    # 組合驗證（QC102、QC104）
    qc_bundle = validate_bundle(out["bundle"], reloaded, inputs["X_raw"]["Validation"], y_va, best.validation_predictions["chosen"], cfg)
    # 記錄結果
    log(summary, f"[6.10 鎖定]    model_bundle sha256={bundle_sha[:16]}…｜{qc_bundle.counts()}")
    # 合併 QC
    qc_all = pd.concat([qc_all, qc_bundle.to_frame()], ignore_index=True)
    # 組合驗證 FAIL → 清除暫存後停止
    if (qc_all["status"] == "FAIL").any():
        # 刪除暫存
        shutil.rmtree(stage, ignore_errors=True)
        # 停止
        _stop_if_fail(summary, qc_all, report_root, run_id, "bundle")
    # ---- 發布（Test 尚未讀取）----
    report_dir, model_dir, n_files = publish_train(project_root, cfg, run_id, stage, out, inputs, y_va, qc_all, bundle_sha)
    # 記錄發布
    log(summary, f"[6.10 發布]    run_id={run_id}，共 {n_files} 個檔案 → {report_dir.relative_to(project_root)}、{model_dir.relative_to(project_root)}")
    # 列出警告
    _log_qc(summary, qc_all, ("WARN",))
    # 回傳 run_id
    return run_id


def run_step6_test(project_root, cfg, run_id, summary):
    """test 模式（6.11）：先驗證鎖定的 SelectedBundle，再讀取 Test；只 transform / predict_proba / 同一閾值。"""
    # 報表資料夾
    report_dir = project_root / cfg["report_dir"] / run_id
    # 載入鎖定組合（核對指紋）
    bundle, selection, sha = load_bundle(project_root / cfg["model_dir"] / run_id / "Selected")
    # QC101：先鎖定後 Test
    qc_lock = validate_test_lock(selection, sha, test_loaded_before_lock=False)
    # FAIL 即停止（尚未讀取 Test）
    _stop_if_fail(summary, qc_lock.to_frame(), project_root / cfg["report_dir"], run_id, "test lock")
    # 記錄鎖定資訊
    log(summary, f"[6.11 鎖定]    {bundle.experiment_id}（{bundle.calibration_method}，t={bundle.threshold_low:.2f}）locked_at {selection['locked_at']}")
    # 鎖定確認後才讀取 Test（Train 只供 Dummy 基準）
    inputs = load_model_inputs(project_root, cfg, splits=("Train", "Test"))
    # 輸入驗證
    qc_in = validate_model_inputs(inputs, cfg)
    # 改為 test 階段標記
    qc_in.stage = "test_input"
    # 更新列的 stage
    for r in qc_in.rows:
        # 標記
        r["stage"] = "test_input"
    # FAIL 即停止
    _stop_if_fail(summary, qc_in.to_frame(), project_root / cfg["report_dir"], run_id, "test input")
    # Test y
    y_te = inputs["y"]["Test"].astype("int64").to_numpy()
    # 選定模型 Test 低分機率
    p_te = predict_p_low(bundle, inputs["X_raw"]["Test"])
    # 凍結閾值指標
    m_best = evaluate(y_te, p_te, bundle.threshold_low)
    # 參考：0.5 閾值
    m_05 = evaluate(y_te, p_te, cfg["threshold"]["default"])
    # 三種 Dummy 基準（以鎖定規則在 Test 評估）
    v0 = bundle.variant
    # 基準評估
    baseline, _ = evaluate_baselines(inputs["features"][v0]["Train"], inputs["y"]["Train"].astype("int64").to_numpy(),
                                     {"Test": (inputs["features"][v0]["Test"], y_te)}, cfg["random_state"], cfg["baselines"], cfg["threshold"]["default"])  # 基準
    # Validation 對照（凍結時記錄）
    val = selection.get("validation_metrics", {})
    # 組合 Test 指標表
    rows = [{"experiment_id": bundle.experiment_id, "role": "selected (frozen threshold)", "dataset": "Test", **m_best},
            {"experiment_id": bundle.experiment_id, "role": "selected (t=0.50 reference)", "dataset": "Test", **m_05},
            {"experiment_id": bundle.experiment_id, "role": "selected (Validation, for comparison)", "dataset": "Validation", "threshold_low": bundle.threshold_low, **val}]
    # 加入基準
    rows += [{"role": f"baseline {r['strategy']}", **r.drop(labels=["model_name", "strategy"]).to_dict()} for _, r in baseline.iterrows()]
    # 轉為 DataFrame
    test_table = pd.DataFrame(rows)
    # Test 重用註記（前次已檢視，不是全新獨立驗證）
    reuse = cfg.get("test_reuse", {})
    # 加入註記欄
    test_table["test_set_status"] = test_table["dataset"].map(
        lambda d: ("reused: " + reuse.get("note", "")) if d == "Test" and reuse.get("reused") else "")  # 只標在 Test 列
    # 方向檢查（QC102）
    qc_dir = validate_test_direction(m_best, bundle)
    # 合併 Test QC
    qc_test = pd.concat([qc_lock.to_frame(), qc_in.to_frame(), qc_dir.to_frame()], ignore_index=True)
    # 輸出
    paths = export_test(project_root, report_dir, run_id, test_table, build_test_figures(bundle, y_te, p_te), qc_test, cfg,
                        {"experiment_id": bundle.experiment_id, "threshold_low": bundle.threshold_low, "metrics": m_best,
                         "test_reuse": reuse,
                         "baselines": baseline[["experiment_id", "macro_f1", "balanced_accuracy", "brier_low"]].to_dict(orient="records")})  # Test 摘要
    # 記錄結果
    log(summary, f"[6.11 Test]    {bundle.experiment_id} t={bundle.threshold_low:.2f}：Acc {m_best['accuracy']:.4f}｜BA {m_best['balanced_accuracy']:.4f}"
                 f"｜Macro F1 {m_best['macro_f1']:.4f}｜低分 Recall {m_best['recall_low']:.4f}｜AP {m_best['ap_low']:.4f}｜Brier {m_best['brier_low']:.4f}")
    # 逐一記錄基準
    for _, r in baseline.iterrows():
        # 記錄
        log(summary, f"    基準 {r['experiment_id']} {r['strategy']:<13} Acc {r['accuracy']:.4f}｜BA {r['balanced_accuracy']:.4f}｜Macro F1 {r['macro_f1']:.4f}｜Brier {r['brier_low']:.4f}")
    # 記錄輸出
    log(summary, f"[6.11 輸出]    {len(paths)} 個檔案（Tables/test_metrics.csv、Figures/08_test_selected.png、qc_report、manifest）")
    # 列出警告
    _log_qc(summary, qc_test, ("WARN",))
    # 回傳指標
    return m_best


def run_step6_predict(project_root, cfg, run_id, summary):
    """predict 模式（6.12）：載入 SelectedBundle → 驗證 → transform → 3,752 筆機率與類別（保留 id / host_id / 列序）。"""
    # 報表資料夾
    report_dir = project_root / cfg["report_dir"] / run_id
    # 載入鎖定組合（核對指紋）
    bundle, selection, sha = load_bundle(project_root / cfg["model_dir"] / run_id / "Selected")
    # 讀取 Predict
    inputs = load_model_inputs(project_root, cfg, splits=("Predict",))
    # 輸入驗證（含 Predict 無 y）
    qc_in = validate_model_inputs(inputs, cfg)
    # 更新列的 stage
    for r in qc_in.rows:
        # 標記
        r["stage"] = "predict_input"
    # FAIL 即停止
    _stop_if_fail(summary, qc_in.to_frame(), project_root / cfg["report_dir"], run_id, "predict input")
    # 既有 split 的房東集合
    sm = inputs["split_manifest"]
    # Train / Validation / Test 房東
    seen = set(sm.loc[sm["dataset_split"].isin(["Train", "Validation", "Test"]), "host_id"])
    # 推論
    pred = predict_rows(bundle, inputs["X_raw"]["Predict"], inputs["rows"]["Predict"], seen_hosts=seen)
    # 另一路徑：Step 5 已處理 Predict 特徵 → 同一模型與校準
    p_alt = apply_calibration(extract_p_low(bundle.model, inputs["features"][bundle.variant]["Predict"].to_numpy(dtype="float64")), bundle.calibrator)
    # Predict 驗證（QC98、QC103、QC104、WARN）
    qc_pred = validate_predict(pred, inputs["rows"]["Predict"], cfg, seen, selection.get("validation_mean_p_low", float("nan")), p_from_features=p_alt)
    # 合併 QC
    qc_all = pd.concat([qc_in.to_frame(), qc_pred.to_frame()], ignore_index=True)
    # FAIL 即停止（不輸出預測）
    _stop_if_fail(summary, qc_all, project_root / cfg["report_dir"], run_id, "predict")
    # 輸出
    paths = export_predict(project_root, cfg, project_root / cfg["prediction_dir"] / run_id, report_dir, run_id, pred, qc_all,
                           {"experiment_id": bundle.experiment_id, "threshold_low": bundle.threshold_low, "rows": len(pred),
                            "predicted_low": int((pred["predicted_rating_label"] == 0).sum()),
                            "host_seen_rows": int(pred["host_seen_in_split"].sum()), "mean_prob_low": float(pred["prob_low"].mean())})  # Predict 摘要
    # 記錄結果
    log(summary, f"[6.12 Predict] {len(pred):,} 筆：預測低分 {int((pred['predicted_rating_label'] == 0).sum()):,}／高分 {int((pred['predicted_rating_label'] == 1).sum()):,}"
                 f"｜平均 prob_low {pred['prob_low'].mean():.4f}｜已見房東房源 {int(pred['host_seen_in_split'].sum()):,}")
    # 記錄輸出
    log(summary, f"[6.12 輸出]    {paths[0].relative_to(project_root)}")
    # 列出警告
    _log_qc(summary, qc_all, ("WARN",))
    # 回傳預測
    return pred


def parse_args():
    """解析命令列參數：--step all / 4 / 5 / 6；Step 5、6 另有 --mode、--experiment、--input、--run-id。"""
    # 建立參數解析器
    parser = argparse.ArgumentParser(description="Airbnb Step 1–6 Pipeline")
    # 執行範圍參數
    parser.add_argument("--step", choices=["all", "4", "5", "6"], default="all",
                        help="all：執行 Step 1–6；4：只執行 Step 4；5：只執行 Step 5；6：只執行 Step 6（讀既有 Step 5 產物）")
    # Step 5 / 6 模式
    parser.add_argument("--mode", choices=["fit", "transform", "train", "test", "predict", "all"], default=None,
                        help="Step 5：fit / transform（預設 fit）；Step 6：train / test / predict / all（預設 all）")
    # Step 5 / 6 方案
    parser.add_argument("--experiment", choices=["all"] + VARIANTS, default="all", help="all 或 A1 / A2 / B1 / B2（Step 6 只接受 all / A1）")
    # transform 輸入檔
    parser.add_argument("--input", default=None, help="transform 模式的輸入 CSV（清洗後 18 欄、split 20 欄或 Raw 22 欄）")
    # Step 6 run_id
    parser.add_argument("--run-id", default=None, help="Step 6 test / predict 使用的 run_id（省略時取最新已鎖定版本）")
    # 回傳解析結果
    return parser.parse_args()


# 僅在直接執行本檔案時才啟動流程（被 import 時不執行）
if __name__ == "__main__":
    # 設定主控台以 UTF-8 輸出
    sys.stdout.reconfigure(encoding="utf-8")
    # 解析參數
    args = parse_args()
    # 嘗試執行主流程
    try:
        # 只執行 Step 4（analysis mode：直接讀既有 Train）
        if args.step == "4":
            # 呼叫 Step 4
            run_step4(BASE_DIR)
        # 只執行 Step 5（讀既有 split，不重新切分）
        elif args.step == "5":
            # 方案清單
            experiments = VARIANTS if args.experiment == "all" else [args.experiment]
            # 呼叫 Step 5（預設 fit 模式）
            run_step5(BASE_DIR, args.mode or "fit", experiments, input_path=args.input)
        # 只執行 Step 6（讀既有 Step 5 產物）
        elif args.step == "6":
            # Step 6 只接受 train / test / predict / all
            require((args.mode or "all") in ("train", "test", "predict", "all"), "Step 6 的 --mode 只能是 train / test / predict / all")
            # Step 6 修訂版只接受 A1（all 也只展開 A1 四組）
            require(args.experiment in ("all", "A1"), "Step 6 的 --experiment 只能是 all / A1（修訂版僅使用 A1 特徵方案）")
            # 方案清單（all 表示設定中的 A1）
            experiments = None if args.experiment == "all" else [args.experiment]
            # 呼叫 Step 6
            run_step6(BASE_DIR, args.mode or "all", experiments, run_id=args.run_id)
        # 預設執行完整 Step 1–6
        else:
            # 呼叫主函式
            main()
    # 任一品質關卡失敗會拋出 ValueError、AssertionError 或 RuntimeError
    except (ValueError, AssertionError, RuntimeError) as err:
        # 輸出錯誤訊息，提醒回查原始資料與規則
        print(f"\n流程停止：{err}", file=sys.stderr)
        # 以非 0 結束代碼離開，表示執行失敗
        sys.exit(1)
