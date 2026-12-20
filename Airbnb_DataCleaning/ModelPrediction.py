# -*- coding: utf-8 -*-
# =============================================================================
# ModelPrediction.py
# 用途：Step 6.11 / 6.12 推論：載入可信 SelectedBundle（核對 selection.json 指紋）
#       → 驗證原始 14 欄 X → 凍結 Step 5 轉換器 transform → 模型 p_low → 校準 → 閾值分類
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架（第 9 節 6.11、6.12）
# 原則：不做 fit、不調參；未知標籤不得填成真實 y；保留 id / host_id 與原始列序
# =============================================================================

# 匯入 json，用於讀取 selection.json
import json
# 匯入 Path，用於處理路徑
from pathlib import Path

# 匯入 joblib，用於載入模型組合
import joblib
# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於整理輸出
import pandas as pd

# 從 Step 5 模組匯入檔案雜湊
from FeatureEngineering import file_sha256

# 模型組合檔名
BUNDLE_FILE = "model_bundle.joblib"
# 選模紀錄檔名
SELECTION_FILE = "selection.json"


def load_bundle(selected_dir):
    """載入本專案產生的可信 model_bundle.joblib，並核對 selection.json 指紋；回傳 (bundle, selection, sha256)。"""
    # 轉為 Path
    selected_dir = Path(selected_dir)
    # 組合路徑
    bundle_path = selected_dir / BUNDLE_FILE
    # 選模紀錄路徑
    selection_path = selected_dir / SELECTION_FILE
    # 兩者必須存在
    if not bundle_path.exists() or not selection_path.exists():
        # 拋出錯誤
        raise ValueError(f"[ModelPrediction FAIL] 找不到已鎖定的 SelectedBundle：{selected_dir}（請先執行 --mode train）")
    # 讀取選模紀錄
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    # 計算組合指紋
    sha = file_sha256(bundle_path)
    # 指紋必須一致（避免載入被替換的檔案）
    if sha != selection.get("bundle_sha256"):
        # 拋出錯誤
        raise ValueError("[ModelPrediction FAIL] model_bundle.joblib 指紋與 selection.json 不一致")
    # 載入組合（只載入本專案產生的可信檔案）
    bundle = joblib.load(bundle_path)
    # 實驗 ID 必須一致
    if bundle.experiment_id != selection.get("experiment_id"):
        # 拋出錯誤
        raise ValueError("[ModelPrediction FAIL] SelectedBundle 的 experiment_id 與 selection.json 不一致")
    # 回傳
    return bundle, selection, sha


def validate_raw_input(X_raw, bundle):
    """驗證原始輸入包含 Step 5 schema 規定的 14 個輸入特徵。"""
    # 必要輸入欄位
    required = list(bundle.schema["input_features"])
    # 缺少的欄位
    missing = [c for c in required if c not in X_raw.columns]
    # 缺欄即 FAIL
    if missing:
        # 拋出錯誤
        raise ValueError(f"[ModelPrediction FAIL] 輸入缺少欄位：{missing}")
    # 回傳只含 14 欄的複本
    return X_raw[required].copy()


def predict(bundle, X_raw, rows, seen_hosts=None):
    """對原始 X 逐筆輸出 prob_low、prob_high、predicted_rating_label 與追溯欄位；回傳 DataFrame。"""
    # 驗證輸入
    X = validate_raw_input(X_raw, bundle)
    # 推論（transform → predict_proba → 校準 → 閾值）
    out = bundle.predict(X).reset_index(drop=True)
    # 類別名稱對照
    names = {int(k): v for k, v in bundle.class_mapping.items()}
    # 組合輸出
    result = pd.DataFrame({
        "row_number": rows["row_number"].to_numpy(dtype="int64"),                     # 原始列序
        "id": rows["id"].to_numpy(dtype="int64"),                                     # 房源 id
        "host_id": rows["host_id"].to_numpy(dtype="int64"),                           # 房東 id
        "prob_low": out["prob_low"].to_numpy(dtype="float64"),                        # 低分機率
        "prob_high": out["prob_high"].to_numpy(dtype="float64"),                      # 高分機率
        "predicted_rating_label": out["predicted_rating_label"].to_numpy(dtype="int64"),  # 依閾值的預測類別（不是實際評分）
        "predicted_class": out["predicted_rating_label"].map(names).to_numpy(),       # 類別名稱
        "experiment_id": bundle.experiment_id,                                        # 模型實驗 ID
        "calibration": bundle.calibration_method,                                     # 校準方式
        "threshold_low": bundle.threshold_low,                                        # 低分閾值
        "run_id": bundle.run_id,                                                      # 執行編號
    })  # 結束 DataFrame
    # 已見房東旗標（房東曾出現在 Train / Validation / Test）
    if seen_hosts is not None:
        # 加入旗標欄
        result["host_seen_in_split"] = result["host_id"].isin(seen_hosts).astype("int8")
    # 回傳
    return result


def predict_p_low(bundle, X_raw):
    """只回傳低分機率陣列（Test 評估使用）。"""
    # 驗證輸入後推論
    return np.asarray(bundle.predict_p_low(validate_raw_input(X_raw, bundle)), dtype="float64")
