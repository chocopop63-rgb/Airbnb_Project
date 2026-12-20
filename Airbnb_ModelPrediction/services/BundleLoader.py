# -*- coding: utf-8 -*-
# =============================================================================
# BundleLoader.py
# 用途：載入可信本機 artifact 並組成 SelectedBundle
#       Selected：ModelPrediction.load_bundle(selected_dir)（核對 selection.json 指紋）
#       Candidates：model.joblib + metadata.json + schema.json + calibrator.joblib（若有）
#                   + 同批次凍結的 Step5/A1/preprocessor.joblib → 重建 SelectedBundle
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.4 Step 5/6 整合規則、QC7-01）
# 原則：以 SHA256、schema_hash、run_id 驗證相容性；raw 時校準器必須為 None；
#       任何缺檔或不符直接拋出錯誤，不得默默回退；不接受使用者上傳 pickle / joblib
# =============================================================================

# 匯入 json，用於讀取 metadata / schema
import json

# 匯入 Settings（匯入時即把 TrainingRoot 加入 sys.path，須在訓練模組之前）
from services import Settings  # noqa: F401
# 匯入 joblib，用於載入可信本機 artifact
import joblib

# 從訓練專案匯入檔案雜湊函式
from FeatureEngineering import file_sha256
# 從訓練專案匯入校準方法名稱
from ModelCalibration import RAW, SIGMOID
# 從訓練專案匯入 Selected 載入函式
from ModelPrediction import load_bundle
# 從訓練專案匯入 SelectedBundle 類別（候選重建使用相同推論邏輯）
from ModelTraining import SelectedBundle


class BundleError(Exception):
    """Bundle 驗證失敗（訊息不含絕對路徑）。"""


def verify_sha(path, expected, label):
    """檔案必須存在且 SHA256 與註冊表一致。"""
    # 檔案必須存在
    if not path.exists():
        # 缺檔即失敗
        raise BundleError(f"{label} 缺少檔案 {path.name}")
    # 計算實際雜湊
    actual = file_sha256(path)
    # 雜湊必須一致
    if actual != expected:
        # 不一致即失敗
        raise BundleError(f"{label} 的 {path.name} SHA256 不符（{actual[:12]}… ≠ {expected[:12]}…）")


def load_step5_transformer(step5_dir, expected_sha):
    """載入同批次凍結的 Step 5 A1 轉換器與 schema（核對 SHA256）。"""
    # 轉換器路徑
    pre_path = step5_dir / "preprocessor.joblib"
    # 核對雜湊
    verify_sha(pre_path, expected_sha, "Step5/A1")
    # 載入轉換器（只載入本機可信檔案）
    transformer = joblib.load(pre_path)
    # 讀取 Step 5 schema
    schema = json.loads((step5_dir / "schema.json").read_text(encoding="utf-8"))
    # 回傳
    return transformer, schema


def check_common(bundle, entry, registry):
    """共同檢查：run_id、schema_hash、特徵數、校準方式、閾值、類別順序。"""
    # 實驗 ID 一致
    if bundle.experiment_id != entry["experiment_id"]:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 的 experiment_id 不符")
    # 方案必須是 A1
    if bundle.variant != registry["variant"]:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 不是 {registry['variant']} 方案")
    # schema_hash 一致
    if bundle.schema.get("schema_hash") != registry["schema_hash"]:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 的 schema_hash 不符")
    # 特徵數一致（124）
    if len(bundle.feature_columns()) != registry["n_features"]:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 特徵數不是 {registry['n_features']}")
    # 轉換器輸出欄位與 schema 欄位一致（名稱與順序）
    if list(bundle.transformer.selected_features_) != bundle.feature_columns():
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 轉換器欄位與 schema 不一致")
    # 校準方式一致
    if bundle.calibration_method != entry["calibration"]:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 校準方式不符")
    # raw 時校準器必須為 None；sigmoid 時必須存在
    if (entry["calibration"] == RAW) != (bundle.calibrator is None):
        # 失敗
        raise BundleError(f"{entry['experiment_id']} 校準器與校準方式不一致")
    # 閾值一致（使用原始值，不可改為 0.5）
    if abs(bundle.threshold_low - float(entry["threshold_low"])) > 1e-12:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} threshold_low 不符")
    # 模型類別必須是 [0, 1]（依 classes_ 取 label=0 的機率）
    if [int(c) for c in bundle.model.classes_] != [0, 1]:
        # 失敗
        raise BundleError(f"{entry['experiment_id']} classes_ 不是 [0, 1]")


def load_selected(selected_dir, entry, registry):
    """載入 Selected：既有 load_bundle 核對 selection.json，再核對註冊表雜湊與版本。"""
    # 核對註冊表記錄的 bundle 雜湊
    verify_sha(selected_dir / "model_bundle.joblib", entry["files"]["model_bundle.joblib"], entry["experiment_id"])
    # 使用既有函式載入（內含 selection.json 指紋與 experiment_id 檢查）
    bundle, selection, _ = load_bundle(selected_dir)
    # 選模紀錄的 run_id 必須是固定批次
    if selection.get("run_id") != registry["run_id"]:
        # 失敗
        raise BundleError("Selected 的 run_id 與註冊表不符")
    # Bundle 內的 run_id 必須是固定批次
    if bundle.run_id != registry["run_id"]:
        # 失敗
        raise BundleError("SelectedBundle.run_id 與註冊表不符")
    # 共同檢查
    check_common(bundle, entry, registry)
    # 回傳
    return bundle


def load_candidate(candidate_dir, entry, registry, transformer, step5_schema):
    """重建候選 SelectedBundle：核對每個檔案雜湊、metadata 與 schema 相容性。"""
    # 實驗 ID
    eid = entry["experiment_id"]
    # 逐一核對註冊表列出的檔案
    for name, sha in entry["files"].items():
        # 核對雜湊
        verify_sha(candidate_dir / name, sha, eid)
    # raw 候選不得有校準器檔案
    if entry["calibration"] == RAW and (candidate_dir / "calibrator.joblib").exists():
        # 失敗
        raise BundleError(f"{eid} 為 raw 卻存在 calibrator.joblib")
    # 讀取 metadata
    metadata = json.loads((candidate_dir / "metadata.json").read_text(encoding="utf-8"))
    # 讀取候選 schema
    schema = json.loads((candidate_dir / "schema.json").read_text(encoding="utf-8"))
    # metadata 的 run_id 必須是固定批次
    if metadata.get("run_id") != registry["run_id"] or schema.get("step6_run_id") != registry["run_id"]:
        # 失敗
        raise BundleError(f"{eid} 的 run_id 與註冊表不符")
    # 候選 schema 欄位必須與 Step 5 凍結 schema 完全相同
    if [c["name"] for c in schema["columns"]] != [c["name"] for c in step5_schema["columns"]]:
        # 失敗
        raise BundleError(f"{eid} schema 欄位與 Step5/A1 不一致")
    # 候選 schema 的 Step 5 run_id 必須與凍結轉換器相同
    if schema.get("run_id") != step5_schema.get("run_id"):
        # 失敗
        raise BundleError(f"{eid} 不是由同批次 Step5/A1 轉換器訓練")
    # 載入模型（只載入本機可信檔案）
    model = joblib.load(candidate_dir / "model.joblib")
    # sigmoid 時載入校準器，raw 時為 None
    calibrator = joblib.load(candidate_dir / "calibrator.joblib") if metadata["calibration"] == SIGMOID else None
    # 以 SelectedBundle 重建（與 Selected 相同的 transform → p_low → 校準 → 閾值邏輯）
    bundle = SelectedBundle(transformer=transformer, model=model, calibrator=calibrator,
                            calibration_method=metadata["calibration"], threshold_low=metadata["threshold_low"],
                            class_mapping=registry["class_mapping"], schema=schema, run_id=metadata["run_id"],
                            experiment_id=metadata["experiment_id"], variant=metadata["variant"],
                            model_name=metadata["model_name"], weight_strategy=metadata["weight_strategy"],
                            params=metadata["params"])  # 結束建構
    # 共同檢查
    check_common(bundle, entry, registry)
    # 回傳
    return bundle
