# -*- coding: utf-8 -*-
# =============================================================================
# ModelTraining.py
# 用途：Step 6.1–6.5、6.10 調度：讀取 Step 3 / Step 5 輸入 → 建立 Dummy、XGBoost、LightGBM
#       → 產生 balanced 權重 → 初始模型 → 群組 CV 調參 → OOF 校準 → Validation 閾值 → 選模與凍結
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架 修訂版（第 4、5、6、9 節；A1 單一特徵方案，四組實驗）
# 原則：不改寫 split 與 Feature CSV；train 模式不讀取 Test；
#       權重統一以 sample_weight 實作（scale_pos_weight=1，不疊加 class_weight）
# =============================================================================

# 匯入 hashlib，用於計算模型與資料指紋
import hashlib
# 匯入 json，用於讀取設定檔
import json
# 匯入 pickle，用於估算模型序列化大小
import pickle
# 匯入 time，用於記錄訓練秒數
import time
# 匯入 Path，用於處理路徑
from pathlib import Path

# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於讀取 CSV 與整理報表
import pandas as pd
# 匯入 LightGBM 分類器
from lightgbm import LGBMClassifier
# 匯入 XGBoost 分類器
from xgboost import XGBClassifier

# 從 Step 5 模組匯入設定讀取、split 讀檔、特徵清單與檔案雜湊
from FeatureEngineering import file_sha256, input_features, load_config as load_feature_config, read_split
# 從 Step 5 報表模組匯入 artifact 載入函式
from FeatureReporting import load_artifact
# 從校準模組匯入校準、比較與閾值函式
from ModelCalibration import RAW, SIGMOID, apply_calibration, compare_calibration, fit_calibrator, select_threshold, threshold_grid, threshold_sweep
# 從評估模組匯入指標函式
from ModelEvaluation import LOW, evaluate, evaluate_baselines, extract_p_low, predict_label, summarize_folds
# 從調參模組匯入群組折、折內特徵工程、調參與 OOF
from ModelTuning import build_fold_cache, make_group_folds, make_oof, tune

# 讀取 Rows CSV 的型態契約（rating_label 允許空值）
ROW_DTYPES = {"row_number": "int64", "id": "int64", "host_id": "int64", "dataset_split": "str", "rating_label": "Int64"}
# 模型名稱顯示對照
MODEL_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}


# -----------------------------------------------------------------------------
# 一、設定與輸入
# -----------------------------------------------------------------------------

def load_config(path):
    """讀取 Step 6 設定檔並檢查必要鍵值。"""
    # 以 UTF-8 讀取 JSON
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    # 必要鍵值（07 文件第 10 節建議結構）
    required = ["split_dir", "feature_dir", "step5_artifact_dir", "model_dir", "report_dir", "prediction_dir", "variants",
                "target", "group", "class_mapping", "baselines", "models", "weights", "random_state", "device", "cv",
                "tuning", "calibration", "threshold", "selection", "qc", "initial_params", "search_space"]  # 鍵值清單
    # 找出缺少的鍵值
    missing = [k for k in required if k not in cfg]
    # 缺鍵即 FAIL
    if missing:
        # 拋出錯誤
        raise ValueError(f"[ModelTraining FAIL] 設定檔缺少鍵值：{missing}")
    # 設定中的方案必須都在允許清單內（修訂版只允許 A1）
    if any(v not in cfg.get("allowed_variants", ["A1"]) for v in cfg["variants"]):
        # 拋出錯誤
        raise ValueError(f"[ModelTraining FAIL] variants 只允許 {cfg.get('allowed_variants', ['A1'])}：{cfg['variants']}")
    # 本專案只使用 CPU（降低環境差異）
    if cfg["device"] != "cpu":
        # 拋出錯誤
        raise ValueError("[ModelTraining FAIL] 本次期末報告規格限定 device=cpu")
    # 回傳設定
    return cfg


def config_hash(cfg):
    """以排序後 JSON 計算設定 SHA-256。"""
    # 序列化並雜湊
    return hashlib.sha256(json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def load_inputs(project_root, cfg, splits=("Train", "Validation")):
    """讀取指定 split 的原始 X / y、A1/B1 特徵矩陣、Rows、Step 5 artifact 與 manifest；回傳輸入字典。"""
    # 轉為 Path
    root = Path(project_root)
    # 讀取 Step 5 設定（折內重建轉換器需要）
    feature_cfg = load_feature_config(root / cfg["feature_config_path"])
    # 收集原始 split
    raw = {}
    # 收集特徵矩陣
    features = {v: {} for v in cfg["variants"]}
    # 收集 Rows
    rows = {}
    # 收集檔案指紋
    fingerprints = {}
    # 逐一 split
    for name in splits:
        # 原始 split 路徑
        p = root / cfg["split_dir"] / cfg["split_files"][name]
        # 不存在即 FAIL
        if not p.exists():
            # 拋出錯誤
            raise ValueError(f"[ModelTraining FAIL] 找不到 {name}：{p}（請先執行 Step 1–3）")
        # 依型態契約讀取
        raw[name] = read_split(p)
        # 記錄指紋
        fingerprints[f"split/{name}"] = {"path": p.relative_to(root).as_posix(), "sha256": file_sha256(p), "rows": len(raw[name])}
        # Rows 路徑
        rp = root / cfg["feature_dir"] / "Rows" / cfg["row_files"][name]
        # 讀取 Rows（UTF-8 BOM；空字串視為缺失）
        rows[name] = pd.read_csv(rp, encoding="utf-8-sig", dtype=ROW_DTYPES, keep_default_na=False, na_values=[""])
        # 記錄指紋
        fingerprints[f"rows/{name}"] = {"path": rp.relative_to(root).as_posix(), "sha256": file_sha256(rp), "rows": len(rows[name])}
        # 逐一方案
        for v in cfg["variants"]:
            # 特徵矩陣路徑
            fp = root / cfg["feature_dir"] / v / cfg["split_files"][name]
            # 讀取（全部為數值）
            features[v][name] = pd.read_csv(fp, encoding="utf-8-sig").astype("float64")
            # 記錄指紋
            fingerprints[f"features/{v}/{name}"] = {"path": fp.relative_to(root).as_posix(), "sha256": file_sha256(fp), "rows": len(features[v][name])}
    # 載入 Step 5 artifact（完整 Train 擬合的轉換器與 schema）
    artifacts = {v: load_artifact(root / cfg["step5_artifact_dir"], v) for v in cfg["variants"]}
    # 記錄 artifact 指紋
    for v in cfg["variants"]:
        # 轉換器路徑
        ap = root / cfg["step5_artifact_dir"] / v / "preprocessor.joblib"
        # 記錄指紋
        fingerprints[f"step5_artifact/{v}"] = {"path": ap.relative_to(root).as_posix(), "sha256": file_sha256(ap)}
    # Step 5 manifest 路徑
    mp = root / cfg["step5_manifest_path"]
    # 讀取 manifest（不存在時為 None，交由驗證 FAIL）
    step5_manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
    # split_manifest 路徑（只用 id / host_id / dataset_split 檢查房東互斥，不含 Test 特徵與標籤）
    smp = root / cfg["split_dir"] / "split_manifest.csv"
    # 讀取 split_manifest
    split_manifest = pd.read_csv(smp, dtype={"id": "int64", "host_id": "int64", "dataset_split": "str"}, usecols=["id", "host_id", "dataset_split"])
    # 原始 14 欄 X（allowlist）
    X_raw = {n: df[input_features(feature_cfg)].copy() for n, df in raw.items()}
    # y（Int64，Predict 為空）
    y = {n: df[cfg["target"]].astype("Int64") for n, df in raw.items()}
    # 回傳輸入字典
    return {"raw": raw, "X_raw": X_raw, "y": y, "features": features, "rows": rows, "artifacts": artifacts,
            "step5_manifest": step5_manifest, "split_manifest": split_manifest, "feature_cfg": feature_cfg,
            "fingerprints": fingerprints, "splits": list(splits)}  # 輸入字典


# -----------------------------------------------------------------------------
# 二、模型、權重與實驗規格
# -----------------------------------------------------------------------------

def build_specs(cfg, variants=None):
    """A1 × XGBoost/LightGBM × none/balanced 的四組實驗規格（完整 ID 例如 A1-M02-B）；拒絕 A1 以外的方案。"""
    # 預設使用設定中的方案
    variants = list(variants or cfg["variants"])
    # 允許的方案（修訂版只允許 A1）
    allowed = cfg.get("allowed_variants", ["A1"])
    # 出現其他方案即 FAIL
    bad = [v for v in variants if v not in allowed]
    # 拒絕
    if bad:
        # 拋出錯誤
        raise ValueError(f"[ModelTraining FAIL] 本版只允許 {allowed} 進入訓練，拒絕：{bad}")
    # 收集規格
    specs = []
    # 逐一方案
    for v in variants:
        # 逐一演算法
        for m in cfg["models"]:
            # 逐一權重策略
            for w in cfg["weights"]:
                # 實驗 ID
                eid = f"{v}-{cfg['model_codes'][m]}-{cfg['weight_codes'][w]}"
                # 加入規格
                specs.append({"experiment_id": eid, "variant": v, "model_name": m, "weight_strategy": w})
    # 回傳清單
    return specs


def make_weights(y, mode):
    """balanced：N / (2 × 類別筆數)；none：回傳 None（不加權）。只依傳入的 fit y 計算。"""
    # 不加權
    if mode == "none":
        # 回傳 None
        return None
    # 平衡權重
    if mode == "balanced":
        # 轉為 int64 陣列
        y = np.asarray(y, dtype="int64")
        # 總筆數
        n = len(y)
        # 各類別筆數
        counts = {c: int((y == c).sum()) for c in (0, 1)}
        # 任一類別缺失無法計算
        if min(counts.values()) == 0:
            # 拋出錯誤
            raise ValueError(f"[ModelTraining FAIL] 權重計算時類別缺失：{counts}")
        # 每筆權重
        return np.array([n / (2 * counts[int(c)]) for c in y], dtype="float64")
    # 其他策略不支援
    raise ValueError(f"[ModelTraining FAIL] 不支援的權重策略：{mode}")


def build_model(model_name, params, cfg):
    """建立 XGBoost 或 LightGBM 分類器（CPU、固定 random_state；scale_pos_weight=1）。"""
    # XGBoost
    if model_name == "xgboost":
        # 建立分類器
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cpu",  # 目標與裝置
                             scale_pos_weight=1, random_state=cfg["random_state"], n_jobs=cfg.get("n_jobs", 4),     # 不加權正類、固定種子
                             **params)  # 超參數
    # LightGBM
    if model_name == "lightgbm":
        # 建立分類器（verbose=-1 關閉訓練訊息）
        return LGBMClassifier(objective="binary", random_state=cfg["random_state"], n_jobs=cfg.get("n_jobs", 4),     # 目標與種子
                              scale_pos_weight=1, deterministic=True, force_row_wise=True, verbose=-1,             # 可重現設定
                              **params)  # 超參數
    # 其他模型不支援
    raise ValueError(f"[ModelTraining FAIL] 不支援的模型：{model_name}")


def model_nbytes(model):
    """模型序列化後的位元組數（模型大小）。"""
    # pickle 後的長度
    return len(pickle.dumps(model))


def fit_full_train(spec, params, X, y, cfg):
    """以完整 Train 矩陣擬合模型（權重依完整 Train y 計算）；回傳 (模型, 資訊字典)。"""
    # 依 Train y 計算權重
    w = make_weights(y, spec["weight_strategy"])
    # 建立模型
    model = build_model(spec["model_name"], params, cfg)
    # 計時開始
    t0 = time.perf_counter()
    # 擬合
    model.fit(X, np.asarray(y, dtype="int64"), sample_weight=w)
    # 計時結束
    seconds = time.perf_counter() - t0
    # 回傳模型與資訊
    return model, {"fit_seconds": round(seconds, 4), "model_bytes": model_nbytes(model), "rows": int(len(y)),
                   "n_features": int(X.shape[1]), "weight_low": float(w[np.asarray(y) == 0][0]) if w is not None else 1.0,
                   "weight_high": float(w[np.asarray(y) == 1][0]) if w is not None else 1.0}  # 資訊字典


# -----------------------------------------------------------------------------
# 三、結果物件
# -----------------------------------------------------------------------------

class TrainingResult:
    """單一候選實驗的結果契約（07 文件第 4 節）。"""

    def __init__(self, spec):
        """以實驗規格建立空結果。"""
        # 實驗 ID
        self.experiment_id = spec["experiment_id"]
        # 特徵方案
        self.variant = spec["variant"]
        # 演算法
        self.model_name = spec["model_name"]
        # 權重策略
        self.weight_strategy = spec["weight_strategy"]
        # 最佳參數
        self.params = {}
        # 最佳參數的每折指標
        self.fold_metrics = []
        # OOF 低分機率
        self.oof_predictions = None
        # Validation 原始與校準後機率
        self.validation_predictions = {}
        # 指標（initial / tuned@0.5 / tuned@t）
        self.metrics = {}
        # 校準資訊（方法、校準器、比較表）
        self.calibration = {}
        # 選定閾值
        self.threshold = 0.5
        # 已擬合模型等 artifact
        self.artifact = {}
        # 特徵 schema
        self.schema = {}
        # 執行時間
        self.runtime = {}
        # QC 結果（由 ModelValidation 填入）
        self.qc_results = None
        # 警告
        self.warnings = []
        # 清冊片段
        self.manifest = {}
        # 調參試驗表
        self.trials = None
        # 閾值掃描表
        self.sweep = None
        # OOF 寫入次數
        self.oof_hits = None
        # 調參時最佳試驗的折指標（重現性比對）
        self.tune_best_folds = []

    def spec(self):
        """回傳實驗規格字典。"""
        # 規格
        return {"experiment_id": self.experiment_id, "variant": self.variant, "model_name": self.model_name, "weight_strategy": self.weight_strategy}


class SelectedBundle:
    """凍結的選定模型組合：Step 5 完整 Train 轉換器 + 模型 + 校準器（或 raw）+ threshold_low。"""

    def __init__(self, transformer, model, calibrator, calibration_method, threshold_low, class_mapping, schema, run_id,
                 experiment_id, variant, model_name, weight_strategy, params):
        """保存推論所需的全部物件與設定。"""
        # Step 5 轉換器（完整 Train 擬合）
        self.transformer = transformer
        # 已擬合模型
        self.model = model
        # 校準器（raw 時為 None）
        self.calibrator = calibrator
        # 校準方法（raw / sigmoid）
        self.calibration_method = calibration_method
        # raw 標誌
        self.is_raw = calibration_method == RAW
        # 低分閾值
        self.threshold_low = float(threshold_low)
        # 類別對照
        self.class_mapping = dict(class_mapping)
        # 特徵 schema（Step 5）
        self.schema = schema
        # 執行編號
        self.run_id = run_id
        # 實驗 ID
        self.experiment_id = experiment_id
        # 特徵方案
        self.variant = variant
        # 演算法
        self.model_name = model_name
        # 權重策略
        self.weight_strategy = weight_strategy
        # 最佳參數
        self.params = dict(params)

    def feature_columns(self):
        """schema 規定的欄名與順序。"""
        # 依 schema 取出欄名
        return [c["name"] for c in self.schema["columns"]]

    def transform(self, X_raw):
        """以凍結的 Step 5 轉換器轉換原始 14 欄 X，並核對 schema。"""
        # 只 transform（不 fit）
        X = self.transformer.transform(X_raw)
        # 欄名與順序必須符合 schema
        if list(X.columns) != self.feature_columns():
            # 拋出錯誤
            raise ValueError("[SelectedBundle FAIL] 轉換後欄位與 schema 不一致")
        # 回傳矩陣
        return X

    def predict_p_low(self, X_raw):
        """原始 14 欄 X → 轉換 → 模型 p_low → 校準（或 raw）。"""
        # 轉換為特徵矩陣
        X = self.transform(X_raw)
        # 依 classes_ 取出原始低分機率
        p_raw = extract_p_low(self.model, X.to_numpy(dtype="float64"))
        # 套用校準
        return apply_calibration(p_raw, self.calibrator)

    def predict(self, X_raw):
        """回傳 prob_low、prob_high 與 predicted_rating_label 的 DataFrame（索引沿用輸入）。"""
        # 低分機率
        p_low = self.predict_p_low(X_raw)
        # 組合輸出
        return pd.DataFrame({"prob_low": p_low, "prob_high": 1.0 - p_low,                    # 兩類機率
                             "predicted_rating_label": predict_label(p_low, self.threshold_low)},  # 依閾值分類
                            index=X_raw.index)  # 沿用原始索引


# -----------------------------------------------------------------------------
# 四、單一候選訓練流程
# -----------------------------------------------------------------------------

def fit_initial_and_evaluate(spec, inputs, cfg):
    """6.5：以起始參數與 full Train 124 欄矩陣擬合，Validation 只 predict_proba（閾值 0.5）；回傳 (指標列, p_val)。"""
    # 起始參數
    params = dict(cfg["initial_params"][spec["model_name"]])
    # Train 矩陣
    X_tr = inputs["features"][spec["variant"]]["Train"].to_numpy(dtype="float64")
    # Validation 矩陣
    X_va = inputs["features"][spec["variant"]]["Validation"].to_numpy(dtype="float64")
    # 擬合
    model, info = fit_full_train(spec, params, X_tr, inputs["y"]["Train"].astype("int64").to_numpy(), cfg)
    # Validation 低分機率
    p_val = extract_p_low(model, X_va)
    # 評估
    m = evaluate(inputs["y"]["Validation"].astype("int64").to_numpy(), p_val, cfg["threshold"]["default"])
    # 指標列
    row = {**spec, "stage": "initial", "dataset": "Validation", "params": json.dumps(params, sort_keys=True), **info, **m}
    # 回傳
    return row, p_val


def train_candidate(spec, inputs, fold_cache, cfg, log):
    """6.5–6.9：初始 → 調參 → OOF → 完整 Train → 校準比較 → 閾值；回傳 TrainingResult。"""
    # 建立結果物件
    res = TrainingResult(spec)
    # 計時開始
    t_all = time.perf_counter()
    # ---- 6.5 初始模型 ----
    initial_row, p_init = fit_initial_and_evaluate(spec, inputs, cfg)
    # 保存初始指標
    res.metrics["initial"] = initial_row
    # 記錄
    log(f"    [6.5 初始]   Macro F1 {initial_row['macro_f1']:.4f}｜BA {initial_row['balanced_accuracy']:.4f}｜低分 Recall {initial_row['recall_low']:.4f}｜AP {initial_row['ap_low']:.4f}")
    # ---- 6.7–6.8 群組 CV 調參 ----
    entries = fold_cache[spec["variant"]]
    # 隨機搜尋
    trials, best_params, best_folds = tune(spec, entries, cfg, build_model, make_weights, log=log)
    # 保存試驗表
    res.trials = trials
    # 保存最佳參數
    res.params = best_params
    # 保存調參時最佳試驗折指標
    res.tune_best_folds = best_folds
    # 取出最佳試驗列
    best_row = trials[trials["is_best"]].iloc[0]
    # 記錄最佳試驗（來源、AP、參數）
    log(f"    [6.8 調參]   最佳 trial {int(best_row['trial'])}（{best_row['candidate_source']}）cv AP {best_row['cv_ap_low_mean']:.4f}"
        f"｜AUC {best_row['cv_roc_auc_low_mean']:.4f}｜{json.dumps({k: best_params[k] for k in cfg['search_space'][spec['model_name']]}, sort_keys=True)}")
    # ---- OOF（最佳參數）----
    fold_metrics, oof, hits = make_oof(spec, best_params, entries, cfg, build_model, make_weights)
    # 保存折指標
    res.fold_metrics = fold_metrics
    # 保存 OOF
    res.oof_predictions = oof
    # 保存寫入次數
    res.oof_hits = hits
    # ---- 完整 Train 擬合（Step 5 完整 Train 矩陣）----
    X_tr = inputs["features"][spec["variant"]]["Train"].to_numpy(dtype="float64")
    # Validation 矩陣
    X_va = inputs["features"][spec["variant"]]["Validation"].to_numpy(dtype="float64")
    # Train y
    y_tr = inputs["y"]["Train"].astype("int64").to_numpy()
    # Validation y
    y_va = inputs["y"]["Validation"].astype("int64").to_numpy()
    # 擬合
    model, info = fit_full_train(spec, best_params, X_tr, y_tr, cfg)
    # 原始 Validation 機率
    p_raw = extract_p_low(model, X_va)
    # ---- 6.9 校準（只用 Train OOF）----
    calibrators = {m: fit_calibrator(oof, y_tr, m, cfg["calibration"]["logit_clip"]) for m in cfg["calibration"]["methods"]}
    # Validation 比較
    cal_table, cal_bins, chosen = compare_calibration(spec["experiment_id"], y_va, p_raw, calibrators, cfg["calibration"]["n_bins"], oof=(y_tr, oof))
    # 選定方法的 Validation 機率
    p_val = apply_calibration(p_raw, calibrators[chosen])
    # ---- 閾值 ----
    sweep = threshold_sweep(spec["experiment_id"], y_va, p_val, threshold_grid(cfg["threshold"]))
    # 選定閾值
    t_best, _ = select_threshold(sweep, cfg["threshold"]["default"])
    # 保存掃描表
    res.sweep = sweep
    # 保存閾值
    res.threshold = t_best
    # 保存校準資訊
    res.calibration = {"method": chosen, "calibrators": calibrators, "table": cal_table, "bins": cal_bins,
                       "params": calibrators[SIGMOID].params() if calibrators.get(SIGMOID) is not None else None}  # 校準資訊
    # 保存 Validation 機率
    res.validation_predictions = {"raw": p_raw, "chosen": p_val, "initial": p_init}
    # 調整後指標（0.5 與最佳 t）
    m05 = evaluate(y_va, p_val, cfg["threshold"]["default"])
    # 最佳閾值指標
    mt = evaluate(y_va, p_val, t_best)
    # CV 彙整
    cv = summarize_folds(fold_metrics)
    # 保存指標
    res.metrics["tuned_default"] = {**res.spec(), "stage": "tuned", "dataset": "Validation", "calibration": chosen, **info, **m05}
    # 保存最佳閾值指標
    res.metrics["tuned_best"] = {**res.spec(), "stage": "tuned", "dataset": "Validation", "calibration": chosen, **info, **mt}
    # 保存 CV 彙整
    res.metrics["cv"] = cv
    # 保存 artifact
    res.artifact = {"model": model, "calibrator": calibrators[chosen]}
    # 保存 schema（Step 5 schema）
    res.schema = inputs["artifacts"][spec["variant"]][1]
    # 執行時間
    res.runtime = {"total_seconds": round(time.perf_counter() - t_all, 2), "full_fit_seconds": info["fit_seconds"],
                   "model_bytes": info["model_bytes"]}  # 時間與大小
    # 低分 Recall 過低警告
    if mt["recall_low"] < cfg["qc"]["low_recall_warn"]:
        # 加入警告
        res.warnings.append(f"{spec['experiment_id']} 低分 Recall {mt['recall_low']:.4f} < {cfg['qc']['low_recall_warn']}")
    # 記錄
    log(f"    [6.9 校準]   {chosen}（Brier raw {cal_table.query('dataset==\"Validation\" and method==\"raw\"')['brier_low'].iloc[0]:.4f}"
        f" / sigmoid {cal_table.query('dataset==\"Validation\" and method==\"sigmoid\"')['brier_low'].iloc[0]:.4f}）"
        f"｜threshold_low={t_best:.2f}")
    # 記錄
    log(f"    [6.9 結果]   t=0.50 Macro F1 {m05['macro_f1']:.4f} → t={t_best:.2f} Macro F1 {mt['macro_f1']:.4f}｜BA {mt['balanced_accuracy']:.4f}"
        f"｜低分 Recall {mt['recall_low']:.4f}｜Brier {mt['brier_low']:.4f}｜{res.runtime['total_seconds']}s")
    # 回傳結果
    return res


# -----------------------------------------------------------------------------
# 五、選模與凍結（6.10）
# -----------------------------------------------------------------------------

def compare_models(results, baseline_val, cfg):
    """依 Macro F1（大→小）與 Brier（小→大）名次相加選模；平手依 AP、BA、Log Loss、ID。回傳比較表。"""
    # 收集列
    rows = []
    # 逐一候選
    for r in results:
        # 最佳閾值指標
        m = r.metrics["tuned_best"]
        # 加入列
        rows.append({"experiment_id": r.experiment_id, "variant": r.variant, "model_name": MODEL_LABELS[r.model_name],
                     "weight_strategy": r.weight_strategy, "calibration": r.calibration["method"], "threshold_low": r.threshold,
                     "macro_f1": m["macro_f1"], "brier_low": m["brier_low"], "ap_low": m["ap_low"], "roc_auc_low": m["roc_auc_low"],
                     "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"], "log_loss": m["log_loss"],
                     "recall_low": m["recall_low"], "precision_low": m["precision_low"], "recall_high": m["recall_high"],
                     "precision_high": m["precision_high"], "initial_macro_f1": r.metrics["initial"]["macro_f1"],
                     "tuned_macro_f1_at_0.5": r.metrics["tuned_default"]["macro_f1"],
                     "cv_ap_low_mean": r.metrics["cv"]["cv_ap_low_mean"], "cv_ap_low_std": r.metrics["cv"]["cv_ap_low_std"],
                     "cv_roc_auc_low_mean": r.metrics["cv"]["cv_roc_auc_low_mean"],
                     "cv_macro_f1_raw05_mean": r.metrics["cv"]["cv_macro_f1_mean"], "cv_macro_f1_raw05_std": r.metrics["cv"]["cv_macro_f1_std"],
                     "initial_roc_auc_low": r.metrics["initial"]["roc_auc_low"], "initial_ap_low": r.metrics["initial"]["ap_low"],
                     "best_trial_source": str(r.trials.loc[r.trials["is_best"], "candidate_source"].iloc[0]),
                     "params": json.dumps(r.params, sort_keys=True)})  # 參數
    # 比較表
    table = pd.DataFrame(rows)
    # Macro F1 名次（大者為 1）
    table["rank_macro_f1"] = table["macro_f1"].round(12).rank(ascending=False, method="min").astype(int)
    # Brier 名次（小者為 1）
    table["rank_brier"] = table["brier_low"].round(12).rank(ascending=True, method="min").astype(int)
    # 名次相加
    table["rank_sum"] = table["rank_macro_f1"] + table["rank_brier"]
    # 排序（名次和 → AP 高 → BA 高 → Log Loss 低 → ID 字典序）
    table = table.sort_values(["rank_sum", "ap_low", "balanced_accuracy", "log_loss", "experiment_id"],
                              ascending=[True, False, False, True, True], ignore_index=True)
    # 最終名次
    table.insert(0, "final_rank", np.arange(1, len(table) + 1))
    # 是否選定
    table["selected"] = table["final_rank"] == 1
    # 最佳 Dummy Macro F1（Validation）
    best_dummy_f1 = float(baseline_val["macro_f1"].max())
    # 最佳 Dummy Brier（Validation）
    best_dummy_brier = float(baseline_val["brier_low"].min())
    # 是否優於基準（分類）
    table["beats_baseline_macro_f1"] = table["macro_f1"] > best_dummy_f1
    # 是否優於基準（機率）
    table["beats_baseline_brier"] = table["brier_low"] < best_dummy_brier
    # 選擇理由
    table["reason"] = [("選定：名次和最小" if s else f"名次和 {rs}（F1 名次 {rf}、Brier 名次 {rb}）") +
                       ("" if bf and bb else "；未同時優於 Dummy 基準") for s, rs, rf, rb, bf, bb in
                       zip(table["selected"], table["rank_sum"], table["rank_macro_f1"], table["rank_brier"],
                           table["beats_baseline_macro_f1"], table["beats_baseline_brier"])]  # 理由文字
    # 回傳
    return table


def select_and_freeze(results, comparison, inputs, cfg, run_id):
    """取出名次第一的候選，組成 SelectedBundle（Step 5 完整 Train 轉換器 + 模型 + 校準 + 閾值）。"""
    # 選定 ID
    eid = str(comparison.loc[comparison["selected"], "experiment_id"].iloc[0])
    # 對應結果
    best = next(r for r in results if r.experiment_id == eid)
    # Step 5 轉換器與 schema
    transformer, schema = inputs["artifacts"][best.variant]
    # 建立凍結組合
    bundle = SelectedBundle(transformer=transformer, model=best.artifact["model"], calibrator=best.artifact["calibrator"],
                            calibration_method=best.calibration["method"], threshold_low=best.threshold,
                            class_mapping=cfg["class_mapping"], schema=schema, run_id=run_id, experiment_id=eid,
                            variant=best.variant, model_name=best.model_name, weight_strategy=best.weight_strategy,
                            params=best.params)  # 組合參數
    # 回傳組合與結果
    return bundle, best


def run_training(inputs, cfg, run_id, log, variants=None):
    """6.1–6.10 主流程（Test 不讀取）；回傳訓練結果字典。"""
    # Train 原始 X
    X_raw = inputs["X_raw"]["Train"]
    # Train y
    y_tr = inputs["y"]["Train"].astype("int64").to_numpy()
    # Validation y
    y_va = inputs["y"]["Validation"].astype("int64").to_numpy()
    # ---- 6.1 訓練目標 ----
    log(f"[6.1 目標]     rating_label 二元分類；事件=低分(0)；Train 低/高 {int((y_tr == 0).sum()):,}/{int((y_tr == 1).sum()):,}"
        f"（不平衡比 {(y_tr == 1).sum() / (y_tr == 0).sum():.2f}:1）")
    # ---- 6.2 基準模型（只跑一次，A1/B1 的 y 相同）----
    baseline, baseline_probs = evaluate_baselines(inputs["features"][cfg["variants"][0]]["Train"], y_tr,
                                                  {"Train": (inputs["features"][cfg["variants"][0]]["Train"], y_tr),
                                                   "Validation": (inputs["features"][cfg["variants"][0]]["Validation"], y_va)},
                                                  cfg["random_state"], cfg["baselines"], cfg["threshold"]["default"])  # 基準評估
    # 逐一記錄 Validation 基準
    for _, r in baseline[baseline["dataset"] == "Validation"].iterrows():
        # 記錄
        log(f"[6.2 基準]     {r['experiment_id']} {r['strategy']:<13} Acc {r['accuracy']:.4f}｜BA {r['balanced_accuracy']:.4f}"
            f"｜Macro F1 {r['macro_f1']:.4f}｜Brier {r['brier_low']:.4f}")
    # ---- 6.3–6.4 實驗規格 ----
    specs = build_specs(cfg, variants)
    # 記錄
    log(f"[6.3 規格]     {len(specs)} 組：{[s['experiment_id'] for s in specs]}")
    # ---- 6.7 群組折（所有候選共用）----
    folds = make_group_folds(X_raw, y_tr, inputs["raw"]["Train"][cfg["group"]].to_numpy(), cfg["cv"]["n_splits"],
                             cfg["random_state"], cfg["cv"].get("shuffle", True))  # 共用五折
    # 折內 Step 5 轉換（每方案每折擬合一次，供所有候選重用）
    fold_cache = build_fold_cache(X_raw, y_tr, folds, sorted({s["variant"] for s in specs}), inputs["feature_cfg"])
    # 記錄
    log(f"[6.7 群組折]   StratifiedGroupKFold(n_splits={cfg['cv']['n_splits']})；各折 val 筆數 {[len(v) for _, v in folds]}"
        f"；折內欄數 {[len(e['fit_columns']) for e in fold_cache[specs[0]['variant']]]}")
    # 收集候選結果
    results = []
    # 逐一候選
    for spec in specs:
        # 記錄候選
        log(f"  ▶ {spec['experiment_id']}（{MODEL_LABELS[spec['model_name']]}／{spec['weight_strategy']}）")
        # 訓練
        results.append(train_candidate(spec, inputs, fold_cache, cfg, log))
    # ---- 6.10 比較與選模 ----
    comparison = compare_models(results, baseline[baseline["dataset"] == "Validation"], cfg)
    # 凍結
    bundle, best = select_and_freeze(results, comparison, inputs, cfg, run_id)
    # 記錄
    log(f"[6.10 選模]    {bundle.experiment_id}（{bundle.calibration_method}，threshold_low={bundle.threshold_low:.2f}）"
        f"Macro F1 {best.metrics['tuned_best']['macro_f1']:.4f}｜Brier {best.metrics['tuned_best']['brier_low']:.4f}")
    # 回傳
    return {"baseline": baseline, "baseline_probs": baseline_probs, "specs": specs, "folds": folds, "fold_cache": fold_cache,
            "results": results, "comparison": comparison, "bundle": bundle, "best": best}  # 訓練結果
