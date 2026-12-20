# -*- coding: utf-8 -*-
# =============================================================================
# InferencePipeline.py
# 用途：共用推論流程 1 驗證 → 2 轉換 → 3 推論 → 4 校準 → 5 分類 → 6 回傳
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.5 推論執行順序、7.8 單筆與批次 API）
# 原則：沿用既有 SelectedBundle.transform / extract_p_low / apply_calibration / predict_label；
#       不 fit、不重新校準、不重選閾值；分類使用未四捨五入的原始機率
# =============================================================================

# 匯入 uuid，用於產生 request_id
import uuid

# 匯入 numpy，用於機率檢查
import numpy as np

# 匯入 Settings（確保 TrainingRoot 已加入 sys.path）
from services.Settings import SETTINGS
# 從訓練專案匯入校準套用函式
from ModelCalibration import apply_calibration
# 從訓練專案匯入低分機率擷取與閾值分類函式
from ModelEvaluation import extract_p_low, predict_label
# 匯入錯誤建構函式
from services.Errors import ApiError, invalid_fields, too_large
# 匯入輸入驗證函式
from services.InputValidation import check_listing, parse_listing, to_frame

# 機率和的容許誤差（QC7-02）
PROB_TOLERANCE = 1e-9


def new_request_id(request_id=None):
    """沿用呼叫端 request_id，否則產生 UUID。"""
    # 回傳字串
    return request_id or str(uuid.uuid4())


def run_frame(model, frame):
    """對 14 欄 DataFrame 執行轉換、推論、校準與分類；回傳各陣列字典。"""
    # 取得 SelectedBundle
    bundle = model.bundle
    # 2 轉換：凍結 A1 轉換器 transform，並核對 124 欄名稱與順序
    X = bundle.transform(frame)
    # 3 推論：依 classes_ 擷取 label=0 的原始 p_low
    p_raw = extract_p_low(bundle.model, X.to_numpy(dtype="float64"))
    # 4 校準：sigmoid 或 raw（None）
    prob_low = np.asarray(apply_calibration(p_raw, bundle.calibrator), dtype="float64")
    # 高分機率
    prob_high = 1.0 - prob_low
    # 機率必須有限且介於 0 與 1
    if not (np.isfinite(prob_low).all() and (prob_low >= 0).all() and (prob_low <= 1).all()):
        # 非法機率 → 500
        raise ApiError(500, "INFERENCE_INVALID", "模型輸出非法機率")
    # 兩類機率和必須為 1
    if np.abs(prob_low + prob_high - 1.0).max() > PROB_TOLERANCE:
        # 不符 → 500
        raise ApiError(500, "INFERENCE_INVALID", "prob_low + prob_high ≠ 1")
    # 5 分類：prob_low ≥ threshold_low → 0（低分），否則 1（高分）
    labels = np.asarray(predict_label(prob_low, bundle.threshold_low), dtype="int64")
    # 回傳
    return {"X": X, "p_raw": np.asarray(p_raw, dtype="float64"), "prob_low": prob_low, "prob_high": prob_high, "labels": labels}


def result_fields(model, prob_low, prob_high, label):
    """單筆結果的共同欄位（6 回傳）。"""
    # 類別名稱對照
    names = {int(k): v for k, v in model.bundle.class_mapping.items()}
    # 組合欄位
    return {
        "experiment_id": model.experiment_id,                       # 模型 ID
        "run_id": SETTINGS.run_id,                                  # 版本
        "calibration": model.bundle.calibration_method,             # 校準方式
        "threshold_low": float(model.bundle.threshold_low),         # 低分閾值
        "prob_low": float(prob_low),                                # 低分機率
        "prob_high": float(prob_high),                              # 高分機率
        "predicted_rating_label": int(label),                       # 預測類別
        "predicted_class": names[int(label)],                       # 類別名稱
        "schema_hash": model.bundle.schema["schema_hash"],          # schema 指紋
    }  # 結束字典


def predict_single(registry, req):
    """單筆推論：模型查找 → 跨欄位驗證 → 推論 → 回應字典。"""
    # 1 驗證模型與版本
    model = registry.get(req.experiment_id, req.run_id)
    # 1 跨欄位檢查與警示
    errors, warnings = check_listing(req.listing, registry.profile)
    # 有欄位錯誤 → 422
    if errors:
        # 拋出錯誤
        raise invalid_fields(errors)
    # 轉為 DataFrame 並推論
    out = run_frame(model, to_frame([req.listing]))
    # 組合回應
    return {"request_id": new_request_id(req.request_id),
            **result_fields(model, out["prob_low"][0], out["prob_high"][0], out["labels"][0]),
            "warnings": warnings}  # 結束回應


def predict_batch(registry, req):
    """批次推論：逐列驗證（錯誤列不影響其他列）→ 有效列一次推論 → 成功 / 錯誤列。"""
    # 筆數上限
    limit = SETTINGS.limit("batch_max_rows")
    # 超出上限 → 413
    if len(req.rows) > limit:
        # 拋出錯誤
        raise too_large(f"每次批次最多 {limit} 列，實際 {len(req.rows)} 列")
    # 驗證模型與版本
    model = registry.get(req.experiment_id, req.run_id)
    # 有效列
    valid = []
    # 錯誤列
    errors = []
    # 已出現的 row_number（防重）
    seen_rows = set()
    # 已出現的 id（重複 ID 警示）
    seen_ids = set()
    # 逐列驗證
    for row in req.rows:
        # row_number 重複 → 錯誤
        if row.row_number in seen_rows:
            # 記錄錯誤
            errors.append({"row_number": row.row_number, "id": row.id, "host_id": row.host_id,
                           "error_code": "DUPLICATE_ROW_NUMBER", "field": "row_number", "message": "row_number 重複"})
            # 下一列
            continue
        # 記錄 row_number
        seen_rows.add(row.row_number)
        # 14 欄型別與範圍驗證
        listing, field_errors = parse_listing(row.listing)
        # 型別錯誤 → 錯誤列
        if field_errors:
            # 逐一欄位錯誤
            for fe in field_errors:
                # 記錄錯誤
                errors.append({"row_number": row.row_number, "id": row.id, "host_id": row.host_id,
                               "error_code": "VALIDATION_ERROR", "field": fe["field"], "message": fe["message"]})
            # 下一列
            continue
        # 跨欄位檢查
        cross_errors, warnings = check_listing(listing, registry.profile)
        # 跨欄位錯誤 → 錯誤列
        if cross_errors:
            # 逐一記錄
            for fe in cross_errors:
                # 記錄錯誤
                errors.append({"row_number": row.row_number, "id": row.id, "host_id": row.host_id,
                               "error_code": "VALIDATION_ERROR", "field": fe["field"], "message": fe["message"]})
            # 下一列
            continue
        # 重複 id → 警示（仍推論）
        if row.id is not None and row.id in seen_ids:
            # 加入警示
            warnings.append({"code": "DUPLICATE_ID", "field": "id", "message": f"id {row.id} 在本批次重複"})
        # 記錄 id
        if row.id is not None:
            # 加入集合
            seen_ids.add(row.id)
        # 加入有效列
        valid.append((row, listing, warnings))
    # 成功列
    results = []
    # 有有效列才推論
    if valid:
        # 一次推論全部有效列（維持輸入列序）
        out = run_frame(model, to_frame([v[1] for v in valid]))
        # 逐列組合結果
        for i, (row, _, warnings) in enumerate(valid):
            # 加入成功列
            results.append({"row_number": row.row_number, "id": row.id, "host_id": row.host_id,
                            **result_fields(model, out["prob_low"][i], out["prob_high"][i], out["labels"][i]),
                            "warnings": warnings})  # 結束單列
    # 組合回應
    return {"request_id": new_request_id(), "job_id": req.job_id, "experiment_id": model.experiment_id,
            "run_id": SETTINGS.run_id, "total_rows": len(req.rows), "success_rows": len(results),
            "error_rows": len({e["row_number"] for e in errors}), "results": results, "errors": errors}  # 結束回應


def ensure_valid(registry, listing):
    """單筆跨欄位檢查；有錯誤即 422，否則回傳警示（模擬與解釋共用）。"""
    # 檢查
    errors, warnings = check_listing(listing, registry.profile)
    # 有錯誤
    if errors:
        # 422
        raise invalid_fields(errors)
    # 回傳警示
    return warnings
