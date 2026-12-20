# -*- coding: utf-8 -*-
# =============================================================================
# SimulationService.py
# 用途：條件模擬：固定同一 model / run / schema / threshold，基準與各情境逐一執行完整推論
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.10 房源條件模擬）
# 原則：反事實式情境推估，不是因果證明；不修改基準資料；超出 Train 分布等情形保留警示
# =============================================================================

# 匯入 Settings（確保 TrainingRoot 已加入 sys.path）
from services.Settings import SETTINGS
# 匯入錯誤建構函式
from services.Errors import ApiError, invalid_fields, too_large
# 匯入推論共用函式
from services.InferencePipeline import ensure_valid, new_request_id, result_fields, run_frame
# 匯入輸入轉換與驗證
from services.InputValidation import parse_listing, to_frame
# 匯入 14 欄清單
from schemas.listing import INPUT_FEATURES


def simulate(registry, req):
    """基準 + 情境 → 同一模型推論 → 前後機率、差值（百分點）與是否跨越閾值。"""
    # 情境數上限
    limit = SETTINGS.limit("max_scenarios")
    # 超出上限 → 413
    if len(req.scenarios) > limit:
        # 拋出錯誤
        raise too_large(f"每次最多 {limit} 個情境")
    # 驗證模型與版本（整個模擬固定同一模型）
    model = registry.get(req.experiment_id, req.run_id)
    # 基準跨欄位檢查
    base_warnings = ensure_valid(registry, req.baseline)
    # 基準字典（複本，不修改請求）
    base_dict = req.baseline.model_dump()
    # 情境物件清單
    listings = [req.baseline]
    # 情境資訊
    meta = []
    # 欄位錯誤彙整
    errors = []
    # 逐一情境
    for i, sc in enumerate(req.scenarios):
        # 不允許調整 14 欄以外的欄位
        unknown = [k for k in sc.changes if k not in INPUT_FEATURES]
        # 有未知欄位
        if unknown:
            # 記錄錯誤
            errors.append({"field": f"scenarios.{i}.changes", "message": f"不可調整的欄位：{unknown}", "type": "value_error"})
            # 下一情境
            continue
        # 合併基準與調整值
        merged = {**base_dict, **sc.changes}
        # 重新驗證整筆 14 欄
        listing, field_errors = parse_listing(merged)
        # 型別錯誤
        if field_errors:
            # 加上情境前綴
            errors.extend({**fe, "field": f"scenarios.{i}.{fe['field']}"} for fe in field_errors)
            # 下一情境
            continue
        # 跨欄位檢查（錯誤在 ensure_valid 拋出前先收集）
        try:
            # 取得情境警示
            warnings = ensure_valid(registry, listing)
        # 跨欄位錯誤
        except ApiError as err:
            # 加上情境前綴
            errors.extend({**fe, "field": f"scenarios.{i}.{fe['field']}"} for fe in err.field_errors)
            # 下一情境
            continue
        # 實際有變更的欄位
        changed = [k for k in INPUT_FEATURES if merged[k] != base_dict[k]]
        # 加入推論清單
        listings.append(listing)
        # 記錄情境資訊
        meta.append({"name": sc.name, "changes": {k: merged[k] for k in changed}, "changed_fields": changed, "warnings": warnings})
    # 任一情境錯誤 → 422
    if errors:
        # 拋出錯誤
        raise invalid_fields(errors, "情境欄位不合法")
    # 基準與全部情境一次推論（同模型、同版本）
    out = run_frame(model, to_frame(listings))
    # 基準結果
    base = result_fields(model, out["prob_low"][0], out["prob_high"][0], out["labels"][0])
    # 情境結果
    scenarios = []
    # 逐一情境
    for j, m in enumerate(meta, start=1):
        # 情境推論結果
        res = result_fields(model, out["prob_low"][j], out["prob_high"][j], out["labels"][j])
        # 組合
        scenarios.append({
            **m,                                                                  # 名稱、變更、警示
            "prob_low": res["prob_low"],                                          # 新低分機率
            "prob_high": res["prob_high"],                                        # 新高分機率
            "predicted_rating_label": res["predicted_rating_label"],              # 新類別
            "predicted_class": res["predicted_class"],                            # 新類別名稱
            "delta_prob_low_pp": (res["prob_low"] - base["prob_low"]) * 100.0,    # 低分機率差值（百分點）
            "crosses_threshold": res["predicted_rating_label"] != base["predicted_rating_label"],  # 是否跨越分類閾值
        })  # 結束單一情境
    # 組合回應
    return {"request_id": new_request_id(), **{k: base[k] for k in ("experiment_id", "run_id", "calibration", "threshold_low", "schema_hash")},
            "baseline": {**{k: base[k] for k in ("prob_low", "prob_high", "predicted_rating_label", "predicted_class")}, "warnings": base_warnings},
            "scenarios": scenarios,
            "note": "情境比較是模型的反事實式推估，不代表調整條件必然造成評分改變"}  # 結束回應
