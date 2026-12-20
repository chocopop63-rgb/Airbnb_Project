# -*- coding: utf-8 -*-
# =============================================================================
# ExplanationService.py
# 用途：XAI：凍結 A1 轉換器轉換單筆 → 124 欄 → SHAP TreeExplainer 特徵貢獻 → 業務欄位聚合
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.10 XAI 實作方式）
# 原則：貢獻以「低分（label=0）」為方向，尺度為未校準模型 margin（log-odds）；
#       sigmoid 校準後的機率與 SHAP 尺度不同，必須標示，不把 SHAP 值視為百分點；
#       TreeExplainer 採 tree_path_dependent（不需背景資料，不使用 Test）；
#       快取鍵含 run_id、experiment_id、schema_hash 與輸入 hash
# =============================================================================

# 匯入 hashlib，用於輸入雜湊
import hashlib
# 匯入 json，用於穩定序列化輸入
import json
# 匯入 threading，用於快取鎖
import threading
# 匯入 warnings，用於關閉 SHAP 對 LightGBM 輸出格式的已知提示
import warnings
# 匯入 OrderedDict，用於 LRU 快取
from collections import OrderedDict

# 匯入 numpy，用於數值運算
import numpy as np

# 匯入 Settings（確保 TrainingRoot 已加入 sys.path）
from services.Settings import SETTINGS
# 匯入推論共用函式
from services.InferencePipeline import ensure_valid, new_request_id, result_fields, run_frame
# 匯入輸入轉換
from services.InputValidation import to_frame

# 嘗試匯入 SHAP（未安裝時改用模型內建 TreeSHAP）
try:
    # 匯入 shap
    import shap
# 未安裝
except ImportError:  # pragma: no cover
    # 標記不可用
    shap = None

# 衍生 / 轉換欄位 → 業務欄位對照
DERIVED_MAP = {
    "log_price": "price",                                            # 價格 log
    "log_baths": "baths",                                            # 浴室 log
    "log_beds": "beds",                                              # 床數 log
    "log_calculated_host_listings_count": "calculated_host_listings_count",  # 房東房源數 log
    "log_price_per_bed": "price / beds（衍生）",                       # 每床價格
    "log_price_per_effective_bedroom": "price / bedrooms（衍生）",     # 每有效臥室價格
    "availability_ratio": "availability_365",                         # 可訂比率
    "is_multi_listing_host": "calculated_host_listings_count",       # 多房源房東
}  # 結束對照
# One Hot 前綴 → 業務欄位（較長前綴先比對）
ONE_HOT_PREFIXES = ["neighbourhood_group_", "neighbourhood_", "room_type_", "license_"]


def business_name(feature):
    """124 欄特徵名稱 → 業務欄位名稱。"""
    # 先查衍生對照
    if feature in DERIVED_MAP:
        # 回傳業務名稱
        return DERIVED_MAP[feature]
    # 依前綴判斷 One Hot
    for prefix in ONE_HOT_PREFIXES:
        # 符合前綴
        if feature.startswith(prefix):
            # 去掉底線即業務欄位
            return prefix[:-1]
    # 其他欄位名稱相同
    return feature


def raw_value(feature, listing):
    """取得可映射的原始值（衍生欄位以文字描述）。"""
    # 業務欄位
    name = business_name(feature)
    # 原始欄位直接取值
    if hasattr(listing, name):
        # 回傳原始值
        return getattr(listing, name)
    # 每床價格
    if feature == "log_price_per_bed":
        # 描述
        return f"price={listing.price:g}, beds={listing.beds}"
    # 每有效臥室價格
    if feature == "log_price_per_effective_bedroom":
        # 描述
        return f"price={listing.price:g}, bedrooms={listing.bedrooms}"
    # 無法映射
    return None


class ExplanationService:
    """SHAP 解釋服務（每個模型一個 TreeExplainer，LRU 快取結果）。"""

    def __init__(self, cache_size=None):
        """cache_size：快取筆數上限。"""
        # 快取上限
        self.cache_size = cache_size or SETTINGS.config["explain"]["cache_size"]
        # LRU 快取
        self.cache = OrderedDict()
        # 各模型的 explainer
        self.explainers = {}
        # 執行緒鎖（FastAPI 同步端點在 threadpool 執行）
        self.lock = threading.Lock()

    def _contributions_high(self, model, X):
        """回傳 (貢獻矩陣, base_value, method)；方向為高分（label=1）margin。"""
        # 原始特徵陣列
        arr = X.to_numpy(dtype="float64")
        # 優先使用 SHAP TreeExplainer
        if shap is not None:
            # 嘗試 SHAP
            try:
                # 取得或建立 explainer
                with self.lock:
                    # 尚未建立
                    if model.experiment_id not in self.explainers:
                        # tree_path_dependent，不需背景資料
                        self.explainers[model.experiment_id] = shap.TreeExplainer(model.bundle.model, feature_perturbation="tree_path_dependent")
                    # 取出
                    explainer = self.explainers[model.experiment_id]
                # 暫時關閉 LightGBM 輸出格式提示（下方已處理清單 / 三維格式）
                with warnings.catch_warnings():
                    # 忽略 UserWarning
                    warnings.simplefilter("ignore", UserWarning)
                    # 計算 SHAP 值
                    values = explainer.shap_values(arr)
                # 舊版回傳兩類清單時取 label=1
                if isinstance(values, list):
                    # 類別 1 的貢獻
                    values = values[list(model.bundle.model.classes_).index(1)]
                # 三維（樣本 × 特徵 × 類別）時取類別 1
                if np.ndim(values) == 3:
                    # 類別 1 的貢獻
                    values = values[:, :, list(model.bundle.model.classes_).index(1)]
                # 期望值
                base = np.atleast_1d(explainer.expected_value)
                # 兩類期望值時取類別 1
                base = float(base[-1])
                # 回傳
                return np.asarray(values, dtype="float64"), base, "shap.TreeExplainer(tree_path_dependent)"
            # SHAP 失敗 → 改用內建 TreeSHAP
            except Exception:  # noqa: BLE001
                # 繼續往下
                pass
        # LightGBM 內建 TreeSHAP
        if hasattr(model.bundle.model, "booster_"):
            # 最後一欄為 bias
            contrib = model.bundle.model.predict(arr, pred_contrib=True)
        # XGBoost 內建 TreeSHAP
        else:
            # 匯入 xgboost DMatrix
            import xgboost
            # 最後一欄為 bias
            contrib = model.bundle.model.get_booster().predict(xgboost.DMatrix(arr), pred_contribs=True)
        # 拆出特徵貢獻與 bias
        return np.asarray(contrib[:, :-1], dtype="float64"), float(contrib[0, -1]), "native TreeSHAP (pred_contrib)"

    def explain(self, registry, req):
        """單筆解釋：驗證 → 推論 → SHAP → 低分方向 → top_k 與業務欄位聚合。"""
        # 驗證模型與版本
        model = registry.get(req.experiment_id, req.run_id)
        # 跨欄位檢查
        warnings = ensure_valid(registry, req.listing)
        # 回傳特徵數
        top_k = req.top_k or SETTINGS.config["explain"]["top_k"]
        # 輸入雜湊（排序鍵後序列化）
        input_hash = hashlib.sha256(json.dumps(req.listing.model_dump(), sort_keys=True).encode("utf-8")).hexdigest()
        # 快取鍵
        key = (SETTINGS.run_id, model.experiment_id, model.bundle.schema["schema_hash"], input_hash, top_k)
        # 查快取
        with self.lock:
            # 命中
            if key in self.cache:
                # 移到最新
                self.cache.move_to_end(key)
                # 回傳複本並更新 request_id
                return {**self.cache[key], "request_id": new_request_id(), "cached": True}
        # 推論（同一轉換器與模型）
        out = run_frame(model, to_frame([req.listing]))
        # 高分方向貢獻
        contrib_high, base_high, method = self._contributions_high(model, out["X"])
        # 轉為低分方向（label=0）：貢獻與 base 取負號
        contrib_low = -contrib_high[0]
        # 低分方向 base value
        base_low = -base_high
        # 原始 p_low 的 logit（未校準 margin）
        p = float(np.clip(out["p_raw"][0], 1e-15, 1 - 1e-15))
        # margin
        margin_low = float(np.log(p / (1 - p)))
        # 加總檢查誤差
        additivity_error = abs(base_low + float(contrib_low.sum()) - margin_low)
        # 特徵名稱
        names = list(out["X"].columns)
        # 轉換後的值
        transformed = out["X"].iloc[0].to_numpy(dtype="float64")
        # 依絕對值排序的索引
        order = np.argsort(-np.abs(contrib_low))
        # top_k 特徵
        top = [{
            "feature_name": names[i],                                        # 模型特徵名稱
            "business_feature": business_name(names[i]),                     # 業務欄位
            "raw_value": raw_value(names[i], req.listing),                   # 原始值（可映射時）
            "transformed_value": float(transformed[i]),                      # 轉換後值
            "contribution": float(contrib_low[i]),                           # 低分方向貢獻（log-odds）
            "direction": "提高低分風險" if contrib_low[i] > 0 else "降低低分風險",  # 方向說明
        } for i in order[:top_k]]  # 結束清單
        # 業務欄位聚合（保留細項）
        grouped = {}
        # 逐一特徵
        for i, name in enumerate(names):
            # 業務欄位
            biz = business_name(name)
            # 初始化
            item = grouped.setdefault(biz, {"business_feature": biz, "contribution": 0.0, "details": []})
            # 累加
            item["contribution"] += float(contrib_low[i])
            # 非零才保留細項
            if contrib_low[i] != 0:
                # 加入細項
                item["details"].append({"feature_name": name, "contribution": float(contrib_low[i])})
        # 依絕對值排序聚合結果
        grouped_list = sorted(grouped.values(), key=lambda g: -abs(g["contribution"]))
        # 尺度說明
        scale_note = ("SHAP 值為未校準模型的 log-odds（低分方向），與網站顯示的 sigmoid 校準後機率尺度不同，不可直接視為百分點變化"
                      if model.bundle.calibration_method == "sigmoid" else
                      "SHAP 值為模型 log-odds（低分方向）；此模型採 raw 機率，但 log-odds 仍不等於百分點變化")  # 依校準方式說明
        # 組合結果
        result = {
            "request_id": new_request_id(),                                  # 追蹤 ID
            **result_fields(model, out["prob_low"][0], out["prob_high"][0], out["labels"][0]),  # 推論結果
            "p_raw_low": float(out["p_raw"][0]),                             # 未校準低分機率
            "output_space": "log_odds_low (uncalibrated model margin)",      # 輸出尺度
            "base_value": base_low,                                          # 低分方向 base value
            "margin_low": margin_low,                                        # 本筆 margin
            "additivity_error": additivity_error,                            # 加總誤差
            "method": method,                                                # 解釋方法
            "top_features": top,                                             # 前 k 個特徵
            "grouped_features": grouped_list,                                # 業務欄位聚合
            "scale_note": scale_note,                                        # 尺度提醒
            "warnings": warnings,                                            # 輸入警示
            "cached": False,                                                 # 是否來自快取
        }  # 結束結果
        # 寫入快取
        with self.lock:
            # 加入
            self.cache[key] = result
            # 超出上限移除最舊
            while len(self.cache) > self.cache_size:
                # 移除最舊
                self.cache.popitem(last=False)
        # 回傳
        return result
