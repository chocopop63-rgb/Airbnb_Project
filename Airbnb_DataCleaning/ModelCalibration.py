# -*- coding: utf-8 -*-
# =============================================================================
# ModelCalibration.py
# 用途：Step 6.9 機率校準與分類門檻
#       raw：保留原始 p_low；sigmoid：以 Train OOF 的 logit(p_low) 擬合 Platt 對應
#       門檻：0.05–0.95（步長 0.01），Macro F1 最大 → Balanced Accuracy → 最接近 0.5 → 較小 t
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架（第 8 節）
# 原則：校準器只使用 Train OOF 機率與未重加權標籤；門檻只使用 Validation
# =============================================================================

# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於整理比較表
import pandas as pd
# 匯入邏輯斯迴歸，作為 sigmoid（Platt）校準器
from sklearn.linear_model import LogisticRegression

# 從評估模組匯入指標函式與標籤常數
from ModelEvaluation import LOW, calibration_table, evaluate

# 原始機率方法名稱
RAW = "raw"
# sigmoid 校準方法名稱
SIGMOID = "sigmoid"


def _logit(p, clip):
    """截斷後的 logit 轉換：log(p / (1 − p))。"""
    # 截斷到 [clip, 1 − clip]，避免無限值
    p = np.clip(np.asarray(p, dtype="float64"), clip, 1 - clip)
    # 回傳 logit
    return np.log(p / (1 - p))


class SigmoidCalibrator:
    """以 y_low（1=低分）對 logit(p_low) 擬合的 Platt 校準器；predict 回傳校準後 p_low。"""

    def __init__(self, clip=1e-6):
        """clip：logit 前的機率截斷值。"""
        # 保存截斷值
        self.clip = clip
        # 內部邏輯斯迴歸（擬合後才有）
        self.model_ = None
        # 擬合筆數
        self.n_fit_ = 0
        # 擬合來源標記
        self.fit_source_ = None

    def fit(self, p_low, y, fit_source="train_oof"):
        """p_low：OOF 低分機率；y：原始 0/1 標籤（未重加權）。"""
        # 低分事件（1=低分）
        y_low = (np.asarray(y, dtype="int64") == LOW).astype("int64")
        # 單一特徵：logit(p_low)
        z = _logit(p_low, self.clip).reshape(-1, 1)
        # 幾乎不正則化的邏輯斯迴歸（等同 Platt scaling；scikit-learn 1.10 以 alpha=1/C 取代 C）
        self.model_ = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=1000)
        # 擬合（不使用 sample_weight，即未重加權標籤）
        self.model_.fit(z, y_low)
        # 記錄擬合筆數
        self.n_fit_ = int(len(y_low))
        # 記錄擬合來源
        self.fit_source_ = fit_source
        # 回傳自身
        return self

    def predict(self, p_low):
        """將原始 p_low 轉為校準後 p_low。"""
        # 必須先擬合
        if self.model_ is None:
            # 拋出錯誤
            raise ValueError("[ModelCalibration FAIL] 校準器尚未擬合")
        # logit 特徵
        z = _logit(p_low, self.clip).reshape(-1, 1)
        # 取出類別 1（低分事件）的機率欄
        idx = list(self.model_.classes_).index(1)
        # 回傳校準後機率
        return self.model_.predict_proba(z)[:, idx].astype("float64")

    def params(self):
        """回傳斜率與截距（metadata 使用）。"""
        # 斜率、截距、筆數與來源
        return {"slope": float(self.model_.coef_[0][0]), "intercept": float(self.model_.intercept_[0]),
                "n_fit": self.n_fit_, "fit_source": self.fit_source_, "clip": self.clip}  # 參數字典


def fit_calibrator(oof_p, y, method=SIGMOID, clip=1e-6):
    """依方法建立校準器；raw 回傳 None（表示不轉換）。"""
    # raw 不需要校準器
    if method == RAW:
        # 回傳 None
        return None
    # sigmoid 校準
    if method == SIGMOID:
        # 擬合並回傳
        return SigmoidCalibrator(clip=clip).fit(oof_p, y, fit_source="train_oof")
    # 其他方法不支援
    raise ValueError(f"[ModelCalibration FAIL] 不支援的校準方法：{method}")


def apply_calibration(p_low, calibrator):
    """套用校準器；calibrator 為 None 時回傳原始機率。"""
    # raw：原樣回傳
    if calibrator is None:
        # 回傳 float64 陣列
        return np.asarray(p_low, dtype="float64")
    # sigmoid：轉換
    return calibrator.predict(p_low)


def compare_calibration(experiment_id, y_val, p_val_raw, calibrators, n_bins=10, oof=None):
    """Validation 比較 raw / sigmoid；回傳 (指標表, 分箱表, 選定方法)。選擇：Brier 小 → Log Loss 小 → raw 優先。"""
    # 收集指標列
    rows = []
    # 收集分箱表
    bins = []
    # 逐一方法
    for method, cal in calibrators.items():
        # 套用校準
        p = apply_calibration(p_val_raw, cal)
        # 計算指標（閾值 0.5 僅供參考）
        m = evaluate(y_val, p, 0.5)
        # 加入列
        rows.append({"experiment_id": experiment_id, "method": method, "dataset": "Validation", "brier_low": m["brier_low"],
                     "log_loss": m["log_loss"], "ap_low": m["ap_low"], "roc_auc_low": m["roc_auc_low"],
                     "mean_p_low": float(np.mean(p)), "observed_low_rate": float(np.mean(np.asarray(y_val) == LOW)),
                     "fit_source": "none" if cal is None else cal.fit_source_, "n_fit": 0 if cal is None else cal.n_fit_})  # 擬合資訊
        # 分箱統計
        bins.append(calibration_table(y_val, p, n_bins, label=f"{experiment_id}|{method}|Validation").assign(experiment_id=experiment_id, method=method))
        # OOF 分箱（僅參考，不是獨立評估）
        if oof is not None:
            # OOF 機率（OOF y, OOF p_raw）
            y_oof, p_oof_raw = oof
            # 套用校準
            p_oof = apply_calibration(p_oof_raw, cal)
            # OOF 指標
            mo = evaluate(y_oof, p_oof, 0.5)
            # 加入列
            rows.append({"experiment_id": experiment_id, "method": method, "dataset": "Train_OOF", "brier_low": mo["brier_low"],
                         "log_loss": mo["log_loss"], "ap_low": mo["ap_low"], "roc_auc_low": mo["roc_auc_low"],
                         "mean_p_low": float(np.mean(p_oof)), "observed_low_rate": float(np.mean(np.asarray(y_oof) == LOW)),
                         "fit_source": "none" if cal is None else cal.fit_source_, "n_fit": 0 if cal is None else cal.n_fit_})  # 擬合資訊
    # 指標表
    table = pd.DataFrame(rows)
    # 只用 Validation 選擇
    val = table[table["dataset"] == "Validation"].copy()
    # raw 優先的排序鍵（平手時保留原始機率）
    val["_raw_first"] = (val["method"] != RAW).astype(int)
    # 依 Brier → Log Loss → raw 優先排序
    val = val.sort_values(["brier_low", "log_loss", "_raw_first"], ascending=[True, True, True])
    # 選定方法
    chosen = str(val.iloc[0]["method"])
    # 標記選定
    table["selected"] = table["method"].eq(chosen) & table["dataset"].eq("Validation")
    # 回傳
    return table, pd.concat(bins, ignore_index=True), chosen


def threshold_grid(cfg_threshold):
    """產生候選閾值（以整數步數避免浮點累積誤差）。"""
    # 起點
    lo = cfg_threshold["min"]
    # 終點
    hi = cfg_threshold["max"]
    # 步長
    step = cfg_threshold["step"]
    # 步數
    n = int(round((hi - lo) / step))
    # 回傳四捨五入後的閾值陣列
    return np.round(lo + step * np.arange(n + 1), 10)


def threshold_sweep(experiment_id, y, p_low, grid):
    """逐一閾值計算 Macro F1、兩類 Recall / Precision、Balanced Accuracy；回傳 DataFrame。"""
    # 收集列
    rows = []
    # 逐一閾值
    for t in grid:
        # 計算指標
        m = evaluate(y, p_low, float(t))
        # 加入列
        rows.append({"experiment_id": experiment_id, "threshold_low": float(t), "macro_f1": m["macro_f1"],
                     "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"],
                     "recall_low": m["recall_low"], "precision_low": m["precision_low"],
                     "recall_high": m["recall_high"], "precision_high": m["precision_high"], "pred_low": m["pred_low"]})  # 指標
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def select_threshold(sweep, default=0.5):
    """Macro F1 最大 → Balanced Accuracy 較高 → 最接近 0.50 → 較小 t；回傳 (閾值, 選定列)。"""
    # 複製避免修改原表
    s = sweep.copy()
    # 四捨五入避免浮點雜訊造成假性差異
    s["_f1"] = s["macro_f1"].round(12)
    # Balanced Accuracy 四捨五入
    s["_ba"] = s["balanced_accuracy"].round(12)
    # 與 0.5 的距離
    s["_dist"] = (s["threshold_low"] - default).abs().round(12)
    # 依規則排序
    s = s.sort_values(["_f1", "_ba", "_dist", "threshold_low"], ascending=[False, False, True, True])
    # 第一列即為選定
    best = s.iloc[0]
    # 回傳閾值與列
    return float(best["threshold_low"]), best.drop(labels=["_f1", "_ba", "_dist"])
