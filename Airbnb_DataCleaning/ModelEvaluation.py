# -*- coding: utf-8 -*-
# =============================================================================
# ModelEvaluation.py
# 用途：Step 6 指標計算（6.2 基準模型、6.6 評估規格、6.11 Test 評估共用）
#       統一機率方向：事件 = 低分（label 0），p_low = P(y=0)，p_high = 1 − p_low
#       預測規則：p_low ≥ threshold_low → 預測 0（低分），否則 1（高分）
#       評估不加權；混淆矩陣欄名使用「實際低分／預測低分」等四種明確名稱，避免正類方向混淆
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架（第 5、6 節）
# 原則：本模組不做任何 fit（DummyClassifier 基準除外，其只使用 Train y）
# =============================================================================

# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於整理指標表
import pandas as pd
# 匯入 DummyClassifier，用於 6.2 三種基準模型
from sklearn.dummy import DummyClassifier
# 匯入校準曲線分箱函式
from sklearn.calibration import calibration_curve
# 匯入分類、排序與機率品質指標
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score)  # 匯入清單結束

# 事件標籤（低分）
LOW = 0
# 非事件標籤（高分）
HIGH = 1
# 混淆矩陣固定標籤順序
LABELS = [LOW, HIGH]
# 機率截斷下限（避免 log 0）
EPS = 1e-15
# 基準模型代碼對照（6.2）
BASELINE_IDS = {"most_frequent": "M01-F", "stratified": "M01-S", "prior": "M01-P"}


def extract_p_low(estimator, X):
    """依 estimator.classes_ 取出低分（label 0）機率欄；不假定欄位固定位置。"""
    # 取得類別順序
    classes = list(getattr(estimator, "classes_", []))
    # 低分類別必須存在
    if LOW not in classes:
        # 拋出錯誤
        raise ValueError(f"[ModelEvaluation FAIL] classes_ 不含低分標籤 0：{classes}")
    # 低分欄位置
    idx = classes.index(LOW)
    # 預測機率矩陣
    proba = estimator.predict_proba(X)
    # 回傳低分機率（float64）
    return np.asarray(proba[:, idx], dtype="float64")


def predict_label(p_low, threshold_low):
    """依閾值輸出 0/1：p_low ≥ t → 0（低分），否則 1（高分）。"""
    # 轉為陣列並比較
    return np.where(np.asarray(p_low, dtype="float64") >= threshold_low, LOW, HIGH).astype("int64")


def evaluate(y, p_low, threshold=0.5):
    """計算分類、排序與機率品質指標；y 為 0/1，p_low 為低分機率；回傳字典。"""
    # 標籤轉為 int64 陣列
    y = np.asarray(y, dtype="int64")
    # 低分機率轉為 float64 陣列
    p_low = np.asarray(p_low, dtype="float64")
    # 依閾值預測
    pred = predict_label(p_low, threshold)
    # 低分事件指標（y_low = 1 表示低分）
    y_low = (y == LOW).astype("int64")
    # 混淆矩陣（固定 labels=[0, 1]）
    cm = confusion_matrix(y, pred, labels=LABELS)
    # 截斷後的機率（log loss 用）
    p_clip = np.clip(p_low, EPS, 1 - EPS)
    # 是否兩類別皆存在（排序指標需要）
    both = len(np.unique(y_low)) == 2
    # 回傳指標字典
    return {
        "threshold_low": float(threshold),                                                     # 使用的閾值
        "n": int(len(y)),                                                                      # 筆數
        "n_low": int(y_low.sum()),                                                             # 實際低分數
        "accuracy": float(accuracy_score(y, pred)),                                            # 準確率
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),                          # 平衡準確率
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),  # Macro F1
        "precision_low": float(precision_score(y, pred, pos_label=LOW, zero_division=0)),      # 低分 Precision
        "recall_low": float(recall_score(y, pred, pos_label=LOW, zero_division=0)),            # 低分 Recall
        "f1_low": float(f1_score(y, pred, pos_label=LOW, zero_division=0)),                    # 低分 F1
        "precision_high": float(precision_score(y, pred, pos_label=HIGH, zero_division=0)),    # 高分 Precision
        "recall_high": float(recall_score(y, pred, pos_label=HIGH, zero_division=0)),          # 高分 Recall
        "f1_high": float(f1_score(y, pred, pos_label=HIGH, zero_division=0)),                  # 高分 F1
        "roc_auc_low": float(roc_auc_score(y_low, p_low)) if both else float("nan"),           # 以低分為事件的 ROC-AUC
        "ap_low": float(average_precision_score(y_low, p_low)) if both else float("nan"),      # 以低分為事件的 Average Precision
        "brier_low": float(brier_score_loss(y_low, p_low)),                                    # 低分機率 Brier Score
        "log_loss": float(log_loss(y_low, p_clip, labels=[0, 1])),                             # Log Loss（與二元交叉熵相同）
        "pred_low": int((pred == LOW).sum()),                                                  # 預測低分數
        "actual_low_pred_low": int(cm[0, 0]),                                                  # 實際低分／預測低分
        "actual_low_pred_high": int(cm[0, 1]),                                                 # 實際低分／預測高分（漏判）
        "actual_high_pred_low": int(cm[1, 0]),                                                 # 實際高分／預測低分（誤判）
        "actual_high_pred_high": int(cm[1, 1]),                                                # 實際高分／預測高分
    }  # 結束字典


def confusion(y, p_low, threshold=0.5):
    """回傳固定 labels=[0, 1] 的混淆矩陣（列：實際；欄：預測）。"""
    # 依閾值預測後計算
    return confusion_matrix(np.asarray(y, dtype="int64"), predict_label(p_low, threshold), labels=LABELS)


def calibration_table(y, p_low, n_bins=10, label=""):
    """校準分箱統計：每箱平均預測低分機率、實際低分比例與樣本數。"""
    # 標籤轉陣列
    y = np.asarray(y, dtype="int64")
    # 低分事件
    y_low = (y == LOW).astype("int64")
    # 機率轉陣列
    p_low = np.asarray(p_low, dtype="float64")
    # 均勻分箱邊界
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # 每筆所在箱號（最後一箱含 1.0）
    bins = np.clip(np.digitize(p_low, edges[1:-1], right=False), 0, n_bins - 1)
    # 收集列
    rows = []
    # 逐箱統計
    for b in range(n_bins):
        # 該箱遮罩
        m = bins == b
        # 該箱樣本數
        n = int(m.sum())
        # 加入列（空箱以 NaN 表示）
        rows.append({"label": label, "bin": b, "bin_lower": float(edges[b]), "bin_upper": float(edges[b + 1]), "n": n,
                     "mean_p_low": float(p_low[m].mean()) if n else float("nan"),       # 平均預測機率
                     "observed_low_rate": float(y_low[m].mean()) if n else float("nan")})  # 實際低分比例
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def calibration_points(y, p_low, n_bins=10):
    """回傳 (平均預測, 實際比例) 供作圖（sklearn calibration_curve，uniform 分箱）。"""
    # 低分事件
    y_low = (np.asarray(y, dtype="int64") == LOW).astype("int64")
    # 計算校準曲線（回傳順序為 prob_true, prob_pred）
    prob_true, prob_pred = calibration_curve(y_low, np.asarray(p_low, dtype="float64"), n_bins=n_bins, strategy="uniform")
    # 回傳預測與實際
    return prob_pred, prob_true


def evaluate_baselines(X_train, y_train, datasets, random_state=42, strategies=None, threshold=0.5):
    """6.2：以 Train y 擬合三種 DummyClassifier，評估 datasets={名稱: (X, y)}；回傳 (指標表, 機率字典)。"""
    # 預設三種策略
    strategies = list(strategies or BASELINE_IDS)
    # 收集列
    rows = []
    # 收集機率（作圖用）
    probs = {}
    # 逐一策略
    for strategy in strategies:
        # 建立基準模型（stratified 使用固定種子）
        model = DummyClassifier(strategy=strategy, random_state=random_state if strategy == "stratified" else None)
        # 只用 Train y 擬合（特徵不影響 Dummy）
        model.fit(X_train, np.asarray(y_train, dtype="int64"))
        # 逐一評估資料集
        for name, (X, y) in datasets.items():
            # 取出低分機率
            p_low = extract_p_low(model, X)
            # 計算指標
            metrics = evaluate(y, p_low, threshold)
            # 加入列
            rows.append({"experiment_id": BASELINE_IDS[strategy], "model_name": "DummyClassifier", "strategy": strategy,
                         "dataset": name, **metrics})  # 指標
            # 保存機率
            probs[(BASELINE_IDS[strategy], name)] = p_low
    # 回傳指標表與機率
    return pd.DataFrame(rows), probs


def summarize_folds(fold_metrics, keys=("ap_low", "roc_auc_low", "macro_f1", "balanced_accuracy", "recall_low", "precision_low", "brier_low", "log_loss")):
    """將每折指標彙整為 mean / std 字典。"""
    # 轉為 DataFrame
    df = pd.DataFrame(fold_metrics)
    # 收集結果
    out = {}
    # 逐一指標
    for k in keys:
        # 平均值
        out[f"cv_{k}_mean"] = float(df[k].mean())
        # 標準差（母體標準差，ddof=0）
        out[f"cv_{k}_std"] = float(df[k].std(ddof=0))
    # 回傳字典
    return out
