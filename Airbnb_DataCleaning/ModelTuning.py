# -*- coding: utf-8 -*-
# =============================================================================
# ModelTuning.py
# 用途：Step 6.7 Stratified Group K Fold（groups=host_id，只在 Train 內）
#       Step 6.8 隨機搜尋超參數（修訂版：每組 20 個有效候選 = 1 組歷史 anchor + 19 組共用隨機候選，
#                主指標為折均低分 AP，不依固定分類門檻；raw@0.5 指標只作診斷）
#       OOF：以最佳參數在各折產生未見房東的 p_low，供 6.9 校準
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架 修訂版（第 7 節）
# 原則：折內重新 fit A1 轉換器（填補、OHE、P99、衍生、特徵選擇）；
#       不使用整個 Train 擬合的 124 欄矩陣做 CV；不讀取 Validation / Test
# =============================================================================

# 匯入 hashlib，用於計算共用五折索引指紋
import hashlib
# 匯入 json，用於將參數序列化到報表
import json
# 匯入 time，用於記錄訓練秒數
import time

# 匯入 numpy，用於索引與隨機抽樣
import numpy as np
# 匯入 pandas，用於整理試驗結果
import pandas as pd
# 匯入群組分層 K 折
from sklearn.model_selection import StratifiedGroupKFold

# 從 Step 5 轉換器模組匯入特徵轉換器
from FeatureTransformers import AirbnbFeatureTransformer
# 從評估模組匯入指標函式
from ModelEvaluation import evaluate, extract_p_low, summarize_folds


def make_group_folds(X, y, groups, n_splits=5, random_state=42, shuffle=True):
    """在 Train 內建立 StratifiedGroupKFold；回傳 [(fit_idx, val_idx), ...]（位置索引）。"""
    # 建立切分器（房東不跨折）
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    # 產生切分並轉為 int64 陣列
    return [(np.asarray(f, dtype="int64"), np.asarray(v, dtype="int64"))
            for f, v in sgkf.split(X, np.asarray(y, dtype="int64"), np.asarray(groups))]  # 逐折切分


def build_fold_cache(X_raw, y, folds, variants, feature_cfg):
    """每個方案、每一折在 fit 部分重新擬合 Step 5 轉換器並轉換 fit / val；回傳 {variant: [折資料, ...]}。"""
    # 收集結果
    cache = {}
    # 逐一方案
    for variant in variants:
        # 方案設定（是否截尾房東數、是否縮放）
        exp = feature_cfg["experiments"][variant]
        # 收集各折
        entries = []
        # 逐一折
        for k, (fit_idx, val_idx) in enumerate(folds):
            # 折內 fit 的原始 14 欄 X
            raw_fit = X_raw.iloc[fit_idx]
            # 折內 val 的原始 14 欄 X
            raw_val = X_raw.iloc[val_idx]
            # 建立新的 Step 5 轉換器
            prep = AirbnbFeatureTransformer(cfg=feature_cfg, host_cap=exp["host_cap"], scale=exp["scale"])
            # 只以 fit 折擬合並轉換
            X_fit = prep.fit_transform(raw_fit)
            # val 折只 transform
            X_val = prep.transform(raw_val)
            # 保存折資料
            entries.append({"fold": k, "fit_idx": fit_idx, "val_idx": val_idx,                              # 折編號與索引
                            "X_fit": X_fit.to_numpy(dtype="float64"), "X_val": X_val.to_numpy(dtype="float64"),  # 矩陣
                            "fit_columns": list(X_fit.columns), "val_columns": list(X_val.columns),           # 欄名
                            "y_fit": np.asarray(y, dtype="int64")[fit_idx], "y_val": np.asarray(y, dtype="int64")[val_idx]})  # 標籤
        # 保存方案
        cache[variant] = entries
    # 回傳快取
    return cache


def param_key(params):
    """參數組合的穩定字串鍵（去重用；數值統一轉 float 避免 1 與 1.0 被視為不同）。"""
    # 數值轉 float 後依鍵排序序列化
    return json.dumps({k: float(v) for k, v in params.items()}, sort_keys=True)


def is_valid_params(model_name, params, space, fixed):
    """驗證參數組合：鍵值完整、值在搜尋空間內、LightGBM num_leaves ≤ 2^max_depth 且 subsample_freq=1。"""
    # 每個搜尋鍵都必須存在且值在候選內
    for k, values in space.items():
        # 缺鍵或值不在候選內
        if k not in params or float(params[k]) not in [float(v) for v in values]:
            # 不合法
            return False
    # 固定參數必須一致
    for k, v in fixed.items():
        # 不一致即不合法
        if params.get(k) != v:
            # 不合法
            return False
    # LightGBM 葉節點限制
    if model_name == "lightgbm" and params["num_leaves"] > 2 ** params["max_depth"]:
        # 不合法
        return False
    # 合法
    return True


def sample_params(model_name, space, n_random, random_state, fixed, exclude=()):
    """固定種子隨機搜尋：抽 n_random 組不重複且合法的參數（排除 exclude 中的 anchor）。"""
    # 以模型名稱固定種子（同演算法的 none / balanced 取得同一組隨機候選，搜尋預算一致）
    rng = np.random.default_rng(random_state + (0 if model_name == "xgboost" else 1000))
    # 收集候選
    trials = []
    # 已抽到或需排除的組合鍵
    seen = {param_key(p) for p in exclude}
    # 最多嘗試次數（避免無限迴圈）
    attempts = 0
    # 直到抽滿或超過上限
    while len(trials) < n_random and attempts < max(n_random, 1) * 500:
        # 嘗試次數加一
        attempts += 1
        # 從每個參數候選值中各抽一個，再補固定參數（LightGBM subsample_freq=1）
        params = {**{k: v[int(rng.integers(len(v)))] for k, v in space.items()}, **fixed}
        # 不合法則重抽
        if not is_valid_params(model_name, params, space, fixed):
            # 下一次
            continue
        # 組合鍵
        key = param_key(params)
        # 重複或為 anchor 則重抽
        if key in seen:
            # 下一次
            continue
        # 記錄已抽
        seen.add(key)
        # 加入候選
        trials.append(params)
    # 抽不滿即 FAIL
    if len(trials) < n_random:
        # 拋出錯誤
        raise ValueError(f"[ModelTuning FAIL] {model_name} 只抽到 {len(trials)} 組有效候選（需要 {n_random}）")
    # 回傳候選清單
    return trials


def build_candidates(spec, cfg):
    """每組候選 = 自身歷史 anchor（include_previous_best）+ 同演算法共用的隨機候選；回傳 [(來源, 參數), ...]。"""
    # 演算法
    m = spec["model_name"]
    # 搜尋空間
    space = cfg["search_space"][m]
    # 固定參數
    fixed = cfg.get("fixed_params", {}).get(m, {})
    # 總候選數
    n_iter = cfg["tuning"]["n_iter"]
    # 是否納入歷史最佳
    use_anchor = cfg["tuning"].get("include_previous_best", False)
    # 同演算法兩組權重的 anchor（隨機候選需排除兩者）
    anchors = {eid: p for eid, p in cfg.get("previous_best", {}).items()
               if isinstance(p, dict) and eid.startswith(f"{spec['variant']}-{cfg['model_codes'][m]}-")} if use_anchor else {}  # anchor 字典
    # 共用隨機候選
    randoms = sample_params(m, space, n_iter - (1 if use_anchor else 0), cfg["random_state"], fixed, exclude=list(anchors.values()))
    # 收集候選
    candidates = []
    # 自身 anchor 排在 trial 0
    if use_anchor:
        # 自身 anchor 參數（補固定參數）
        anchor = {**anchors[spec["experiment_id"]], **fixed}
        # anchor 也必須合法
        if not is_valid_params(m, anchor, space, fixed):
            # 拋出錯誤
            raise ValueError(f"[ModelTuning FAIL] 歷史 anchor 參數不合法：{spec['experiment_id']}")
        # 加入
        candidates.append(("previous_best", anchor))
    # 加入隨機候選
    candidates += [("random", p) for p in randoms]
    # 回傳
    return candidates


def folds_hash(entries):
    """各折 fit / val 索引的 SHA-256（驗證所有候選共用五折）。"""
    # 建立雜湊器
    h = hashlib.sha256()
    # 逐一折
    for e in entries:
        # 加入 fit 與 val 索引
        h.update(np.asarray(e["fit_idx"], dtype="int64").tobytes() + b"|" + np.asarray(e["val_idx"], dtype="int64").tobytes() + b"#")
    # 回傳十六進位字串
    return h.hexdigest()


def cross_validate(spec, params, entries, cfg, build_model, make_weights):
    """以指定參數在各折擬合並評估（閾值 0.5）；回傳 (每折指標清單, OOF p_low 陣列, 每折權重資訊)。"""
    # 總筆數（各折 val 合計 = Train）
    n_total = sum(len(e["val_idx"]) for e in entries)
    # OOF 機率（先填 NaN，最後檢查全部填滿）
    oof = np.full(n_total, np.nan, dtype="float64")
    # OOF 被寫入次數（檢查每筆恰一次）
    hits = np.zeros(n_total, dtype="int64")
    # 收集每折指標
    fold_metrics = []
    # 逐一折
    for e in entries:
        # 以該折 fit y 重新計算權重（不重採樣）
        w = make_weights(e["y_fit"], spec["weight_strategy"])
        # 建立模型
        model = build_model(spec["model_name"], params, cfg)
        # 計時開始
        t0 = time.perf_counter()
        # 擬合（sample_weight=None 表示不加權）
        model.fit(e["X_fit"], e["y_fit"], sample_weight=w)
        # 計時結束
        seconds = time.perf_counter() - t0
        # 依 classes_ 取出低分機率
        p_low = extract_p_low(model, e["X_val"])
        # 寫入 OOF
        oof[e["val_idx"]] = p_low
        # 計數
        hits[e["val_idx"]] += 1
        # 評估（閾值 0.5）
        m = evaluate(e["y_val"], p_low, cfg["tuning"]["score_threshold"])
        # 權重資訊（none 時權重皆為 1）
        w_arr = np.ones(len(e["y_fit"])) if w is None else w
        # 加入折指標
        fold_metrics.append({"fold": e["fold"], "n_fit": len(e["fit_idx"]), "n_val": len(e["val_idx"]),           # 筆數
                             "n_features": len(e["fit_columns"]), "fit_seconds": round(seconds, 4),             # 欄數與時間
                             "weight_low": float(w_arr[e["y_fit"] == 0][0]) if (e["y_fit"] == 0).any() else float("nan"),  # 低分權重
                             "weight_high": float(w_arr[e["y_fit"] == 1][0]) if (e["y_fit"] == 1).any() else float("nan"),  # 高分權重
                             "weight_sum": float(w_arr.sum()), **m})  # 權重合計與指標
    # 回傳指標、OOF 與寫入次數
    return fold_metrics, oof, hits


def _complexity(model_name, params):
    """模型大小代理值：樹數 × 每棵樹最大葉數（平手時較小者優先）。"""
    # XGBoost：葉數上限為 2^深度
    leaves = 2 ** params["max_depth"] if model_name == "xgboost" else min(params["num_leaves"], 2 ** params["max_depth"])
    # 回傳樹數 × 葉數
    return int(params["n_estimators"] * leaves)


def tune(spec, entries, cfg, build_model, make_weights, log=None):
    """6.8 隨機搜尋（修訂）：折均低分 AP 最大 → ROC-AUC 高 → AP 標準差低 → 模型較小 → trial 小；回傳 (試驗表, 最佳參數, 最佳試驗折指標)。"""
    # 候選參數（歷史 anchor + 共用隨機候選）
    candidates = build_candidates(spec, cfg)
    # 共用五折指紋
    fhash = folds_hash(entries)
    # 收集試驗列
    rows = []
    # 收集各試驗折指標
    fold_records = {}
    # 逐一試驗
    for i, (source, params) in enumerate(candidates):
        # 交叉驗證
        fm, _, _ = cross_validate(spec, params, entries, cfg, build_model, make_weights)
        # 彙整 mean / std（含 raw@0.5 的 Macro F1、Recall、Brier 診斷）
        summary = summarize_folds(fm)
        # 保存折指標
        fold_records[i] = fm
        # 加入試驗列
        rows.append({"experiment_id": spec["experiment_id"], "trial": i, "candidate_source": source,                   # 試驗與來源
                     "params": json.dumps(params, sort_keys=True), **summary,                                         # 參數與折均 / 標準差
                     "fold_ap_low": ";".join(f"{m['ap_low']:.6f}" for m in fm),                                        # 每折 AP
                     "fold_roc_auc_low": ";".join(f"{m['roc_auc_low']:.6f}" for m in fm),                              # 每折 ROC-AUC
                     "fold_macro_f1_raw05": ";".join(f"{m['macro_f1']:.6f}" for m in fm),                              # 每折 raw@0.5 Macro F1（診斷）
                     "complexity": _complexity(spec["model_name"], params),                                           # 模型大小代理值
                     "fold_indices_sha256": fhash,                                                                    # 共用五折指紋
                     "fit_seconds_total": round(sum(m["fit_seconds"] for m in fm), 4)})                               # 總訓練秒數
        # 進度輸出
        if log is not None:
            # 印出單一試驗結果
            log(f"      trial {i:>2}（{source:<13}）：cv AP {summary['cv_ap_low_mean']:.4f} ± {summary['cv_ap_low_std']:.4f}"
                f"｜AUC {summary['cv_roc_auc_low_mean']:.4f}｜raw@0.5 Macro F1 {summary['cv_macro_f1_mean']:.4f}")
    # 試驗表
    trials = pd.DataFrame(rows)
    # 四捨五入後排序，避免浮點雜訊
    order = trials.assign(_ap=trials["cv_ap_low_mean"].round(12), _auc=trials["cv_roc_auc_low_mean"].round(12),
                          _apsd=trials["cv_ap_low_std"].round(12))  # 排序輔助欄
    # 依規則排序（AP 高 → AUC 高 → AP 標準差低 → 複雜度低 → trial 小）
    order = order.sort_values(["_ap", "_auc", "_apsd", "complexity", "trial"], ascending=[False, False, True, True, True])
    # 名次
    trials["rank"] = trials["trial"].map({t: r + 1 for r, t in enumerate(order["trial"])})
    # 最佳試驗編號
    best_trial = int(order.iloc[0]["trial"])
    # 標記最佳
    trials["is_best"] = trials["trial"] == best_trial
    # 回傳試驗表、最佳參數與其折指標
    return trials, candidates[best_trial][1], fold_records[best_trial]


def make_oof(spec, params, entries, cfg, build_model, make_weights):
    """以最佳參數重新產生完整 OOF（每筆來自不含其房東的訓練折）；回傳 (折指標, OOF, 寫入次數)。"""
    # 直接重用交叉驗證流程
    return cross_validate(spec, params, entries, cfg, build_model, make_weights)
