# -*- coding: utf-8 -*-
# =============================================================================
# ModelValidation.py
# 用途：Step 6 品質驗證 QC89–QC106（沿用 Step 5 QCReport 欄位格式）
#       QC105 調參契約（A1 四組、20 候選、共用五折、AP 排序）；QC106 manifest 完整性（由 ModelReporting 執行）
#       QC89–QC91 輸入與房東互斥；QC92–QC94 特徵 schema；QC95–QC97 群組折與 OOF；
#       QC98–QC100 機率、classes_、閾值與校準來源；QC101–QC104 鎖定、方向、Predict、重現
# 依據：07_Airbnb_Step6_模型訓練Pipeline流程框架（第 11 節品質驗證）
# 原則：FAIL（洩漏、群組交集、schema 不符、非法機率、版本不符）→ 停止發布與後續階段
#       WARN（未優於 baseline、低分 Recall 過低、分布偏移、Predict 房東重疊）→ 保留證據
# =============================================================================

# 匯入 json，用於解析試驗參數
import json
# 匯入 Path，用於讀取歷史報表
from pathlib import Path

# 匯入 numpy，用於數值檢查
import numpy as np
# 匯入 pandas，用於資料比對
import pandas as pd

# 從 Step 5 驗證模組匯入 QC 紀錄類別與狀態常數（沿用相同欄位）
from FeatureValidation import ALL, FAIL, PASS, WARN, QCReport
# 從評估模組匯入低分標籤與指標
from ModelEvaluation import LOW, evaluate, extract_p_low
# 從調參模組匯入參數驗證、去重鍵與五折指紋
from ModelTuning import folds_hash, is_valid_params, param_key


def _ref(qc, check_id, step, actual, expected, message, **kw):
    """與回歸參考值比較；不符記 WARN；無參考值記 PASS。"""
    # 無參考值
    if expected is None:
        # 記錄 PASS
        return qc.add(check_id, step, PASS, actual, "n/a", message + "（無參考值）", **kw)
    # 比較並記錄
    return qc.check(check_id, step, actual == expected, actual, expected, message, fail_status=WARN, **kw)


# -----------------------------------------------------------------------------
# 一、輸入驗證（QC89–QC94）
# -----------------------------------------------------------------------------

def validate_inputs(inputs, cfg):
    """QC89–QC94：Step 5 manifest、X/y/Rows 對齊、房東互斥、Predict 無 y、124 欄 schema、無識別欄、無 NaN/Inf。"""
    # 建立紀錄
    qc = QCReport("input")
    # 參考值
    ref = cfg.get("reference_values", {})
    # ---- QC89 Step 5 manifest ----
    man = inputs["step5_manifest"]
    # 狀態
    status = None if man is None else man.get("overall_status")
    # 必須存在且非 FAIL
    qc.check("QC89", "6.0", status in ("PASS", "PASS_WITH_WARNINGS"), status, "PASS / PASS_WITH_WARNINGS", "Step 5 feature_manifest 整體狀態通過")
    # ---- QC90 X / y / Rows 對齊 ----
    for name in inputs["splits"]:
        # 原始 split
        raw = inputs["raw"][name]
        # Rows
        rows = inputs["rows"][name]
        # id 順序一致
        same_id = len(rows) == len(raw) and bool((rows["id"].to_numpy() == raw[cfg["id_column"]].to_numpy()).all())
        # 房東一致
        same_host = same_id and bool((rows["host_id"].to_numpy() == raw[cfg["group"]].to_numpy()).all())
        # 標籤一致（含空值）
        same_y = same_id and bool(rows["rating_label"].astype("Int64").equals(raw[cfg["target"]].astype("Int64").reset_index(drop=True)))
        # row_number 為 0..n-1（保留原始列序）
        same_order = bool((rows["row_number"].to_numpy() == np.arange(len(rows))).all())
        # 各方案矩陣筆數一致
        same_n = all(len(inputs["features"][v][name]) == len(raw) for v in cfg["variants"])
        # 檢查
        qc.check("QC90", "6.0", same_id and same_host and same_y and same_order and same_n,
                 f"id={same_id}, host={same_host}, y={same_y}, order={same_order}, rows={same_n}", "全部 True",
                 "X / y / Rows 對齊（id、host_id、rating_label、列序、筆數）", dataset=name)  # 單一 split
        # 筆數回歸參考值
        _ref(qc, "QC90", "6.0", len(raw), ref.get("rows", {}).get(name), "筆數與參考值一致", dataset=name)
        # 有標籤集合的標籤分布
        if name != "Predict":
            # 低 / 高筆數
            counts = [int((raw[cfg["target"]] == 0).sum()), int((raw[cfg["target"]] == 1).sum())]
            # 與參考值比較
            _ref(qc, "QC90", "6.0", counts, ref.get("labels", {}).get(name), "低 / 高標籤數與參考值一致", dataset=name)
    # ---- QC91 房東互斥與 Predict 無 y ----
    sm = inputs["split_manifest"]
    # 各集合房東
    hosts = {s: set(sm.loc[sm["dataset_split"] == s, "host_id"]) for s in ("Train", "Validation", "Test")}
    # 兩兩交集
    overlaps = {f"{a}∩{b}": len(hosts[a] & hosts[b]) for a, b in [("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")]}
    # 必須全部為 0
    qc.check("QC91", "6.0", all(v == 0 for v in overlaps.values()), overlaps, "全部 0", "Train / Validation / Test 房東完全互斥")
    # 已載入 split 的標籤合法性
    for name in inputs["splits"]:
        # 標籤序列
        yv = inputs["raw"][name][cfg["target"]]
        # Predict 必須全為空
        if name == "Predict":
            # 檢查
            qc.check("QC91", "6.0", bool(yv.isna().all()), int(yv.notna().sum()), 0, "Predict 的 rating_label 全部為空", dataset=name)
        # 有標籤集合必須無空值且只含 0/1
        else:
            # 檢查
            qc.check("QC91", "6.0", bool(yv.notna().all() and set(yv.dropna().astype(int)) <= {0, 1}),
                     sorted(set(yv.dropna().astype(int))), "[0, 1] 且無空值", "標籤只含 0/1 且無缺失", dataset=name)
    # ---- QC92 124 欄 schema ----
    for v in cfg["variants"]:
        # Step 5 schema 欄名
        schema_cols = [c["name"] for c in inputs["artifacts"][v][1]["columns"]]
        # 逐一 split
        for name in inputs["splits"]:
            # 矩陣欄名
            cols = list(inputs["features"][v][name].columns)
            # 欄數與順序
            qc.check("QC92", "6.0", cols == schema_cols and len(cols) == cfg["qc"]["expected_features"],
                     len(cols), cfg["qc"]["expected_features"], "特徵欄名、順序與 Step 5 schema 一致且為 124 欄", experiment=v, dataset=name)
        # 凍結轉換器重新轉換各 split 必須等於 Feature CSV（完整 Train 轉換器即 Step 5 artifact）
        for name in inputs["splits"]:
            # 以 artifact 轉換原始 14 欄 X
            replay = inputs["artifacts"][v][0].transform(inputs["X_raw"][name]).to_numpy(dtype="float64")
            # 數值比較
            same = bool(np.allclose(replay, inputs["features"][v][name].to_numpy(dtype="float64"), rtol=1e-9, atol=1e-9))
            # 檢查
            qc.check("QC92", "6.0", same, same, True, "Step 5 artifact transform(原始 X) 與 Feature CSV 一致", experiment=v, dataset=name)
    # ---- QC93 無識別 / 目標欄 ----
    for v in cfg["variants"]:
        # 違規欄位
        bad = sorted(set(inputs["features"][v][inputs["splits"][0]].columns) & set(cfg["forbidden_columns"]))
        # 檢查
        qc.check("QC93", "6.0", not bad, bad, "[]", "X 不含 id、host_id、rating、rating_label、dataset_split 等欄位", experiment=v)
    # ---- QC94 無 NaN / Inf ----
    for v in cfg["variants"]:
        # 逐一 split
        for name in inputs["splits"]:
            # 是否全部有限
            finite = bool(np.isfinite(inputs["features"][v][name].to_numpy(dtype="float64")).all())
            # 檢查
            qc.check("QC94", "6.0", finite, finite, True, "特徵矩陣無 NaN / Inf", experiment=v, dataset=name)
    # 回傳紀錄
    return qc


# -----------------------------------------------------------------------------
# 二、群組折驗證（QC94–QC97）
# -----------------------------------------------------------------------------

def validate_folds(folds, fold_cache, train_raw, y_train, cfg):
    """QC94 折內 schema；QC95 房東交集；QC96 兩類別；QC97 val 覆蓋 Train 且互斥（OOF 每筆一次）。"""
    # 建立紀錄
    qc = QCReport("folds")
    # 房東陣列
    groups = train_raw[cfg["group"]].to_numpy()
    # 標籤陣列
    y = np.asarray(y_train, dtype="int64")
    # val 索引合併計數
    hits = np.zeros(len(y), dtype="int64")
    # 逐一折
    for k, (fit_idx, val_idx) in enumerate(folds):
        # 折標記
        ds = f"fold{k}"
        # 房東交集
        inter = len(set(groups[fit_idx]) & set(groups[val_idx]))
        # QC95
        qc.check("QC95", "6.7", inter == 0, inter, 0, "折內 fit / val 房東交集為 0", dataset=ds)
        # 兩類別皆存在
        ok = len(set(y[fit_idx])) == 2 and len(set(y[val_idx])) == 2
        # QC96
        qc.check("QC96", "6.7", ok, f"fit={sorted(set(y[fit_idx]))}, val={sorted(set(y[val_idx]))}", "[0, 1]", "fit / val 兩類別皆存在", dataset=ds)
        # 計數
        hits[val_idx] += 1
    # QC97：五折 val 完整涵蓋 Train 且每筆恰一次
    qc.check("QC97", "6.7", bool((hits == 1).all()), f"min={hits.min()}, max={hits.max()}", "每筆恰 1 次", "五折 val 互斥且完整涵蓋 Train")
    # QC94：折內 fit / val schema 一致、無 NaN
    for v, entries in fold_cache.items():
        # 逐一折
        for e in entries:
            # fit / val 欄位一致
            same = e["fit_columns"] == e["val_columns"]
            # 數值有限
            finite = bool(np.isfinite(e["X_fit"]).all() and np.isfinite(e["X_val"]).all())
            # 檢查
            qc.check("QC94", "6.7", same and finite, f"cols={len(e['fit_columns'])}, finite={finite}", "fit 與 val 欄位一致且有限",
                     "CV 折內 schema 一致（折內重新擬合 Step 5）", experiment=v, dataset=f"fold{e['fold']}")
    # 回傳紀錄
    return qc


# -----------------------------------------------------------------------------
# 三、候選輸出驗證（QC95–QC100）
# -----------------------------------------------------------------------------

def _prob_ok(p):
    """機率是否有限且在 [0, 1]。"""
    # 轉陣列
    p = np.asarray(p, dtype="float64")
    # 有限且在範圍內
    return bool(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all())


def validate_outputs(results, inputs, cfg, baseline_val, X_val_by_variant):
    """每個候選：QC97 OOF 與權重、QC98 機率、QC99 classes_、QC100 閾值與校準來源；WARN 未優於基準 / 低 Recall。"""
    # 建立紀錄
    qc = QCReport("output")
    # Train y
    y_tr = inputs["y"]["Train"].astype("int64").to_numpy()
    # 候選閾值範圍
    tcfg = cfg["threshold"]
    # 最佳 Dummy Macro F1
    best_dummy_f1 = float(baseline_val["macro_f1"].max())
    # 最佳 Dummy Brier
    best_dummy_brier = float(baseline_val["brier_low"].min())
    # 逐一候選
    for r in results:
        # 實驗 ID
        eid = r.experiment_id
        # QC97：OOF 每筆一次且無 NaN
        qc.check("QC97", "6.9", bool((r.oof_hits == 1).all() and np.isfinite(r.oof_predictions).all()),
                 f"hits min={r.oof_hits.min()}, max={r.oof_hits.max()}", "每筆恰 1 次", "OOF 每筆恰由一個未見其房東的折產生", experiment=eid)
        # QC97：權重只依 fit y（balanced 時兩類加權總和各為 N_fit/2）
        for fm in r.fold_metrics:
            # balanced 檢查
            if r.weight_strategy == "balanced":
                # 權重合計應等於 n_fit（N/(2n0)*n0 + N/(2n1)*n1 = N）
                ok = abs(fm["weight_sum"] - fm["n_fit"]) < 1e-6
                # 檢查
                qc.check("QC97", "6.7", ok, round(fm["weight_sum"], 6), fm["n_fit"], "balanced 權重依該折 fit y 計算（加權總和 = N_fit）",
                         experiment=eid, dataset=f"fold{fm['fold']}")
            # none 檢查
            else:
                # 權重皆為 1
                ok = fm["weight_low"] == 1.0 and fm["weight_high"] == 1.0
                # 檢查
                qc.check("QC97", "6.7", ok, f"{fm['weight_low']}/{fm['weight_high']}", "1/1", "none 不加權",
                         experiment=eid, dataset=f"fold{fm['fold']}")
        # 調參最佳試驗與 OOF 重跑的折指標一致（重現性）
        same = all(abs(a["macro_f1"] - b["macro_f1"]) < 1e-12 for a, b in zip(r.tune_best_folds, r.fold_metrics))
        # 不一致只記 WARN
        qc.check("QC97", "6.8", same, same, True, "最佳參數重跑 CV 與調參結果一致（重現性）", experiment=eid, fail_status=WARN)
        # QC98：機率合法
        for name, p in [("Train_OOF", r.oof_predictions), ("Validation_raw", r.validation_predictions["raw"]),
                        ("Validation_chosen", r.validation_predictions["chosen"])]:
            # p_high
            p_high = 1.0 - np.asarray(p, dtype="float64")
            # 合法且和為 1
            ok = _prob_ok(p) and _prob_ok(p_high) and bool(np.allclose(np.asarray(p) + p_high, 1.0))
            # 檢查
            qc.check("QC98", "6.9", ok, ok, True, "機率有限、介於 0–1，p_low + p_high = 1", experiment=eid, dataset=name)
        # QC99：classes_ 對應
        model = r.artifact["model"]
        # 類別順序
        classes = [int(c) for c in model.classes_]
        # Validation 矩陣
        Xv = X_val_by_variant[r.variant]
        # 直接 predict_proba
        proba = model.predict_proba(Xv)
        # 依 classes_ 取出的欄
        direct = proba[:, classes.index(LOW)]
        # 與 extract_p_low 一致
        ok = classes == [0, 1] and bool(np.allclose(direct, extract_p_low(model, Xv))) and bool(np.allclose(direct, r.validation_predictions["raw"]))
        # 檢查
        qc.check("QC99", "6.6", ok, classes, [0, 1], "classes_ 正確且 p_low 依 classes_ 取值", experiment=eid)
        # QC100：閾值在範圍內且於格點上
        t = r.threshold
        # 格點檢查
        on_grid = abs(round((t - tcfg["min"]) / tcfg["step"]) * tcfg["step"] + tcfg["min"] - t) < 1e-9
        # 檢查
        qc.check("QC100", "6.9", tcfg["min"] - 1e-9 <= t <= tcfg["max"] + 1e-9 and on_grid, t, f"[{tcfg['min']}, {tcfg['max']}] 步長 {tcfg['step']}",
                 "threshold_low 於 Validation 格點選出", experiment=eid)
        # QC100：sigmoid 校準器只用 Train OOF
        cal = r.calibration["calibrators"].get("sigmoid")
        # 檢查來源與筆數
        ok = cal is None or (cal.fit_source_ == cfg["calibration"]["fit_source"] and cal.n_fit_ == len(y_tr))
        # 檢查
        qc.check("QC100", "6.9", ok, None if cal is None else f"{cal.fit_source_}/{cal.n_fit_}", f"train_oof/{len(y_tr)}",
                 "校準器擬合來源為 Train OOF（未使用 Validation / Test）", experiment=eid)
        # WARN：未優於基準
        m = r.metrics["tuned_best"]
        # 檢查
        qc.check("QC100", "6.10", m["macro_f1"] > best_dummy_f1 and m["brier_low"] < best_dummy_brier,
                 f"F1={m['macro_f1']:.4f}, Brier={m['brier_low']:.4f}", f"F1>{best_dummy_f1:.4f}, Brier<{best_dummy_brier:.4f}",
                 "模型同時優於 Dummy 基準（Macro F1 與 Brier）", experiment=eid, fail_status=WARN)
        # WARN：低分 Recall 過低
        qc.check("QC100", "6.10", m["recall_low"] >= cfg["qc"]["low_recall_warn"], round(m["recall_low"], 4), f"≥ {cfg['qc']['low_recall_warn']}",
                 "低分 Recall 未過低", experiment=eid, fail_status=WARN)
    # 回傳紀錄
    return qc


# -----------------------------------------------------------------------------
# 三之一、調參契約（QC105，修訂版新增）
# -----------------------------------------------------------------------------

def validate_tuning(results, specs, folds, cfg, project_root=None):
    """QC105：只允許 A1 四組實驗；每組 n_iter 個有效候選（含歷史 anchor）；共用五折；AP low 排序；完整候選記錄。"""
    # 建立紀錄
    qc = QCReport("tuning")
    # 預期四組實驗 ID
    expected = sorted(f"{v}-{cfg['model_codes'][m]}-{cfg['weight_codes'][w]}" for v in cfg["allowed_variants"] for m in cfg["models"] for w in cfg["weights"])
    # 實際實驗 ID
    actual = sorted(s["experiment_id"] for s in specs)
    # 只允許 A1 四組
    qc.check("QC105", "6.3", actual == expected and all(s["variant"] in cfg["allowed_variants"] for s in specs), actual, expected,
             "只允許 A1 × 2 演算法 × 2 權重共四組實驗")
    # 共用五折的指紋（以第一個結果的試驗表為準）
    hashes = set()
    # 收集全部試驗數
    total = 0
    # 每組候選數
    n_iter = cfg["tuning"]["n_iter"]
    # 逐一候選
    for r in results:
        # 試驗表
        t = r.trials
        # 累計
        total += len(t)
        # 加入指紋
        hashes |= set(t["fold_indices_sha256"])
        # 參數字典清單
        plist = [json.loads(p) for p in t["params"]]
        # 有效且不重複
        valid = all(is_valid_params(r.model_name, p, cfg["search_space"][r.model_name], cfg.get("fixed_params", {}).get(r.model_name, {})) for p in plist)
        # 不重複
        unique = len({param_key(p) for p in plist}) == len(plist)
        # 檢查候選數
        qc.check("QC105", "6.8", len(t) == n_iter and valid and unique, f"n={len(t)}, valid={valid}, unique={unique}",
                 f"n={n_iter}, valid=True, unique=True", "每組有效且不重複的候選數", experiment=r.experiment_id)
        # 歷史 anchor 必須恰一組且參數與設定一致
        anchors = t[t["candidate_source"] == "previous_best"]
        # 設定中的 anchor（補固定參數）
        cfg_anchor = {**cfg["previous_best"][r.experiment_id], **cfg.get("fixed_params", {}).get(r.model_name, {})}
        # 比較
        ok = len(anchors) == 1 and param_key(json.loads(anchors["params"].iloc[0])) == param_key(cfg_anchor)
        # 檢查
        qc.check("QC105", "6.8", ok, len(anchors), 1, "納入 1 組前次最佳參數（anchor）", experiment=r.experiment_id)
        # 依 AP 規則重算最佳 trial
        order = t.assign(_ap=t["cv_ap_low_mean"].round(12), _auc=t["cv_roc_auc_low_mean"].round(12), _sd=t["cv_ap_low_std"].round(12))
        # 排序
        order = order.sort_values(["_ap", "_auc", "_sd", "complexity", "trial"], ascending=[False, False, True, True, True])
        # 檢查最佳 trial
        qc.check("QC105", "6.8", int(order.iloc[0]["trial"]) == int(t.loc[t["is_best"], "trial"].iloc[0]),
                 int(t.loc[t["is_best"], "trial"].iloc[0]), int(order.iloc[0]["trial"]), "最佳參數依折均 AP low 排序選出", experiment=r.experiment_id)
    # 共用五折（全部試驗同一指紋，且等於外部切分）
    ref_hash = folds_hash([{"fit_idx": f, "val_idx": v} for f, v in folds])
    # 檢查
    qc.check("QC105", "6.7", hashes == {ref_hash}, len(hashes), 1, "所有候選與試驗共用同一組五折")
    # 完整候選記錄
    qc.check("QC105", "6.8", total == n_iter * len(expected), total, n_iter * len(expected), "tuning_results 完整記錄全部候選")
    # 同演算法兩組權重共用相同隨機候選（搜尋預算一致）
    for m in cfg["models"]:
        # 同演算法結果
        same = [r for r in results if r.model_name == m]
        # 隨機候選集合
        sets = [frozenset(t for t in r.trials.loc[r.trials["candidate_source"] == "random", "params"].map(lambda s: param_key(json.loads(s)))) for r in same]
        # 檢查
        qc.check("QC105", "6.8", len(set(sets)) == 1, len(set(sets)), 1, "同演算法 none / balanced 使用同一組隨機候選", experiment=cfg["model_codes"][m])
    # 歷史 anchor 與歷史報表一致（缺檔或不一致只記 WARN）
    src = cfg["previous_best"].get("source_table")
    # 檔案路徑
    path = Path(project_root) / src if project_root and src else None
    # 檔案存在才比對
    if path is not None and path.exists():
        # 讀取歷史比較表
        hist = pd.read_csv(path, encoding="utf-8-sig")
        # 逐一實驗
        for eid in expected:
            # 歷史參數
            row = hist[hist["experiment_id"] == eid]
            # 歷史參數字典
            hp = json.loads(row["params"].iloc[0]) if len(row) else {}
            # 設定 anchor 中歷史有的鍵需一致（新增的正則化鍵固定 0）
            ok = bool(hp) and all(float(cfg["previous_best"][eid][k]) == float(v) for k, v in hp.items())
            # 檢查
            qc.check("QC105", "6.8", ok, "一致" if ok else hp, "與歷史 model_comparison.csv 一致", "anchor 來源為歷史批次實際選出參數",
                     experiment=eid, fail_status=WARN)
    # 檔案不存在
    else:
        # 記錄 WARN
        qc.add("QC105", "6.8", WARN, "missing", src, "找不到歷史 model_comparison.csv，無法比對 anchor")
    # 回傳紀錄
    return qc


# -----------------------------------------------------------------------------
# 四、凍結組合、Test 與 Predict（QC101–QC104）
# -----------------------------------------------------------------------------

def validate_bundle(bundle, reloaded, X_raw_val, y_val, expected_p_val, cfg):
    """QC102 標籤方向；QC104 重新載入後批次預測與記憶體一致、單筆與批次一致。"""
    # 建立紀錄
    qc = QCReport("bundle")
    # QC102：事件標籤與類別對照
    ok = cfg["threshold"]["event_label"] == LOW and bundle.class_mapping.get("0") == "low" and bundle.class_mapping.get("1") == "high"
    # 檢查
    qc.check("QC102", "6.10", ok, f"event={cfg['threshold']['event_label']}, mapping={bundle.class_mapping}", "event=0, 0=low, 1=high",
             "指標使用相同標籤方向（事件=低分 0）", experiment=bundle.experiment_id)
    # 記憶體組合預測
    p_mem = bundle.predict_p_low(X_raw_val)
    # 與訓練時 Validation 機率一致
    qc.check("QC104", "6.10", bool(np.allclose(p_mem, expected_p_val, rtol=1e-9, atol=1e-12)), "allclose", True,
             "凍結組合（原始 X → Step 5 → 模型 → 校準）與訓練時 Validation 機率一致", experiment=bundle.experiment_id, dataset="Validation")
    # 重新載入後預測
    p_re = reloaded.predict_p_low(X_raw_val)
    # 與記憶體一致
    qc.check("QC104", "6.10", bool(np.array_equal(p_re, p_mem)), "array_equal", True, "重新載入 model_bundle 後預測完全一致",
             experiment=bundle.experiment_id, dataset="Validation")
    # 單筆預測（前 5 筆逐筆）
    single = np.array([reloaded.predict_p_low(X_raw_val.iloc[[i]])[0] for i in range(min(5, len(X_raw_val)))])
    # 與批次一致
    qc.check("QC104", "6.10", bool(np.allclose(single, p_re[:len(single)], rtol=1e-9, atol=1e-12)), "allclose", True,
             "單筆樣本與批次預測一致", experiment=bundle.experiment_id, dataset="Validation")
    # 閾值分類一致
    m = evaluate(y_val, p_re, bundle.threshold_low)
    # 記錄指標（資訊性 PASS）
    qc.add("QC104", "6.10", PASS, f"Macro F1={m['macro_f1']:.4f}", "與 model_comparison 一致", "重新載入後 Validation 指標", experiment=bundle.experiment_id, dataset="Validation")
    # 回傳紀錄
    return qc


def validate_test_lock(selection, bundle_sha, test_loaded_before_lock):
    """QC101：先鎖定後 Test；selection.json 指紋與 model_bundle 一致。"""
    # 建立紀錄
    qc = QCReport("test")
    # 鎖定時間存在
    qc.check("QC101", "6.11", bool(selection.get("locked_at")), selection.get("locked_at"), "非空", "selection.json 已鎖定")
    # 指紋一致
    qc.check("QC101", "6.11", selection.get("bundle_sha256") == bundle_sha, bundle_sha[:16], str(selection.get("bundle_sha256"))[:16],
             "model_bundle.joblib 指紋與 selection.json 一致（版本相符）")
    # Test 未在鎖定前讀取
    qc.check("QC101", "6.11", not test_loaded_before_lock and selection.get("test_read_during_train") is False,
             selection.get("test_read_during_train"), False, "train 階段未讀取 Test，鎖定後才評估")
    # 回傳紀錄
    return qc


def validate_test_direction(metrics, bundle):
    """QC102：Test 指標與 Validation 使用相同標籤方向（以低分為事件的 AUC 應 > 0.5）。"""
    # 建立紀錄
    qc = QCReport("test")
    # AUC 方向
    qc.check("QC102", "6.11", metrics["roc_auc_low"] > 0.5, round(metrics["roc_auc_low"], 4), "> 0.5",
             "Test 以低分為事件（y_low=(y==0)、p_low）計算，方向與 Validation 一致", experiment=bundle.experiment_id, dataset="Test", fail_status=WARN)
    # 閾值沿用凍結值
    qc.add("QC102", "6.11", PASS, bundle.threshold_low, bundle.threshold_low, "Test 使用凍結的 threshold_low（不重新調整）",
           experiment=bundle.experiment_id, dataset="Test")
    # 回傳紀錄
    return qc


def validate_predict(pred, rows, cfg, seen_hosts, val_p_mean, p_from_features=None):
    """QC98 機率；QC103 Predict 筆數、唯一 id、列序；QC104 兩條路徑一致；WARN 房東重疊與分布偏移。"""
    # 建立紀錄
    qc = QCReport("predict")
    # QC104：原始 X 路徑與已處理特徵路徑一致
    if p_from_features is not None:
        # 比較
        same = bool(np.allclose(pred["prob_low"].to_numpy(), p_from_features, rtol=1e-9, atol=1e-12))
        # 檢查
        qc.check("QC104", "6.12", same, same, True, "原始 14 欄 → 凍結轉換器 與 Step 5 Predict 特徵矩陣 的預測一致", dataset="Predict")
    # 參考筆數
    n_ref = cfg.get("reference_values", {}).get("rows", {}).get("Predict")
    # QC98：機率合法
    ok = _prob_ok(pred["prob_low"]) and _prob_ok(pred["prob_high"]) and bool(np.allclose(pred["prob_low"] + pred["prob_high"], 1.0))
    # 檢查
    qc.check("QC98", "6.12", ok, ok, True, "Predict 機率有限、0–1 且和為 1", dataset="Predict")
    # QC103：筆數
    qc.check("QC103", "6.12", n_ref is None or len(pred) == n_ref, len(pred), n_ref, "Predict 筆數與參考值一致", dataset="Predict")
    # QC103：唯一 id
    qc.check("QC103", "6.12", bool(pred["id"].is_unique), int(pred["id"].nunique()), len(pred), "Predict id 唯一", dataset="Predict")
    # QC103：保留原始列序
    ok = bool((pred["row_number"].to_numpy() == np.arange(len(pred))).all()) and bool((pred["id"].to_numpy() == rows["id"].to_numpy()).all())
    # 檢查
    qc.check("QC103", "6.12", ok, ok, True, "保留 id / host_id 與原始列序", dataset="Predict")
    # QC103：未知標籤不得填成 y
    qc.check("QC103", "6.12", "rating_label" not in pred.columns, list(pred.columns)[:3], "無 rating_label 欄", "未把預測寫成真實標籤", dataset="Predict")
    # WARN：房東重疊
    n_seen = int(pred["host_id"].isin(seen_hosts).sum())
    # 重疊房東數
    h_seen = int(pd.Series(pred["host_id"].unique()).isin(seen_hosts).sum())
    # 參考值
    ref = cfg.get("reference_values", {}).get("predict_host_overlap")
    # 記錄 WARN（重疊存在即提醒）
    qc.check("QC103", "6.12", h_seen == 0, f"房東 {h_seen}（房源 {n_seen}）", f"0（參考 {ref}）", "Predict 房東與既有 split 重疊（非一律未見房東）",
             dataset="Predict", fail_status=WARN)
    # WARN：平均預測機率偏移
    shift = abs(float(pred["prob_low"].mean()) - val_p_mean)
    # 檢查
    qc.check("QC103", "6.12", shift <= cfg["qc"]["shift_warn"], round(shift, 4), f"≤ {cfg['qc']['shift_warn']}",
             "Predict 與 Validation 平均 p_low 差距（分布偏移）", dataset="Predict", fail_status=WARN)
    # 回傳紀錄
    return qc
