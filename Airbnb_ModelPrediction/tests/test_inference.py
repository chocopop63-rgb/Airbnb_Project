# -*- coding: utf-8 -*-
# =============================================================================
# test_inference.py
# 用途：Step 7 推論服務回歸測試（QC7-01、QC7-02、QC7-03、QC7-04、QC7-06 的 Python 端）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.12 驗收 QC 清單）
# 執行：env\Scripts\python.exe -m pytest tests -q
# =============================================================================

# 匯入 json，用於建立暫存註冊表
import json
# 匯入 math，用於 logit 計算
import math

# 匯入 numpy，用於數值比對
import numpy as np
# 匯入 pandas，用於讀取既有預測結果
import pandas as pd
# 匯入 pytest
import pytest

# 匯入共用工具
from conftest import to_listing
# 匯入設定類別與全域設定
from services.Settings import SETTINGS, Settings
# 匯入模型註冊表
from services.ModelRegistry import ModelRegistry

# 四個核准模型
EXPERIMENTS = ["A1-M03-A", "A1-M03-B", "A1-M02-A", "A1-M02-B"]


# -----------------------------------------------------------------------------
# QC7-01：可信模型及 schema hash 相符，14→124 特徵順序一致，任何缺檔不得默默回退
# -----------------------------------------------------------------------------

def test_qc7_01_all_models_ready(client):
    """四個模型皆通過雜湊與 schema 驗證，readiness 為 200。"""
    # 呼叫 readiness
    r = client.get("/health/ready")
    # 200
    assert r.status_code == 200
    # 每個模型都是 ready
    assert {m["experiment_id"]: m["status"] for m in r.json()["models"]} == {e: "ready" for e in EXPERIMENTS}


def test_qc7_01_feature_order(client, listing):
    """轉換後 124 欄名稱與順序等於 schema。"""
    # 取得註冊表
    registry = client.app.state.registry
    # 匯入轉換函式
    from services.InputValidation import parse_listing, to_frame
    # 驗證範例
    item, _ = parse_listing(listing)
    # 逐一模型
    for eid in EXPERIMENTS:
        # 取得 bundle
        bundle = registry.get(eid).bundle
        # 轉換
        X = bundle.transform(to_frame([item]))
        # 欄數 124
        assert X.shape[1] == 124
        # 欄名與順序一致
        assert list(X.columns) == [c["name"] for c in bundle.schema["columns"]]
        # schema hash 與註冊表一致
        assert bundle.schema["schema_hash"] == SETTINGS.registry["schema_hash"]


def test_qc7_01_tampered_hash_not_fallback(tmp_path):
    """註冊表雜湊被改動時，該模型標記 failed 且不回退到其他模型。"""
    # 複製註冊表
    reg = json.loads(SETTINGS.registry_path.read_text(encoding="utf-8"))
    # 改壞 A1-M02-A 的模型雜湊
    reg["models"][2]["files"]["model.joblib"] = "0" * 64
    # 寫入暫存註冊表
    path = tmp_path / "model_registry.json"
    # 寫檔
    path.write_text(json.dumps(reg), encoding="utf-8")
    # 以暫存註冊表載入
    registry = ModelRegistry(Settings(registry_path=path)).load()
    # 被改動的模型失敗
    assert registry.models["A1-M02-A"].status == "failed"
    # 預設模型仍可用
    assert registry.is_ready()
    # 請求失敗模型 → 503，不會改用其他模型
    with pytest.raises(Exception) as info:
        # 查找
        registry.get("A1-M02-A")
    # 狀態碼 503
    assert info.value.status_code == 503


# -----------------------------------------------------------------------------
# QC7-02：四模型各用對應校準器 / 閾值；p_low + p_high = 1；分類邊界
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("eid", EXPERIMENTS)
def test_qc7_02_model_switch(client, listing, eid):
    """每個模型回傳自己的校準方式與閾值，機率和為 1，分類符合 p_low ≥ t。"""
    # 註冊表設定
    entry = next(m for m in SETTINGS.registry["models"] if m["experiment_id"] == eid)
    # 呼叫 API
    body = client.post("/api/v1/predict", json={"experiment_id": eid, "listing": listing}).json()
    # 模型 ID
    assert body["experiment_id"] == eid
    # 校準方式
    assert body["calibration"] == entry["calibration"]
    # 閾值
    assert body["threshold_low"] == entry["threshold_low"]
    # 機率和
    assert abs(body["prob_low"] + body["prob_high"] - 1) <= 1e-9
    # 分類規則
    assert body["predicted_rating_label"] == (0 if body["prob_low"] >= body["threshold_low"] else 1)


def test_qc7_02_threshold_boundary(client):
    """閾值邊界：p_low 恰等於閾值判為低分，略小判為高分。"""
    # 匯入分類函式
    from ModelEvaluation import predict_label
    # 逐一模型閾值
    for entry in SETTINGS.registry["models"]:
        # 閾值
        t = entry["threshold_low"]
        # 等於 → 0，略小 → 1
        assert list(predict_label(np.array([t, t - 1e-12]), t)) == [0, 1]


# -----------------------------------------------------------------------------
# QC7-03：選定模型對舊 Predict 同列同輸入結果一致（機率誤差 ≤ 1e-8、分類完全相同）
# -----------------------------------------------------------------------------

def test_qc7_03_regression_with_predict_results(client, predict_rows):
    """以批次 API 重算 3,752 筆，與 Step 6 predict_results.csv 比對。"""
    # 讀取既有預測
    old = pd.read_csv(SETTINGS.path("predict_results"), dtype={"id": "int64", "host_id": "int64"})
    # 新結果
    new = []
    # 每 500 列一批
    for start in range(0, len(predict_rows), 500):
        # 本批資料
        part = predict_rows.iloc[start:start + 500]
        # 組合列
        rows = [{"row_number": int(i), "id": int(r["id"]), "host_id": int(r["host_id"]), "listing": to_listing(r)} for i, r in part.iterrows()]
        # 呼叫批次 API
        body = client.post("/api/v1/predict/batch", json={"experiment_id": SETTINGS.default_experiment, "rows": rows}).json()
        # 不應有錯誤列
        assert body["errors"] == []
        # 收集結果
        new.extend(body["results"])
    # 轉為 DataFrame
    new = pd.DataFrame(new)
    # 依 id 合併
    merged = old.merge(new, on="id", suffixes=("_old", "_new"))
    # 筆數一致
    assert len(merged) == len(old) == 3752
    # 機率誤差
    assert (merged["prob_low_old"] - merged["prob_low_new"]).abs().max() <= 1e-8
    # 分類完全相同
    assert (merged["predicted_rating_label_old"] == merged["predicted_rating_label_new"]).all()


# -----------------------------------------------------------------------------
# QC7-04：單筆 / 批次同輸入一致；列序、錯誤、缺值、未知類別、重複 ID
# -----------------------------------------------------------------------------

def test_qc7_04_single_equals_batch(client, listing):
    """同輸入單筆與批次結果相同，且批次維持輸入列序。"""
    # 單筆
    single = client.post("/api/v1/predict", json={"listing": listing}).json()
    # 第二筆改價格
    other = {**listing, "price": 300}
    # 批次（列序 5、2）
    body = client.post("/api/v1/predict/batch", json={"rows": [{"row_number": 5, "listing": listing},
                                                               {"row_number": 2, "listing": other}]}).json()
    # 列序維持
    assert [r["row_number"] for r in body["results"]] == [5, 2]
    # 機率相同
    assert body["results"][0]["prob_low"] == single["prob_low"]


def test_qc7_04_row_errors_and_warnings(client, listing):
    """錯誤列不影響其他列；缺值與未知類別產生警示；重複 row_number 為錯誤、重複 id 為警示。"""
    # 組合批次
    rows = [
        {"row_number": 0, "id": 1, "listing": listing},                                   # 正常
        {"row_number": 1, "id": 1, "listing": {**listing, "baths": None}},                # 缺值 + 重複 id
        {"row_number": 2, "listing": {**listing, "price": -1}},                           # 負價格 → 錯誤
        {"row_number": 3, "listing": {**listing, "neighbourhood": "Atlantis"}},          # 未知社區 → 警示
        {"row_number": 3, "listing": listing},                                            # 重複 row_number → 錯誤
        {"row_number": 4, "listing": {**listing, "is_Studio": 1}},                        # Studio 卻有 bedrooms → 錯誤
    ]  # 結束批次
    # 呼叫 API
    body = client.post("/api/v1/predict/batch", json={"rows": rows}).json()
    # 成功列
    ok = {r["row_number"]: r for r in body["results"]}
    # 錯誤列序
    bad = {e["row_number"] for e in body["errors"]}
    # 成功 0、1、3
    assert set(ok) == {0, 1, 3}
    # 錯誤 2、3（重複）、4
    assert bad == {2, 3, 4}
    # 缺值警示
    assert any(w["code"] == "IMPUTED_VALUE" for w in ok[1]["warnings"])
    # 重複 id 警示
    assert any(w["code"] == "DUPLICATE_ID" for w in ok[1]["warnings"])
    # 未知類別警示
    assert any(w["code"] == "UNKNOWN_CATEGORY" for w in ok[3]["warnings"])


def test_error_codes(client, listing):
    """400 格式錯誤、404 模型不存在、409 版本不符、413 超出限制、422 欄位不合法（含目標欄位混入）。"""
    # 400
    assert client.post("/api/v1/predict", content=b"{bad", headers={"content-type": "application/json"}).status_code == 400
    # 404
    assert client.post("/api/v1/predict", json={"experiment_id": "A1-M99-Z", "listing": listing}).status_code == 404
    # 409
    assert client.post("/api/v1/predict", json={"run_id": "20000101_000000", "listing": listing}).status_code == 409
    # 413
    assert client.post("/api/v1/predict/batch", json={"rows": [{"row_number": i, "listing": listing} for i in range(501)]}).status_code == 413
    # 422：rating 不得作為特徵
    r = client.post("/api/v1/predict", json={"listing": {**listing, "rating": 4.9}})
    # 狀態碼
    assert r.status_code == 422
    # 回應含 request_id 且不含伺服器路徑
    assert r.json()["request_id"] and ":\\" not in r.text


# -----------------------------------------------------------------------------
# QC7-06（Python 端）：模擬基準不變、差值正確；XAI 方向與尺度正確
# -----------------------------------------------------------------------------

def test_qc7_06_simulation(client, listing):
    """模擬基準等於單筆結果，差值 = (新 − 基準) × 100，跨閾值旗標正確。"""
    # 單筆
    single = client.post("/api/v1/predict", json={"listing": listing}).json()
    # 模擬
    body = client.post("/api/v1/simulate", json={"baseline": listing, "scenarios": [
        {"name": "A", "changes": {"price": 100}}, {"name": "B", "changes": {"minimum_nights": 3}}]}).json()
    # 基準相同
    assert body["baseline"]["prob_low"] == single["prob_low"]
    # 逐一情境
    for sc in body["scenarios"]:
        # 差值
        assert abs(sc["delta_prob_low_pp"] - (sc["prob_low"] - single["prob_low"]) * 100) < 1e-12
        # 跨閾值旗標
        assert sc["crosses_threshold"] == (sc["predicted_rating_label"] != single["predicted_rating_label"])
    # 情境 A 只改 price
    assert body["scenarios"][0]["changed_fields"] == ["price"]


@pytest.mark.parametrize("eid", EXPERIMENTS)
def test_qc7_06_explain_scale_and_direction(client, listing, eid):
    """base_value + Σ貢獻 = logit(未校準 p_low)，方向文字與符號一致。"""
    # 呼叫 API
    body = client.post("/api/v1/explain", json={"experiment_id": eid, "listing": listing}).json()
    # 低分 logit
    margin = math.log(body["p_raw_low"] / (1 - body["p_raw_low"]))
    # 加總誤差在容許範圍內
    assert abs(body["base_value"] + sum(g["contribution"] for g in body["grouped_features"]) - margin) < SETTINGS.config["explain"]["additivity_tolerance"]
    # 方向文字
    assert all((t["direction"] == "提高低分風險") == (t["contribution"] > 0) for t in body["top_features"])
    # 尺度標示
    assert body["output_space"].startswith("log_odds_low")
