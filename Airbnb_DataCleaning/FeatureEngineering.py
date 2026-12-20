# -*- coding: utf-8 -*-
# =============================================================================
# FeatureEngineering.py
# 用途：Step 5 特徵工程調度：讀取 Step 3 四個 split → 分離 X / y / Rows
#       → 以 Train 擬合四方案（A1 / A2 / B1 / B2）→ 轉換 16 組矩陣 → 建立分析報表
# 依據：06_Airbnb_Step5_特徵工程Pipeline流程框架（第 4、5、6、8 節）
# 原則：只讀取 Step 3 CSV，不修改；Step 4 feature_candidates.csv 僅作策略追溯
# =============================================================================

# 匯入 hashlib，用於計算設定與資料指紋
import hashlib
# 匯入 json，用於讀取設定檔
import json
# 匯入 Path，用於處理路徑
from pathlib import Path

# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於資料處理
import pandas as pd
# 匯入 scipy.stats，用於偏態計算
from scipy import stats
# 匯入互資訊計算函式
from sklearn.feature_selection import mutual_info_classif
# 匯入 MinMax、Robust、Standard 縮放器（僅用於 Train 比較報表）
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

# 從轉換器模組匯入轉換器與衍生特徵名稱
from FeatureTransformers import AVAILABILITY_RATIO, IS_MULTI_LISTING_HOST, AirbnbFeatureTransformer, infrequent_categories, log_name

# 四個 split 的固定順序
SPLITS = ["Train", "Validation", "Test", "Predict"]
# 有標籤的 split
LABELED_SPLITS = ["Train", "Validation", "Test"]
# 四種實驗方案的固定順序
VARIANTS = ["A1", "A2", "B1", "B2"]
# Step 3 split CSV 的讀檔型態契約（id、host_id 保留 int64；rating_label 為 nullable Int64）
SPLIT_DTYPES = {
    "id": "int64", "host_id": "int64", "neighbourhood_group": "str", "neighbourhood": "str",   # 識別與地區
    "latitude": "float64", "longitude": "float64", "room_type": "str", "price": "float64",       # 位置、房型、價格
    "minimum_nights": "int64", "calculated_host_listings_count": "int64",                         # 最短天數、房東房源數
    "availability_365": "int64", "license": "str", "rating": "float64", "bedrooms": "Int64",      # 可訂天數、許可、評分、臥室
    "beds": "int64", "baths": "float64", "rating_status": "str", "is_Studio": "int64",            # 床、浴室、評分狀態、Studio
    "rating_label": "Int64", "dataset_split": "str",                                              # 標籤、集合
}  # 結束型態字典
# 步驟名稱（feature_summary 使用）
STEP_NAMES = {
    "5.1": "選欄", "5.2": "型態", "5.3": "缺失值", "5.4": "類別編碼", "5.5": "離群值截尾",  # 前五步
    "5.6": "Log 轉換", "5.7": "縮放", "5.8": "衍生特徵", "5.9": "特徵選擇", "5.10": "最終驗證",  # 後五步
}  # 結束步驟字典


# -----------------------------------------------------------------------------
# 一、設定與輸入
# -----------------------------------------------------------------------------

def load_config(path):
    """讀取 Step 5 設定檔並檢查必要鍵值。"""
    # 以 UTF-8 讀取 JSON
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    # 必要鍵值
    required = ["split_dir", "feature_dir", "artifact_dir", "report_dir", "target", "numeric_features",
                "categorical_features", "binary_features", "exclude_input", "imputation", "encoding",
                "capping", "log_features", "derived", "selection", "experiments", "qc"]  # 第 7 節建議結構
    # 找出缺少的鍵值
    missing = [k for k in required if k not in cfg]
    # 缺鍵即 FAIL
    if missing:
        # 拋出錯誤
        raise ValueError(f"[FeatureEngineering FAIL] 設定檔缺少鍵值：{missing}")
    # 回傳設定
    return cfg


def config_hash(cfg):
    """以排序後 JSON 計算設定檔 SHA-256（manifest 使用）。"""
    # 序列化為穩定字串
    text = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    # 回傳雜湊
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    """計算檔案 SHA-256（輸入 split 指紋）。"""
    # 建立雜湊器
    h = hashlib.sha256()
    # 以二進位開檔
    with open(path, "rb") as fh:
        # 分塊讀取
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            # 更新雜湊
            h.update(chunk)
    # 回傳十六進位字串
    return h.hexdigest()


def read_split(path):
    """依型態契約讀取 Step 3 split CSV（空字串視為缺失）。"""
    # 讀取 CSV
    return pd.read_csv(path, encoding="utf-8", dtype=SPLIT_DTYPES, keep_default_na=False, na_values=[""])


def load_split_inputs(project_root, cfg):
    """讀取四個 split、manifest、Step 3 QC 與 Step 4 候選表；回傳輸入字典。"""
    # 轉為 Path
    root = Path(project_root)
    # split 資料夾
    split_dir = root / cfg["split_dir"]
    # 收集四個 split
    splits = {}
    # 收集檔案指紋
    fingerprints = {}
    # 逐一讀取
    for name in SPLITS:
        # 檔案路徑
        path = split_dir / cfg["split_files"][name]
        # 不存在即 FAIL
        if not path.exists():
            # 拋出錯誤
            raise ValueError(f"[FeatureEngineering FAIL] 找不到 {name}：{path}（請先執行 Step 1–3）")
        # 讀取資料
        splits[name] = read_split(path)
        # 記錄檔案雜湊
        fingerprints[name] = {"path": path.relative_to(root).as_posix(), "sha256": file_sha256(path), "rows": len(splits[name])}
    # manifest 路徑
    manifest_path = split_dir / cfg["manifest_file"]
    # 讀取 manifest（明確指定整數精度）
    manifest = pd.read_csv(manifest_path, dtype={"id": "int64", "host_id": "int64", "fold_id": "Int64", "dataset_split": "str"},
                           keep_default_na=False, na_values=[""])  # 空字串視為缺失
    # 記錄 manifest 指紋
    fingerprints["split_manifest"] = {"path": manifest_path.relative_to(root).as_posix(), "sha256": file_sha256(manifest_path), "rows": len(manifest)}
    # Step 3 QC 路徑
    qc_path = root / cfg["step3_qc_path"]
    # 讀取 Step 3 QC（不存在時為 None，交由輸入驗證 FAIL）
    step3_qc = pd.read_csv(qc_path, encoding="utf-8-sig", dtype="str") if qc_path.exists() else None
    # Step 4 候選表路徑
    cand_path = root / cfg["eda_candidates"]
    # 讀取候選表（僅策略追溯；不存在時為 None）
    candidates = pd.read_csv(cand_path, encoding="utf-8-sig", dtype="str") if cand_path.exists() else None
    # 記錄候選表指紋
    if cand_path.exists():
        # 加入指紋
        fingerprints["feature_candidates"] = {"path": cand_path.relative_to(root).as_posix(), "sha256": file_sha256(cand_path)}
    # 回傳輸入字典
    return {"splits": splits, "manifest": manifest, "step3_qc": step3_qc, "eda_candidates": candidates, "fingerprints": fingerprints}


def input_features(cfg):
    """14 個 allowlist 特徵。"""
    # 數值 + 類別 + 二元
    return list(cfg["numeric_features"]) + list(cfg["categorical_features"]) + list(cfg["binary_features"])


def split_X_y_metadata(splits, cfg):
    """分離各 split 的 X（14 欄）、y（rating_label）與 Rows 輔助欄；不修改原始 DataFrame。"""
    # 收集 X
    X = {}
    # 收集 y
    y = {}
    # 收集 Rows
    rows = {}
    # 逐一處理
    for name in SPLITS:
        # 取出 split
        df = splits[name]
        # X 只含 allowlist 特徵（複製，避免影響原始資料）
        X[name] = df[input_features(cfg)].copy()
        # y：rating_label（Predict 為全部缺失）
        y[name] = df[cfg["target"]].astype("Int64").copy()
        # Rows：row_number 為 split 檔內原始列位置
        rows[name] = pd.DataFrame({
            "row_number": np.arange(len(df), dtype="int64"),               # 原始列位置
            "id": df[cfg["id_column"]].astype("int64").to_numpy(),          # 房源 id
            "host_id": df[cfg["group_column"]].astype("int64").to_numpy(),  # 房東 id
            "dataset_split": df[cfg["split_column"]].astype("str").to_numpy(),  # 所屬集合
            "rating_label": df[cfg["target"]].astype("Int64").to_numpy(),   # 標籤（Predict 留空）
        }, index=df.index)  # 沿用原始索引
    # 回傳三個字典
    return X, y, rows


# -----------------------------------------------------------------------------
# 二、擬合與轉換
# -----------------------------------------------------------------------------

class FittedBundle:
    """四方案已擬合轉換器的集合；transform 只使用已擬合參數。"""

    def __init__(self, transformers, cfg):
        """transformers：{variant: 已擬合 AirbnbFeatureTransformer}。"""
        # 保存轉換器字典
        self.transformers = transformers
        # 保存設定
        self.cfg = cfg

    @property
    def variants(self):
        """已擬合的方案清單。"""
        # 依固定順序回傳
        return [v for v in VARIANTS if v in self.transformers]

    def transform(self, X, variant):
        """以指定方案轉換 X（不重新 fit）。"""
        # 方案不存在即 FAIL
        if variant not in self.transformers:
            # 拋出錯誤
            raise ValueError(f"[FeatureEngineering FAIL] 未擬合的方案：{variant}")
        # 呼叫已擬合轉換器
        return self.transformers[variant].transform(X)

    def selected_features(self, variant="A1"):
        """回傳指定方案的最終欄位。"""
        # 讀取轉換器的選擇結果
        return list(self.transformers[variant].selected_features_)

    def schema(self, variant, versions=None):
        """建立方案 schema（欄名、順序、型態、種類、雜湊與版本）。"""
        # 取出轉換器
        tf = self.transformers[variant]
        # 數值欄位集合
        numeric = set(tf.numeric_output_features())
        # 逐欄描述
        columns = [{"position": i, "name": c, "dtype": "float64" if c in numeric else "int8",
                    "kind": "numeric" if c in numeric else "binary"} for i, c in enumerate(tf.selected_features_)]  # 欄位清單
        # 以欄名與型態計算 schema 雜湊
        schema_hash = hashlib.sha256(json.dumps([(c["name"], c["dtype"]) for c in columns]).encode("utf-8")).hexdigest()
        # 回傳 schema 字典
        return {
            "variant": variant,                                                    # 方案
            "host_cap": bool(tf.host_cap),                                         # 房東數是否截尾
            "scale": bool(tf.scale),                                               # 是否縮放
            "input_features": list(tf.feature_names_in_),                          # 14 個輸入特徵
            "n_features": len(columns),                                            # 輸出欄數
            "n_numeric": len(numeric),                                             # 數值欄數
            "n_binary": len(columns) - len(numeric),                               # 二元欄數
            "columns": columns,                                                    # 欄位明細
            "schema_hash": schema_hash,                                            # schema 雜湊
            "fit_scope": "Train only",                                             # 擬合範圍
            "versions": versions or {},                                            # 套件版本
        }  # 結束 schema


class FeatureEngineering:
    """Step 5 擬合器：以 Train 擬合四方案並回傳 FittedBundle。"""

    def __init__(self, cfg):
        """保存設定。"""
        # 設定字典
        self.cfg = cfg

    def fit(self, train_X, y_train=None):
        """以 Train X 擬合設定中的每個方案（y 不參與轉換參數，僅保留介面）。"""
        # 收集已擬合轉換器
        transformers = {}
        # 逐一方案擬合
        for variant in VARIANTS:
            # 方案設定不存在則略過
            if variant not in self.cfg["experiments"]:
                # 下一個
                continue
            # 方案參數
            exp = self.cfg["experiments"][variant]
            # 建立並擬合轉換器
            transformers[variant] = AirbnbFeatureTransformer(cfg=self.cfg, host_cap=exp["host_cap"], scale=exp["scale"]).fit(train_X)
        # 回傳集合
        return FittedBundle(transformers, self.cfg)


class FeatureResult:
    """Step 5 結果契約（06 文件第 4 節）。"""

    def __init__(self):
        """建立空結果。"""
        # 四方案 × 四 split 的 X 矩陣
        self.X_by_variant = {}
        # 各 split Rows 輔助資料
        self.row_metadata = {}
        # 各 split y
        self.y_by_split = {}
        # 已擬合 FittedBundle
        self.fitted_artifacts = None
        # 各方案 schema
        self.feature_schema = {}
        # 詳細統計表
        self.tables = {}
        # 圖表（由 FeatureReporting 建立）
        self.figures = {}
        # QC 結果（由 FeatureValidation 填入）
        self.qc_results = None
        # 分析警告
        self.warnings = []
        # 執行清冊（由 FeatureReporting 建立）
        self.manifest = {}
        # 步驟摘要
        self.feature_summary = []
        # 特徵決策
        self.feature_decisions = None
        # 關鍵指標
        self.metrics = {}
        # 原始 X（供驗證與重現使用）
        self.X_input = {}


# -----------------------------------------------------------------------------
# 三、分析報表（只使用 Train 擬合結果；其他 split 只做套用後統計）
# -----------------------------------------------------------------------------

def _warn(result, step, message):
    """加入分析警告。"""
    # 記錄步驟與訊息
    result.warnings.append({"step": step, "message": message})


def build_missing_summary(X, cfg):
    """各 split、各特徵的原始缺失數與缺失率。"""
    # 收集列
    rows = []
    # 逐一 split
    for name in SPLITS:
        # 逐一特徵
        for col in input_features(cfg):
            # 缺失數
            n = int(X[name][col].isna().sum())
            # 加入列
            rows.append({"dataset": name, "feature": col, "rows": len(X[name]), "missing": n,
                         "missing_pct": round(n / len(X[name]) * 100, 4) if len(X[name]) else 0.0})  # 缺失率
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_imputation_stats(bundle, X, cfg):
    """填補規則、填補值與各 split 填補數（以 A1 轉換器；四方案填補參數相同）。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # 臥室欄名
    bed = cfg["bedrooms_column"]
    # Studio 欄名
    studio = cfg["studio_column"]
    # 收集列
    rows = []
    # 逐一數值特徵
    for col in cfg["numeric_features"]:
        # 臥室有兩條語意規則
        if col == bed:
            # 兩條規則：Studio → 0；非 Studio → 中位數
            rules = [("Studio & missing → 0", float(cfg["imputation"]["studio_bedrooms"]), lambda d: d[bed].isna() & (d[studio] == 1)),
                     ("non-Studio & missing → Train non-Studio median", tf.bedrooms_non_studio_median_, lambda d: d[bed].isna() & (d[studio] != 1))]  # 規則
        # 其他數值欄位
        else:
            # 中位數規則
            rules = [("missing → Train median", tf.numeric_medians_[col], lambda d, c=col: d[c].isna())]
        # 逐條規則
        for rule, value, mask in rules:
            # 各 split 填補數
            counts = {name: int(mask(X[name]).sum()) for name in SPLITS}
            # 加入列
            rows.append({"feature": col, "rule": rule, "fill_value": value, **{f"filled_{k}": v for k, v in counts.items()},
                         "filled_total": sum(counts.values())})  # 合計
    # 類別欄位
    for col in cfg["categorical_features"]:
        # 各 split 缺失數
        counts = {name: int(X[name][col].isna().sum()) for name in SPLITS}
        # 加入列
        rows.append({"feature": col, "rule": "missing → constant", "fill_value": cfg["imputation"]["category_missing"],
                     **{f"filled_{k}": v for k, v in counts.items()}, "filled_total": sum(counts.values())})  # 合計
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_encoding_summary(bundle, cfg):
    """OHE 結構：Train 類別數、輸出欄數、低頻合併數與未知類別處理方式。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # 收集列
    rows = []
    # 逐一類別特徵
    for col in cfg["categorical_features"]:
        # 編碼器
        enc = tf.encoders_[col]
        # Train 類別數
        n_cat = len(enc.categories_[0])
        # 輸出欄名
        names = list(enc.get_feature_names_out([col]))
        # 低頻類別
        infreq = infrequent_categories(enc)
        # 加入列
        rows.append({"feature": col, "train_categories": n_cat, "output_columns": len(names),
                     "frequent_categories": n_cat - len(infreq), "infrequent_merged": len(infreq),
                     "handle_unknown": enc.handle_unknown, "min_frequency": enc.min_frequency, "drop": str(enc.drop),
                     "dtype": "int8"})  # 輸出型態
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_unknown_categories(bundle, X, cfg):
    """各 split 中 Train 未見過的類別（依未知處理方式全 0 或歸入 infrequent）。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # 收集列
    rows = []
    # 逐一 split
    for name in SPLITS:
        # 填補後資料
        imputed = tf._impute(tf._prepare(X[name]))
        # 逐一類別特徵
        for col in cfg["categorical_features"]:
            # Train 類別集合
            known = set(str(v) for v in tf.encoders_[col].categories_[0])
            # 未知遮罩
            mask = ~imputed[col].astype("str").isin(known)
            # 未知值清單
            values = sorted(imputed.loc[mask, col].astype("str").unique().tolist())
            # 加入列
            rows.append({"dataset": name, "feature": col, "unknown_rows": int(mask.sum()),
                         "unknown_pct": round(mask.mean() * 100, 4), "unknown_values": "; ".join(values[:20]),
                         "handling": tf.encoders_[col].handle_unknown})  # 處理方式
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_outlier_iqr(bundle, X, cfg):
    """Train 填補後數值的 IQR 離群分析（僅分析，不用於截尾）。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # Train 填補後資料
    imputed = tf._impute(tf._prepare(X["Train"]))
    # IQR 倍數
    k = cfg.get("iqr_multiplier", 1.5)
    # 收集列
    rows = []
    # 逐一數值特徵
    for col in cfg["numeric_features"]:
        # 數值序列
        s = imputed[col]
        # 第一、三四分位數
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        # 四分位距
        iqr = q3 - q1
        # 下界
        lower = q1 - k * iqr
        # 上界
        upper = q3 + k * iqr
        # 離群數（IQR=0 時不判定）
        n_out = int(((s < lower) | (s > upper)).sum()) if iqr > 0 else 0
        # 加入列
        rows.append({"feature": col, "q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper,
                     "outliers": n_out, "outlier_pct": round(n_out / len(s) * 100, 4), "iqr_zero": iqr == 0,
                     "capped_by_p99": col in cfg["capping"]["features"]})  # 是否截尾
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_capping_summary(bundle, X, cfg):
    """截尾上界（Train P99 higher）、參考值與各 split 受截尾筆數。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # 參考上界
    ref = cfg.get("reference_values", {}).get("cap_upper", {})
    # 各 split 填補後資料
    imputed = {n: tf._impute(tf._prepare(X[n])) for n in SPLITS}
    # 收集列
    rows = []
    # 逐一截尾特徵
    for col, upper in tf.cap_upper_.items():
        # 各 split 超過上界的筆數
        counts = {n: int((imputed[n][col] > upper).sum()) for n in SPLITS}
        # 加入列
        rows.append({"feature": col, "percentile": cfg["capping"]["percentile"], "interpolation": cfg["capping"]["interpolation"],
                     "upper": upper, "reference_upper": ref.get(col), "train_max_before": float(imputed["Train"][col].max()),
                     **{f"capped_{k}": v for k, v in counts.items()}})  # 各 split 截尾數
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_log_comparison(bundle, X, cfg):
    """Train log1p 前後偏態比較（A：截尾後；B：房東數未截尾）。"""
    # 收集列
    rows = []
    # 逐一方案（只取未縮放方案）
    for variant in ["A1", "B1"]:
        # 轉換器
        tf = bundle.transformers[variant]
        # Train 中間結果
        steps = tf.transform_steps(X["Train"])
        # 逐一 log 特徵
        for col in cfg["log_features"]:
            # log 前數值（B 方案房東數為未截尾值）
            before = steps["imputed"][col] if (col == cfg["host_column"] and not tf.host_cap) else steps["capped"][col]
            # log 後數值
            after = steps["numeric_unscaled"][log_name(col)]
            # 加入列
            rows.append({"variant": variant, "feature": col, "output": log_name(col), "capped": not (col == cfg["host_column"] and not tf.host_cap),
                         "skew_before": float(stats.skew(before)), "skew_after": float(stats.skew(after)),
                         "min_after": float(after.min()), "max_after": float(after.max())})  # 範圍
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_scaler_params(bundle):
    """A2 / B2 的 StandardScaler 參數（基礎 9 欄 + 衍生 3 欄）。"""
    # 收集列
    rows = []
    # 逐一方案
    for variant, tf in bundle.transformers.items():
        # 未縮放方案略過
        if not tf.scale:
            # 下一個
            continue
        # 兩組 scaler
        for group, sc in [("base", tf.scaler_), ("derived", tf.derived_scaler_)]:
            # 逐欄
            for col, mean, scale in zip(sc.feature_names_in_, sc.mean_, sc.scale_):
                # 加入列
                rows.append({"variant": variant, "group": group, "feature": col, "mean": float(mean), "scale": float(scale)})
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_scaler_comparison(bundle, X):
    """Train 上 Standard / MinMax / Robust 比較（僅報表，不作正式轉換）。"""
    # A1 未縮放基礎數值
    base = bundle.transformers["A1"].transform_steps(X["Train"])["numeric_unscaled"]
    # 收集列
    rows = []
    # 三種縮放器
    for name, scaler in [("StandardScaler", StandardScaler()), ("MinMaxScaler", MinMaxScaler()), ("RobustScaler", RobustScaler())]:
        # 擬合並轉換 Train
        arr = scaler.fit_transform(base)
        # 逐欄統計
        for i, col in enumerate(base.columns):
            # 單欄數值
            v = arr[:, i]
            # 加入列
            rows.append({"scaler": name, "feature": col, "mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
                         "median": float(np.median(v)), "max": float(v.max()), "formal": name == "StandardScaler"})  # 是否為正式方法
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_derived_summary(bundle, X, cfg):
    """衍生特徵的上界、Train 統計與各 split 截尾數。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # 參考上界
    ref = cfg.get("reference_values", {}).get("derived_upper", {})
    # 各 split 中間結果
    steps = {n: tf.transform_steps(X[n]) for n in SPLITS}
    # 收集列
    rows = []
    # 兩個價格比率
    for col, upper in tf.derived_upper_.items():
        # Train 原始比率
        s = steps["Train"]["ratios"][col]
        # 加入列
        rows.append({"feature": log_name(col), "source": col, "formula": "price / beds" if col == "price_per_bed" else "price / max(bedrooms, 1)",
                     "upper": upper, "reference_upper": ref.get(col), "train_mean_raw": float(s.mean()), "train_max_raw": float(s.max()),
                     **{f"capped_{n}": int((steps[n]["ratios"][col] > upper).sum()) for n in SPLITS}, "status": "kept"})  # 保留
    # 可訂天數比率
    s = steps["Train"]["ratios"][AVAILABILITY_RATIO]
    # 加入列
    rows.append({"feature": AVAILABILITY_RATIO, "source": cfg["availability_column"], "formula": "availability_365 / 365",
                 "upper": None, "reference_upper": None, "train_mean_raw": float(s.mean()), "train_max_raw": float(s.max()),
                 **{f"capped_{n}": 0 for n in SPLITS}, "status": "excluded (redundant with availability_365)"})  # 排除
    # 多房源房東旗標
    s = steps["Train"]["full"][IS_MULTI_LISTING_HOST]
    # 加入列
    rows.append({"feature": IS_MULTI_LISTING_HOST, "source": cfg["host_column"], "formula": "calculated_host_listings_count > 1",
                 "upper": None, "reference_upper": None, "train_mean_raw": float(s.mean()), "train_max_raw": float(s.max()),
                 **{f"capped_{n}": 0 for n in SPLITS}, "status": "kept"})  # 保留
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_variance_summary(bundle, X, cfg):
    """A1 Train 125 欄的變異數、正例比例與低頻二元標記。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # Train 125 欄
    full = tf.transform_steps(X["Train"])["full"]
    # 二元欄位集合
    binary = set(tf.binary_output_features())
    # 低頻門檻
    rare = cfg["selection"]["rare_binary_ratio"]
    # 收集列
    rows = []
    # 逐欄
    for col in full.columns:
        # 欄位數值
        s = full[col]
        # 是否為二元欄
        is_bin = col in binary
        # 正例比例（二元欄）
        pos = float(s.mean()) if is_bin else None
        # 加入列
        rows.append({"feature": col, "kind": "binary" if is_bin else "numeric", "variance": float(s.var(ddof=0)),
                     "zero_variance": bool(s.var(ddof=0) == 0), "positive_rate": pos,
                     "rare_binary": bool(is_bin and pos is not None and min(pos, 1 - pos) < rare),
                     "excluded": col in tf.excluded_features_, "variance_removed": col in tf.variance_removed_,
                     "selected": col in tf.selected_features_})  # 是否選用
    # 回傳 DataFrame
    return pd.DataFrame(rows)


def build_correlation(bundle, X, cfg):
    """A1 Train 最終欄位的 Pearson 相關，回傳 (|r| ≥ 門檻的配對表, 數值欄相關矩陣)。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # Train 最終矩陣
    final = tf.transform(X["Train"])
    # 全欄位相關矩陣（定值欄的相關為 NaN）
    corr = final.astype("float64").corr(method="pearson")
    # 門檻
    thr = cfg["selection"]["correlation_threshold"]
    # 欄名清單
    cols = list(corr.columns)
    # 收集列
    rows = []
    # 上三角逐對檢查
    for i in range(len(cols)):
        # 第二層迴圈
        for j in range(i + 1, len(cols)):
            # 相關係數
            r = corr.iat[i, j]
            # 超過門檻才記錄
            if pd.notna(r) and abs(r) >= thr:
                # 加入列
                rows.append({"feature_1": cols[i], "feature_2": cols[j], "pearson_r": float(r), "abs_r": float(abs(r)),
                             "action": "candidate only (not removed)"})  # 只記錄
    # 配對表（依絕對值排序）
    pairs = pd.DataFrame(rows, columns=["feature_1", "feature_2", "pearson_r", "abs_r", "action"]).sort_values("abs_r", ascending=False, ignore_index=True)
    # 數值欄相關矩陣（熱圖使用）
    numeric = tf.numeric_output_features()
    # 回傳配對表與矩陣
    return pairs, corr.loc[numeric, numeric]


def build_mi_ranking(bundle, X, y, cfg):
    """A1 Train 與 y 的互資訊排名（random_state=42、n_neighbors=3）；只分析不剔除。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # Train 最終矩陣
    final = tf.transform(X["Train"])
    # 二元欄位集合
    binary = set(tf.binary_output_features())
    # 離散特徵遮罩（二元欄視為離散）
    discrete = np.array([c in binary for c in final.columns])
    # 計算互資訊
    mi = mutual_info_classif(final.to_numpy(dtype="float64"), y["Train"].astype("int64").to_numpy(), discrete_features=discrete,
                             n_neighbors=cfg["selection"]["mi_neighbors"], random_state=cfg["selection"]["mi_random_state"])  # 固定隨機種子
    # 建立排名表
    table = pd.DataFrame({"feature": final.columns, "kind": ["binary" if d else "numeric" for d in discrete], "mutual_info": mi})
    # 依互資訊排序
    table = table.sort_values("mutual_info", ascending=False, ignore_index=True)
    # 加入名次
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    # 標記 MI=0
    table["mi_zero"] = table["mutual_info"] <= 0
    # 回傳排名
    return table


def build_feature_summary(bundle, cfg):
    """每一步的欄位數與處理規則。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # OHE 欄數
    n_ohe = sum(len(e.get_feature_names_out([c])) for c, e in tf.encoders_.items())
    # 各步驟摘要
    return pd.DataFrame([
        {"step": "5.1", "step_name": STEP_NAMES["5.1"], "input_columns": 20, "output_columns": len(input_features(cfg)),
         "rule": "固定 14 個 allowlist 特徵；識別、目標、dataset_split 不進 X；y = rating_label"},
        {"step": "5.2", "step_name": STEP_NAMES["5.2"], "input_columns": 14, "output_columns": 14,
         "rule": f"數值 {len(cfg['numeric_features'])}、類別 {len(cfg['categorical_features'])}、二元 {len(cfg['binary_features'])}；數值必須有限"},
        {"step": "5.3", "step_name": STEP_NAMES["5.3"], "input_columns": 14, "output_columns": 14,
         "rule": f"Studio 缺臥室→0；非 Studio→Train 非 Studio 中位數 {tf.bedrooms_non_studio_median_}；其餘數值 Train 中位數；類別→__MISSING__"},
        {"step": "5.4", "step_name": STEP_NAMES["5.4"], "input_columns": 14, "output_columns": n_ohe + len(cfg["numeric_features"]) + len(cfg["binary_features"]),
         "rule": f"OHE {n_ohe} 欄（neighbourhood min_frequency={cfg['encoding']['min_frequency']}）＋ 數值 9 ＋ is_Studio"},
        {"step": "5.5", "step_name": STEP_NAMES["5.5"], "input_columns": n_ohe + 10, "output_columns": n_ohe + 10,
         "rule": "Train P99（higher）上界截尾：" + "、".join(f"{k}={v:g}" for k, v in tf.cap_upper_.items()) + "；不刪除房源"},
        {"step": "5.6", "step_name": STEP_NAMES["5.6"], "input_columns": n_ohe + 10, "output_columns": n_ohe + 10,
         "rule": "log1p：" + "、".join(cfg["log_features"]) + "；B 方案房東數使用未截尾值"},
        {"step": "5.7", "step_name": STEP_NAMES["5.7"], "input_columns": n_ohe + 10, "output_columns": n_ohe + 10,
         "rule": "A2/B2 各自擬合 StandardScaler（9 數值欄）；OHE 與 is_Studio 不縮放；A1/B1 不縮放"},
        {"step": "5.8", "step_name": STEP_NAMES["5.8"], "input_columns": n_ohe + 10, "output_columns": len(tf.intermediate_features_),
         "rule": "新增 is_multi_listing_host、log_price_per_bed、log_price_per_effective_bedroom、availability_ratio"},
        {"step": "5.9", "step_name": STEP_NAMES["5.9"], "input_columns": len(tf.intermediate_features_), "output_columns": len(tf.selected_features_),
         "rule": f"排除 {tf.excluded_features_}；VarianceThreshold={cfg['selection']['variance_threshold']}（移除 {len(tf.variance_removed_)}）；低頻、相關、MI 只記錄"},
        {"step": "5.10", "step_name": STEP_NAMES["5.10"], "input_columns": len(tf.selected_features_), "output_columns": len(tf.selected_features_),
         "rule": "16 組矩陣結構、參數、標籤、群組、二元欄、重現性及 A/B 變因控制驗證"},
    ])  # 結束摘要


def build_feature_decisions(bundle, tables, candidates, cfg):
    """每個欄位的保留 / 排除 / 候選決策與證據（含 Step 4 候選追溯）。"""
    # A1 轉換器
    tf = bundle.transformers["A1"]
    # 變異數表（以欄名索引）
    var = tables["variance_summary"].set_index("feature")
    # MI 表（以欄名索引）
    mi = tables["mi_ranking"].set_index("feature")
    # 高相關欄位集合
    corr_cols = set(tables["correlation_pairs"]["feature_1"]) | set(tables["correlation_pairs"]["feature_2"])
    # Step 4 候選表（以特徵索引）
    cand = candidates.set_index("feature") if candidates is not None and "feature" in candidates.columns else pd.DataFrame()
    # 收集列
    rows = []
    # 非 OHE 欄位：去除 log_ 前綴即為來源特徵
    source_of = {col: (col[len("log_"):] if col.startswith("log_") else col) for col in tf.intermediate_features_}
    # OHE 欄位：以各編碼器產生的欄名對應回類別特徵
    for c, enc in tf.encoders_.items():
        # 逐一輸出欄名
        for name in enc.get_feature_names_out([c]):
            # 記錄來源類別特徵
            source_of[name] = c
    # 逐一 125 欄
    for col in tf.intermediate_features_:
        # 來源特徵
        src = source_of[col]
        # 決策
        decision = "excluded" if col in tf.excluded_features_ else "removed_variance" if col in tf.variance_removed_ else "kept"
        # 候選標記
        flags = []
        # 低頻二元
        if col in var.index and bool(var.at[col, "rare_binary"]):
            # 加入標記
            flags.append("rare_binary<1%")
        # 高相關
        if col in corr_cols:
            # 加入標記
            flags.append("|r|>=0.8")
        # MI=0
        if col in mi.index and bool(mi.at[col, "mi_zero"]):
            # 加入標記
            flags.append("MI=0")
        # 原因
        reason = ("與 availability_365 完全冗餘（線性比例），正式排除" if col == AVAILABILITY_RATIO else
                  "Train 變異數為 0" if decision == "removed_variance" else "保留於 124 欄基準；候選標記僅送 Step 6 評估" if flags else "保留")  # 原因
        # 加入列
        rows.append({"feature": col, "source_feature": src, "decision": decision, "candidate_flags": "; ".join(flags),
                     "mutual_info": float(mi.at[col, "mutual_info"]) if col in mi.index else None,
                     "positive_rate": var.at[col, "positive_rate"] if col in var.index else None, "reason": reason,
                     "step4_candidate_transform": cand.at[src, "candidate_transform"] if src in cand.index and "candidate_transform" in cand.columns else ""})  # Step 4 追溯
    # 回傳 DataFrame
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 四、主流程
# -----------------------------------------------------------------------------

def run_feature_engineering(inputs, cfg):
    """擬合四方案、轉換 16 組矩陣並建立分析報表；回傳 FeatureResult（尚未驗證、尚未發布）。"""
    # 建立結果物件
    result = FeatureResult()
    # 分離 X / y / Rows
    X, y, rows = split_X_y_metadata(inputs["splits"], cfg)
    # 保存原始 X
    result.X_input = X
    # 保存 y
    result.y_by_split = y
    # 保存 Rows
    result.row_metadata = rows
    # 只以 Train 擬合四方案
    bundle = FeatureEngineering(cfg).fit(X["Train"], y["Train"])
    # 保存已擬合物件
    result.fitted_artifacts = bundle
    # 以已擬合轉換器轉換 4 方案 × 4 split
    result.X_by_variant = {v: {s: bundle.transform(X[s], variant=v) for s in SPLITS} for v in bundle.variants}
    # 建立各方案 schema
    result.feature_schema = {v: bundle.schema(v) for v in bundle.variants}
    # ---- 分析報表 ----
    result.tables["missing_summary"] = build_missing_summary(X, cfg)
    # 填補統計
    result.tables["imputation_stats"] = build_imputation_stats(bundle, X, cfg)
    # 編碼結構
    result.tables["encoding_summary"] = build_encoding_summary(bundle, cfg)
    # 未知類別
    result.tables["unknown_categories"] = build_unknown_categories(bundle, X, cfg)
    # IQR 離群分析
    result.tables["outlier_iqr"] = build_outlier_iqr(bundle, X, cfg)
    # 截尾摘要
    result.tables["capping_summary"] = build_capping_summary(bundle, X, cfg)
    # log 比較
    result.tables["log_comparison"] = build_log_comparison(bundle, X, cfg)
    # scaler 參數
    result.tables["scaler_params"] = build_scaler_params(bundle)
    # 縮放方法比較（僅報表）
    result.tables["scaler_comparison"] = build_scaler_comparison(bundle, X)
    # 衍生特徵摘要
    result.tables["derived_summary"] = build_derived_summary(bundle, X, cfg)
    # 變異數摘要
    result.tables["variance_summary"] = build_variance_summary(bundle, X, cfg)
    # 相關配對與熱圖矩陣
    pairs, corr_matrix = build_correlation(bundle, X, cfg)
    # 保存相關配對
    result.tables["correlation_pairs"] = pairs
    # 保存熱圖矩陣（圖表使用，不另輸出 CSV）
    result.metrics["_corr_matrix"] = corr_matrix
    # 互資訊排名
    result.tables["mi_ranking"] = build_mi_ranking(bundle, X, y, cfg)
    # 步驟摘要
    result.feature_summary = build_feature_summary(bundle, cfg)
    # 特徵決策
    result.feature_decisions = build_feature_decisions(bundle, result.tables, inputs.get("eda_candidates"), cfg)
    # ---- 分析警告 ----
    for _, r in result.tables["outlier_iqr"].query("iqr_zero").iterrows():
        # IQR=0 警告
        _warn(result, "5.5", f"{r['feature']} 的 Train IQR=0，不做 IQR 截尾（僅以 P99 截尾）")
    # MI=0 欄位
    mi_zero = result.tables["mi_ranking"].query("mi_zero")["feature"].tolist()
    # 有 MI=0 時警告
    if mi_zero:
        # 記錄警告
        _warn(result, "5.9", f"MI=0 的欄位 {len(mi_zero)} 個（只記錄不剔除）：{mi_zero[:10]}")
    # 關鍵指標
    result.metrics.update({
        "n_features": len(bundle.selected_features("A1")),                                     # 最終欄數
        "n_intermediate": len(bundle.transformers["A1"].intermediate_features_),               # 中間欄數
        "rows": {s: len(X[s]) for s in SPLITS},                                                # 各 split 筆數
        "cap_upper": bundle.transformers["A1"].cap_upper_,                                     # 截尾上界
        "derived_upper": bundle.transformers["A1"].derived_upper_,                             # 衍生上界
        "bedrooms_non_studio_median": bundle.transformers["A1"].bedrooms_non_studio_median_,   # 臥室中位數
        "imputed_total": int(result.tables["imputation_stats"]["filled_total"].sum()),         # 總填補數
        "correlation_pairs": len(pairs),                                                       # 高相關配對數
        "mi_zero_features": mi_zero,                                                           # MI=0 欄位
    })  # 結束指標
    # 回傳結果
    return result
