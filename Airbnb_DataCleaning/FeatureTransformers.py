# -*- coding: utf-8 -*-
# =============================================================================
# FeatureTransformers.py
# 用途：Step 5 可重用、可序列化（joblib）的特徵轉換器 AirbnbFeatureTransformer
# 依據：06_Airbnb_Step5_特徵工程Pipeline流程框架（第 4–6、8 節）
# 處理順序：輸入檢查 → 5.3 語意填補 → 5.4 OHE → 5.5 P99 截尾 → 5.6 log1p
#           → 5.7 StandardScaler（A2 / B2）→ 5.8 衍生特徵 → 5.9 特徵選擇
# 原則：只處理 X；所有參數只在 fit(Train) 時學習；transform 不重新 fit，
#       不引用任何全域資料或其他 split
# =============================================================================

# 匯入 numpy，用於數值運算
import numpy as np
# 匯入 pandas，用於 DataFrame 處理
import pandas as pd
# 匯入 sklearn 基底類別，讓轉換器可 clone、可放入 sklearn Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
# 匯入 VarianceThreshold，用於 Train 變異數篩選
from sklearn.feature_selection import VarianceThreshold
# 匯入 OneHotEncoder，用於類別編碼
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# 匯入 check_is_fitted，用於確認轉換器已擬合
from sklearn.utils.validation import check_is_fitted

# 衍生特徵：價格 / 床數
PRICE_PER_BED = "price_per_bed"
# 衍生特徵：價格 / max(臥室數, 1)
PRICE_PER_EFFECTIVE_BEDROOM = "price_per_effective_bedroom"
# 衍生特徵：可訂天數比率（建立、分析後排除）
AVAILABILITY_RATIO = "availability_ratio"
# 衍生特徵：是否為多房源房東
IS_MULTI_LISTING_HOST = "is_multi_listing_host"
# 需截尾並取 log 的兩個衍生比率
DERIVED_RATIOS = [PRICE_PER_BED, PRICE_PER_EFFECTIVE_BEDROOM]
# log 轉換後欄名前綴
LOG_PREFIX = "log_"


def log_name(column):
    """回傳 log1p 轉換後的欄名（例如 price → log_price）。"""
    # 加上 log_ 前綴
    return f"{LOG_PREFIX}{column}"


def fit_upper(series, percentile, interpolation):
    """以 Train 計算截尾上界（例如 P99、interpolation=higher）。"""
    # 取百分位數（percentile 0.99 → 99），method 指定插值方式
    return float(np.percentile(series.to_numpy(dtype="float64"), percentile * 100, method=interpolation))


def infrequent_categories(enc):
    """取得 OneHotEncoder 的低頻類別清單（未啟用低頻合併時回傳空清單）。"""
    # 嘗試讀取屬性
    try:
        # 低頻類別陣列清單
        values = enc.infrequent_categories_
    # 未啟用低頻合併時會拋出屬性錯誤
    except AttributeError:
        # 回傳空清單
        return []
    # 第一個（也是唯一）特徵的低頻類別
    first = values[0] if values is not None and len(values) else None
    # None 表示沒有低頻類別
    return [] if first is None else [str(v) for v in first]


class AirbnbFeatureTransformer(BaseEstimator, TransformerMixin):
    """Airbnb Step 5 特徵轉換器：14 個原始特徵 → 124 個模型特徵（依方案決定是否截尾房東數與縮放）。"""

    def __init__(self, cfg=None, host_cap=True, scale=False):
        """cfg：feature_engineering.json 內容；host_cap：房東持有房源數是否 P99 截尾；scale：是否 StandardScaler。"""
        # 保存設定字典（sklearn 規範：__init__ 只保存參數）
        self.cfg = cfg
        # 保存是否截尾房東持有房源數（A=True、B=False）
        self.host_cap = host_cap
        # 保存是否縮放數值欄（A2/B2=True、A1/B1=False）
        self.scale = scale

    # ------------------------------------------------------------------
    # 一、設定存取
    # ------------------------------------------------------------------

    @property
    def input_features(self):
        """14 個 allowlist 輸入特徵（數值 9 + 類別 4 + 二元 1）。"""
        # 依設定順序串接
        return list(self.cfg["numeric_features"]) + list(self.cfg["categorical_features"]) + list(self.cfg["binary_features"])

    def _base_numeric_names(self):
        """9 個基礎數值欄位的輸出名稱（log 特徵改名為 log_*）。"""
        # 需要 log 的欄位集合
        logs = set(self.cfg["log_features"])
        # 依設定順序產生欄名
        return [log_name(c) if c in logs else c for c in self.cfg["numeric_features"]]

    def _derived_numeric_names(self):
        """3 個衍生數值欄位名稱（兩個 log 比率 + availability_ratio）。"""
        # 兩個比率取 log 後的名稱，再加上可訂天數比率
        return [log_name(c) for c in DERIVED_RATIOS] + [AVAILABILITY_RATIO]

    # ------------------------------------------------------------------
    # 二、輸入檢查（FAIL 直接拋出 ValueError）
    # ------------------------------------------------------------------

    def _prepare(self, X):
        """檢查必要欄位與型態，回傳只含 14 個特徵的新 DataFrame（不修改輸入）。"""
        # 輸入必須是 DataFrame（需要欄名對應）
        if not isinstance(X, pd.DataFrame):
            # 拋出錯誤
            raise ValueError("[FeatureTransformers FAIL] 輸入必須為 pandas DataFrame")
        # 找出缺少的必要欄位
        missing = [c for c in self.input_features if c not in X.columns]
        # 缺欄即 FAIL
        if missing:
            # 拋出錯誤
            raise ValueError(f"[FeatureTransformers FAIL] 缺少必要欄位：{missing}")
        # 建立輸出 DataFrame，沿用原始索引（不重排列）
        out = pd.DataFrame(index=X.index)
        # 逐一處理數值欄位
        for col in self.cfg["numeric_features"]:
            # 嘗試安全轉為數值
            try:
                # 先轉數值，再轉為 float64（nullable 的 <NA> 轉為 NaN）
                values = pd.to_numeric(X[col], errors="raise").astype("Float64").astype("float64")
            # 無法轉換即 FAIL
            except (TypeError, ValueError) as err:
                # 拋出錯誤並附原因
                raise ValueError(f"[FeatureTransformers FAIL] 數值欄位 {col} 無法安全轉換：{err}") from err
            # 不允許無限值
            if np.isinf(values.to_numpy()).any():
                # 拋出錯誤
                raise ValueError(f"[FeatureTransformers FAIL] 數值欄位 {col} 含無限值")
            # 寫入輸出
            out[col] = values
        # 逐一處理類別欄位
        for col in self.cfg["categorical_features"]:
            # 轉為 object；空字串視為缺失，其餘轉為去除前後空白的字串
            values = X[col].astype("object").map(lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else str(v).strip())
            # 寫入輸出（缺失交由填補器處理）
            out[col] = values.astype("object")
        # 逐一處理二元欄位
        for col in self.cfg["binary_features"]:
            # 嘗試轉為數值
            try:
                # 轉數值後轉 float，方便檢查缺失
                values = pd.to_numeric(X[col], errors="raise").astype("Float64").astype("float64")
            # 無法轉換即 FAIL
            except (TypeError, ValueError) as err:
                # 拋出錯誤
                raise ValueError(f"[FeatureTransformers FAIL] 二元欄位 {col} 無法轉換：{err}") from err
            # 缺失或非 0/1 即 FAIL
            if values.isna().any() or not values.isin([0.0, 1.0]).all():
                # 拋出錯誤
                raise ValueError(f"[FeatureTransformers FAIL] 二元欄位 {col} 必須為 0/1 且不可缺失")
            # 轉為 int8 寫入
            out[col] = values.astype("int8")
        # 回傳 14 欄資料
        return out

    # ------------------------------------------------------------------
    # 三、各步驟轉換（只使用已擬合參數）
    # ------------------------------------------------------------------

    def _impute(self, Xp):
        """5.3 語意填補：Studio 缺臥室 → 0；非 Studio → Train 非 Studio 中位數；其餘數值 → Train 中位數；類別 → __MISSING__。"""
        # 複製，避免修改上一步結果
        Xi = Xp.copy()
        # 臥室欄位名稱
        bed_col = self.cfg["bedrooms_column"]
        # Studio 欄位名稱
        studio_col = self.cfg["studio_column"]
        # 臥室缺失遮罩
        bed_na = Xi[bed_col].isna()
        # Studio 遮罩
        is_studio = Xi[studio_col] == 1
        # Studio 且臥室缺失 → 固定 0（無獨立臥室）
        Xi.loc[bed_na & is_studio, bed_col] = float(self.cfg["imputation"]["studio_bedrooms"])
        # 非 Studio 且臥室缺失 → Train 非 Studio 中位數
        Xi.loc[bed_na & ~is_studio, bed_col] = self.bedrooms_non_studio_median_
        # 其餘數值欄位以 Train 中位數填補
        for col, median in self.numeric_medians_.items():
            # 臥室已用語意規則處理，跳過
            if col == bed_col:
                # 下一欄
                continue
            # 以中位數填補
            Xi[col] = Xi[col].fillna(median)
        # 類別缺失固定填 __MISSING__
        for col in self.cfg["categorical_features"]:
            # 填補並維持 object 型態
            Xi[col] = Xi[col].fillna(self.cfg["imputation"]["category_missing"]).astype("object")
        # 回傳填補後資料
        return Xi

    def _encode(self, Xi):
        """5.4 OHE：依設定順序逐一類別欄位轉換，輸出 int8 的 0/1 DataFrame。"""
        # 收集各類別欄位的編碼結果
        blocks = []
        # 依設定順序處理
        for col in self.cfg["categorical_features"]:
            # 取出已擬合的編碼器
            enc = self.encoders_[col]
            # 轉換（輸出 dense int8 陣列）
            arr = enc.transform(Xi[[col]])
            # 轉為 DataFrame，沿用索引與 sklearn 產生的欄名
            blocks.append(pd.DataFrame(arr, index=Xi.index, columns=list(enc.get_feature_names_out([col]))).astype("int8"))
        # 水平合併所有編碼欄位
        return pd.concat(blocks, axis=1)

    def _cap(self, Xi):
        """5.5 截尾：以 Train P99 上界截尾指定欄位；回傳截尾後的數值欄位（不刪除房源）。"""
        # 複製數值欄位
        capped = Xi[self.cfg["numeric_features"]].copy()
        # 逐一截尾
        for col, upper in self.cap_upper_.items():
            # 僅截上界
            capped[col] = capped[col].clip(upper=upper)
        # 回傳截尾後數值
        return capped

    def _numeric_unscaled(self, Xi):
        """5.5–5.6：截尾後 log1p，產生 9 個基礎數值欄（B 方案房東數使用未截尾值）。"""
        # 先截尾
        capped = self._cap(Xi)
        # 房東持有房源數欄名
        host_col = self.cfg["host_column"]
        # B 方案：房東數改回未截尾值（唯一變因）
        if not self.host_cap:
            # 使用填補後、未截尾的原始值
            capped[host_col] = Xi[host_col]
        # 需要 log 的欄位集合
        logs = set(self.cfg["log_features"])
        # 建立輸出 DataFrame
        out = pd.DataFrame(index=Xi.index)
        # 依設定順序產生欄位
        for col in self.cfg["numeric_features"]:
            # log 特徵取 log1p 並改名；其他保持原值
            out[log_name(col) if col in logs else col] = np.log1p(capped[col]) if col in logs else capped[col]
        # 回傳 float64
        return out.astype("float64")

    def _raw_ratios(self, Xi):
        """5.8：由「填補後、未截尾、未 log、未縮放」資料計算衍生比率。"""
        # 價格
        price = Xi[self.cfg["price_column"]]
        # 床數
        beds = Xi[self.cfg["beds_column"]]
        # 床數必須 > 0，否則每床價格無定義
        if (beds <= 0).any():
            # 拋出錯誤
            raise ValueError(f"[FeatureTransformers FAIL] beds 必須 > 0（違規 {int((beds <= 0).sum())} 筆）")
        # 建立輸出 DataFrame
        out = pd.DataFrame(index=Xi.index)
        # 每床價格
        out[PRICE_PER_BED] = price / beds
        # 每有效臥室價格（Studio 的 bedrooms=0 → 以 1 計，為開放式價格代理值）
        out[PRICE_PER_EFFECTIVE_BEDROOM] = price / Xi[self.cfg["bedrooms_column"]].clip(lower=1)
        # 可訂天數比率（不是入住率）
        out[AVAILABILITY_RATIO] = Xi[self.cfg["availability_column"]] / 365.0
        # 回傳 float64
        return out.astype("float64")

    def _derived_unscaled(self, ratios):
        """5.8：兩個價格比率以 Train P99 截尾後 log1p；availability_ratio 保持原值。"""
        # 建立輸出 DataFrame
        out = pd.DataFrame(index=ratios.index)
        # 逐一處理比率
        for col in DERIVED_RATIOS:
            # 截尾後 log1p
            out[log_name(col)] = np.log1p(ratios[col].clip(upper=self.derived_upper_[col]))
        # 可訂天數比率直接保留
        out[AVAILABILITY_RATIO] = ratios[AVAILABILITY_RATIO]
        # 回傳 float64
        return out.astype("float64")

    def _build_full(self, Xi):
        """組合 125 欄中間矩陣：9 基礎數值 + 3 衍生數值 + 111 OHE + is_Studio + is_multi_listing_host。"""
        # 基礎數值（未縮放）
        numeric = self._numeric_unscaled(Xi)
        # 衍生數值（未縮放）
        derived = self._derived_unscaled(self._raw_ratios(Xi))
        # 需要縮放時套用已擬合 scaler
        if self.scale:
            # 基礎數值縮放
            numeric = pd.DataFrame(self.scaler_.transform(numeric), index=numeric.index, columns=numeric.columns)
            # 衍生數值以同一組 derived_scaler 縮放
            derived = pd.DataFrame(self.derived_scaler_.transform(derived), index=derived.index, columns=derived.columns)
        # 類別編碼
        ohe = self._encode(Xi)
        # 二元原始特徵（is_Studio）
        binary = Xi[self.cfg["binary_features"]].astype("int8")
        # 多房源房東旗標（由未截尾房東數計算）
        multi = (Xi[self.cfg["host_column"]] > 1).astype("int8").rename(IS_MULTI_LISTING_HOST).to_frame()
        # 依固定順序合併
        return pd.concat([numeric, derived, ohe, binary, multi], axis=1)

    # ------------------------------------------------------------------
    # 四、sklearn 介面
    # ------------------------------------------------------------------

    def fit(self, X, y=None):
        """只以傳入的 Train X 學習全部參數（中位數、OHE 類別、P99、scaler、選擇結果）。"""
        # 設定不可為空
        if self.cfg is None:
            # 拋出錯誤
            raise ValueError("[FeatureTransformers FAIL] 缺少 cfg 設定")
        # 輸入檢查
        Xp = self._prepare(X)
        # 記錄輸入特徵名稱（sklearn 慣例）
        self.feature_names_in_ = np.array(self.input_features, dtype=object)
        # 記錄輸入特徵數
        self.n_features_in_ = len(self.input_features)
        # 臥室欄名
        bed_col = self.cfg["bedrooms_column"]
        # 非 Studio 且臥室有值的 Train 列
        non_studio = Xp.loc[(Xp[self.cfg["studio_column"]] == 0) & Xp[bed_col].notna(), bed_col]
        # 非 Studio 臥室中位數
        self.bedrooms_non_studio_median_ = float(non_studio.median())
        # 其餘數值欄位的 Train 中位數
        self.numeric_medians_ = {c: float(Xp[c].median()) for c in self.cfg["numeric_features"]}
        # 填補（使用剛學到的參數）
        Xi = self._impute(Xp)
        # 編碼設定
        enc_cfg = self.cfg["encoding"]
        # 每個類別欄位一個編碼器
        self.encoders_ = {}
        # 逐一擬合
        for col in self.cfg["categorical_features"]:
            # neighbourhood：低頻合併、未知類別歸入 infrequent
            if col == self.cfg["neighbourhood_column"]:
                # 建立編碼器
                enc = OneHotEncoder(handle_unknown=enc_cfg["neighbourhood_unknown"], min_frequency=enc_cfg["min_frequency"],
                                    drop=enc_cfg["drop"], dtype=np.int8, sparse_output=False)  # 輸出 dense int8
            # 其他類別：一般 OHE，未知類別全 0
            else:
                # 建立編碼器
                enc = OneHotEncoder(handle_unknown=enc_cfg["regular_unknown"], drop=enc_cfg["drop"], dtype=np.int8, sparse_output=False)
            # 以 Train 擬合
            self.encoders_[col] = enc.fit(Xi[[col]])
        # 截尾設定
        cap_cfg = self.cfg["capping"]
        # 以 Train 計算 P99 上界
        self.cap_upper_ = {c: fit_upper(Xi[c], cap_cfg["percentile"], cap_cfg["interpolation"]) for c in cap_cfg["features"]}
        # 9 個基礎數值（未縮放）
        numeric = self._numeric_unscaled(Xi)
        # 縮放方案：擬合基礎數值 scaler
        self.scaler_ = StandardScaler().fit(numeric) if self.scale else None
        # 衍生設定
        der_cfg = self.cfg["derived"]
        # 原始比率
        ratios = self._raw_ratios(Xi)
        # 以 Train 計算比率 P99 上界
        self.derived_upper_ = {c: fit_upper(ratios[c], der_cfg["percentile"], der_cfg["interpolation"]) for c in DERIVED_RATIOS}
        # 衍生數值（未縮放）
        derived = self._derived_unscaled(ratios)
        # 縮放方案：擬合衍生 scaler（3 個衍生數值欄）
        self.derived_scaler_ = StandardScaler().fit(derived) if self.scale else None
        # 125 欄中間矩陣
        full = self._build_full(Xi)
        # 記錄 125 欄名稱
        self.intermediate_features_ = list(full.columns)
        # 正式排除欄位（availability_ratio）
        self.excluded_features_ = [c for c in self.cfg["selection"]["exclude"] if c in full.columns]
        # 排除後的候選欄位
        candidates = full.drop(columns=self.excluded_features_)
        # 以 Train 擬合變異數篩選
        self.variance_selector_ = VarianceThreshold(threshold=self.cfg["selection"]["variance_threshold"]).fit(candidates.to_numpy(dtype="float64"))
        # 保留欄位遮罩
        support = self.variance_selector_.get_support()
        # 被變異數篩選移除的欄位
        self.variance_removed_ = [c for c, keep in zip(candidates.columns, support) if not keep]
        # 最終選用欄位（順序由 fit 生成）
        self.selected_features_ = [c for c, keep in zip(candidates.columns, support) if keep]
        # sklearn 慣例的輸出欄名
        self.feature_names_out_ = np.array(self.selected_features_, dtype=object)
        # 回傳自身
        return self

    def transform(self, X):
        """只使用已擬合參數轉換任意 split 的 X（不得重新 fit）；回傳固定欄序的數值 DataFrame。"""
        # 確認已擬合
        check_is_fitted(self, "selected_features_")
        # 輸入檢查
        Xp = self._prepare(X)
        # 填補
        Xi = self._impute(Xp)
        # 建立 125 欄並依 schema 取出最終欄位
        return self._build_full(Xi)[self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None):
        """回傳最終輸出欄名（sklearn 介面）。"""
        # 確認已擬合
        check_is_fitted(self, "selected_features_")
        # 回傳欄名陣列
        return self.feature_names_out_.copy()

    # ------------------------------------------------------------------
    # 五、驗證與報表用的中間結果（僅讀取，不重新擬合）
    # ------------------------------------------------------------------

    def transform_steps(self, X):
        """回傳每一步的中間結果字典，供 FeatureValidation 與報表檢查使用。"""
        # 確認已擬合
        check_is_fitted(self, "selected_features_")
        # 輸入檢查後的 14 欄
        Xp = self._prepare(X)
        # 填補後
        Xi = self._impute(Xp)
        # 原始比率
        ratios = self._raw_ratios(Xi)
        # 125 欄中間矩陣
        full = self._build_full(Xi)
        # 回傳全部中間結果
        return {
            "prepared": Xp,                                   # 5.1–5.2 檢查後 14 欄
            "imputed": Xi,                                    # 5.3 填補後
            "encoded": self._encode(Xi),                      # 5.4 OHE 111 欄
            "capped": self._cap(Xi),                          # 5.5 截尾後數值
            "numeric_unscaled": self._numeric_unscaled(Xi),   # 5.6 log 後未縮放數值
            "ratios": ratios,                                 # 5.8 原始比率
            "derived_unscaled": self._derived_unscaled(ratios),  # 5.8 衍生未縮放
            "full": full,                                     # 125 欄中間矩陣
            "final": full[self.selected_features_].copy(),    # 5.9 最終矩陣
        }  # 結束字典

    def numeric_output_features(self):
        """最終輸出中的數值欄位（11 欄）。"""
        # 基礎與衍生數值欄名集合
        numeric = set(self._base_numeric_names()) | set(self._derived_numeric_names())
        # 依最終欄序篩選
        return [c for c in self.selected_features_ if c in numeric]

    def binary_output_features(self):
        """最終輸出中的二元欄位（113 欄）。"""
        # 數值欄位集合
        numeric = set(self.numeric_output_features())
        # 其餘皆為二元欄位
        return [c for c in self.selected_features_ if c not in numeric]

    def fitted_params(self):
        """回傳可寫入 JSON 的已擬合參數快照（中位數、OHE 類別、P99、scaler）。"""
        # 確認已擬合
        check_is_fitted(self, "selected_features_")
        # 組合參數字典
        params = {
            "host_cap": bool(self.host_cap),                                            # 是否截尾房東數
            "scale": bool(self.scale),                                                  # 是否縮放
            "bedrooms_non_studio_median": self.bedrooms_non_studio_median_,             # 非 Studio 臥室中位數
            "numeric_medians": self.numeric_medians_,                                   # 數值中位數
            "categories": {c: [str(v) for v in e.categories_[0]] for c, e in self.encoders_.items()},  # Train 類別
            "infrequent_categories": {c: infrequent_categories(e) for c, e in self.encoders_.items()},  # 低頻類別（未啟用為空清單）
            "cap_upper": self.cap_upper_,                                               # 截尾上界
            "derived_upper": self.derived_upper_,                                       # 衍生比率上界
            "excluded_features": self.excluded_features_,                               # 正式排除欄位
            "variance_removed": self.variance_removed_,                                 # 變異數移除欄位
        }  # 結束字典
        # 縮放方案加入 scaler 參數
        if self.scale:
            # 基礎數值 scaler 平均與標準差
            params["scaler"] = {c: {"mean": float(m), "scale": float(s)} for c, m, s in zip(self.scaler_.feature_names_in_, self.scaler_.mean_, self.scaler_.scale_)}
            # 衍生 scaler 平均與標準差
            params["derived_scaler"] = {c: {"mean": float(m), "scale": float(s)} for c, m, s in
                                        zip(self.derived_scaler_.feature_names_in_, self.derived_scaler_.mean_, self.derived_scaler_.scale_)}  # 逐欄
        # 回傳參數
        return params
