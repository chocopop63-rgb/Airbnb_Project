# -*- coding: utf-8 -*-
# =============================================================================
# ExploratoryDataAnalysis.py
# 用途：Step 4 探索性資料分析（4.1 ～ 4.8），只使用 Train，產生統計表、圖表、警告與 Step 5 候選策略
# 依據：05_Airbnb_Step4_EDA_Pipeline流程框架（第 3 ～ 6 節）
# 原則：不覆寫 Train、不做正式特徵工程或模型訓練；所有暫時轉換（log1p、填補、合併、分箱）只操作副本
# =============================================================================

# 匯入 hashlib，用於計算 DataFrame 內容雜湊（確認原始資料未被修改）
import hashlib
# 匯入 json，用於讀取 EDA 設定檔
import json
# 匯入 dataclass 與 field，用於定義統一的分析結果物件 EDAResult
from dataclasses import dataclass, field
# 匯入 Path，用於處理設定檔路徑
from pathlib import Path

# 匯入 matplotlib，並在匯入 pyplot 前指定 Agg 後端（批次執行不開視窗）
import matplotlib
# 設定為非互動式後端，只在記憶體中產生圖表
matplotlib.use("Agg")
# 匯入 pyplot，用於建立圖表
import matplotlib.pyplot as plt
# 匯入 numpy，用於數值計算
import numpy as np
# 匯入 pandas，用於資料處理
import pandas as pd
# 匯入 seaborn，用於 KDE、箱型圖、小提琴圖與熱圖
import seaborn as sns
# 從 scipy.stats 匯入 Mann-Whitney U 檢定與卡方獨立性檢定
from scipy.stats import chi2_contingency, mannwhitneyu

# 關閉「同時開啟過多圖表」的警告（EDAResult 需保留全部圖表物件直到匯出）
plt.rcParams["figure.max_open_warning"] = 0
# 統一圖表主題（白底格線，字體大小一致）
sns.set_theme(style="whitegrid", font_scale=0.9)

# 低評分（0）的代表色
COLOR_LOW = "#c53030"
# 高評分（1）的代表色
COLOR_HIGH = "#2b6cb0"
# 中性色（一般長條、直方圖）
COLOR_NEUTRAL = "#4a5568"
# 類別 → 顏色對照（繪製分組圖時使用）
LABEL_PALETTE = {0: COLOR_LOW, 1: COLOR_HIGH}
# 稀有類別合併後的名稱
OTHER_LABEL = "Other"
# 分箱時的缺失值類別名稱
MISSING_LABEL = "Missing"

# 各步驟名稱（4.1 ～ 4.8），用於摘要與驗證
STEP_NAMES = {
    "4.1": "overview",                  # 資料概況
    "4.2": "target_distribution",       # 目標分布
    "4.3": "numerical_distribution",    # 數值分布
    "4.4": "categorical_distribution",  # 類別分布
    "4.5": "outlier_analysis",          # 異常值分析
    "4.6": "numeric_target",            # 數值特徵與目標關聯
    "4.7": "categorical_target",        # 類別特徵與目標關聯
    "4.8": "feature_correlation",       # 特徵間相關性
}  # 結束 STEP_NAMES 字典

# 各步驟預期產出的統計表（檔名不含副檔名，輸出於 Tables/）
EXPECTED_TABLES = {
    "4.1": ["01_overview", "01_schema", "01_numeric_describe", "01_categorical_describe", "01_missing_unique", "01_studio_check"],  # 概況
    "4.2": ["02_target_summary", "02_baseline"],                                                                                  # 目標
    "4.3": ["03_numeric_distribution", "03_log_comparison"],                                                                      # 數值分布
    "4.4": ["04_category_counts", "04_category_summary", "04_rare_thresholds"],                                                   # 類別分布
    "4.5": ["05_outlier_summary", "05_iqr", "05_zscore", "05_modified_z", "05_percentiles", "05_extreme_rows"],                  # 異常值
    "4.6": ["06_grouped_stats", "06_bin_target_rates", "06_mann_whitney", "06_rank_biserial"],                                    # 數值 × 目標
    "4.7": ["07_crosstab", "07_category_rates", "07_grouped_neighbourhood", "07_chi_square", "07_cramers_v"],                     # 類別 × 目標
    "4.8": ["08_pearson", "08_spearman", "08_pair_count", "08_correlation_pairs", "08_vif", "08_vif_sensitivity",
            "08_categorical_corr", "08_hierarchy"],                                                                               # 相關性
}  # 結束 EXPECTED_TABLES 字典

# 各步驟預期產出的圖表（檔名不含副檔名，輸出於 Figures/）；08_high_corr_* 依資料而定，另行檢查
EXPECTED_FIGURES = {
    "4.1": [],                                                                                    # 概況不產圖
    "4.2": ["02_target_count", "02_target_percentage"],                                           # 目標
    "4.3": ["03_histogram", "03_kde", "03_log_comparison"],                                       # 數值分布
    "4.4": ["04_category_distribution", "04_neighbourhood_top20"],                                # 類別分布
    "4.5": ["05_boxplot"],                                                                        # 異常值
    "4.6": ["06_boxplot", "06_violin", "06_bin_rates", "06_effect_size"],                         # 數值 × 目標
    "4.7": ["07_stacked", "07_neighbourhood_rates", "07_cramers_v"],                              # 類別 × 目標
    "4.8": ["08_numeric_heatmap", "08_categorical_heatmap"],                                      # 相關性
}  # 結束 EXPECTED_FIGURES 字典


# -----------------------------------------------------------------------------
# 一、結果物件與共用工具
# -----------------------------------------------------------------------------

@dataclass
class EDAResult:
    """Step 4 分析結果：統計表、圖表、警告、步驟摘要、候選策略與關鍵指標。"""
    # 統計表：名稱 → DataFrame（依產生順序）
    tables: dict = field(default_factory=dict)
    # 圖表：名稱 → matplotlib Figure
    figures: dict = field(default_factory=dict)
    # 分析警告清單（每筆為 dict：step、feature、message）
    warnings: list = field(default_factory=list)
    # 步驟摘要清單（每筆為 dict，對應 eda_summary.csv 一列）
    summary: list = field(default_factory=list)
    # Step 5 特徵工程候選決策表
    feature_candidates: pd.DataFrame = None
    # 關鍵指標（供輸出驗證與回歸比對）
    metrics: dict = field(default_factory=dict)
    # 已完成的步驟編號
    steps_completed: list = field(default_factory=list)
    # 分析前 Train DataFrame 的內容雜湊
    input_hash: str = ""
    # 分析後 Train DataFrame 的內容雜湊（必須與 input_hash 相同）
    output_hash: str = ""


def load_config(path):
    """讀取 eda_config.json，並把分箱邊界中的 "inf" 字串轉為無限大。"""
    # 以 UTF-8 讀取 JSON 設定
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    # 逐一處理自訂分箱設定
    for spec in cfg.get("custom_bins", {}).values():
        # 將 "inf" 轉為 float 無限大，其餘維持數值
        spec["edges"] = [float("inf") if str(e).lower() == "inf" else float(e) for e in spec["edges"]]
    # 回傳設定字典
    return cfg


def frame_sha256(df):
    """計算 DataFrame 內容（含欄名、索引與型態）的 SHA-256，用於確認資料未被修改。"""
    # 建立 SHA-256 雜湊器
    h = hashlib.sha256()
    # 先加入欄位名稱與型態，確保 schema 改變也會被偵測
    h.update("|".join(f"{c}:{df[c].dtype}" for c in df.columns).encode("utf-8"))
    # 加入逐列雜湊值（含索引）
    h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    # 回傳十六進位字串
    return h.hexdigest()


def _warn(result, step, feature, message):
    """記錄一筆分析警告（統計例外不模擬數值，只記錄）。"""
    # 加入警告清單
    result.warnings.append({"step": step, "feature": feature, "message": message})


def _add_table(result, name, table):
    """把統計表登錄到結果物件（重設索引，方便輸出 CSV）。"""
    # 以名稱為鍵儲存
    result.tables[name] = table.reset_index(drop=True)


def _add_figure(result, name, fig):
    """把圖表登錄到結果物件，並先自動調整版面。"""
    # 自動調整子圖間距
    fig.tight_layout()
    # 以名稱為鍵儲存
    result.figures[name] = fig


def _grid(n, ncols=3, size=(5.0, 3.6)):
    """建立 n 個子圖的網格，回傳 fig 與扁平化 axes（多餘子圖隱藏）。"""
    # 計算需要的列數
    nrows = int(np.ceil(n / ncols))
    # 建立子圖網格
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows), squeeze=False)
    # 轉為一維陣列方便逐一使用
    axes = axes.ravel()
    # 隱藏用不到的子圖
    for ax in axes[n:]:
        # 關閉座標軸
        ax.set_visible(False)
    # 回傳圖表與子圖
    return fig, axes


def _step_warnings(result, step):
    """取出指定步驟的警告文字，以分號串接。"""
    # 篩選該步驟的警告訊息
    msgs = [f"{w['feature']}: {w['message']}" for w in result.warnings if w["step"] == step]
    # 串接後回傳
    return "；".join(msgs)


def _add_summary(result, step, n_valid, key_results, finding):
    """新增一列步驟摘要（eda_summary.csv）。"""
    # 取得該步驟的警告文字
    warns = _step_warnings(result, step)
    # 加入摘要列
    result.summary.append({
        "step": step,                                          # 步驟編號
        "step_name": STEP_NAMES.get(step, step),               # 步驟名稱
        "n_valid": n_valid,                                    # 有效樣本數
        "key_results": key_results,                            # 描述性結果
        "finding": finding,                                    # 關鍵發現
        "warning_count": sum(1 for w in result.warnings if w["step"] == step),  # 警告數
        "warnings": warns,                                     # 警告內容
    })  # 結束摘要列
    # 標記步驟完成
    result.steps_completed.append(step)


def group_rare(series, min_count, other=OTHER_LABEL):
    """把出現次數低於 min_count 的類別合併為 Other（回傳新 Series，不修改原資料）。"""
    # 以字串型態複製一份
    s = series.astype("str")
    # 計算各類別次數
    counts = s.value_counts()
    # 找出稀有類別
    rare = counts.index[counts < min_count]
    # 稀有類別改為 Other，其餘保留
    return s.where(~s.isin(rare), other)


def cramers_v(table):
    """由列聯表計算卡方檢定、期望次數檢查、Cramér's V 與偏誤修正 Cramér's V（Bergsma 2013）。"""
    # 轉為 numpy 陣列
    obs = np.asarray(table, dtype=float)
    # 卡方檢定（不使用 Yates 修正，各表一致）
    chi2, p, dof, expected = chi2_contingency(obs, correction=False)
    # 總樣本數
    n = obs.sum()
    # 列數與欄數
    r, k = obs.shape
    # phi 平方
    phi2 = chi2 / n
    # 原始 Cramér's V
    v = np.sqrt(phi2 / min(r - 1, k - 1)) if min(r - 1, k - 1) > 0 else np.nan
    # 偏誤修正後的 phi 平方（下限 0）
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    # 修正後列數
    r_corr = r - (r - 1) ** 2 / (n - 1)
    # 修正後欄數
    k_corr = k - (k - 1) ** 2 / (n - 1)
    # 修正後分母
    denom = min(k_corr - 1, r_corr - 1)
    # 偏誤修正 Cramér's V
    v_corr = np.sqrt(phi2_corr / denom) if denom > 0 else np.nan
    # 期望次數 < 5 的格數
    lt5 = int((expected < 5).sum())
    # 回傳結果字典
    return {
        "n": int(n),                                   # 樣本數
        "rows": r,                                     # 類別數（列）
        "cols": k,                                     # 目標類別數（欄）
        "chi2": chi2,                                  # 卡方統計量
        "dof": int(dof),                               # 自由度
        "p_value": p,                                  # p 值
        "expected_lt5_cells": lt5,                     # 期望次數 < 5 的格數
        "expected_lt5_rate": lt5 / expected.size,      # 期望次數 < 5 的比例
        "min_expected": float(expected.min()),         # 最小期望次數
        "cramers_v": v,                                # 原始 V
        "cramers_v_corrected": v_corr,                 # 修正 V
    }  # 結束結果字典


def _effect_magnitude(r):
    """依 |r| 判斷效果量大小（<0.1 可忽略、<0.3 小、<0.5 中、其餘大）。"""
    # 取絕對值
    a = abs(r)
    # 依門檻回傳文字
    return "negligible" if a < 0.1 else "small" if a < 0.3 else "medium" if a < 0.5 else "large"


def _bin_feature(series, col, cfg):
    """依設定分箱（自訂邊界或分位數），缺失值獨立成 Missing；回傳字串型態分箱與順序清單。"""
    # 轉為浮點數副本
    s = series.astype("float64")
    # 若有自訂分箱設定
    if col in cfg["custom_bins"]:
        # 取出邊界與標籤
        spec = cfg["custom_bins"][col]
        # 左閉右開區間切分
        binned = pd.cut(s, bins=spec["edges"], labels=spec["labels"], right=False)
        # 分箱順序
        order = list(spec["labels"])
    # 否則使用分位數分箱（界線由 Train 即時計算）
    else:
        # 分位數切分，重複界線自動合併，同時取回界線
        binned, edges = pd.qcut(s, q=cfg["quantile_bins"], retbins=True, duplicates="drop")
        # 依界線產生可讀標籤
        labels = [f"Q{i + 1}: {edges[i]:.4g}-{edges[i + 1]:.4g}" for i in range(len(edges) - 1)]
        # 以新標籤重新命名分類
        binned = binned.cat.rename_categories(labels)
        # 分箱順序
        order = labels
    # 轉為物件型態方便加入缺失類別
    out = binned.astype("object")
    # 原值存在但落在邊界外的資料（邊界設定不足）
    out_of_range = out.isna() & s.notna()
    # 標示為 OutOfRange
    out[out_of_range] = "OutOfRange"
    # 原值缺失的資料標示為 Missing
    out[s.isna()] = MISSING_LABEL
    # 依實際出現情況補上額外類別順序
    order = order + [x for x in ["OutOfRange", MISSING_LABEL] if (out == x).any()]
    # 回傳分箱結果、順序與邊界外筆數
    return out.astype("str"), order, int(out_of_range.sum())


# -----------------------------------------------------------------------------
# 二、4.1 資料概況
# -----------------------------------------------------------------------------

def overview(df, cfg, result):
    """4.1：shape、schema、特徵分類、描述統計、缺失值、唯一值，以及 Studio 與 bedrooms 缺失交叉驗證。"""
    # 數值特徵清單
    num = cfg["numeric_features"]
    # 類別特徵清單
    cat = cfg["categorical_features"]
    # 排除於模型輸入的欄位
    excluded = cfg["excluded_from_X"]

    # ---- 01_overview：整體概況 ----
    # 組合概況指標
    rows = [
        ("rows", len(df)),                                                   # 筆數
        ("columns", df.shape[1]),                                            # 欄數
        ("numeric_features", len(num)),                                      # 數值特徵數
        ("categorical_features", len(cat)),                                  # 類別特徵數
        ("model_input_features", len(num) + len(cat)),                       # 模型輸入原始特徵數
        ("excluded_columns", len([c for c in df.columns if c in excluded])), # 排除欄位數
        ("unique_id", int(df[cfg["id_column"]].nunique())),                  # 不同房源數
        ("unique_host_id", int(df[cfg["group_column"]].nunique())),          # 不同房東數
        ("duplicate_rows", int(df.duplicated().sum())),                      # 完全重複列數
        ("total_missing_cells", int(df.isna().sum().sum())),                 # 缺失格數
        ("memory_mb", round(df.memory_usage(deep=True).sum() / 1024 ** 2, 4)),  # 記憶體用量（MB）
    ]  # 結束概況指標
    # 整理為 DataFrame
    _add_table(result, "01_overview", pd.DataFrame(rows, columns=["metric", "value"]))

    # ---- 01_schema：欄位型態與角色 ----
    # 建立欄位角色判斷函式
    def role(col):
        # 數值特徵
        if col in num:
            # 回傳角色
            return "numeric_feature"
        # 類別特徵
        if col in cat:
            # 回傳角色
            return "categorical_feature"
        # 目標欄位
        if col == cfg["target"]:
            # 回傳角色
            return "target"
        # 識別或群組欄位
        if col in (cfg["id_column"], cfg["group_column"]):
            # 回傳角色
            return "identifier"
        # 其他排除欄位
        return "excluded"
    # 逐欄建立 schema 列
    schema = pd.DataFrame([{
        "column": c,                                            # 欄位名稱
        "dtype": str(df[c].dtype),                              # 型態
        "role": role(c),                                        # 角色
        "non_null": int(df[c].notna().sum()),                   # 非缺失數
        "missing": int(df[c].isna().sum()),                     # 缺失數
        "missing_pct": df[c].isna().mean() * 100,               # 缺失比例（%）
        "nunique": int(df[c].nunique(dropna=True)),             # 唯一值數
    } for c in df.columns])  # 結束逐欄建立
    # 登錄 schema 表
    _add_table(result, "01_schema", schema)

    # ---- 01_numeric_describe：數值描述統計 ----
    # 計算描述統計並轉置為每列一個特徵
    desc = df[num].astype("float64").describe().T
    # 加入缺失數
    desc["missing"] = df[num].isna().sum()
    # 欄位名稱移到欄位中
    desc = desc.reset_index(names="feature")
    # 登錄數值描述表
    _add_table(result, "01_numeric_describe", desc)

    # ---- 01_categorical_describe：類別描述統計 ----
    # 收集類別描述列
    cat_rows = []
    # 逐一處理類別特徵
    for c in cat:
        # 各類別次數
        vc = df[c].astype("str").value_counts()
        # 加入一列
        cat_rows.append({
            "feature": c,                                 # 特徵名稱
            "count": int(df[c].notna().sum()),            # 有效筆數
            "missing": int(df[c].isna().sum()),           # 缺失數
            "unique": int(vc.size),                       # 類別數
            "top": vc.index[0],                           # 最常見類別
            "freq": int(vc.iloc[0]),                      # 最常見類別次數
            "top_pct": vc.iloc[0] / len(df) * 100,        # 最常見類別比例（%）
        })  # 結束此列
    # 登錄類別描述表
    _add_table(result, "01_categorical_describe", pd.DataFrame(cat_rows))

    # ---- 01_missing_unique：缺失值與唯一值 ----
    # 建立缺失與唯一值表
    mu = pd.DataFrame({
        "column": df.columns,                                           # 欄位名稱
        "missing": df.isna().sum().values,                              # 缺失數
        "missing_pct": df.isna().mean().values * 100,                   # 缺失比例（%）
        "nunique": df.nunique(dropna=True).values,                      # 唯一值數
        "nunique_pct": df.nunique(dropna=True).values / len(df) * 100,  # 唯一值比例（%）
    })  # 結束建立
    # 依缺失數由多到少排序後登錄
    _add_table(result, "01_missing_unique", mu.sort_values(["missing", "column"], ascending=[False, True]))

    # ---- 01_studio_check：Studio 與 bedrooms 缺失交叉驗證 ----
    # bedrooms 是否缺失
    bed_missing = df["bedrooms"].isna()
    # 交叉表：is_Studio × bedrooms 是否缺失
    ct = pd.crosstab(df["is_Studio"], bed_missing.map({True: "bedrooms_missing", False: "bedrooms_present"}))
    # 確保兩個欄位都存在
    ct = ct.reindex(columns=["bedrooms_missing", "bedrooms_present"], fill_value=0)
    # 加入合計欄
    ct["total"] = ct.sum(axis=1)
    # 索引轉為欄位
    studio = ct.reset_index()
    # 結構性缺失一致：bedrooms 缺失 ⇔ is_Studio = 1
    consistent = bool((bed_missing == df["is_Studio"].eq(1)).all())
    # 記錄一致性結果
    studio["structural_missing_consistent"] = consistent
    # 登錄交叉驗證表
    _add_table(result, "01_studio_check", studio)
    # 若不一致則記錄警告
    if not consistent:
        # 寫入警告
        _warn(result, "4.1", "bedrooms", "bedrooms 缺失與 is_Studio=1 不完全一致")

    # ---- 指標與摘要 ----
    # 記錄筆數
    result.metrics["train_rows"] = len(df)
    # 記錄欄數
    result.metrics["train_columns"] = df.shape[1]
    # 記錄 bedrooms 缺失數
    result.metrics["bedrooms_missing"] = int(bed_missing.sum())
    # 記錄 baths 缺失數
    result.metrics["baths_missing"] = int(df["baths"].isna().sum())
    # 記錄 Studio 一致性
    result.metrics["studio_consistent"] = consistent
    # 新增步驟摘要
    _add_summary(result, "4.1", len(df),
                 f"{len(df):,} 筆 × {df.shape[1]} 欄；數值 {len(num)}、類別 {len(cat)}；房東 {df[cfg['group_column']].nunique():,}",
                 f"bedrooms 缺失 {int(bed_missing.sum()):,} 筆（Studio 結構性缺失，一致={consistent}）；baths 缺失 {int(df['baths'].isna().sum())} 筆")


# -----------------------------------------------------------------------------
# 三、4.2 目標分布
# -----------------------------------------------------------------------------

def target_distribution(df, cfg, result):
    """4.2：有效標籤、筆數、比例、不平衡比（IR）與多數類別基準；不作重採樣。"""
    # 目標欄位
    y = df[cfg["target"]]
    # 有效標籤（排除缺失）
    valid = y.dropna().astype("int64")
    # 類別標籤清單
    labels = cfg["class_labels"]
    # 各類別次數（依設定順序）
    counts = valid.value_counts().reindex(labels, fill_value=0)
    # 有效樣本數
    n = int(counts.sum())
    # 各類別比例（%）
    pct = counts / n * 100
    # 目標摘要表
    summary = pd.DataFrame({
        "rating_label": labels,                                            # 標籤值
        "label_name": [cfg["class_names"][str(l)] for l in labels],        # 標籤說明
        "count": counts.values,                                            # 筆數
        "pct": pct.values,                                                 # 比例（%）
    })  # 結束目標摘要表
    # 登錄目標摘要表
    _add_table(result, "02_target_summary", summary)
    # 少數類別
    minority = int(counts.idxmin())
    # 多數類別
    majority = int(counts.idxmax())
    # 不平衡比（多數 / 少數）
    ir = counts.max() / counts.min() if counts.min() > 0 else np.inf
    # 多數類別基準準確率（全部預測為多數類別）
    baseline = counts.max() / n * 100
    # 基準表
    base = pd.DataFrame([
        ("n_valid", n),                                     # 有效標籤數
        ("n_missing", int(y.isna().sum())),                 # 缺失標籤數
        ("minority_class", minority),                       # 少數類別
        ("majority_class", majority),                       # 多數類別
        ("minority_pct", pct[minority]),                    # 少數類別比例
        ("imbalance_ratio", ir),                            # 不平衡比
        ("majority_baseline_accuracy_pct", baseline),       # 多數類別基準準確率
        ("baseline_minority_recall", 0.0),                  # 基準模型對少數類別的 Recall（必為 0）
        ("baseline_balanced_accuracy", 0.5),                # 基準模型的 Balanced Accuracy（必為 0.5）
        ("resampling_applied", "No"),                       # 本階段不作重採樣
    ], columns=["metric", "value"])  # 結束基準表
    # 登錄基準表
    _add_table(result, "02_baseline", base)

    # ---- 圖表：筆數 ----
    # 建立圖表
    fig, ax = plt.subplots(figsize=(6, 4.2))
    # 各類別顏色
    colors = [LABEL_PALETTE.get(l, COLOR_NEUTRAL) for l in labels]
    # 繪製長條圖
    bars = ax.bar([cfg["class_names"][str(l)] for l in labels], counts.values, color=colors)
    # 在長條上標示筆數
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts.values], padding=3)
    # 設定標題
    ax.set_title(f"Target count (Train, n={n:,}, IR={ir:.2f}:1)")
    # 設定 y 軸標籤
    ax.set_ylabel("Listings")
    # 登錄圖表
    _add_figure(result, "02_target_count", fig)

    # ---- 圖表：比例與基準率 ----
    # 建立圖表
    fig, ax = plt.subplots(figsize=(6, 4.2))
    # 繪製比例長條圖
    bars = ax.bar([cfg["class_names"][str(l)] for l in labels], pct.values, color=colors)
    # 標示比例
    ax.bar_label(bars, labels=[f"{p:.2f}%" for p in pct.values], padding=3)
    # 畫出多數類別基準線
    ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label=f"Majority baseline {baseline:.2f}%")
    # 設定 y 軸範圍
    ax.set_ylim(0, 105)
    # 設定標題
    ax.set_title("Target percentage (Train)")
    # 設定 y 軸標籤
    ax.set_ylabel("Percent (%)")
    # 顯示圖例
    ax.legend(loc="upper left")
    # 登錄圖表
    _add_figure(result, "02_target_percentage", fig)

    # ---- 指標與摘要 ----
    # 記錄低評分筆數
    result.metrics["label_0_count"] = int(counts.get(0, 0))
    # 記錄高評分筆數
    result.metrics["label_1_count"] = int(counts.get(1, 0))
    # 記錄不平衡比
    result.metrics["imbalance_ratio"] = float(ir)
    # 記錄基準準確率
    result.metrics["majority_baseline_pct"] = float(baseline)
    # 記錄整體低評分率（後續分組比較的基準）
    result.metrics["baseline_low_rate_pct"] = float(pct.get(0, 0.0))
    # 新增步驟摘要
    _add_summary(result, "4.2", n,
                 f"0 = {counts.get(0, 0):,}（{pct.get(0, 0):.2f}%）；1 = {counts.get(1, 0):,}（{pct.get(1, 0):.2f}%）",
                 f"IR {ir:.2f}:1；多數類別基準準確率 {baseline:.2f}%；不作重採樣，建模優先對照 Class Weight")


# -----------------------------------------------------------------------------
# 四、4.3 數值分布
# -----------------------------------------------------------------------------

def numerical_distribution(df, cfg, result):
    """4.3：9 個數值欄位的偏態、峰度、平均數與中位數；直方圖、KDE；指定欄位暫時 log1p 比較。"""
    # 數值特徵清單
    num = cfg["numeric_features"]
    # 收集分布統計列
    rows = []
    # 逐一處理數值特徵
    for c in num:
        # 去除缺失並轉為浮點數（副本）
        s = df[c].dropna().astype("float64")
        # 偏態
        skew = s.skew()
        # 加入一列
        rows.append({
            "feature": c,                                                     # 特徵名稱
            "n": int(s.size),                                                 # 有效筆數
            "missing": int(df[c].isna().sum()),                               # 缺失數
            "mean": s.mean(),                                                 # 平均數
            "median": s.median(),                                             # 中位數
            "mean_minus_median": s.mean() - s.median(),                       # 平均數減中位數
            "std": s.std(),                                                   # 標準差
            "min": s.min(),                                                   # 最小值
            "max": s.max(),                                                   # 最大值
            "skewness": skew,                                                 # 偏態（樣本校正）
            "kurtosis": s.kurt(),                                             # 超額峰度（樣本校正）
            "skew_level": "symmetric" if abs(skew) < 0.5 else "moderate" if abs(skew) < 1 else "high",  # 偏態程度
            "skew_direction": "right" if skew > 0 else "left" if skew < 0 else "none",               # 偏態方向
            "n_unique": int(s.nunique()),                                     # 唯一值數
        })  # 結束此列
    # 整理為 DataFrame
    dist = pd.DataFrame(rows)
    # 登錄分布統計表
    _add_table(result, "03_numeric_distribution", dist)

    # ---- 03_log_comparison：暫時 log1p 比較（副本，不回寫）----
    # 收集比較列
    log_rows = []
    # 逐一處理需比較的欄位
    for c in cfg["log_features"]:
        # 去除缺失的副本
        s = df[c].dropna().astype("float64")
        # log1p 要求數值 > -1
        if (s <= -1).any():
            # 記錄警告並略過
            _warn(result, "4.3", c, "存在 <= -1 的值，log1p 不適用")
            # 繼續下一欄
            continue
        # 暫時轉換
        t = np.log1p(s)
        # 加入一列
        log_rows.append({
            "feature": c,                                      # 特徵名稱
            "n": int(s.size),                                  # 有效筆數
            "raw_skewness": s.skew(),                          # 原始偏態
            "log1p_skewness": t.skew(),                        # log1p 後偏態
            "raw_kurtosis": s.kurt(),                          # 原始峰度
            "log1p_kurtosis": t.kurt(),                        # log1p 後峰度
            "abs_skew_reduction": abs(s.skew()) - abs(t.skew()),  # 偏態絕對值下降量
            "raw_mean": s.mean(),                              # 原始平均數
            "raw_median": s.median(),                          # 原始中位數
            "log1p_mean": t.mean(),                            # 轉換後平均數
            "log1p_median": t.median(),                        # 轉換後中位數
        })  # 結束此列
    # 整理為 DataFrame
    log_cmp = pd.DataFrame(log_rows)
    # 登錄 log 比較表
    _add_table(result, "03_log_comparison", log_cmp)

    # ---- 圖表：直方圖 ----
    # 建立 3×3 網格
    fig, axes = _grid(len(num))
    # 逐一繪製
    for ax, c in zip(axes, num):
        # 去除缺失
        s = df[c].dropna().astype("float64")
        # 繪製直方圖
        sns.histplot(x=s.to_numpy(), bins=50, ax=ax, color=COLOR_NEUTRAL)
        # 標註平均數
        ax.axvline(s.mean(), color=COLOR_LOW, linestyle="--", linewidth=1, label="mean")
        # 標註中位數
        ax.axvline(s.median(), color=COLOR_HIGH, linestyle="-", linewidth=1, label="median")
        # 設定標題（含偏態）
        ax.set_title(f"{c} (skew={s.skew():.2f})")
        # 設定 y 軸標籤
        ax.set_ylabel("Count")
        # 顯示圖例
        ax.legend(fontsize=7)
    # 總標題
    fig.suptitle("Numeric feature histograms (Train)")
    # 登錄圖表
    _add_figure(result, "03_histogram", fig)

    # ---- 圖表：KDE ----
    # 建立 3×3 網格
    fig, axes = _grid(len(num))
    # 逐一繪製
    for ax, c in zip(axes, num):
        # 去除缺失
        s = df[c].dropna().astype("float64")
        # 繪製 KDE（數值範圍內，避免延伸到不合理區域）
        sns.kdeplot(x=s.to_numpy(), ax=ax, fill=True, color=COLOR_HIGH, cut=0, warn_singular=False)
        # 設定標題（含峰度）
        ax.set_title(f"{c} (kurtosis={s.kurt():.2f})")
    # 總標題
    fig.suptitle("Numeric feature KDE (Train)")
    # 登錄圖表
    _add_figure(result, "03_kde", fig)

    # ---- 圖表：log1p 比較 ----
    # 需比較的欄位
    feats = list(log_cmp["feature"]) if not log_cmp.empty else []
    # 建立 n 列 × 2 欄的子圖
    fig, axes = plt.subplots(max(len(feats), 1), 2, figsize=(11, 3.4 * max(len(feats), 1)), squeeze=False)
    # 逐一繪製
    for i, c in enumerate(feats):
        # 原始值
        s = df[c].dropna().astype("float64")
        # 原始分布
        sns.histplot(x=s.to_numpy(), bins=50, ax=axes[i, 0], color=COLOR_NEUTRAL)
        # 原始標題
        axes[i, 0].set_title(f"{c} raw (skew={s.skew():.2f})")
        # 轉換後分布
        sns.histplot(x=np.log1p(s).to_numpy(), bins=50, ax=axes[i, 1], color=COLOR_HIGH)
        # 轉換後標題
        axes[i, 1].set_title(f"log1p({c}) (skew={np.log1p(s).skew():.2f})")
    # 總標題
    fig.suptitle("Temporary log1p comparison (copy only, not written back)")
    # 登錄圖表
    _add_figure(result, "03_log_comparison", fig)

    # ---- 指標與摘要 ----
    # 以特徵為索引方便查詢
    d = dist.set_index("feature")
    # 記錄 price 偏態
    result.metrics["price_skewness"] = float(d.loc["price", "skewness"])
    # 記錄 minimum_nights 偏態
    result.metrics["minimum_nights_skewness"] = float(d.loc["minimum_nights", "skewness"])
    # 記錄 price log1p 後偏態
    if "price" in feats:
        # 寫入指標
        result.metrics["price_log1p_skewness"] = float(log_cmp.set_index("feature").loc["price", "log1p_skewness"])
    # 高偏態欄位清單
    high_skew = d.index[d["skew_level"] == "high"].tolist()
    # 新增步驟摘要
    _add_summary(result, "4.3", int(d["n"].min()),
                 "；".join(f"{r.feature} skew {r.skewness:.4f}" for r in dist.itertuples()),
                 f"高偏態欄位：{high_skew}；price log1p 後偏態 {result.metrics.get('price_log1p_skewness', float('nan')):.4f}")


# -----------------------------------------------------------------------------
# 五、4.4 類別分布
# -----------------------------------------------------------------------------

def categorical_distribution(df, cfg, result):
    """4.4：5 個類別欄位的頻率、集中度、高基數、Top 20；稀有類別 <1% 及最小樣本門檻敏感度分析。"""
    # 類別特徵清單
    cat = cfg["categorical_features"]
    # 總筆數
    n = len(df)
    # 稀有比例門檻（%）
    rare_pct = cfg["rare_ratio"] * 100
    # 收集各類別次數列
    count_rows = []
    # 收集摘要列
    summary_rows = []
    # 收集門檻敏感度列
    threshold_rows = []
    # 逐一處理類別特徵
    for c in cat:
        # 以字串計數（is_Studio 也視為類別）
        vc = df[c].astype("str").value_counts()
        # 比例（%）
        pct = vc / n * 100
        # 逐一加入類別次數
        for rank, (k, v) in enumerate(vc.items(), start=1):
            # 加入一列
            count_rows.append({
                "feature": c,                                    # 特徵名稱
                "category": k,                                   # 類別
                "rank": rank,                                    # 依次數排名
                "count": int(v),                                 # 次數
                "pct": pct[k],                                   # 比例（%）
                "cum_pct": pct.iloc[:rank].sum(),                # 累積比例（%）
                "is_rare_lt_ratio": bool(pct[k] < rare_pct),     # 是否為稀有類別（<1%）
            })  # 結束此列
        # 稀有類別遮罩
        rare = pct < rare_pct
        # 加入摘要列
        summary_rows.append({
            "feature": c,                                                        # 特徵名稱
            "n_categories": int(vc.size),                                        # 類別數
            "top_category": vc.index[0],                                         # 最常見類別
            "top_pct": pct.iloc[0],                                              # 最常見類別比例
            "top5_cum_pct": pct.iloc[:5].sum(),                                  # 前 5 類累積比例（集中度）
            "hhi": float(((vc / n) ** 2).sum()),                                 # Herfindahl 集中度指數
            "is_high_cardinality": bool(vc.size > cfg["high_cardinality_threshold"]),  # 是否高基數
            "rare_categories_lt_ratio": int(rare.sum()),                         # 稀有類別數
            "rare_rows": int(vc[rare].sum()),                                    # 稀有類別合計筆數
            "rare_rows_pct": float(pct[rare].sum()),                             # 稀有類別合計比例
            "min_category_count": int(vc.min()),                                 # 最小類別次數
        })  # 結束摘要列
        # 逐一套用最小樣本門檻
        for m in cfg["rare_min_counts"]:
            # 保留的類別
            kept = vc[vc >= m]
            # 需合併的類別
            merged = vc[vc < m]
            # 合併後類別數（保留類別 + Other）
            n_after = int(kept.size + (1 if merged.sum() > 0 else 0))
            # 加入一列
            threshold_rows.append({
                "feature": c,                                     # 特徵名稱
                "min_count": m,                                   # 最小樣本門檻
                "original_categories": int(vc.size),              # 原始類別數
                "kept_categories": int(kept.size),                # 保留類別數
                "merged_categories": int(merged.size),            # 合併類別數
                "categories_after_merge": n_after,                # 合併後類別數（含 Other）
                "other_rows": int(merged.sum()),                  # 歸入 Other 的筆數
                "other_pct": merged.sum() / n * 100,              # 歸入 Other 的比例（%）
            })  # 結束此列
    # 登錄類別次數表
    _add_table(result, "04_category_counts", pd.DataFrame(count_rows))
    # 登錄類別摘要表
    cat_summary = pd.DataFrame(summary_rows)
    # 登錄
    _add_table(result, "04_category_summary", cat_summary)
    # 門檻敏感度表
    thresholds = pd.DataFrame(threshold_rows)
    # 登錄
    _add_table(result, "04_rare_thresholds", thresholds)

    # ---- 圖表：低基數類別分布 ----
    # 排除高基數的 neighbourhood
    low_card = [c for c in cat if c != "neighbourhood"]
    # 建立網格
    fig, axes = _grid(len(low_card), ncols=2, size=(6.0, 3.8))
    # 逐一繪製
    for ax, c in zip(axes, low_card):
        # 類別次數
        vc = df[c].astype("str").value_counts()
        # 繪製水平長條圖
        bars = ax.barh(vc.index[::-1], vc.values[::-1], color=COLOR_NEUTRAL)
        # 標示比例
        ax.bar_label(bars, labels=[f"{v / n * 100:.2f}%" for v in vc.values[::-1]], padding=3, fontsize=8)
        # 設定標題
        ax.set_title(f"{c} ({vc.size} categories)")
        # 設定 x 軸標籤
        ax.set_xlabel("Listings")
        # 預留標籤空間
        ax.set_xlim(0, vc.max() * 1.2)
    # 總標題
    fig.suptitle("Categorical feature distribution (Train)")
    # 登錄圖表
    _add_figure(result, "04_category_distribution", fig)

    # ---- 圖表：neighbourhood Top 20 ----
    # 前 N 名
    top = df["neighbourhood"].astype("str").value_counts().head(cfg["top_n"])
    # 建立圖表
    fig, ax = plt.subplots(figsize=(8, 6.5))
    # 繪製水平長條圖（最多者在上）
    bars = ax.barh(top.index[::-1], top.values[::-1], color=COLOR_HIGH)
    # 標示筆數
    ax.bar_label(bars, labels=[f"{v:,}" for v in top.values[::-1]], padding=3, fontsize=8)
    # 設定標題
    ax.set_title(f"neighbourhood Top {cfg['top_n']} (of {df['neighbourhood'].nunique()} categories)")
    # 設定 x 軸標籤
    ax.set_xlabel("Listings")
    # 登錄圖表
    _add_figure(result, "04_neighbourhood_top20", fig)

    # ---- 指標與摘要 ----
    # 取出 neighbourhood 在設定門檻下的結果
    nb = thresholds[(thresholds["feature"] == "neighbourhood") & (thresholds["min_count"] == cfg["neighbourhood_min_count"])]
    # 若設定門檻不在敏感度清單中，另外計算
    if nb.empty:
        # 合併後的副本
        g = group_rare(df["neighbourhood"], cfg["neighbourhood_min_count"])
        # 合併後類別數
        n_after = int(g.nunique())
        # Other 筆數
        other = int((g == OTHER_LABEL).sum())
    # 否則直接使用敏感度表結果
    else:
        # 合併後類別數
        n_after = int(nb["categories_after_merge"].iloc[0])
        # Other 筆數
        other = int(nb["other_rows"].iloc[0])
    # 以特徵為索引
    s = cat_summary.set_index("feature")
    # 記錄 neighbourhood 原始類別數
    result.metrics["neighbourhood_categories"] = int(s.loc["neighbourhood", "n_categories"])
    # 記錄合併後類別數
    result.metrics["neighbourhood_grouped_categories"] = n_after
    # 記錄 Other 筆數
    result.metrics["neighbourhood_other_rows"] = other
    # 完整 OHE 欄數：多類別各自展開，二元欄位 is_Studio 保留 1 欄
    full_ohe = int(sum(s.loc[c, "n_categories"] for c in cat if c != "is_Studio") + (1 if "is_Studio" in cat else 0))
    # 合併後 OHE 欄數：neighbourhood 改用合併後類別數
    reduced_ohe = int(full_ohe - s.loc["neighbourhood", "n_categories"] + n_after)
    # 記錄完整 OHE 欄數
    result.metrics["full_ohe_columns"] = full_ohe
    # 記錄合併後 OHE 欄數
    result.metrics["reduced_ohe_columns"] = reduced_ohe
    # 新增步驟摘要
    _add_summary(result, "4.4", n,
                 "；".join(f"{r.feature} {r.n_categories} 類" for r in cat_summary.itertuples()),
                 f"neighbourhood 門檻 {cfg['neighbourhood_min_count']} 合併後 {n_after} 類、Other {other:,} 筆（{other / n * 100:.2f}%）；"
                 f"OHE 欄數 {full_ohe} → {reduced_ohe}（減少 {full_ohe - reduced_ohe}，{(full_ohe - reduced_ohe) / full_ohe * 100:.2f}%）")


# -----------------------------------------------------------------------------
# 六、4.5 異常值分析
# -----------------------------------------------------------------------------

def outlier_analysis(df, cfg, result):
    """4.5：IQR、Z-Score、Modified Z-Score、百分位數與極端值 Top 5；IQR 或 MAD 為 0 時警告，不自動刪除。"""
    # 數值特徵清單
    num = cfg["numeric_features"]
    # IQR 倍數
    k = cfg["iqr_multiplier"]
    # 收集各表的列
    iqr_rows, z_rows, mz_rows, pct_rows, extreme_rows, summary_rows = [], [], [], [], [], []
    # 逐一處理數值特徵
    for c in num:
        # 去除缺失的浮點數副本
        s = df[c].dropna().astype("float64")
        # 有效筆數
        n = s.size

        # ---- IQR ----
        # 第一、三四分位數
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        # 四分位距
        iqr = q3 - q1
        # 下界
        lower = q1 - k * iqr
        # 上界
        upper = q3 + k * iqr
        # 低於下界筆數
        n_low = int((s < lower).sum())
        # 高於上界筆數
        n_high = int((s > upper).sum())
        # IQR 是否可用（IQR = 0 時規則失效）
        iqr_ok = bool(iqr > 0)
        # IQR = 0 時記錄警告
        if not iqr_ok:
            # 寫入警告
            _warn(result, "4.5", c, "IQR = 0，一般 IQR 規則不適用（結果僅供參考）")
        # 加入 IQR 列
        iqr_rows.append({"feature": c, "n": n, "q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper,
                         "n_low": n_low, "n_high": n_high, "n_outliers": n_low + n_high,
                         "outlier_pct": (n_low + n_high) / n * 100, "iqr_applicable": iqr_ok})  # 各欄位依序為 IQR 統計

        # ---- Z-Score ----
        # 平均數與樣本標準差
        mean, std = s.mean(), s.std()
        # Z 分數（標準差為 0 時不計算）
        z = (s - mean) / std if std > 0 else pd.Series(np.nan, index=s.index)
        # 超過門檻的筆數
        n_z = int((z.abs() > cfg["z_threshold"]).sum())
        # 加入 Z 列
        z_rows.append({"feature": c, "n": n, "mean": mean, "std": std, "threshold": cfg["z_threshold"],
                       "n_outliers": n_z, "outlier_pct": n_z / n * 100, "max_abs_z": float(z.abs().max())})  # Z-Score 統計

        # ---- Modified Z-Score ----
        # 中位數
        med = s.median()
        # 中位數絕對離差（MAD）
        mad = (s - med).abs().median()
        # MAD 是否可用
        mad_ok = bool(mad > 0)
        # MAD = 0 時記錄警告，不計算
        if not mad_ok:
            # 寫入警告
            _warn(result, "4.5", c, "MAD = 0，Modified Z-Score 不適用")
            # 不可計算
            n_mz = pd.NA
        # MAD 可用時計算
        else:
            # Modified Z 分數
            mz = 0.6745 * (s - med) / mad
            # 超過門檻的筆數
            n_mz = int((mz.abs() > cfg["modified_z_threshold"]).sum())
        # 加入 Modified Z 列
        mz_rows.append({"feature": c, "n": n, "median": med, "mad": mad, "threshold": cfg["modified_z_threshold"],
                        "n_outliers": n_mz, "outlier_pct": (n_mz / n * 100) if mad_ok else np.nan, "mad_applicable": mad_ok})  # Modified Z 統計

        # ---- 百分位數 ----
        # 計算指定百分位數
        qs = s.quantile(cfg["percentiles"])
        # 建立一列：最小值、各百分位、最大值
        prow = {"feature": c, "n": n, "min": s.min()}
        # 逐一加入百分位欄
        for p, v in qs.items():
            # 欄名例如 p1、p99、p99.9
            prow[f"p{p * 100:g}"] = v
        # 加入最大值
        prow["max"] = s.max()
        # 最大值相對 P99 的倍數（判斷尾端極端程度）
        prow["max_over_p99"] = s.max() / qs.iloc[-2] if qs.iloc[-2] != 0 else np.nan
        # 加入百分位列
        pct_rows.append(prow)

        # ---- 極端值 Top N（只列出，不刪除）----
        # 取最大的 N 筆索引
        top_idx = s.nlargest(cfg["extreme_top_n"]).index
        # 取出識別欄位、數值與標籤
        top = df.loc[top_idx, [cfg["id_column"], cfg["group_column"], c, cfg["target"]]]
        # 每位房東在 Top N 中出現次數（判斷是否同一房東）
        host_rep = top[cfg["group_column"]].map(top[cfg["group_column"]].value_counts())
        # 逐筆加入
        for rank, (idx, row) in enumerate(top.iterrows(), start=1):
            # 加入極端值列
            extreme_rows.append({"feature": c, "rank": rank, "id": int(row[cfg["id_column"]]),
                                 "host_id": int(row[cfg["group_column"]]), "value": float(row[c]),
                                 "rating_label": int(row[cfg["target"]]),
                                 "host_count_in_top": int(host_rep.loc[idx]),
                                 "action": "keep; manual review"})  # 只標記待查核

        # ---- 綜合摘要 ----
        # 加入摘要列
        summary_rows.append({
            "feature": c,                                                    # 特徵名稱
            "n": n,                                                          # 有效筆數
            "iqr_outliers": n_low + n_high,                                  # IQR 離群筆數
            "iqr_pct": (n_low + n_high) / n * 100,                           # IQR 離群比例
            "iqr_applicable": iqr_ok,                                        # IQR 是否適用
            "z_outliers": n_z,                                               # Z 離群筆數
            "z_pct": n_z / n * 100,                                          # Z 離群比例
            "modified_z_outliers": n_mz,                                     # Modified Z 離群筆數
            "mad_applicable": mad_ok,                                        # MAD 是否適用
            "p99": qs.iloc[-2],                                              # P99
            "max": s.max(),                                                  # 最大值
            "action": "No automatic removal; compare treatments in Step 5/6",  # 不自動刪除
        })  # 結束摘要列
    # 登錄各表
    _add_table(result, "05_outlier_summary", pd.DataFrame(summary_rows))
    # 登錄 IQR 表
    _add_table(result, "05_iqr", pd.DataFrame(iqr_rows))
    # 登錄 Z 表
    _add_table(result, "05_zscore", pd.DataFrame(z_rows))
    # Modified Z 表（離群數使用 nullable 整數）
    mz_df = pd.DataFrame(mz_rows)
    # 轉型
    mz_df["n_outliers"] = mz_df["n_outliers"].astype("Int64")
    # 登錄 Modified Z 表
    _add_table(result, "05_modified_z", mz_df)
    # 登錄百分位表
    pct_df = pd.DataFrame(pct_rows)
    # 登錄
    _add_table(result, "05_percentiles", pct_df)
    # 登錄極端值表
    _add_table(result, "05_extreme_rows", pd.DataFrame(extreme_rows))
    # 摘要表也同步轉型
    result.tables["05_outlier_summary"]["modified_z_outliers"] = result.tables["05_outlier_summary"]["modified_z_outliers"].astype("Int64")

    # ---- 圖表：箱型圖 ----
    # 建立網格
    fig, axes = _grid(len(num), size=(5.0, 2.6))
    # 逐一繪製
    for ax, c in zip(axes, num):
        # 去除缺失
        s = df[c].dropna().astype("float64")
        # 繪製水平箱型圖
        sns.boxplot(x=s.to_numpy(), ax=ax, color="#cbd5e0", whis=k, fliersize=2)
        # 設定標題
        ax.set_title(f"{c} (IQR outliers {int(((s < s.quantile(.25) - k * (s.quantile(.75) - s.quantile(.25))) | (s > s.quantile(.75) + k * (s.quantile(.75) - s.quantile(.25)))).sum()):,})")
    # 總標題
    fig.suptitle(f"Boxplots with {k}×IQR whiskers (no rows removed)")
    # 登錄圖表
    _add_figure(result, "05_boxplot", fig)

    # ---- 指標與摘要 ----
    # IQR 表以特徵為索引
    iq = pd.DataFrame(iqr_rows).set_index("feature")
    # 記錄 price IQR 離群數
    result.metrics["price_iqr_outliers"] = int(iq.loc["price", "n_outliers"])
    # 百分位表以特徵為索引
    pp = pct_df.set_index("feature")
    # 記錄 price P99
    result.metrics["price_p99"] = float(pp.loc["price", "p99"])
    # 記錄 price P99.9
    result.metrics["price_p999"] = float(pp.loc["price", "p99.9"])
    # 記錄 IQR = 0 的欄位
    result.metrics["iqr_zero_features"] = iq.index[~iq["iqr_applicable"]].tolist()
    # 新增步驟摘要
    _add_summary(result, "4.5", int(iq["n"].min()),
                 f"price IQR 離群 {int(iq.loc['price', 'n_outliers']):,} 筆（{iq.loc['price', 'outlier_pct']:.2f}%）；"
                 f"P99 {pp.loc['price', 'p99']:.2f}、P99.9 {pp.loc['price', 'p99.9']:.3f}",
                 f"IQR = 0 的欄位 {result.metrics['iqr_zero_features']}；所有極端值僅標記待查核，不自動刪除")


# -----------------------------------------------------------------------------
# 七、4.6 數值特徵與目標
# -----------------------------------------------------------------------------

def numeric_target(df, cfg, result):
    """4.6：高低評分分組統計、區間低評分率、Mann-Whitney U 與 Rank-Biserial（依 host_id 相依性解讀）。"""
    # 數值特徵清單
    num = cfg["numeric_features"]
    # 目標欄位（整數）
    y = df[cfg["target"]].astype("int64")
    # 類別標籤
    labels = cfg["class_labels"]
    # 整體低評分率（%）
    base_low = float((y == 0).mean() * 100)
    # 收集各表的列
    grouped_rows, bin_rows, mw_rows = [], [], []
    # 逐一處理數值特徵
    for c in num:
        # 浮點數副本
        x = df[c].astype("float64")

        # ---- 分組統計 ----
        # 逐一處理各標籤
        for l in labels:
            # 此組非缺失值
            s = x[y == l].dropna()
            # 加入一列
            grouped_rows.append({"feature": c, "rating_label": l, "n": int(s.size), "missing": int(x[y == l].isna().sum()),
                                 "mean": s.mean(), "median": s.median(), "std": s.std(),
                                 "q1": s.quantile(0.25), "q3": s.quantile(0.75), "min": s.min(), "max": s.max()})  # 分組統計

        # ---- 區間低評分率（分箱只建立在副本上）----
        # 依設定分箱
        b, order, n_oor = _bin_feature(x, c, cfg)
        # 有邊界外資料時記錄警告
        if n_oor > 0:
            # 寫入警告
            _warn(result, "4.6", c, f"{n_oor} 筆超出自訂分箱邊界，標示為 OutOfRange")
        # 依分箱計算筆數與低評分數
        g = pd.DataFrame({"bin": b, "low": (y == 0).astype("int64")}).groupby("bin", sort=False)["low"].agg(["size", "sum"])
        # 依分箱順序排列（只保留實際出現的分箱）
        g = g.reindex([o for o in order if o in g.index])
        # 逐一加入
        for i, (bin_name, row) in enumerate(g.iterrows(), start=1):
            # 加入一列
            bin_rows.append({"feature": c, "bin_order": i, "bin": bin_name, "n": int(row["size"]),
                             "share_pct": row["size"] / len(df) * 100, "n_low": int(row["sum"]),
                             "n_high": int(row["size"] - row["sum"]), "low_rate_pct": row["sum"] / row["size"] * 100,
                             "baseline_low_rate_pct": base_low, "diff_pp": row["sum"] / row["size"] * 100 - base_low,
                             "denominator": "listings in bin"})  # 區間低評分率

        # ---- Mann-Whitney U 與 Rank-Biserial ----
        # 低評分組
        x0 = x[y == 0].dropna()
        # 高評分組
        x1 = x[y == 1].dropna()
        # 雙尾檢定（statistic 為低評分組的 U）
        test = mannwhitneyu(x0.to_numpy(), x1.to_numpy(), alternative="two-sided")
        # Rank-Biserial：正值表示低評分組數值偏高
        rb = 2 * test.statistic / (x0.size * x1.size) - 1
        # 非缺失資料的房東數（相依性說明）
        n_hosts = int(df.loc[x.notna(), cfg["group_column"]].nunique())
        # 加入一列
        mw_rows.append({"feature": c, "n_low": int(x0.size), "n_high": int(x1.size), "median_low": x0.median(),
                        "median_high": x1.median(), "u_statistic_low": float(test.statistic), "p_value": float(test.pvalue),
                        "significant": bool(test.pvalue < cfg["alpha"]), "rank_biserial": rb,
                        "n_hosts": n_hosts, "rows_per_host": x.notna().sum() / n_hosts,
                        "dependency_note": "Listings of the same host_id are not independent; p-values are optimistic, prioritise effect size"})  # 相依性說明
    # 登錄分組統計
    _add_table(result, "06_grouped_stats", pd.DataFrame(grouped_rows))
    # 區間低評分率表
    bins = pd.DataFrame(bin_rows)
    # 登錄
    _add_table(result, "06_bin_target_rates", bins)
    # Mann-Whitney 表
    mw = pd.DataFrame(mw_rows)
    # 登錄
    _add_table(result, "06_mann_whitney", mw)
    # 效果量表（依絕對值排序）
    rbt = mw[["feature", "rank_biserial"]].copy()
    # 絕對值
    rbt["abs_rank_biserial"] = rbt["rank_biserial"].abs()
    # 效果量大小
    rbt["magnitude"] = rbt["rank_biserial"].map(_effect_magnitude)
    # 方向說明
    rbt["direction"] = np.where(rbt["rank_biserial"] > 0, "higher in low-rating group", "lower in low-rating group")
    # 依絕對值排序
    rbt = rbt.sort_values("abs_rank_biserial", ascending=False)
    # 排名
    rbt["rank"] = range(1, len(rbt) + 1)
    # 登錄
    _add_table(result, "06_rank_biserial", rbt)

    # ---- 圖表：分組箱型圖與小提琴圖（偏態欄位以 log1p 顯示）----
    # 依序產生兩種圖
    for name, kind in (("06_boxplot", "box"), ("06_violin", "violin")):
        # 建立網格
        fig, axes = _grid(len(num))
        # 逐一繪製
        for ax, c in zip(axes, num):
            # 繪圖用副本
            plot_df = pd.DataFrame({"label": y.to_numpy(), "value": df[c].astype("float64").to_numpy()}).dropna()
            # 偏態欄位以 log1p 顯示
            use_log = c in cfg["log_features"]
            # 套用 log1p（只影響圖表）
            if use_log:
                # 轉換顯示值
                plot_df["value"] = np.log1p(plot_df["value"])
            # 箱型圖
            if kind == "box":
                # 繪製
                sns.boxplot(data=plot_df, x="label", y="value", hue="label", palette=LABEL_PALETTE, ax=ax, legend=False, fliersize=1.5)
            # 小提琴圖
            else:
                # 繪製
                sns.violinplot(data=plot_df, x="label", y="value", hue="label", palette=LABEL_PALETTE, ax=ax, legend=False, cut=0, density_norm="width")
            # 設定標題
            ax.set_title(f"{'log1p(' + c + ')' if use_log else c}")
            # x 軸標籤
            ax.set_xlabel("rating_label (0=low, 1=high)")
            # y 軸標籤
            ax.set_ylabel("")
        # 總標題
        fig.suptitle(f"Numeric features by rating_label ({kind}; skewed features shown as log1p)")
        # 登錄圖表
        _add_figure(result, name, fig)

    # ---- 圖表：區間低評分率 ----
    # 建立網格
    fig, axes = _grid(len(num), size=(5.2, 3.8))
    # 逐一繪製
    for ax, c in zip(axes, num):
        # 此特徵的分箱結果
        sub = bins[bins["feature"] == c]
        # 繪製長條圖
        bars = ax.bar(sub["bin"].astype(str), sub["low_rate_pct"], color=COLOR_LOW, alpha=0.8)
        # 標示低評分率
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in sub["low_rate_pct"]], padding=2, fontsize=7)
        # 畫出整體基準率
        ax.axhline(base_low, color="black", linestyle="--", linewidth=1, label=f"baseline {base_low:.2f}%")
        # 設定標題
        ax.set_title(c)
        # y 軸標籤
        ax.set_ylabel("Low-rating rate (%)")
        # x 軸標籤旋轉
        ax.tick_params(axis="x", labelrotation=35, labelsize=7)
        # 顯示圖例
        ax.legend(fontsize=7)
    # 總標題
    fig.suptitle("Low-rating rate by feature bin (Train)")
    # 登錄圖表
    _add_figure(result, "06_bin_rates", fig)

    # ---- 圖表：效果量 ----
    # 依數值排序
    eff = rbt.sort_values("rank_biserial")
    # 建立圖表
    fig, ax = plt.subplots(figsize=(8, 5))
    # 依正負上色
    colors = [COLOR_LOW if v > 0 else COLOR_HIGH for v in eff["rank_biserial"]]
    # 繪製水平長條圖
    bars = ax.barh(eff["feature"], eff["rank_biserial"], color=colors)
    # 標示數值
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in eff["rank_biserial"]], padding=3, fontsize=8)
    # 效果量參考線
    for v in (-0.3, -0.1, 0.1, 0.3):
        # 畫出虛線
        ax.axvline(v, color="gray", linestyle=":", linewidth=1)
    # 零線
    ax.axvline(0, color="black", linewidth=0.8)
    # 設定標題
    ax.set_title("Rank-biserial effect size (positive = higher in low-rating group)")
    # x 軸標籤
    ax.set_xlabel("Rank-biserial r")
    # 預留標籤空間
    ax.set_xlim(min(-0.35, eff["rank_biserial"].min() - 0.1), max(0.35, eff["rank_biserial"].max() + 0.1))
    # 登錄圖表
    _add_figure(result, "06_effect_size", fig)

    # ---- 指標與摘要 ----
    # 以特徵為索引
    m = mw.set_index("feature")
    # 記錄房東經營數的效果量
    result.metrics["host_listings_rank_biserial"] = float(m.loc["calculated_host_listings_count", "rank_biserial"])
    # 房東規模分箱結果
    hb = bins[bins["feature"] == "calculated_host_listings_count"].set_index("bin")
    # 單一房源組低評分率
    result.metrics["host_single_low_rate_pct"] = float(hb["low_rate_pct"].iloc[0])
    # 最大規模組低評分率
    result.metrics["host_largest_low_rate_pct"] = float(hb["low_rate_pct"].iloc[-1])
    # 價格分箱低評分率範圍
    pb = bins[bins["feature"] == "price"]["low_rate_pct"]
    # 記錄最小值
    result.metrics["price_bin_low_rate_min"] = float(pb.min())
    # 記錄最大值
    result.metrics["price_bin_low_rate_max"] = float(pb.max())
    # 記錄整體低評分率
    result.metrics["baseline_low_rate_pct"] = base_low
    # 效果量最大的特徵
    top = rbt.iloc[0]
    # 新增步驟摘要
    _add_summary(result, "4.6", len(df),
                 "；".join(f"{r.feature} r={r.rank_biserial:.4f}" for r in rbt.itertuples()),
                 f"效果量最大：{top['feature']}（{top['rank_biserial']:.4f}）；房東規模 {hb.index[0]} 與 {hb.index[-1]} 組低評分率 "
                 f"{hb['low_rate_pct'].iloc[0]:.2f}% / {hb['low_rate_pct'].iloc[-1]:.2f}%；同房東房源不獨立，p 值偏樂觀")


# -----------------------------------------------------------------------------
# 八、4.7 類別特徵與目標
# -----------------------------------------------------------------------------

def categorical_target(df, cfg, result):
    """4.7：交叉表、類別內比例、Top 20；地區門檻分組；卡方期望次數檢查與修正 Cramér's V。"""
    # 類別特徵清單
    cat = cfg["categorical_features"]
    # 目標欄位（整數）
    y = df[cfg["target"]].astype("int64")
    # 類別標籤
    labels = cfg["class_labels"]
    # 整體低評分率（%）
    base_low = float((y == 0).mean() * 100)
    # 收集各表的列
    cross_rows, rate_rows, chi_rows = [], [], []

    # 計算單一特徵（或其合併版本）的交叉表、比例與卡方
    def analyse(series, feature, variant):
        # 字串化的類別副本
        s = series.astype("str")
        # 交叉表（列為類別、欄為標籤）
        ct = pd.crosstab(s, y).reindex(columns=labels, fill_value=0)
        # 依總筆數排序
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
        # 卡方與 Cramér's V
        stats = cramers_v(ct.values)
        # 期望次數檢查結果
        check = "PASS" if stats["expected_lt5_rate"] <= cfg["chi_expected_lt5_max_rate"] else "WARN"
        # 未通過時記錄警告
        if check == "WARN":
            # 寫入警告
            _warn(result, "4.7", f"{feature}[{variant}]",
                  f"期望次數 < 5 的格數比例 {stats['expected_lt5_rate'] * 100:.2f}% > {cfg['chi_expected_lt5_max_rate'] * 100:.0f}%，卡方近似不可靠")
        # 加入卡方列
        chi_rows.append({"feature": feature, "variant": variant, **stats, "expected_check": check,
                         "significant": bool(stats["p_value"] < cfg["alpha"])})  # 卡方結果
        # 回傳交叉表
        return ct

    # 逐一分析原始類別特徵
    for c in cat:
        # 原始版本分析
        ct = analyse(df[c], c, "original")
        # 逐一類別加入交叉表與比例
        for rank, (k, row) in enumerate(ct.iterrows(), start=1):
            # 該類別總筆數
            total = int(row.sum())
            # 加入交叉表列
            cross_rows.append({"feature": c, "category": k, **{f"label_{l}": int(row[l]) for l in labels}, "total": total})
            # 加入比例列
            rate_rows.append({"feature": c, "category": k, "rank_by_count": rank, "n": total,
                              "share_pct": total / len(df) * 100, "low_rate_pct": row[0] / total * 100,
                              "high_rate_pct": row[1] / total * 100, "baseline_low_rate_pct": base_low,
                              "diff_pp": row[0] / total * 100 - base_low, "denominator": "listings in category"})  # 類別內比例
    # 登錄交叉表
    _add_table(result, "07_crosstab", pd.DataFrame(cross_rows))
    # 比例表
    rates = pd.DataFrame(rate_rows)
    # 登錄比例表
    _add_table(result, "07_category_rates", rates)

    # ---- 地區門檻分組（副本）----
    # 合併稀有地區
    grouped = group_rare(df["neighbourhood"], cfg["neighbourhood_min_count"])
    # 合併版本分析
    gct = analyse(grouped, "neighbourhood", f"grouped_min{cfg['neighbourhood_min_count']}")
    # 原始地區次數（計算 Other 內含的地區數）
    raw_counts = df["neighbourhood"].astype("str").value_counts()
    # 合併到 Other 的地區數
    n_merged = int((raw_counts < cfg["neighbourhood_min_count"]).sum())
    # 建立分組結果表
    gtab = pd.DataFrame({
        "category": gct.index,                                                         # 類別
        "n": gct.sum(axis=1).values,                                                   # 筆數
        "n_low": gct[0].values,                                                        # 低評分數
        "n_high": gct[1].values,                                                       # 高評分數
        "low_rate_pct": (gct[0] / gct.sum(axis=1) * 100).values,                       # 低評分率
        "is_other": (gct.index == OTHER_LABEL),                                        # 是否為 Other
        "merged_neighbourhoods": np.where(gct.index == OTHER_LABEL, n_merged, 1),      # 包含的原始地區數
    })  # 結束分組結果表
    # 低評分率與基準差
    gtab["diff_pp"] = gtab["low_rate_pct"] - base_low
    # 登錄分組結果表
    _add_table(result, "07_grouped_neighbourhood", gtab)
    # 卡方表
    chi = pd.DataFrame(chi_rows)
    # 登錄卡方表
    _add_table(result, "07_chi_square", chi)
    # Cramér's V 表（依修正 V 排序）
    cv = chi[["feature", "variant", "rows", "cramers_v", "cramers_v_corrected", "expected_check"]].rename(columns={"rows": "n_categories"})
    # 排序
    cv = cv.sort_values("cramers_v_corrected", ascending=False)
    # 排名
    cv["rank"] = range(1, len(cv) + 1)
    # 登錄
    _add_table(result, "07_cramers_v", cv)

    # ---- 圖表：堆疊比例圖 ----
    # 低基數類別
    low_card = [c for c in cat if c != "neighbourhood"]
    # 建立網格
    fig, axes = _grid(len(low_card), ncols=2, size=(6.0, 3.8))
    # 逐一繪製
    for ax, c in zip(axes, low_card):
        # 此特徵比例
        sub = rates[rates["feature"] == c]
        # 低評分比例（底部）
        ax.barh(sub["category"], sub["low_rate_pct"], color=COLOR_LOW, label="0 low")
        # 高評分比例（堆疊在右側）
        ax.barh(sub["category"], sub["high_rate_pct"], left=sub["low_rate_pct"], color=COLOR_HIGH, label="1 high")
        # 標示低評分率
        for yi, (v, nn) in enumerate(zip(sub["low_rate_pct"], sub["n"])):
            # 文字標籤
            ax.text(1, yi, f"{v:.1f}% (n={nn:,})", va="center", color="white", fontsize=8)
        # 基準率線
        ax.axvline(base_low, color="black", linestyle="--", linewidth=1, label=f"baseline {base_low:.2f}%")
        # 設定標題
        ax.set_title(c)
        # x 軸範圍
        ax.set_xlim(0, 100)
        # x 軸標籤
        ax.set_xlabel("Percent within category (%)")
        # 顯示圖例
        ax.legend(fontsize=7, loc="lower right")
    # 總標題
    fig.suptitle("Rating label composition by category (Train)")
    # 登錄圖表
    _add_figure(result, "07_stacked", fig)

    # ---- 圖表：地區低評分率（筆數 Top 20）----
    # 取出 neighbourhood 前 N 大
    top = rates[rates["feature"] == "neighbourhood"].nsmallest(cfg["top_n"], "rank_by_count")
    # 建立圖表
    fig, ax = plt.subplots(figsize=(8, 6.5))
    # 繪製水平長條圖（最多者在上）
    bars = ax.barh(top["category"][::-1], top["low_rate_pct"][::-1], color=COLOR_LOW, alpha=0.85)
    # 標示低評分率與筆數
    ax.bar_label(bars, labels=[f"{v:.1f}% (n={nn:,})" for v, nn in zip(top["low_rate_pct"][::-1], top["n"][::-1])], padding=3, fontsize=7)
    # 基準率線
    ax.axvline(base_low, color="black", linestyle="--", linewidth=1, label=f"baseline {base_low:.2f}%")
    # 設定標題
    ax.set_title(f"Low-rating rate of Top {cfg['top_n']} neighbourhoods by listing count")
    # x 軸標籤
    ax.set_xlabel("Low-rating rate (%)")
    # 預留標籤空間
    ax.set_xlim(0, top["low_rate_pct"].max() * 1.35)
    # 圖例
    ax.legend(fontsize=8)
    # 登錄圖表
    _add_figure(result, "07_neighbourhood_rates", fig)

    # ---- 圖表：修正 Cramér's V ----
    # 依數值排序
    cvp = cv.sort_values("cramers_v_corrected")
    # 建立圖表
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # 標籤：特徵 + 版本
    names = [f"{f} [{v}]" for f, v in zip(cvp["feature"], cvp["variant"])]
    # 期望次數不合格者以灰色表示
    colors = [COLOR_HIGH if chk == "PASS" else "#a0aec0" for chk in cvp["expected_check"]]
    # 繪製水平長條圖
    bars = ax.barh(names, cvp["cramers_v_corrected"], color=colors)
    # 標示數值
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in cvp["cramers_v_corrected"]], padding=3, fontsize=8)
    # 設定標題
    ax.set_title("Bias-corrected Cramér's V with rating_label (grey = expected<5 check WARN)")
    # x 軸標籤
    ax.set_xlabel("Corrected Cramér's V")
    # 預留標籤空間
    ax.set_xlim(0, cvp["cramers_v_corrected"].max() * 1.3)
    # 登錄圖表
    _add_figure(result, "07_cramers_v", fig)

    # ---- 指標與摘要 ----
    # 以特徵與版本為索引
    ci = chi.set_index(["feature", "variant"])
    # 合併版本名稱
    gname = f"grouped_min{cfg['neighbourhood_min_count']}"
    # 記錄合併前修正 V
    result.metrics["neighbourhood_cramers_v_original"] = float(ci.loc[("neighbourhood", "original"), "cramers_v_corrected"])
    # 記錄合併後修正 V
    result.metrics["neighbourhood_cramers_v_grouped"] = float(ci.loc[("neighbourhood", gname), "cramers_v_corrected"])
    # 記錄合併前期望次數 < 5 比例
    result.metrics["neighbourhood_expected_lt5_original_pct"] = float(ci.loc[("neighbourhood", "original"), "expected_lt5_rate"] * 100)
    # 記錄合併後期望次數 < 5 比例
    result.metrics["neighbourhood_expected_lt5_grouped_pct"] = float(ci.loc[("neighbourhood", gname), "expected_lt5_rate"] * 100)
    # 記錄 license 修正 V
    result.metrics["license_cramers_v"] = float(ci.loc[("license", "original"), "cramers_v_corrected"])
    # 各類別修正 V（供候選表使用）
    result.metrics["cramers_v_by_feature"] = {f: float(ci.loc[(f, "original"), "cramers_v_corrected"]) for f in cat}
    # room_type 各類別低評分率
    result.metrics["room_type_low_rates"] = rates[rates["feature"] == "room_type"].set_index("category")["low_rate_pct"].to_dict()
    # 新增步驟摘要
    _add_summary(result, "4.7", len(df),
                 "；".join(f"{r.feature}[{r.variant}] V={r.cramers_v_corrected:.4f}" for r in cv.itertuples()),
                 f"neighbourhood 合併前後修正 V {result.metrics['neighbourhood_cramers_v_original']:.4f} → "
                 f"{result.metrics['neighbourhood_cramers_v_grouped']:.4f}；期望次數<5 比例 "
                 f"{result.metrics['neighbourhood_expected_lt5_original_pct']:.2f}% → {result.metrics['neighbourhood_expected_lt5_grouped_pct']:.2f}%")


# -----------------------------------------------------------------------------
# 九、4.8 特徵間相關性
# -----------------------------------------------------------------------------

def _vif(frame):
    """以相關矩陣反矩陣的對角線計算 VIF（等同含截距的逐欄迴歸 1/(1-R²)）。"""
    # 標準化前先計算 Pearson 相關矩陣
    corr = frame.corr().to_numpy()
    # 反矩陣對角線即為 VIF；矩陣奇異時改用虛反矩陣
    try:
        # 一般反矩陣
        inv = np.linalg.inv(corr)
    # 奇異矩陣例外
    except np.linalg.LinAlgError:
        # 改用虛反矩陣
        inv = np.linalg.pinv(corr)
    # 回傳以欄名為索引的 VIF
    return pd.Series(np.diag(inv), index=frame.columns)


def feature_correlation(df, cfg, result):
    """4.8：Pearson、Spearman、有效樣本數、36 配對與高相關門檻；VIF 完整案例及填補敏感度；類別關聯與行政區階層。"""
    # 數值特徵清單
    num = cfg["numeric_features"]
    # 類別特徵清單
    cat = cfg["categorical_features"]
    # 數值副本（浮點數）
    X = df[num].astype("float64")
    # Pearson 相關矩陣（成對刪除缺失）
    pearson = X.corr(method="pearson")
    # Spearman 相關矩陣
    spearman = X.corr(method="spearman")
    # 成對有效樣本數矩陣
    notna = X.notna().astype("int64")
    # 矩陣相乘得到兩兩同時非缺失的筆數
    pair_n = notna.T @ notna
    # 登錄 Pearson 矩陣
    _add_table(result, "08_pearson", pearson.reset_index(names="feature"))
    # 登錄 Spearman 矩陣
    _add_table(result, "08_spearman", spearman.reset_index(names="feature"))
    # 登錄有效樣本數矩陣
    _add_table(result, "08_pair_count", pair_n.reset_index(names="feature"))

    # ---- 36 個配對 ----
    # 高相關門檻
    thr = cfg["correlation_threshold"]
    # 收集配對列
    pairs = []
    # 逐一取上三角配對
    for i in range(len(num)):
        # 第二層迴圈
        for j in range(i + 1, len(num)):
            # 特徵名稱
            a, b = num[i], num[j]
            # 兩種相關係數
            p, s = pearson.loc[a, b], spearman.loc[a, b]
            # 加入一列
            pairs.append({"feature_1": a, "feature_2": b, "n": int(pair_n.loc[a, b]), "pearson": p, "spearman": s,
                          "max_abs_corr": max(abs(p), abs(s)), "high_corr": bool(max(abs(p), abs(s)) >= thr)})  # 配對結果
    # 整理並依最大絕對值排序
    pair_df = pd.DataFrame(pairs).sort_values("max_abs_corr", ascending=False)
    # 登錄配對表
    _add_table(result, "08_correlation_pairs", pair_df)
    # 高相關配對
    high = pair_df[pair_df["high_corr"]]
    # 無高相關配對時記錄警告（允許不產圖）
    if high.empty:
        # 寫入警告
        _warn(result, "4.8", "all", f"無 |r| >= {thr} 的高相關配對，不產生 08_high_corr 圖")

    # ---- VIF：完整案例與填補敏感度（全部在副本上進行）----
    # 完整案例
    cc = X.dropna()
    # 情境：名稱 → 資料
    scenarios = {"complete_case": cc}
    # 情境二：bedrooms、baths 以 Train 中位數填補
    med_fill = X.copy()
    # 填補 bedrooms
    med_fill["bedrooms"] = med_fill["bedrooms"].fillna(X["bedrooms"].median())
    # 填補 baths
    med_fill["baths"] = med_fill["baths"].fillna(X["baths"].median())
    # 加入情境
    scenarios["median_fill"] = med_fill
    # 情境三：Studio 的 bedrooms 設為 0、baths 中位數填補
    studio0 = X.copy()
    # Studio 臥室數設為 0
    studio0.loc[df["is_Studio"].eq(1), "bedrooms"] = 0.0
    # baths 中位數填補
    studio0["baths"] = studio0["baths"].fillna(X["baths"].median())
    # 其餘仍缺失者剔除（保守處理）
    studio0 = studio0.dropna()
    # 加入情境
    scenarios["studio_zero"] = studio0
    # 情境四：情境三再加入 is_Studio 欄位
    studio_flag = studio0.assign(is_Studio=df.loc[studio0.index, "is_Studio"].astype("float64"))
    # 加入情境
    scenarios["studio_zero_plus_is_Studio"] = studio_flag
    # 收集敏感度列
    sens_rows = []
    # 逐一計算
    for name, frame in scenarios.items():
        # 計算 VIF
        v = _vif(frame)
        # 逐欄加入
        for f, val in v.items():
            # 加入一列
            sens_rows.append({"scenario": name, "feature": f, "vif": float(val), "n_rows": len(frame),
                              "above_warn_threshold": bool(val > cfg["vif_warn_threshold"])})  # VIF 結果
    # 敏感度表
    sens = pd.DataFrame(sens_rows)
    # 登錄敏感度表
    _add_table(result, "08_vif_sensitivity", sens)
    # 完整案例 VIF 表
    vif_cc = sens[sens["scenario"] == "complete_case"].drop(columns="scenario").sort_values("vif", ascending=False)
    # 登錄 VIF 表
    _add_table(result, "08_vif", vif_cc)
    # VIF 超過門檻時記錄警告
    for r in sens[sens["above_warn_threshold"]].itertuples():
        # 寫入警告
        _warn(result, "4.8", r.feature, f"VIF {r.vif:.4f} > {cfg['vif_warn_threshold']}（{r.scenario}）")

    # ---- 類別關聯（修正 Cramér's V 矩陣）----
    # 建立空矩陣
    cmat = pd.DataFrame(np.eye(len(cat)), index=cat, columns=cat)
    # 逐一取上三角配對
    for i in range(len(cat)):
        # 第二層迴圈
        for j in range(i + 1, len(cat)):
            # 兩兩交叉表
            ct = pd.crosstab(df[cat[i]].astype("str"), df[cat[j]].astype("str"))
            # 修正 Cramér's V
            v = cramers_v(ct.values)["cramers_v_corrected"]
            # 對稱填入
            cmat.iloc[i, j] = cmat.iloc[j, i] = v
    # 登錄類別關聯矩陣
    _add_table(result, "08_categorical_corr", cmat.reset_index(names="feature"))

    # ---- 行政區階層：每個 neighbourhood 是否只屬於一個 neighbourhood_group ----
    # 依地區彙總
    hier = df.groupby("neighbourhood").agg(
        neighbourhood_group=("neighbourhood_group", lambda s: "|".join(sorted(s.astype("str").unique()))),  # 所屬行政區
        n_groups=("neighbourhood_group", "nunique"),                                                        # 所屬行政區數
        n_rows=("neighbourhood_group", "size"),                                                             # 筆數
    ).reset_index()  # 地區名稱移回欄位
    # 是否為純階層（每個地區只屬於一個行政區）
    pure = bool((hier["n_groups"] == 1).all())
    # 非純階層時記錄警告
    if not pure:
        # 寫入警告
        _warn(result, "4.8", "neighbourhood", "部分 neighbourhood 對應多個 neighbourhood_group")
    # 依行政區與筆數排序後登錄
    _add_table(result, "08_hierarchy", hier.sort_values(["neighbourhood_group", "n_rows"], ascending=[True, False]))

    # ---- 圖表：數值熱圖 ----
    # 建立 1×2 子圖
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    # 逐一繪製兩種相關
    for ax, (name, mat) in zip(axes, (("Pearson", pearson), ("Spearman", spearman))):
        # 熱圖（顯示係數）
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={"shrink": 0.7}, annot_kws={"size": 7})
        # 設定標題
        ax.set_title(f"{name} correlation (pairwise complete, high |r| >= {thr})")
    # 登錄圖表
    _add_figure(result, "08_numeric_heatmap", fig)

    # ---- 圖表：高相關配對散佈圖 ----
    # 逐一處理高相關配對
    for r in high.itertuples():
        # 兩欄皆非缺失的副本
        sub = X[[r.feature_1, r.feature_2]].dropna()
        # 建立圖表
        fig, ax = plt.subplots(figsize=(6, 5))
        # 加入少量抖動，避免離散值重疊
        rng = np.random.default_rng(42)
        # 散佈圖
        ax.scatter(sub[r.feature_1] + rng.uniform(-0.15, 0.15, len(sub)), sub[r.feature_2] + rng.uniform(-0.15, 0.15, len(sub)), s=5, alpha=0.25, color=COLOR_HIGH)
        # x 軸標籤
        ax.set_xlabel(r.feature_1)
        # y 軸標籤
        ax.set_ylabel(r.feature_2)
        # 設定標題
        ax.set_title(f"{r.feature_1} vs {r.feature_2}: Pearson {r.pearson:.4f}, Spearman {r.spearman:.4f} (n={r.n:,}, jittered)")
        # 登錄圖表
        _add_figure(result, f"08_high_corr_{r.feature_1}__{r.feature_2}", fig)

    # ---- 圖表：類別關聯熱圖 ----
    # 建立圖表
    fig, ax = plt.subplots(figsize=(7.5, 6))
    # 熱圖（顯示係數）
    sns.heatmap(cmat, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, square=True, ax=ax)
    # 設定標題
    ax.set_title("Categorical association (bias-corrected Cramér's V)")
    # 登錄圖表
    _add_figure(result, "08_categorical_heatmap", fig)

    # ---- 指標與摘要 ----
    # 以配對為索引
    pi = pair_df.set_index(["feature_1", "feature_2"])
    # bedrooms × beds 配對鍵（依設定順序）
    key = ("bedrooms", "beds") if ("bedrooms", "beds") in pi.index else ("beds", "bedrooms")
    # 記錄 Pearson
    result.metrics["bedrooms_beds_pearson"] = float(pi.loc[key, "pearson"])
    # 記錄 Spearman
    result.metrics["bedrooms_beds_spearman"] = float(pi.loc[key, "spearman"])
    # price × longitude 的 Spearman
    key2 = ("price", "longitude") if ("price", "longitude") in pi.index else ("longitude", "price")
    # 記錄
    result.metrics["price_longitude_spearman"] = float(pi.loc[key2, "spearman"])
    # 記錄完整案例 VIF 最大值
    result.metrics["vif_max_complete_case"] = float(vif_cc["vif"].max())
    # 各情境最大 VIF
    result.metrics["vif_max_by_scenario"] = sens.groupby("scenario")["vif"].max().round(4).to_dict()
    # 記錄配對數
    result.metrics["correlation_pairs"] = len(pair_df)
    # 記錄高相關配對
    result.metrics["high_corr_pairs"] = [f"{r.feature_1}×{r.feature_2}" for r in high.itertuples()]
    # 記錄階層是否純粹
    result.metrics["neighbourhood_hierarchy_pure"] = pure
    # 新增步驟摘要
    _add_summary(result, "4.8", len(cc),
                 f"{len(pair_df)} 配對；高相關 {result.metrics['high_corr_pairs']}；VIF 最大（完整案例 n={len(cc):,}）"
                 f"{result.metrics['vif_max_complete_case']:.4f}；各情境 {result.metrics['vif_max_by_scenario']}",
                 f"bedrooms×beds Pearson {result.metrics['bedrooms_beds_pearson']:.4f}、Spearman {result.metrics['bedrooms_beds_spearman']:.4f}；"
                 f"VIF 可接受，數值相關性不構成直接剔除欄位的理由；neighbourhood→group 純階層={pure}")


# -----------------------------------------------------------------------------
# 十、Step 5 候選決策
# -----------------------------------------------------------------------------

def build_feature_candidates(df, cfg, result):
    """依 4.1 ～ 4.8 的結果產生 14 個原始特徵的候選處理策略（只記錄候選，不做正式轉換）。"""
    # 取出常用表格
    t = result.tables
    # 數值分布（以特徵為索引）
    dist = t["03_numeric_distribution"].set_index("feature")
    # IQR（以特徵為索引）
    iqr = t["05_iqr"].set_index("feature")
    # Mann-Whitney（以特徵為索引）
    mw = t["06_mann_whitney"].set_index("feature")
    # 區間低評分率
    bins = t["06_bin_target_rates"]
    # Modified Z（以特徵為索引）
    mz = t["05_modified_z"].set_index("feature")
    # 指標
    m = result.metrics
    # 各類別修正 V
    cv = m["cramers_v_by_feature"]

    # 取得某特徵的分箱低評分率範圍文字
    def rate_range(f):
        # 此特徵的分箱
        sub = bins[(bins["feature"] == f) & (bins["bin"] != MISSING_LABEL)]
        # 回傳範圍文字
        return f"分箱低評分率 {sub['low_rate_pct'].min():.2f}%–{sub['low_rate_pct'].max():.2f}%"

    # 取得某特徵某分箱的低評分率
    def bin_rate(f, b):
        # 篩選
        sub = bins[(bins["feature"] == f) & (bins["bin"] == b)]
        # 回傳數值（不存在時為 NaN）
        return float(sub["low_rate_pct"].iloc[0]) if not sub.empty else float("nan")

    # minimum_nights 恰為 30 天的比例
    pct30 = float((df["minimum_nights"] == 30).mean() * 100)
    # log 比較表（以特徵為索引）
    logc = t["03_log_comparison"].set_index("feature")
    # 合併後地區類別數
    n_nb = m["neighbourhood_grouped_categories"]
    # 原始類別數
    ncat = t["04_category_summary"].set_index("feature")["n_categories"]
    # Hotel room 低評分率
    hotel = m["room_type_low_rates"].get("Hotel room", float("nan"))
    # 候選清單：特徵、類型、發現、證據、候選轉換、優先度、驗證計畫
    rows = [
        # 候選特徵：price（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("price", "numeric", "高度右偏且有極端高價",
         f"skew {dist.loc['price', 'skewness']:.4f} → log1p {logc.loc['price', 'log1p_skewness']:.4f}；IQR 離群 {int(iqr.loc['price', 'n_outliers']):,} 筆"  # 候選欄位內容
         f"（{iqr.loc['price', 'outlier_pct']:.2f}%）；P99 {m['price_p99']:.2f}、P99.9 {m['price_p999']:.3f}；{rate_range('price')}",  # 候選欄位內容
         "優先評估 log1p；對照原始、P99、P99.9 截斷 + log1p", "High",  # 候選欄位內容
         "Validation 比較原始 / log1p / P99+log1p / P99.9+log1p；截斷界線由 Train 擬合"),  # 候選欄位內容
        # 候選特徵：latitude（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("latitude", "numeric", "地理位置具有評分差異",
         f"rank-biserial {mw.loc['latitude', 'rank_biserial']:.4f}；{rate_range('latitude')}",  # 候選欄位內容
         "保留原始值；不依 IQR 截斷", "Medium", "與 neighbourhood 編碼方案一同比較"),  # 候選欄位內容
        # 候選特徵：longitude（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("longitude", "numeric", "與價格具中度負相關",
         f"與 price Spearman {m['price_longitude_spearman']:.4f}；rank-biserial {mw.loc['longitude', 'rank_biserial']:.4f}",  # 候選欄位內容
         "保留原始值；不截斷地理位置", "Medium", "與 neighbourhood 編碼方案一同比較"),  # 候選欄位內容
        # 候選特徵：minimum_nights（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("minimum_nights", "numeric", "數值高度集中於 30 天",
         f"{pct30:.2f}% 恰為 30 天；IQR = {iqr.loc['minimum_nights', 'iqr']:g}；skew {dist.loc['minimum_nights', 'skewness']:.4f}",  # 候選欄位內容
         "保留；候選 Binning 或 30 天指示變數", "Medium", "Validation 比較原始 / Binning / 30 天指示"),  # 候選欄位內容
        # 候選特徵：calculated_host_listings_count（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("calculated_host_listings_count", "numeric", "數值特徵中效果量最高",
         f"rank-biserial {m['host_listings_rank_biserial']:.4f}；單一房源 {m['host_single_low_rate_pct']:.2f}% vs 最大規模組 {m['host_largest_low_rate_pct']:.2f}%",  # 候選欄位內容
         "保留；候選 log1p、規模 Binning、多房源指示", "High", "Validation 比較原始 / log1p / Binning / 指示變數"),  # 候選欄位內容
        # 候選特徵：availability_365（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("availability_365", "numeric", "低評分率於兩端較高，非線性關聯",
         f"0 天 {bin_rate('availability_365', '0'):.2f}%、365 天 {bin_rate('availability_365', '365'):.2f}%；{rate_range('availability_365')}",  # 候選欄位內容
         "保留；候選區間或 0、365 天指示", "Medium", "Validation 比較線性原值與區間 / 端點指示"),  # 候選欄位內容
        # 候選特徵：bedrooms（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("bedrooms", "numeric", "Studio 結構性缺失",
         f"缺失 {m['bedrooms_missing']:,} 筆，與 is_Studio 一致={m['studio_consistent']}；與 beds Pearson {m['bedrooms_beds_pearson']:.4f}",  # 候選欄位內容
         "Studio 設為 0 的候選方案；其餘保留；不作普通中位數填補", "High", "VIF 敏感度與 Validation 比較 Studio=0 方案"),  # 候選欄位內容
        # 候選特徵：beds（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("beds", "numeric", "與 bedrooms 高相關但 VIF 可接受",
         f"Pearson {m['bedrooms_beds_pearson']:.4f}、Spearman {m['bedrooms_beds_spearman']:.4f}；VIF 最大 {m['vif_max_complete_case']:.4f}",  # 候選欄位內容
         "保留原始值", "Low", "觀察線性模型係數穩定度"),  # 候選欄位內容
        # 候選特徵：baths（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("baths", "numeric", "少量缺失且 IQR / MAD 為 0",
         f"缺失 {m['baths_missing']} 筆；中位數 {dist.loc['baths', 'median']:g}；IQR {iqr.loc['baths', 'iqr']:g}、MAD {mz.loc['baths', 'mad']:g}",  # 候選欄位內容
         "候選 Train 中位數填補；保留極端值待查", "Medium", "填補參數由 Train 擬合後套用其他集合"),  # 候選欄位內容
        # 候選特徵：neighbourhood_group（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("neighbourhood_group", "categorical", "與細部地區有階層關係",
         f"{int(ncat['neighbourhood_group'])} 類；修正 V {cv['neighbourhood_group']:.4f}；純階層={m['neighbourhood_hierarchy_pure']}",  # 候選欄位內容
         f"完整 One-Hot Encoding（{int(ncat['neighbourhood_group'])} 欄）", "Medium", "與 neighbourhood 同時保留或擇一比較"),  # 候選欄位內容
        # 候選特徵：neighbourhood（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("neighbourhood", "categorical", "高基數；合併後關聯強度接近",
         f"{int(ncat['neighbourhood'])} 類 → {n_nb} 類；修正 V {m['neighbourhood_cramers_v_original']:.4f} → {m['neighbourhood_cramers_v_grouped']:.4f}；"  # 候選欄位內容
         f"期望<5 {m['neighbourhood_expected_lt5_original_pct']:.2f}% → {m['neighbourhood_expected_lt5_grouped_pct']:.2f}%",  # 候選欄位內容
         f"Min_Count={cfg['neighbourhood_min_count']} 合併 + OHE（{n_nb} 欄）", "High", "合併門檻在訓練折內決定；Validation 比較完整 OHE 與合併 OHE"),  # 候選欄位內容
        # 候選特徵：room_type（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("room_type", "categorical", "Hotel room 稀有但低評分率高",
         f"{int(ncat['room_type'])} 類；Hotel room 低評分率 {hotel:.2f}%；修正 V {cv['room_type']:.4f}",  # 候選欄位內容
         f"完整 One-Hot Encoding（{int(ncat['room_type'])} 欄）", "Medium", "觀察稀有類別在各集合的穩定度"),  # 候選欄位內容
        # 候選特徵：license（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("license", "categorical", "與評分有中度關聯",
         f"{int(ncat['license'])} 類；修正 V {cv['license']:.4f}",  # 候選欄位內容
         f"完整 One-Hot Encoding（{int(ncat['license'])} 欄）；確認推論時可取得", "Medium", "確認 Predict 資料可取得 license"),  # 候選欄位內容
        # 候選特徵：is_Studio（特徵、類型、發現、證據、候選轉換、優先度、驗證計畫）
        ("is_Studio", "binary", "關聯較弱但具結構性缺失的業務意義",
         f"修正 V {cv['is_Studio']:.4f}；Studio {int((df['is_Studio'] == 1).sum()):,} 筆",  # 候選欄位內容
         "保留 0、1（1 欄）", "Low", "與 bedrooms Studio=0 方案一同評估"),  # 候選欄位內容
    ]  # 結束候選清單
    # 整理為 DataFrame
    cand = pd.DataFrame(rows, columns=["feature", "feature_type", "finding", "evidence", "candidate_transform", "priority", "validation_plan"])
    # 統一的擬合範圍說明
    cand["fit_scope"] = "Fit on Train (or training folds in CV) → apply to Validation / Test / Predict"
    # 狀態：僅為候選
    cand["status"] = "candidate (not applied in Step 4)"
    # 存入結果物件
    result.feature_candidates = cand
    # 加入整合摘要列
    result.summary.append({
        "step": "4.9", "step_name": "feature_candidates", "n_valid": len(df),                            # 步驟資訊
        "key_results": f"{len(cand)} 個原始候選特徵；OHE 欄數 {m['full_ohe_columns']} → {m['reduced_ohe_columns']}",  # 描述
        "finding": "只產出候選策略；正式轉換於 Step 5 由 Train 擬合，Step 6 以 Validation 比較",           # 發現
        "warning_count": 0, "warnings": "",                                                               # 無警告
    })  # 結束摘要列


# -----------------------------------------------------------------------------
# 十一、主流程
# -----------------------------------------------------------------------------

def run_eda(df_train, config):
    """依序執行 4.1 ～ 4.8 並產生候選策略；只操作副本，回傳 EDAResult。"""
    # 建立結果物件
    result = EDAResult()
    # 分析前計算原始 Train 的雜湊
    result.input_hash = frame_sha256(df_train)
    # 所有分析都使用深層副本，確保原始 DataFrame 不被修改
    df = df_train.copy(deep=True)
    # 依序執行的步驟函式
    steps = [overview, target_distribution, numerical_distribution, categorical_distribution,
             outlier_analysis, numeric_target, categorical_target, feature_correlation]  # 4.1 ～ 4.8
    # 逐一執行
    for func in steps:
        # 執行單一步驟
        func(df, config, result)
    # 產生 Step 5 候選策略
    build_feature_candidates(df, config, result)
    # 分析後再次計算原始 Train 的雜湊（必須不變）
    result.output_hash = frame_sha256(df_train)
    # 回傳分析結果
    return result
