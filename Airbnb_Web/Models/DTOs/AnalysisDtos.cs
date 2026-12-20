// =============================================================================
// AnalysisDtos.cs
// 用途：條件模擬（/api/v1/simulate）與 XAI（/api/v1/explain）的請求 / 回應 DTO
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8、7.10）
// =============================================================================

namespace Airbnb_Web.Models.DTOs; // 命名空間：DTO

/// <summary>單一情境（名稱 + 調整欄位）。</summary>
public sealed class ScenarioDto // 情境請求
{
    public string Name { get; set; } = ""; // 情境名稱
    public Dictionary<string, object?> Changes { get; set; } = new(); // 調整欄位（snake_case 鍵）
}

/// <summary>POST /api/v1/simulate 請求。</summary>
public sealed class SimulateRequestDto // 模擬請求
{
    public string? ExperimentId { get; set; } // 模型 ID
    public string? RunId { get; set; } // 版本
    public ListingDto Baseline { get; set; } = new(); // 基準
    public List<ScenarioDto> Scenarios { get; set; } = new(); // 情境
}

/// <summary>模擬基準結果。</summary>
public sealed class SimulationBaselineDto // 基準機率
{
    public double ProbLow { get; set; } // 低分機率
    public double ProbHigh { get; set; } // 高分機率
    public int PredictedRatingLabel { get; set; } // 類別
    public string PredictedClass { get; set; } = ""; // 類別名稱
    public List<WarningDto> Warnings { get; set; } = new(); // 警示
}

/// <summary>模擬情境結果。</summary>
public sealed class SimulationScenarioDto // 單一情境結果
{
    public string Name { get; set; } = ""; // 情境名稱
    public Dictionary<string, object?> Changes { get; set; } = new(); // 實際變更值
    public List<string> ChangedFields { get; set; } = new(); // 變更欄位
    public List<WarningDto> Warnings { get; set; } = new(); // 警示
    public double ProbLow { get; set; } // 新低分機率
    public double ProbHigh { get; set; } // 新高分機率
    public int PredictedRatingLabel { get; set; } // 新類別
    public string PredictedClass { get; set; } = ""; // 新類別名稱
    public double DeltaProbLowPp { get; set; } // 低分機率差值（百分點）
    public bool CrossesThreshold { get; set; } // 是否跨越閾值
}

/// <summary>POST /api/v1/simulate 回應。</summary>
public sealed class SimulateResponseDto // 模擬回應
{
    public string RequestId { get; set; } = ""; // 追蹤 ID
    public string ExperimentId { get; set; } = ""; // 模型 ID
    public string RunId { get; set; } = ""; // 版本
    public string Calibration { get; set; } = ""; // 校準方式
    public double ThresholdLow { get; set; } // 閾值
    public string SchemaHash { get; set; } = ""; // schema 指紋
    public SimulationBaselineDto Baseline { get; set; } = new(); // 基準
    public List<SimulationScenarioDto> Scenarios { get; set; } = new(); // 情境
    public string Note { get; set; } = ""; // 因果限制說明
}

/// <summary>POST /api/v1/explain 請求。</summary>
public sealed class ExplainRequestDto // 解釋請求
{
    public string? ExperimentId { get; set; } // 模型 ID
    public string? RunId { get; set; } // 版本
    public int? TopK { get; set; } // 前幾個特徵
    public ListingDto Listing { get; set; } = new(); // 14 欄輸入
}

/// <summary>單一特徵貢獻。</summary>
public sealed class FeatureContributionDto // top_features 項目
{
    public string FeatureName { get; set; } = ""; // 模型特徵名稱
    public string BusinessFeature { get; set; } = ""; // 業務欄位
    public object? RawValue { get; set; } // 原始值
    public double TransformedValue { get; set; } // 轉換後值
    public double Contribution { get; set; } // 低分方向貢獻（log-odds）
    public string Direction { get; set; } = ""; // 方向說明
}

/// <summary>業務欄位聚合細項。</summary>
public sealed class ContributionDetailDto // 聚合細項
{
    public string FeatureName { get; set; } = ""; // 模型特徵名稱
    public double Contribution { get; set; } // 貢獻
}

/// <summary>業務欄位聚合。</summary>
public sealed class GroupedContributionDto // grouped_features 項目
{
    public string BusinessFeature { get; set; } = ""; // 業務欄位
    public double Contribution { get; set; } // 合計貢獻
    public List<ContributionDetailDto> Details { get; set; } = new(); // 細項
}

/// <summary>POST /api/v1/explain 回應。</summary>
public sealed class ExplainResponseDto // 解釋回應
{
    public string RequestId { get; set; } = ""; // 追蹤 ID
    public string ExperimentId { get; set; } = ""; // 模型 ID
    public string RunId { get; set; } = ""; // 版本
    public string Calibration { get; set; } = ""; // 校準方式
    public double ThresholdLow { get; set; } // 閾值
    public double ProbLow { get; set; } // 低分機率（網站顯示尺度）
    public double ProbHigh { get; set; } // 高分機率
    public int PredictedRatingLabel { get; set; } // 類別
    public string PredictedClass { get; set; } = ""; // 類別名稱
    public string SchemaHash { get; set; } = ""; // schema 指紋
    public double PRawLow { get; set; } // 未校準低分機率
    public string OutputSpace { get; set; } = ""; // 解釋尺度
    public double BaseValue { get; set; } // base value
    public double MarginLow { get; set; } // 本筆 margin
    public double AdditivityError { get; set; } // 加總誤差
    public string Method { get; set; } = ""; // 解釋方法
    public List<FeatureContributionDto> TopFeatures { get; set; } = new(); // 前 k 特徵
    public List<GroupedContributionDto> GroupedFeatures { get; set; } = new(); // 業務欄位聚合
    public string ScaleNote { get; set; } = ""; // 尺度提醒
    public List<WarningDto> Warnings { get; set; } = new(); // 輸入警示
    public bool Cached { get; set; } // 是否來自快取
}
