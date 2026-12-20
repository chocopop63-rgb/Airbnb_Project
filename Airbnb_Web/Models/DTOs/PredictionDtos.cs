// =============================================================================
// PredictionDtos.cs
// 用途：單筆 / 批次推論、模型清單與錯誤回應 DTO（與 Python schemas/prediction.py 一致）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8 REST API 與整合契約）
// =============================================================================

namespace Airbnb_Web.Models.DTOs; // 命名空間：DTO

/// <summary>推論警示。</summary>
public sealed class WarningDto // 不阻擋推論的提示
{
    public string Code { get; set; } = ""; // 警示代碼
    public string? Field { get; set; } // 相關欄位
    public string Message { get; set; } = ""; // 說明
}

/// <summary>POST /api/v1/predict 請求。</summary>
public sealed class PredictRequestDto // 單筆請求
{
    public string? ExperimentId { get; set; } // 模型 ID
    public string? RunId { get; set; } // 版本
    public string? RequestId { get; set; } // 追蹤 ID
    public ListingDto Listing { get; set; } = new(); // 14 欄輸入
}

/// <summary>單筆推論回應（批次成功列亦沿用此結構）。</summary>
public class PredictResponseDto // 單筆回應
{
    public string RequestId { get; set; } = ""; // 追蹤 ID
    public string ExperimentId { get; set; } = ""; // 模型 ID
    public string RunId { get; set; } = ""; // 版本
    public string Calibration { get; set; } = ""; // 校準方式
    public double ThresholdLow { get; set; } // 低分閾值
    public double ProbLow { get; set; } // 低分機率
    public double ProbHigh { get; set; } // 高分機率
    public int PredictedRatingLabel { get; set; } // 預測類別（0 低分 / 1 高分）
    public string PredictedClass { get; set; } = ""; // 類別名稱
    public string SchemaHash { get; set; } = ""; // schema 指紋
    public List<WarningDto> Warnings { get; set; } = new(); // 警示
}

/// <summary>批次中的單列。</summary>
public sealed class BatchRowDto // 批次輸入列
{
    public int RowNumber { get; set; } // 原始列序
    public long? Id { get; set; } // 房源 id（只供追溯）
    public long? HostId { get; set; } // 房東 id（只供追溯）
    public Dictionary<string, object?> Listing { get; set; } = new(); // 原始 14 欄（交由 Python 逐列驗證）
}

/// <summary>POST /api/v1/predict/batch 請求。</summary>
public sealed class BatchRequestDto // 批次請求
{
    public string? ExperimentId { get; set; } // 模型 ID
    public string? RunId { get; set; } // 版本
    public string? JobId { get; set; } // MVC 任務編號
    public List<BatchRowDto> Rows { get; set; } = new(); // 批次列
}

/// <summary>批次成功列。</summary>
public sealed class BatchResultDto : PredictResponseDto // 繼承單筆欄位
{
    public int RowNumber { get; set; } // 原始列序
    public long? Id { get; set; } // 房源 id
    public long? HostId { get; set; } // 房東 id
}

/// <summary>批次錯誤列。</summary>
public sealed class BatchErrorDto // 失敗列與原因
{
    public int RowNumber { get; set; } // 原始列序
    public long? Id { get; set; } // 房源 id
    public long? HostId { get; set; } // 房東 id
    public string ErrorCode { get; set; } = ""; // 錯誤代碼
    public string? Field { get; set; } // 欄位
    public string Message { get; set; } = ""; // 說明
}

/// <summary>批次回應。</summary>
public sealed class BatchResponseDto // 批次結果
{
    public string RequestId { get; set; } = ""; // 追蹤 ID
    public string ExperimentId { get; set; } = ""; // 模型 ID
    public string RunId { get; set; } = ""; // 版本
    public int TotalRows { get; set; } // 總列數
    public int SuccessRows { get; set; } // 成功列數
    public int ErrorRows { get; set; } // 錯誤列數
    public List<BatchResultDto> Results { get; set; } = new(); // 成功列
    public List<BatchErrorDto> Errors { get; set; } = new(); // 錯誤列
}

/// <summary>模型資訊。</summary>
public sealed class ModelInfoDto // /api/v1/models 的單一模型
{
    public string ExperimentId { get; set; } = ""; // 模型 ID
    public string ModelName { get; set; } = ""; // 演算法
    public string DisplayName { get; set; } = ""; // 顯示名稱
    public string WeightStrategy { get; set; } = ""; // 類別權重
    public string Calibration { get; set; } = ""; // 校準方式
    public double ThresholdLow { get; set; } // 低分閾值
    public double ValidationMacroF1 { get; set; } // Validation Macro F1
    public string Source { get; set; } = ""; // selected / candidate
    public bool IsDefault { get; set; } // 是否預設
    public string Status { get; set; } = ""; // 載入狀態
    public string? Error { get; set; } // 失敗原因
    public string RunId { get; set; } = ""; // 版本
    public string SchemaHash { get; set; } = ""; // schema 指紋

    /// <summary>下拉選單顯示文字。</summary>
    public string Label => $"{ExperimentId}｜{DisplayName} / {WeightStrategy}｜{Calibration}｜t={ThresholdLow:0.00}{(IsDefault ? "（預設）" : "")}"; // 組合文字
}

/// <summary>表單下拉選項。</summary>
public sealed class ListingOptionsDto // 行政區、房型、許可與社區對照
{
    public List<string> NeighbourhoodGroup { get; set; } = new(); // 行政區
    public List<string> RoomType { get; set; } = new(); // 房型
    public List<string> License { get; set; } = new(); // 許可
    public Dictionary<string, List<string>> NeighbourhoodByGroup { get; set; } = new(); // 行政區 → 社區
}

/// <summary>GET /api/v1/models 回應。</summary>
public sealed class ModelsResponseDto // 模型清單
{
    public string RunId { get; set; } = ""; // 版本
    public string Variant { get; set; } = ""; // 特徵方案
    public string DefaultExperiment { get; set; } = ""; // 預設模型
    public string SchemaHash { get; set; } = ""; // schema 指紋
    public int NFeatures { get; set; } // 特徵數
    public List<ModelInfoDto> Models { get; set; } = new(); // 模型
    public List<string> InputFeatures { get; set; } = new(); // 14 欄順序
    public ListingOptionsDto Options { get; set; } = new(); // 下拉選項
}

/// <summary>API 錯誤回應。</summary>
public sealed class ApiErrorDto // 統一錯誤格式
{
    public string ErrorCode { get; set; } = ""; // 錯誤代碼
    public string Message { get; set; } = ""; // 說明
    public List<FieldErrorDto> FieldErrors { get; set; } = new(); // 欄位錯誤
    public string RequestId { get; set; } = ""; // 追蹤 ID
}

/// <summary>欄位錯誤。</summary>
public sealed class FieldErrorDto // 單一欄位錯誤
{
    public string Field { get; set; } = ""; // 欄位路徑（例如 listing.price）
    public string Message { get; set; } = ""; // 說明
    public string? Type { get; set; } // 錯誤類型
}
