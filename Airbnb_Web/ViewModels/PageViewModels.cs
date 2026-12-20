// =============================================================================
// PageViewModels.cs
// 用途：各頁面的檢視模型（表單、結果、地圖、圖表）；百分比與顯示格式在此或 View 處理
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.3 ViewModels、7.7 網頁功能與 MVC 路由）
// =============================================================================

using Airbnb_Web.Models; // CSV 資料列
using Airbnb_Web.Models.DTOs; // DTO
using Airbnb_Web.Services; // 服務資料型別

namespace Airbnb_Web.ViewModels; // 命名空間：檢視模型

/// <summary>含模型選單的頁面基底。</summary>
public abstract class ModelChoiceViewModel // 共用模型選單
{
    public List<ModelInfoDto> Models { get; set; } = new(); // 可選模型
    public string? ExperimentId { get; set; } // 選定模型
    public ListingOptionsDto Options { get; set; } = new(); // 下拉選項
    public string RunId { get; set; } = ""; // 版本
    public string? ApiMessage { get; set; } // API 錯誤或提示
}

/// <summary>首頁。</summary>
public sealed class HomeViewModel // 首頁資料
{
    public bool ApiReady { get; set; } // 推論服務是否就緒
    public ModelsResponseDto? Models { get; set; } // 模型清單
    public string? ApiMessage { get; set; } // 錯誤訊息
    public DashboardData? Report { get; set; } // Step 6 報表摘要
}

/// <summary>單筆預測頁。</summary>
public sealed class SinglePredictionViewModel : ModelChoiceViewModel // 單筆
{
    public string? ListingKey { get; set; } // 來源房源（新房源為空）
    public ListingFormModel Listing { get; set; } = ListingFormModel.Sample(); // 表單
    public PredictResponseDto? Result { get; set; } // 推論結果
    public string? PredictionId { get; set; } // 已寫入的歷史 ID
}

/// <summary>批次預測頁。</summary>
public sealed class BatchViewModel : ModelChoiceViewModel // 批次
{
    public BatchPreview? Preview { get; set; } // 上傳預覽
    public BatchJobInfo? Job { get; set; } // 完成的任務
    public List<BatchResultRecord> ResultPreview { get; set; } = new(); // 結果預覽
    public List<BatchErrorRecord> ErrorPreview { get; set; } = new(); // 錯誤預覽
    public long MaxUploadBytes { get; set; } // 上傳大小上限
    public int MaxBatchRows { get; set; } // 列數上限
}

/// <summary>情境輸入（只開放價格、晚數、房型、臥室、床、浴室）。</summary>
public sealed class ScenarioInput // 情境表單
{
    public string Name { get; set; } = ""; // 情境名稱
    public double? Price { get; set; } // 新價格
    public int? MinimumNights { get; set; } // 新最低晚數
    public string? RoomType { get; set; } // 新房型
    public int? Bedrooms { get; set; } // 新臥室數
    public int? Beds { get; set; } // 新床數
    public double? Baths { get; set; } // 新浴室數

    /// <summary>轉為 API 的 changes 字典（只含有填寫的欄位）。</summary>
    public Dictionary<string, object?> ToChanges() // 轉字典
    {
        var d = new Dictionary<string, object?>(); // 結果
        if (Price is { } p) d["price"] = p; // 價格
        if (MinimumNights is { } n) d["minimum_nights"] = n; // 晚數
        if (!string.IsNullOrWhiteSpace(RoomType)) d["room_type"] = RoomType; // 房型
        if (Bedrooms is { } b) d["bedrooms"] = b; // 臥室
        if (Beds is { } bd) d["beds"] = bd; // 床
        if (Baths is { } bt) d["baths"] = bt; // 浴室
        return d; // 回傳
    }
}

/// <summary>條件模擬頁。</summary>
public sealed class SimulationViewModel : ModelChoiceViewModel // 模擬
{
    public string? ListingKey { get; set; } // 來源房源
    public ListingFormModel Baseline { get; set; } = ListingFormModel.Sample(); // 基準
    public ScenarioInput ScenarioA { get; set; } = new() { Name = "情境 A", Price = 100 }; // 情境 A（預設降價）
    public ScenarioInput ScenarioB { get; set; } = new() { Name = "情境 B", MinimumNights = 3 }; // 情境 B（預設縮短晚數）
    public bool SaveToHistory { get; set; } = true; // 是否存入歷史
    public SimulateResponseDto? Result { get; set; } // 模擬結果
    public string? SimulationId { get; set; } // 模擬 ID
}

/// <summary>地圖頁。</summary>
public sealed class MapViewModel : ModelChoiceViewModel { } // 地圖（篩選由前端送出）

/// <summary>歷史列表頁。</summary>
public sealed class HistoryViewModel // 歷史
{
    public HistoryFilter Filter { get; set; } = new(); // 篩選條件
    public List<HistoryRecord> Rows { get; set; } = new(); // 本頁資料
    public int Total { get; set; } // 總筆數
    public int Page { get; set; } = 1; // 頁碼
    public int PageSize { get; set; } = 50; // 每頁筆數
    public List<ModelInfoDto> Models { get; set; } = new(); // 模型清單（篩選用）
    public int TotalPages => Math.Max(1, (int)Math.Ceiling(Total / (double)PageSize)); // 總頁數
}

/// <summary>歷史明細頁。</summary>
public sealed class HistoryDetailsViewModel // 明細
{
    public HistoryRecord History { get; set; } = new(); // 歷史
    public SnapshotRecord Snapshot { get; set; } = new(); // 輸入快照
    public ListingRecord? Listing { get; set; } // 目前房源（若有）
    public List<HistoryRecord> Related { get; set; } = new(); // 同房源其他紀錄
}

/// <summary>建立修訂版本頁。</summary>
public sealed class ReviseViewModel : ModelChoiceViewModel // 修訂
{
    public string PredictionId { get; set; } = ""; // 來源歷史
    public string ListingKey { get; set; } = ""; // 房源鍵（空白表示新房源，只重新預測）
    public int CurrentRevision { get; set; } // 目前修訂版本
    public ListingFormModel Listing { get; set; } = new(); // 表單
}

/// <summary>XAI 頁。</summary>
public sealed class ExplainViewModel // 解釋
{
    public HistoryRecord History { get; set; } = new(); // 歷史
    public SnapshotRecord Snapshot { get; set; } = new(); // 快照
    public ExplainResponseDto? Explain { get; set; } // 解釋結果
    public string? ApiMessage { get; set; } // 錯誤訊息
}

/// <summary>儀表板頁。</summary>
public sealed class DashboardViewModel // 儀表板
{
    public DashboardData Data { get; set; } = new(); // 報表資料
    public string SelectedExperiment { get; set; } = ""; // 選定候選（圖表切換）
    public List<string> Experiments { get; set; } = new(); // 候選清單
}
