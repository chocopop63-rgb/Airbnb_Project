// =============================================================================
// AppOptions.cs
// 用途：appsettings.json 對應的強型別設定（API 位址、資料路徑、資源限制）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.3 appsettings、7.12.6 資源限制）
// =============================================================================

namespace Airbnb_Web.Models; // 命名空間：模型

/// <summary>Python 推論 API 設定。</summary>
public sealed class PredictionApiOptions // 對應 PredictionApi 區段
{
    public const string Section = "PredictionApi"; // 設定區段名稱
    public string BaseUrl { get; set; } = "http://127.0.0.1:8001/"; // API 基底位址
    public int TimeoutSeconds { get; set; } = 60; // 單次請求逾時秒數
    public int RetryCount { get; set; } = 1; // 批次呼叫重試次數
}

/// <summary>資料路徑設定。</summary>
public sealed class DataPathOptions // 對應 DataPaths 區段
{
    public const string Section = "DataPaths"; // 設定區段名稱
    public string TrainingRoot { get; set; } = "../Airbnb_DataCleaning"; // 訓練專案根目錄（唯讀）
    public string RunId { get; set; } = ""; // 固定 Step 6 批次
    public string AppDataRoot { get; set; } = "App_Data"; // 私有 CSV 資料夾
}

/// <summary>資源限制設定。</summary>
public sealed class LimitOptions // 對應 Limits 區段
{
    public const string Section = "Limits"; // 設定區段名稱
    public long MaxUploadBytes { get; set; } = 5 * 1024 * 1024; // 上傳檔案大小上限
    public int MaxBatchRows { get; set; } = 5000; // 單一上傳檔最多列數
    public int ApiBatchSize { get; set; } = 500; // 每次呼叫 Python 批次 API 的列數
    public int PreviewRows { get; set; } = 20; // 預覽列數
    public int HistoryPageSize { get; set; } = 50; // 歷史頁每頁筆數
}
