// =============================================================================
// AppPaths.cs
// 用途：集中解析 App_Data 與 TrainingRoot 路徑；驗證外部傳入的 job_id / export_id 防止路徑穿越
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 App_Data 結構、防路徑穿越）
// =============================================================================

using System.Text.RegularExpressions; // Regex
using Airbnb_Web.Models; // DataPathOptions
using Microsoft.Extensions.Options; // IOptions

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>路徑解析（Singleton）。</summary>
public sealed partial class AppPaths // 部分類別（含 Regex 原始碼產生器）
{
    public string AppDataRoot { get; } // App_Data 絕對路徑
    public string TrainingRoot { get; } // 訓練專案絕對路徑（唯讀）
    public string RunId { get; } // 固定 Step 6 批次

    /// <summary>依設定與 ContentRoot 解析路徑。</summary>
    public AppPaths(IOptions<DataPathOptions> options, IWebHostEnvironment env) // 建構子
        : this(options.Value, env.ContentRootPath) { } // 轉呼叫核心建構子

    /// <summary>核心建構子（測試可直接指定根目錄）。</summary>
    public AppPaths(DataPathOptions o, string contentRoot) // 核心建構子
    {
        AppDataRoot = Path.GetFullPath(Path.Combine(contentRoot, o.AppDataRoot)); // App_Data 絕對路徑
        TrainingRoot = Path.GetFullPath(Path.Combine(contentRoot, o.TrainingRoot)); // TrainingRoot 絕對路徑
        RunId = o.RunId; // 固定批次
    }

    public string ListingsWorking => Path.Combine(AppDataRoot, "Listings", "listings_working.csv"); // 房源工作副本
    public string HistoryFile => Path.Combine(AppDataRoot, "History", "prediction_history.csv"); // 歷史索引
    public string SnapshotFile => Path.Combine(AppDataRoot, "History", "input_snapshots.csv"); // 輸入快照
    public string ScenarioFile => Path.Combine(AppDataRoot, "Simulation", "scenarios.csv"); // 模擬紀錄
    public string ExportsDir => Path.Combine(AppDataRoot, "Exports"); // 匯出資料夾
    public string UploadDir(string jobId) => Path.Combine(AppDataRoot, "Uploads", RequireId(jobId)); // 上傳資料夾
    public string PredictionDir(string jobId) => Path.Combine(AppDataRoot, "Predictions", RequireId(jobId)); // 批次結果資料夾
    public string MapCacheFile(string experimentId) => Path.Combine(AppDataRoot, "Predictions", $"map_{RequireExperiment(experimentId)}_{RunId}", "results.csv"); // 地圖其他模型推論快取
    public string CleanedCsv => Path.Combine(TrainingRoot, "Datas", "Processed", "new_york_listings_2024_cleaned.csv"); // 清洗後資料（唯讀）
    public string Step6Predictions => Path.Combine(TrainingRoot, "Datas", "Processed", "Predictions", "Step6", RunId, "predict_results.csv"); // 既有預測（唯讀）
    public string Step6ReportDir => Path.Combine(TrainingRoot, "Datas", "Reports", "Step6", RunId); // Step 6 報表（唯讀）

    /// <summary>job_id / export_id 必須是 32 位十六進位 GUID（防止路徑穿越）。</summary>
    public static string RequireId(string id) // 驗證 ID
        => IdPattern().IsMatch(id ?? "") ? id! : throw new ArgumentException("非法的識別碼"); // 不符即擲例外

    /// <summary>experiment_id 必須符合 A1-M02-A 格式。</summary>
    public static string RequireExperiment(string id) // 驗證模型 ID
        => ExperimentPattern().IsMatch(id ?? "") ? id! : throw new ArgumentException("非法的模型 ID"); // 不符即擲例外

    /// <summary>判斷字串是否為合法 ID。</summary>
    public static bool IsValidId(string? id) => IdPattern().IsMatch(id ?? ""); // 回傳布林

    [GeneratedRegex("^[0-9a-f]{32}$")] private static partial Regex IdPattern(); // GUID（N 格式）
    [GeneratedRegex("^[A-Z0-9]{1,4}-M[0-9]{2}-[A-Z]$")] private static partial Regex ExperimentPattern(); // 模型 ID 格式
}
