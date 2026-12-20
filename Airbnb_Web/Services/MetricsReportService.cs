// =============================================================================
// MetricsReportService.cs
// 用途：讀取固定 run_id 的 Step 6 Reports（Tables、Figures、model_manifest.json、qc_report.csv）建立儀表板資料
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.11 模型效能儀表板、QC7-07）
// 原則：只讀取既有報告，不用無真實標籤的 Predict 重新計算準確率；圖檔名稱採白名單防路徑穿越
// =============================================================================

using System.Globalization; // CultureInfo
using System.Text.Json; // JsonDocument
using System.Text.RegularExpressions; // Regex
using CsvHelper; // CsvReader

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>以欄名存取的 CSV 列。</summary>
public sealed class ReportRow // 單列
{
    private readonly Dictionary<string, string> _values; // 欄位值

    /// <summary>建立列。</summary>
    public ReportRow(Dictionary<string, string> values) => _values = values; // 保存值

    /// <summary>取字串（不存在回傳空字串）。</summary>
    public string S(string key) => _values.GetValueOrDefault(key) ?? ""; // 字串

    /// <summary>取數值（無法解析回傳 NaN）。</summary>
    public double D(string key) => double.TryParse(S(key), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : double.NaN; // 數值

    /// <summary>取布林。</summary>
    public bool B(string key) => string.Equals(S(key), "True", StringComparison.OrdinalIgnoreCase); // 布林
}

/// <summary>儀表板資料。</summary>
public sealed class DashboardData // 報表彙整
{
    public string RunId { get; set; } = ""; // 版本
    public string OverallStatus { get; set; } = ""; // manifest 整體狀態
    public string CreatedAt { get; set; } = ""; // 產生時間
    public Dictionary<string, int> QcCounts { get; set; } = new(); // QC 統計
    public string TestReuseNote { get; set; } = ""; // Test 重用說明
    public bool TestReused { get; set; } // 是否重用 Test
    public int PredictRows { get; set; } // Predict 筆數
    public int PredictLow { get; set; } // Predict 預測低分
    public int HostSeenRows { get; set; } // 房東重疊房源數
    public double PredictMeanProbLow { get; set; } // Predict 平均 p_low
    public List<ReportRow> ModelComparison { get; set; } = new(); // model_comparison.csv
    public List<ReportRow> ValidationBest { get; set; } = new(); // validation_metrics.csv（tuned_best）
    public List<ReportRow> TestMetrics { get; set; } = new(); // test_metrics.csv
    public List<ReportRow> BaselineValidation { get; set; } = new(); // baseline_metrics.csv（Validation）
    public List<ReportRow> CalibrationMetrics { get; set; } = new(); // calibration_metrics.csv
    public List<ReportRow> CalibrationBins { get; set; } = new(); // calibration_bins.csv
    public List<ReportRow> ThresholdSweep { get; set; } = new(); // threshold_sweep.csv
    public List<ReportRow> CvFolds { get; set; } = new(); // cv_fold_metrics.csv
    public List<ReportRow> QcWarnings { get; set; } = new(); // qc_report.csv 的 WARN
    public List<string> Figures { get; set; } = new(); // 可顯示圖檔
}

/// <summary>Step 6 報表讀取服務（Singleton，結果快取）。</summary>
public sealed partial class MetricsReportService // 儀表板資料
{
    private readonly AppPaths _paths; // 路徑
    private DashboardData? _cache; // 快取（報表為固定批次、唯讀）

    /// <summary>注入路徑。</summary>
    public MetricsReportService(AppPaths paths) => _paths = paths; // 保存路徑

    /// <summary>讀取 CSV 為 ReportRow 清單。</summary>
    internal static List<ReportRow> ReadCsv(string path) // 讀檔
    {
        if (!File.Exists(path)) return new List<ReportRow>(); // 不存在回傳空清單
        using var reader = new StreamReader(path, detectEncodingFromByteOrderMarks: true); // 開檔
        using var csv = new CsvReader(reader, CsvStore.Config); // CSV 讀取器
        csv.Read(); // 讀第一列
        csv.ReadHeader(); // 讀標題
        var headers = csv.HeaderRecord!; // 標題
        var rows = new List<ReportRow>(); // 結果
        while (csv.Read()) // 逐列
        {
            rows.Add(new ReportRow(headers.ToDictionary(h => h, h => csv.GetField(h) ?? ""))); // 加入列
        }
        return rows; // 回傳
    }

    /// <summary>取得儀表板資料。</summary>
    public DashboardData Get() // 取得
    {
        if (_cache is not null) return _cache; // 命中快取
        var dir = _paths.Step6ReportDir; // 報表資料夾
        var tables = Path.Combine(dir, "Tables"); // 表格資料夾
        var data = new DashboardData { RunId = _paths.RunId }; // 結果
        data.ModelComparison = ReadCsv(Path.Combine(tables, "model_comparison.csv")).OrderBy(r => r.D("final_rank")).ToList(); // 模型排名
        data.ValidationBest = ReadCsv(Path.Combine(tables, "validation_metrics.csv")).Where(r => r.S("threshold_rule") == "tuned_best").ToList(); // 選定閾值的 Validation 指標
        data.TestMetrics = ReadCsv(Path.Combine(tables, "test_metrics.csv")); // Test 指標
        data.BaselineValidation = ReadCsv(Path.Combine(tables, "baseline_metrics.csv")).Where(r => r.S("dataset") == "Validation").ToList(); // Validation 基準
        data.CalibrationMetrics = ReadCsv(Path.Combine(tables, "calibration_metrics.csv")); // 校準指標
        data.CalibrationBins = ReadCsv(Path.Combine(tables, "calibration_bins.csv")); // 校準分箱
        data.ThresholdSweep = ReadCsv(Path.Combine(tables, "threshold_sweep.csv")); // 閾值曲線
        data.CvFolds = ReadCsv(Path.Combine(tables, "cv_fold_metrics.csv")); // 群組交叉驗證
        data.QcWarnings = ReadCsv(Path.Combine(dir, "qc_report.csv")).Where(r => r.S("status") == "WARN").ToList(); // QC 警示
        var manifestPath = Path.Combine(dir, "model_manifest.json"); // manifest 路徑
        if (File.Exists(manifestPath)) // 存在才讀取
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath)); // 解析 JSON
            var root = doc.RootElement; // 根節點
            data.OverallStatus = root.GetProperty("overall_status").GetString() ?? ""; // 整體狀態
            data.CreatedAt = root.GetProperty("created_at").GetString() ?? ""; // 產生時間
            data.QcCounts = root.GetProperty("qc_counts").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32()); // QC 統計
            if (root.TryGetProperty("test_reuse", out var reuse)) // Test 重用資訊
            {
                data.TestReused = reuse.GetProperty("reused").GetBoolean(); // 是否重用
                data.TestReuseNote = reuse.GetProperty("note").GetString() ?? ""; // 說明
            }
            if (root.TryGetProperty("predict", out var predict)) // Predict 摘要
            {
                data.PredictRows = predict.GetProperty("rows").GetInt32(); // 筆數
                data.PredictLow = predict.GetProperty("predicted_low").GetInt32(); // 預測低分
                data.HostSeenRows = predict.GetProperty("host_seen_rows").GetInt32(); // 房東重疊房源
                data.PredictMeanProbLow = predict.GetProperty("mean_prob_low").GetDouble(); // 平均 p_low
            }
        }
        var figDir = Path.Combine(dir, "Figures"); // 圖檔資料夾
        data.Figures = Directory.Exists(figDir) ? Directory.GetFiles(figDir, "*.png").Select(p => Path.GetFileName(p)).Where(IsAllowedFigure).OrderBy(n => n).ToList() : new(); // 白名單圖檔
        _cache = data; // 寫入快取
        return data; // 回傳
    }

    /// <summary>圖檔名稱白名單：01–08 開頭、小寫英數底線、.png。</summary>
    public static bool IsAllowedFigure(string? name) => name is not null && FigurePattern().IsMatch(name); // 判斷

    /// <summary>取得白名單圖檔的完整路徑（不合法回傳 null）。</summary>
    public string? FigurePath(string name) // 圖檔路徑
    {
        if (!IsAllowedFigure(name)) return null; // 不在白名單
        var path = Path.Combine(_paths.Step6ReportDir, "Figures", name); // 組合路徑
        return File.Exists(path) ? path : null; // 存在才回傳
    }

    [GeneratedRegex("^0[1-8]_[a-z_]+\\.png$")] private static partial Regex FigurePattern(); // 圖檔名稱規則
}
