// =============================================================================
// HistoryCsvService.cs
// 用途：推論歷史（prediction_history.csv）、輸入快照（input_snapshots.csv）、模擬紀錄（scenarios.csv）與受控匯出
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 CSV 類型、QC7-05）
// 原則：歷史推論不覆蓋，重新預測產生新 prediction_id；以 request_id + row_number 防重；
//       匯出檔防公式注入、檔名由伺服器產生（防路徑穿越）
// =============================================================================

using System.Globalization; // CultureInfo
using Airbnb_Web.Models; // CSV 資料列
using Airbnb_Web.Models.DTOs; // DTO

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>歷史查詢條件。</summary>
public sealed class HistoryFilter // 篩選條件
{
    public DateTime? From { get; set; } // 起日
    public DateTime? To { get; set; } // 迄日
    public string? ExperimentId { get; set; } // 模型
    public string? ListingKey { get; set; } // 房源
    public string? Source { get; set; } // 來源類型
    public int? PredictedLabel { get; set; } // 預測類別
}

/// <summary>匯出列：歷史 + 14 欄快照。</summary>
public sealed class HistoryExportRecord : ListingFieldsRecord // 匯出結構
{
    [CsvHelper.Configuration.Attributes.Name("prediction_id")] public string PredictionId { get; set; } = ""; // 歷史 ID
    [CsvHelper.Configuration.Attributes.Name("created_at")] public string CreatedAt { get; set; } = ""; // 時間
    [CsvHelper.Configuration.Attributes.Name("source")] public string Source { get; set; } = ""; // 來源
    [CsvHelper.Configuration.Attributes.Name("listing_key")] public string ListingKey { get; set; } = ""; // 房源鍵
    [CsvHelper.Configuration.Attributes.Name("experiment_id")] public string ExperimentId { get; set; } = ""; // 模型
    [CsvHelper.Configuration.Attributes.Name("run_id")] public string RunId { get; set; } = ""; // 版本
    [CsvHelper.Configuration.Attributes.Name("calibration")] public string Calibration { get; set; } = ""; // 校準
    [CsvHelper.Configuration.Attributes.Name("threshold_low")] public double ThresholdLow { get; set; } // 閾值
    [CsvHelper.Configuration.Attributes.Name("prob_low")] public double ProbLow { get; set; } // 低分機率
    [CsvHelper.Configuration.Attributes.Name("prob_high")] public double ProbHigh { get; set; } // 高分機率
    [CsvHelper.Configuration.Attributes.Name("predicted_rating_label")] public int PredictedRatingLabel { get; set; } // 類別
    [CsvHelper.Configuration.Attributes.Name("warning_codes")] public string WarningCodes { get; set; } = ""; // 警示
}

/// <summary>歷史與快照服務（Singleton）。</summary>
public sealed class HistoryCsvService // 歷史 CSV
{
    private readonly CsvStore _store; // CSV 儲存
    private readonly AppPaths _paths; // 路徑

    /// <summary>注入相依服務。</summary>
    public HistoryCsvService(CsvStore store, AppPaths paths) // 建構子
    {
        _store = store; // 保存儲存
        _paths = paths; // 保存路徑
    }

    /// <summary>目前時間（ISO 8601）。</summary>
    public static string Now() => DateTimeOffset.Now.ToString("o", CultureInfo.InvariantCulture); // 回傳字串

    /// <summary>新 ID（32 位十六進位）。</summary>
    public static string NewId() => Guid.NewGuid().ToString("N"); // 回傳字串

    /// <summary>建立輸入快照（尚未寫檔）。</summary>
    public static SnapshotRecord CreateSnapshot(ListingDto listing, ListingRecord? source) // 建立快照
    {
        var s = new SnapshotRecord // 快照
        {
            SnapshotId = NewId(), // 快照 ID
            ListingKey = source?.ListingKey ?? "", // 房源鍵（新房源為空）
            Revision = source?.Revision ?? 0, // 修訂版本
            SourceVersion = source?.SourceVersion ?? "form", // 來源版本
            CreatedAt = Now(), // 時間
        }; // 結束快照
        s.CopyFrom(listing); // 複製 14 欄
        return s; // 回傳
    }

    /// <summary>由推論結果建立歷史列（尚未寫檔）。</summary>
    public static HistoryRecord CreateHistory(PredictResponseDto r, SnapshotRecord snap, string source, string jobId = "", int rowNumber = 0) // 建立歷史
        => new() // 新物件
        {
            PredictionId = NewId(), // 歷史 ID
            RequestId = r.RequestId, // 請求 ID
            JobId = jobId, // 批次任務
            RowNumber = rowNumber, // 列序
            ListingKey = snap.ListingKey, // 房源鍵
            SnapshotId = snap.SnapshotId, // 快照 ID
            CreatedAt = Now(), // 時間
            Source = source, // 來源
            ExperimentId = r.ExperimentId, // 模型
            RunId = r.RunId, // 版本
            SchemaHash = r.SchemaHash, // schema 指紋
            ProbLow = r.ProbLow, // 低分機率
            ProbHigh = r.ProbHigh, // 高分機率
            PredictedRatingLabel = r.PredictedRatingLabel, // 類別
            ThresholdLow = r.ThresholdLow, // 閾值
            Calibration = r.Calibration, // 校準
            Status = "success", // 狀態
            WarningCodes = string.Join(';', r.Warnings.Select(w => w.Code).Distinct()), // 警示代碼
        }; // 結束歷史

    /// <summary>寫入快照與歷史（快照依 snapshot_id、歷史依 request_id + row_number 防重）；回傳新增歷史筆數。</summary>
    public async Task<int> AddAsync(IReadOnlyList<SnapshotRecord> snapshots, IReadOnlyList<HistoryRecord> histories, CancellationToken ct = default) // 寫入
    {
        await _store.AppendAsync(_paths.SnapshotFile, snapshots, s => s.SnapshotId, ct); // 先寫快照（歷史引用快照）
        return await _store.AppendAsync(_paths.HistoryFile, histories, h => $"{h.RequestId}#{h.RowNumber}", ct); // 再寫歷史
    }

    /// <summary>寫入模擬紀錄（依 simulation_id + 情境名稱防重）。</summary>
    public Task<int> AddScenariosAsync(IReadOnlyList<ScenarioRecord> records, CancellationToken ct = default) // 寫入模擬
        => _store.AppendAsync(_paths.ScenarioFile, records, r => $"{r.SimulationId}#{r.ScenarioName}", ct); // 附加

    /// <summary>依條件查詢歷史（新到舊）。</summary>
    public async Task<List<HistoryRecord>> QueryAsync(HistoryFilter f, CancellationToken ct = default) // 查詢
    {
        var all = await _store.ReadAllAsync<HistoryRecord>(_paths.HistoryFile, ct); // 讀取全部
        IEnumerable<HistoryRecord> q = all; // 查詢序列
        if (f.From is { } from) q = q.Where(h => DateTimeOffset.Parse(h.CreatedAt, CultureInfo.InvariantCulture).Date >= from.Date); // 起日
        if (f.To is { } to) q = q.Where(h => DateTimeOffset.Parse(h.CreatedAt, CultureInfo.InvariantCulture).Date <= to.Date); // 迄日
        if (!string.IsNullOrWhiteSpace(f.ExperimentId)) q = q.Where(h => h.ExperimentId == f.ExperimentId); // 模型
        if (!string.IsNullOrWhiteSpace(f.ListingKey)) q = q.Where(h => h.ListingKey == f.ListingKey.Trim()); // 房源
        if (!string.IsNullOrWhiteSpace(f.Source)) q = q.Where(h => h.Source == f.Source); // 來源
        if (f.PredictedLabel is { } label) q = q.Where(h => h.PredictedRatingLabel == label); // 類別
        return q.OrderByDescending(h => h.CreatedAt, StringComparer.Ordinal).ToList(); // 依時間排序
    }

    /// <summary>取得單筆歷史與其快照。</summary>
    public async Task<(HistoryRecord History, SnapshotRecord Snapshot)?> GetAsync(string predictionId, CancellationToken ct = default) // 單筆
    {
        var h = (await _store.ReadAllAsync<HistoryRecord>(_paths.HistoryFile, ct)).FirstOrDefault(x => x.PredictionId == predictionId); // 找歷史
        if (h is null) return null; // 不存在
        var s = (await _store.ReadAllAsync<SnapshotRecord>(_paths.SnapshotFile, ct)).FirstOrDefault(x => x.SnapshotId == h.SnapshotId); // 找快照
        return s is null ? null : (h, s); // 回傳
    }

    /// <summary>匯出符合條件的歷史（含 14 欄輸入）到 Exports/{export_id}.csv；回傳 (export_id, 路徑)。</summary>
    public async Task<(string ExportId, string Path)> ExportAsync(HistoryFilter f, CancellationToken ct = default) // 匯出
    {
        var rows = await QueryAsync(f, ct); // 查詢
        var snaps = (await _store.ReadAllAsync<SnapshotRecord>(_paths.SnapshotFile, ct)).ToDictionary(s => s.SnapshotId); // 快照索引
        var export = rows.Where(h => snaps.ContainsKey(h.SnapshotId)).Select(h => // 組合匯出列
        {
            var e = new HistoryExportRecord // 匯出列
            {
                PredictionId = h.PredictionId, CreatedAt = h.CreatedAt, Source = h.Source, ListingKey = h.ListingKey, // 追溯欄位
                ExperimentId = h.ExperimentId, RunId = h.RunId, Calibration = h.Calibration, ThresholdLow = h.ThresholdLow, // 模型版本
                ProbLow = h.ProbLow, ProbHigh = h.ProbHigh, PredictedRatingLabel = h.PredictedRatingLabel, WarningCodes = h.WarningCodes, // 結果
            }; // 結束匯出列
            e.CopyFrom(snaps[h.SnapshotId].ToDto()); // 複製 14 欄輸入
            return e; // 回傳
        }).ToList(); // 轉清單
        var id = NewId(); // 匯出 ID
        var path = Path.Combine(_paths.ExportsDir, id + ".csv"); // 匯出路徑（伺服器產生檔名）
        await _store.WriteAllAsync(path, export, sanitize: true, ct: ct); // 寫檔（防公式注入）
        return (id, path); // 回傳
    }
}
