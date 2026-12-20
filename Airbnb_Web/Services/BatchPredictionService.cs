// =============================================================================
// BatchPredictionService.cs
// 用途：批次 CSV：上傳保存 → 解析預覽 → 以 job_id 分批呼叫 Python（每次 500 列）→ results / errors / 歷史快照
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.8 批次、7.9 Uploads / Predictions、QC7-04、QC7-05）
// 原則：限制檔案大小與總列數；逐列記錄有效性；逾時可重試；已完成的 job 再次執行直接回傳既有結果（避免重複寫入）
// =============================================================================

using System.Globalization; // CultureInfo
using System.Text.Json; // JsonSerializer
using Airbnb_Web.Models; // CSV 資料列與設定
using Airbnb_Web.Models.DTOs; // DTO
using CsvHelper; // CsvReader
using Microsoft.Extensions.Options; // IOptions

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>上傳檔中解析出的單列。</summary>
public sealed class BatchInputRow // 解析結果
{
    public int RowNumber { get; set; } // 原始列序（資料列由 0 起算）
    public long? Id { get; set; } // 房源 id
    public long? HostId { get; set; } // 房東 id
    public Dictionary<string, object?> Listing { get; set; } = new(); // 14 欄（可解析者轉為數字，否則保留字串交由 API 驗證）
}

/// <summary>上傳預覽。</summary>
public sealed class BatchPreview // 預覽資訊
{
    public string JobId { get; set; } = ""; // 任務 ID
    public string FileName { get; set; } = ""; // 原始檔名（只顯示）
    public int TotalRows { get; set; } // 總列數
    public List<string> MissingColumns { get; set; } = new(); // 缺少的必要欄位
    public List<string> ExtraColumns { get; set; } = new(); // 會被忽略的額外欄位
    public List<BatchInputRow> Rows { get; set; } = new(); // 預覽列
    public bool CanRun => MissingColumns.Count == 0 && TotalRows > 0; // 是否可執行
}

/// <summary>任務狀態（job.json）。</summary>
public sealed class BatchJobInfo // 任務紀錄
{
    public string JobId { get; set; } = ""; // 任務 ID
    public string Status { get; set; } = ""; // completed
    public string ExperimentId { get; set; } = ""; // 模型
    public string RunId { get; set; } = ""; // 版本
    public int TotalRows { get; set; } // 總列數
    public int SuccessRows { get; set; } // 成功列數
    public int ErrorRows { get; set; } // 失敗列數
    public string CreatedAt { get; set; } = ""; // 開始時間
    public string CompletedAt { get; set; } = ""; // 完成時間
}

/// <summary>批次預測服務（Scoped）。</summary>
public sealed class BatchPredictionService // 批次流程
{
    /// <summary>14 個必要欄位（與 Python INPUT_FEATURES 相同順序）。</summary>
    public static readonly string[] RequiredColumns = // 必要欄位
    {
        "latitude", "longitude", "price", "baths", "minimum_nights", "calculated_host_listings_count", // 數值 1–6
        "availability_365", "bedrooms", "beds", "neighbourhood_group", "neighbourhood", "room_type", // 數值 7–9、類別
        "license", "is_Studio", // 許可、Studio
    }; // 結束欄位
    private static readonly HashSet<string> NumericColumns = new(RequiredColumns.Take(9).Append("is_Studio")); // 需轉數字的欄位
    private static readonly HashSet<string> IdentityColumns = new() { "id", "host_id", "row_number" }; // 選填追溯欄位（rating 等其餘欄位一律列為額外欄位並忽略）

    private readonly PredictionApiClient _api; // 推論 API
    private readonly HistoryCsvService _history; // 歷史
    private readonly ListingCsvService _listings; // 房源
    private readonly CsvStore _store; // CSV 儲存
    private readonly AppPaths _paths; // 路徑
    private readonly LimitOptions _limits; // 限制
    private readonly PredictionApiOptions _apiOptions; // API 設定

    /// <summary>注入相依服務。</summary>
    public BatchPredictionService(PredictionApiClient api, HistoryCsvService history, ListingCsvService listings, CsvStore store,
                                  AppPaths paths, IOptions<LimitOptions> limits, IOptions<PredictionApiOptions> apiOptions) // 建構子
    {
        _api = api; // 保存 API
        _history = history; // 保存歷史
        _listings = listings; // 保存房源
        _store = store; // 保存儲存
        _paths = paths; // 保存路徑
        _limits = limits.Value; // 保存限制
        _apiOptions = apiOptions.Value; // 保存 API 設定
    }

    /// <summary>範本 CSV 內容（標題 + 一列範例）。</summary>
    public static string TemplateCsv() => // 範本
        "id,host_id," + string.Join(',', RequiredColumns) + "\r\n" + // 標題列
        ",,40.76068,-73.90926,120,1,30,1,365,1,2,Queens,Astoria,Private room,No License,0\r\n"; // 範例列（新房源 id 可空）

    /// <summary>保存上傳檔並產生預覽；檔案過大、列數過多或非 CSV 擲 InvalidDataException。</summary>
    public async Task<BatchPreview> SaveUploadAsync(IFormFile file, CancellationToken ct = default) // 上傳
    {
        if (file.Length == 0) throw new InvalidDataException("檔案是空的"); // 空檔
        if (file.Length > _limits.MaxUploadBytes) throw new InvalidDataException($"檔案超過 {_limits.MaxUploadBytes / 1024 / 1024} MB 上限"); // 過大
        if (!string.Equals(Path.GetExtension(file.FileName), ".csv", StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("只接受 .csv 檔"); // 副檔名
        var jobId = HistoryCsvService.NewId(); // 任務 ID（伺服器產生，防路徑穿越）
        var dir = _paths.UploadDir(jobId); // 上傳資料夾
        Directory.CreateDirectory(dir); // 建立資料夾
        var path = Path.Combine(dir, "input.csv"); // 固定檔名（不使用使用者檔名）
        await using (var fs = File.Create(path)) await file.CopyToAsync(fs, ct); // 寫入原始上傳
        var (rows, missing, extra) = Parse(path); // 解析
        if (rows.Count > _limits.MaxBatchRows) throw new InvalidDataException($"資料列超過 {_limits.MaxBatchRows} 列上限"); // 列數過多
        return new BatchPreview // 預覽
        {
            JobId = jobId, FileName = Path.GetFileName(file.FileName), TotalRows = rows.Count, // 基本資訊
            MissingColumns = missing, ExtraColumns = extra, Rows = rows.Take(_limits.PreviewRows).ToList(), // 欄位與預覽列
        }; // 結束預覽
    }

    /// <summary>解析 CSV：回傳 (資料列, 缺少欄位, 額外欄位)。</summary>
    internal static (List<BatchInputRow> Rows, List<string> Missing, List<string> Extra) Parse(string path) // 解析
    {
        using var reader = new StreamReader(path, detectEncodingFromByteOrderMarks: true); // 開檔（自動處理 BOM）
        using var csv = new CsvReader(reader, CsvStore.Config); // CSV 讀取器
        if (!csv.Read() || !csv.ReadHeader()) return (new(), RequiredColumns.ToList(), new()); // 沒有標題列
        var headers = csv.HeaderRecord!.Select(h => h.Trim()).ToArray(); // 標題
        var missing = RequiredColumns.Where(c => !headers.Contains(c)).ToList(); // 缺少的必要欄位
        var extra = headers.Where(h => !RequiredColumns.Contains(h) && !IdentityColumns.Contains(h)).ToList(); // 額外欄位（含 rating 等，一律忽略）
        var rows = new List<BatchInputRow>(); // 結果
        var index = 0; // 資料列序
        while (csv.Read()) // 逐列讀取
        {
            var row = new BatchInputRow { RowNumber = index }; // 預設列序
            if (headers.Contains("row_number") && int.TryParse(csv.GetField("row_number"), NumberStyles.Integer, CultureInfo.InvariantCulture, out var rn)) row.RowNumber = rn; // 使用檔案提供的列序
            if (headers.Contains("id") && long.TryParse(csv.GetField("id"), NumberStyles.Integer, CultureInfo.InvariantCulture, out var id)) row.Id = id; // 房源 id
            if (headers.Contains("host_id") && long.TryParse(csv.GetField("host_id"), NumberStyles.Integer, CultureInfo.InvariantCulture, out var hid)) row.HostId = hid; // 房東 id
            foreach (var col in RequiredColumns.Where(headers.Contains)) // 逐一必要欄位
            {
                row.Listing[col] = ConvertCell(col, csv.GetField(col)); // 轉換儲存格
            }
            rows.Add(row); // 加入
            index++; // 下一列
        }
        return (rows, missing, extra); // 回傳（rating、rating_label 等額外欄位不會送入模型）
    }

    /// <summary>儲存格轉換：空字串 → null；數值欄可解析 → 數字（InvariantCulture）；否則保留原字串交由 API 回報。</summary>
    internal static object? ConvertCell(string column, string? raw) // 轉換
    {
        var text = raw?.Trim(); // 去除空白
        if (string.IsNullOrEmpty(text)) return null; // 空值
        if (!NumericColumns.Contains(column)) return text; // 類別欄保留字串
        if (long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var l)) return l; // 整數
        if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var d)) return d; // 小數
        return text; // 無法解析（例如 $120）→ 保留字串，API 回 VALIDATION_ERROR
    }

    /// <summary>讀取任務狀態（不存在回傳 null）。</summary>
    public BatchJobInfo? GetJob(string jobId) // 任務狀態
    {
        var path = Path.Combine(_paths.PredictionDir(jobId), "job.json"); // 狀態檔
        return File.Exists(path) ? JsonSerializer.Deserialize<BatchJobInfo>(File.ReadAllText(path)) : null; // 讀取
    }

    /// <summary>執行批次：已完成直接回傳；否則分批呼叫 API、寫出 results / errors / 歷史。</summary>
    public async Task<BatchJobInfo> RunAsync(string jobId, string? experimentId, CancellationToken ct = default) // 執行
    {
        var existing = GetJob(jobId); // 既有狀態
        if (existing is { Status: "completed" }) return existing; // 已完成 → 避免重複寫入
        var input = Path.Combine(_paths.UploadDir(jobId), "input.csv"); // 上傳檔
        if (!File.Exists(input)) throw new FileNotFoundException("找不到上傳檔，請重新上傳"); // 不存在
        var (rows, missing, _) = Parse(input); // 解析
        if (missing.Count > 0) throw new InvalidDataException($"缺少欄位：{string.Join(", ", missing)}"); // 缺欄
        var started = HistoryCsvService.Now(); // 開始時間
        var results = new List<BatchResultDto>(); // 成功列
        var errors = new List<BatchErrorDto>(); // 錯誤列
        string? usedExperiment = null; // 實際使用模型
        string runId = _paths.RunId; // 版本
        foreach (var chunk in rows.Chunk(_limits.ApiBatchSize)) // 每 500 列一批
        {
            var req = new BatchRequestDto // 批次請求
            {
                ExperimentId = experimentId, RunId = _paths.RunId, JobId = jobId, // 模型、版本、任務
                Rows = chunk.Select(r => new BatchRowDto { RowNumber = r.RowNumber, Id = r.Id, HostId = r.HostId, Listing = r.Listing }).ToList(), // 列
            }; // 結束請求
            var resp = await CallWithRetryAsync(req, ct); // 呼叫（含重試）
            usedExperiment = resp.ExperimentId; // 記錄模型
            runId = resp.RunId; // 記錄版本
            results.AddRange(resp.Results); // 收集成功列
            errors.AddRange(resp.Errors); // 收集錯誤列
        }
        var snapshots = new List<SnapshotRecord>(); // 快照
        var histories = new List<HistoryRecord>(); // 歷史
        var resultRecords = new List<BatchResultRecord>(); // results.csv
        var byRow = rows.GroupBy(x => x.RowNumber).ToDictionary(g => g.Key, g => g.First()); // 依列序索引（重複列序以第一列為準，與 API 一致）
        foreach (var r in results) // 逐一成功列
        {
            var source = r.Id is { } id ? await _listings.FindAsync(id.ToString(CultureInfo.InvariantCulture), ct) : null; // 對應房源（若存在）
            var listing = ToListing(byRow[r.RowNumber].Listing); // 原始輸入
            var snap = HistoryCsvService.CreateSnapshot(listing, source); // 快照
            snap.SourceVersion = $"upload:{jobId}"; // 來源版本為上傳任務
            r.RequestId = jobId; // 以 job_id 作為 request_id（重試時 request_id + row_number 防重）
            var hist = HistoryCsvService.CreateHistory(r, snap, "batch", jobId, r.RowNumber); // 歷史
            snapshots.Add(snap); // 加入快照
            histories.Add(hist); // 加入歷史
            resultRecords.Add(new BatchResultRecord // 結果列
            {
                RowNumber = r.RowNumber, Id = r.Id, HostId = r.HostId, PredictionId = hist.PredictionId, // 追溯
                ExperimentId = r.ExperimentId, RunId = r.RunId, Calibration = r.Calibration, ThresholdLow = r.ThresholdLow, // 版本
                ProbLow = r.ProbLow, ProbHigh = r.ProbHigh, PredictedRatingLabel = r.PredictedRatingLabel, // 機率與類別
                PredictedClass = r.PredictedClass, WarningCodes = hist.WarningCodes, // 類別名稱與警示
            }); // 結束結果列
        }
        var dir = _paths.PredictionDir(jobId); // 結果資料夾
        await _store.WriteAllAsync(Path.Combine(dir, "results.csv"), resultRecords, sanitize: true, ct: ct); // 寫 results.csv
        await _store.WriteAllAsync(Path.Combine(dir, "errors.csv"), errors.Select(e => new BatchErrorRecord // 寫 errors.csv
        {
            RowNumber = e.RowNumber, Id = e.Id, HostId = e.HostId, ErrorCode = e.ErrorCode, Field = e.Field ?? "", Message = e.Message, // 失敗原因
        }), sanitize: true, ct: ct); // 結束寫入
        await _history.AddAsync(snapshots, histories, ct); // 寫入歷史（防重）
        var job = new BatchJobInfo // 任務狀態
        {
            JobId = jobId, Status = "completed", ExperimentId = usedExperiment ?? experimentId ?? "", RunId = runId, // 識別
            TotalRows = rows.Count, SuccessRows = results.Count, ErrorRows = errors.Select(e => e.RowNumber).Distinct().Count(), // 筆數
            CreatedAt = started, CompletedAt = HistoryCsvService.Now(), // 時間
        }; // 結束狀態
        await File.WriteAllTextAsync(Path.Combine(dir, "job.json"), JsonSerializer.Serialize(job, new JsonSerializerOptions { WriteIndented = true }), ct); // 最後寫入完成狀態
        return job; // 回傳
    }

    /// <summary>呼叫批次 API；連線失敗或逾時時依設定重試。</summary>
    private async Task<BatchResponseDto> CallWithRetryAsync(BatchRequestDto req, CancellationToken ct) // 重試
    {
        for (var attempt = 0; ; attempt++) // 重試迴圈
        {
            try // 呼叫
            {
                return await _api.PredictBatchAsync(req, ct); // 成功回傳
            }
            catch (PredictionApiException ex) when (ex.StatusCode is 503 or 504 && attempt < _apiOptions.RetryCount) // 可重試錯誤
            {
                await Task.Delay(TimeSpan.FromSeconds(1 + attempt), ct); // 等待後重試
            }
        }
    }

    /// <summary>已驗證的原始字典 → ListingDto（成功列皆已通過 API 驗證）。</summary>
    internal static ListingDto ToListing(IReadOnlyDictionary<string, object?> d) // 轉換
    {
        double? Num(string k) => d.TryGetValue(k, out var v) && v is not null ? Convert.ToDouble(v, CultureInfo.InvariantCulture) : null; // 取數值
        string Str(string k) => d.TryGetValue(k, out var v) ? Convert.ToString(v, CultureInfo.InvariantCulture) ?? "" : ""; // 取字串
        return new ListingDto // 建立 DTO
        {
            Latitude = Num("latitude") ?? 0, Longitude = Num("longitude") ?? 0, Price = Num("price") ?? 0, Baths = Num("baths"), // 位置、價格、浴室
            MinimumNights = (int)(Num("minimum_nights") ?? 0), CalculatedHostListingsCount = (int)(Num("calculated_host_listings_count") ?? 0), // 晚數、房東房源數
            Availability365 = (int)(Num("availability_365") ?? 0), Bedrooms = (int?)Num("bedrooms"), Beds = (int?)Num("beds"), // 可訂、臥室、床
            NeighbourhoodGroup = Str("neighbourhood_group"), Neighbourhood = Str("neighbourhood"), RoomType = Str("room_type"), // 地區、房型
            License = Str("license"), IsStudio = (int)(Num("is_Studio") ?? 0), // 許可、Studio
        }; // 結束 DTO
    }
}
