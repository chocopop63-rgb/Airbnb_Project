// =============================================================================
// MapDataService.cs
// 用途：房源分布地圖資料：工作副本（20,758 筆）依 id 連接預測結果，提供篩選後的點位
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 房源分布地圖、QC7-06）
// 原則：合法座標才顯示；實際評分與預測分開圖層；選預設模型時使用 Step 6 predict_results.csv，
//       選其他模型必須重新推論（結果快取於 App_Data），不沿用預設模型結果
// =============================================================================

using System.Collections.Concurrent; // ConcurrentDictionary
using System.Globalization; // CultureInfo
using Airbnb_Web.Models; // CSV 資料列
using Airbnb_Web.Models.DTOs; // DTO
using Microsoft.Extensions.Options; // IOptions

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>地圖篩選條件。</summary>
public sealed class MapFilter // 篩選
{
    public string? NeighbourhoodGroup { get; set; } // 行政區
    public string? RoomType { get; set; } // 房型
    public double? PriceMin { get; set; } // 最低價格
    public double? PriceMax { get; set; } // 最高價格
    public string Layer { get; set; } = "all"; // 圖層：all / actual / predicted / unpredicted
    public string? ClassFilter { get; set; } // 類別：low / high
    public string? ExperimentId { get; set; } // 模型
}

/// <summary>地圖點位（欄名縮短以減少傳輸量）。</summary>
public sealed class MapPointDto // 單一點位
{
    public string K { get; set; } = ""; // listing_key
    public double Lat { get; set; } // 緯度
    public double Lon { get; set; } // 經度
    public string G { get; set; } = ""; // 行政區
    public string N { get; set; } = ""; // 社區
    public string Rt { get; set; } = ""; // 房型
    public double P { get; set; } // 價格
    public string A { get; set; } = ""; // 實際類別：high / low / none（未評分）
    public double? R { get; set; } // 實際評分
    public double? Pl { get; set; } // 預測低分機率（未評分房源）
    public string? Pc { get; set; } // 預測類別
}

/// <summary>地圖資料回應。</summary>
public sealed class MapDataDto // 回應
{
    public string ExperimentId { get; set; } = ""; // 使用模型
    public string PredictionSource { get; set; } = ""; // 預測來源說明
    public int Total { get; set; } // 篩選後筆數
    public int Rated { get; set; } // 有實際評分筆數
    public int Predicted { get; set; } // 有預測筆數
    public int Unpredicted { get; set; } // 未評分且無預測筆數
    public List<MapPointDto> Points { get; set; } = new(); // 點位
}

/// <summary>地圖資料服務（Scoped；模型預測快取為靜態共用）。</summary>
public sealed class MapDataService // 地圖
{
    private const double RatingThreshold = 4.49; // rating > 4.49 為高分
    private static readonly ConcurrentDictionary<string, Dictionary<long, (double ProbLow, int Label)>> PredictionCache = new(); // 各模型預測快取
    private static readonly SemaphoreSlim InferenceGate = new(1, 1); // 同時只允許一個重新推論任務
    private readonly ListingCsvService _listings; // 房源
    private readonly PredictionApiClient _api; // 推論 API
    private readonly CsvStore _store; // CSV
    private readonly AppPaths _paths; // 路徑
    private readonly LimitOptions _limits; // 限制

    /// <summary>注入相依服務。</summary>
    public MapDataService(ListingCsvService listings, PredictionApiClient api, CsvStore store, AppPaths paths, IOptions<LimitOptions> limits) // 建構子
    {
        _listings = listings; // 保存房源
        _api = api; // 保存 API
        _store = store; // 保存 CSV
        _paths = paths; // 保存路徑
        _limits = limits.Value; // 保存限制
    }

    /// <summary>依實際評分判斷類別。</summary>
    public static string ActualClass(double? rating) => rating is null ? "none" : rating > RatingThreshold ? "high" : "low"; // 回傳類別

    /// <summary>座標是否合法（有限值且在經緯度範圍內）。</summary>
    public static bool ValidCoordinate(double lat, double lon) => double.IsFinite(lat) && double.IsFinite(lon) && lat is >= -90 and <= 90 && lon is >= -180 and <= 180; // 判斷

    /// <summary>取得篩選後點位。</summary>
    public async Task<MapDataDto> GetAsync(MapFilter f, string defaultExperiment, CancellationToken ct = default) // 地圖資料
    {
        var experiment = string.IsNullOrWhiteSpace(f.ExperimentId) ? defaultExperiment : AppPaths.RequireExperiment(f.ExperimentId); // 使用模型
        var preds = await GetPredictionsAsync(experiment, defaultExperiment, ct); // 預測對照
        var listings = await _listings.GetAllAsync(ct); // 全部房源
        var points = new List<MapPointDto>(); // 結果
        foreach (var l in listings) // 逐一房源
        {
            if (!ValidCoordinate(l.Latitude, l.Longitude)) continue; // 非法座標不顯示
            if (!string.IsNullOrEmpty(f.NeighbourhoodGroup) && l.NeighbourhoodGroup != f.NeighbourhoodGroup) continue; // 行政區
            if (!string.IsNullOrEmpty(f.RoomType) && l.RoomType != f.RoomType) continue; // 房型
            if (f.PriceMin is { } min && l.Price < min) continue; // 最低價格
            if (f.PriceMax is { } max && l.Price > max) continue; // 最高價格
            var actual = ActualClass(l.Rating); // 實際類別
            (double ProbLow, int Label)? pred = actual == "none" && l.Id is { } id && preds.TryGetValue(id, out var p) ? p : null; // 只對未評分房源顯示預測
            var predClass = pred is { } pv ? (pv.Label == 0 ? "low" : "high") : null; // 預測類別
            var layerOk = f.Layer switch // 圖層判斷
            {
                "actual" => actual != "none", // 只看實際評分
                "predicted" => pred is not null, // 只看預測
                "unpredicted" => actual == "none" && pred is null, // 未評分且未預測
                _ => true, // 全部
            }; // 結束判斷
            if (!layerOk) continue; // 不符圖層
            if (!string.IsNullOrEmpty(f.ClassFilter) && (actual != "none" ? actual : predClass) != f.ClassFilter) continue; // 類別篩選（實際優先，否則預測）
            points.Add(new MapPointDto // 加入點位
            {
                K = l.ListingKey, Lat = l.Latitude, Lon = l.Longitude, G = l.NeighbourhoodGroup, N = l.Neighbourhood, // 位置與地區
                Rt = l.RoomType, P = l.Price, A = actual, R = l.Rating, Pl = pred?.ProbLow, Pc = predClass, // 房型、價格、類別
            }); // 結束點位
        }
        return new MapDataDto // 回應
        {
            ExperimentId = experiment, // 模型
            PredictionSource = experiment == defaultExperiment ? $"Step 6 predict_results.csv（run {_paths.RunId}）" : $"以 {experiment} 重新推論（快取於 App_Data）", // 來源
            Total = points.Count, Rated = points.Count(p => p.A != "none"), Predicted = points.Count(p => p.Pl is not null), // 筆數
            Unpredicted = points.Count(p => p.A == "none" && p.Pl is null), Points = points, // 未預測與點位
        }; // 結束回應
    }

    /// <summary>取得模型對未評分房源的預測（id → 機率、類別）。</summary>
    private async Task<Dictionary<long, (double ProbLow, int Label)>> GetPredictionsAsync(string experiment, string defaultExperiment, CancellationToken ct) // 預測對照
    {
        if (PredictionCache.TryGetValue(experiment, out var cached)) return cached; // 記憶體快取
        Dictionary<long, (double, int)> map; // 結果
        if (experiment == defaultExperiment) // 預設模型：讀取 Step 6 既有結果
        {
            var rows = await _store.ReadAllAsync<Step6PredictionRecord>(_paths.Step6Predictions, ct); // 讀檔
            map = rows.ToDictionary(r => r.Id, r => (r.ProbLow, r.PredictedRatingLabel)); // 轉對照
        }
        else if (File.Exists(_paths.MapCacheFile(experiment))) // 其他模型且已有快取檔
        {
            var rows = await _store.ReadAllAsync<BatchResultRecord>(_paths.MapCacheFile(experiment), ct); // 讀快取檔
            map = rows.Where(r => r.Id is not null).ToDictionary(r => r.Id!.Value, r => (r.ProbLow, r.PredictedRatingLabel)); // 轉對照
        }
        else // 其他模型：重新推論
        {
            map = await InferAsync(experiment, ct); // 重新推論
        }
        PredictionCache[experiment] = map; // 寫入快取
        return map; // 回傳
    }

    /// <summary>以指定模型對全部未評分房源重新推論，並保存快取檔。</summary>
    private async Task<Dictionary<long, (double, int)>> InferAsync(string experiment, CancellationToken ct) // 重新推論
    {
        await InferenceGate.WaitAsync(ct); // 避免同時多個重算
        try // 確保釋放
        {
            if (File.Exists(_paths.MapCacheFile(experiment))) // 等待期間他人已完成
            {
                var done = await _store.ReadAllAsync<BatchResultRecord>(_paths.MapCacheFile(experiment), ct); // 讀快取
                return done.Where(r => r.Id is not null).ToDictionary(r => r.Id!.Value, r => (r.ProbLow, r.PredictedRatingLabel)); // 回傳
            }
            var targets = (await _listings.GetAllAsync(ct)).Where(l => l.Rating is null && l.Id is not null).ToList(); // 未評分房源
            var results = new List<BatchResultRecord>(); // 結果
            foreach (var chunk in targets.Chunk(_limits.ApiBatchSize)) // 每 500 列一批
            {
                var req = new BatchRequestDto // 請求
                {
                    ExperimentId = experiment, RunId = _paths.RunId, JobId = $"map_{experiment}", // 模型與版本
                    Rows = chunk.Select((l, i) => new BatchRowDto { RowNumber = i, Id = l.Id, HostId = l.HostId, Listing = ToDictionary(l.ToDto()) }).ToList(), // 列
                }; // 結束請求
                var resp = await _api.PredictBatchAsync(req, ct); // 呼叫 API
                results.AddRange(resp.Results.Select(r => new BatchResultRecord // 轉為結果列
                {
                    RowNumber = r.RowNumber, Id = r.Id, HostId = r.HostId, ExperimentId = r.ExperimentId, RunId = r.RunId, // 識別
                    Calibration = r.Calibration, ThresholdLow = r.ThresholdLow, ProbLow = r.ProbLow, ProbHigh = r.ProbHigh, // 機率
                    PredictedRatingLabel = r.PredictedRatingLabel, PredictedClass = r.PredictedClass, // 類別
                    WarningCodes = string.Join(';', r.Warnings.Select(w => w.Code).Distinct()), // 警示
                })); // 結束轉換
            }
            await _store.WriteAllAsync(_paths.MapCacheFile(experiment), results, ct: ct); // 保存快取檔
            return results.Where(r => r.Id is not null).ToDictionary(r => r.Id!.Value, r => (r.ProbLow, r.PredictedRatingLabel)); // 回傳
        }
        finally // 釋放
        {
            InferenceGate.Release(); // 釋放鎖
        }
    }

    /// <summary>ListingDto → API 批次用的 snake_case 字典。</summary>
    internal static Dictionary<string, object?> ToDictionary(ListingDto d) => new() // 建立字典
    {
        ["latitude"] = d.Latitude, ["longitude"] = d.Longitude, ["price"] = d.Price, ["baths"] = d.Baths, // 位置、價格、浴室
        ["minimum_nights"] = d.MinimumNights, ["calculated_host_listings_count"] = d.CalculatedHostListingsCount, // 晚數、房東房源數
        ["availability_365"] = d.Availability365, ["bedrooms"] = d.Bedrooms, ["beds"] = d.Beds, // 可訂、臥室、床
        ["neighbourhood_group"] = d.NeighbourhoodGroup, ["neighbourhood"] = d.Neighbourhood, // 地區
        ["room_type"] = d.RoomType, ["license"] = d.License, ["is_Studio"] = d.IsStudio, // 房型、許可、Studio
    }; // 結束字典
}
