// =============================================================================
// SimulationController.cs
// 用途：條件模擬 /Simulation：固定基準與模型，調整價格、晚數或設備，顯示前後機率、差值與類別
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 條件模擬、7.10 房源條件模擬）
// 原則：同模型、同版本比較；可將情境結果存入歷史與 Simulation/scenarios.csv；不修改原始資料
// =============================================================================

using Airbnb_Web.Models; // CSV 資料列
using Airbnb_Web.Models.DTOs; // DTO
using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>條件模擬。</summary>
public class SimulationController : AppControllerBase // 繼承共用基底
{
    private readonly ListingCsvService _listings; // 房源
    private readonly HistoryCsvService _history; // 歷史

    /// <summary>注入相依服務。</summary>
    public SimulationController(PredictionApiClient api, ListingCsvService listings, HistoryCsvService history) : base(api) // 建構子
    {
        _listings = listings; // 保存房源
        _history = history; // 保存歷史
    }

    /// <summary>模擬頁（可由 listingKey 帶入基準房源）。</summary>
    [HttpGet] // GET
    public async Task<IActionResult> Index(string? listingKey, string? experimentId, CancellationToken ct) // GET /Simulation
    {
        var vm = new SimulationViewModel { ExperimentId = experimentId }; // 檢視模型
        var listing = await _listings.FindAsync(listingKey, ct); // 查找房源
        if (listing is not null) // 找到房源
        {
            vm.ListingKey = listing.ListingKey; // 房源鍵
            vm.Baseline = ListingFormModel.FromDto(listing.ToDto()); // 帶入基準
            vm.ScenarioA.Price = Math.Round(listing.Price * 0.85, 0); // 情境 A 預設降價 15%
        }
        await FillModelsAsync(vm, ct); // 模型選單
        return View(vm); // 回傳 View
    }

    /// <summary>執行模擬並保存紀錄。</summary>
    [HttpPost] // POST
    [ValidateAntiForgeryToken] // 防 CSRF
    public async Task<IActionResult> Index(SimulationViewModel vm, CancellationToken ct) // POST /Simulation
    {
        await FillModelsAsync(vm, ct); // 模型選單
        if (!ModelState.IsValid) return View(vm); // 表單驗證失敗
        var scenarios = new[] { vm.ScenarioA, vm.ScenarioB } // 兩個情境
            .Where(s => s.ToChanges().Count > 0) // 只送出有調整的情境
            .Select(s => new ScenarioDto { Name = string.IsNullOrWhiteSpace(s.Name) ? "情境" : s.Name, Changes = s.ToChanges() }) // 轉 DTO
            .ToList(); // 轉清單
        if (scenarios.Count == 0) // 沒有任何調整
        {
            ModelState.AddModelError(string.Empty, "請至少在一個情境中調整一個欄位"); // 錯誤
            return View(vm); // 保留表單
        }
        var baseline = vm.Baseline.ToDto(); // 基準 DTO
        try // 呼叫 API
        {
            vm.Result = await Api.SimulateAsync(new SimulateRequestDto { ExperimentId = vm.ExperimentId, RunId = vm.RunId, Baseline = baseline, Scenarios = scenarios }, ct); // 模擬
        }
        catch (PredictionApiException ex) // API 錯誤
        {
            ModelState.AddApiErrors(ex, "Baseline"); // 對應欄位錯誤
            return View(vm); // 保留表單
        }
        vm.SimulationId = HistoryCsvService.NewId(); // 模擬 ID
        var source = await _listings.FindAsync(vm.ListingKey, ct); // 來源房源
        var baseSnap = HistoryCsvService.CreateSnapshot(baseline, source); // 基準快照
        var snaps = new List<SnapshotRecord> { baseSnap }; // 快照清單
        var records = new List<ScenarioRecord>(); // 模擬紀錄
        var histories = new List<HistoryRecord>(); // 歷史
        foreach (var sc in vm.Result.Scenarios) // 逐一情境
        {
            var dto = baseline.Clone(); // 複製基準
            ApplyChanges(dto, sc.Changes); // 套用變更
            var snap = HistoryCsvService.CreateSnapshot(dto, source); // 情境快照
            snaps.Add(snap); // 加入快照
            records.Add(new ScenarioRecord // 模擬紀錄
            {
                SimulationId = vm.SimulationId, ScenarioName = sc.Name, BaselineSnapshotId = baseSnap.SnapshotId, ScenarioSnapshotId = snap.SnapshotId, // 識別
                ExperimentId = vm.Result.ExperimentId, RunId = vm.Result.RunId, ChangedFields = string.Join(';', sc.ChangedFields), // 模型與變更
                BaseProbLow = vm.Result.Baseline.ProbLow, NewProbLow = sc.ProbLow, DeltaPp = sc.DeltaProbLowPp, CrossesThreshold = sc.CrossesThreshold, // 結果
                CreatedAt = HistoryCsvService.Now(), // 時間
            }); // 結束紀錄
            if (vm.SaveToHistory) // 存入歷史
            {
                histories.Add(HistoryCsvService.CreateHistory(ToResponse(vm.Result, sc.ProbLow, sc.ProbHigh, sc.PredictedRatingLabel, sc.PredictedClass, sc.Warnings), snap, "simulation", vm.SimulationId, records.Count)); // 情境歷史
            }
        }
        if (vm.SaveToHistory) // 基準也存入歷史
        {
            var b = vm.Result.Baseline; // 基準結果
            histories.Insert(0, HistoryCsvService.CreateHistory(ToResponse(vm.Result, b.ProbLow, b.ProbHigh, b.PredictedRatingLabel, b.PredictedClass, b.Warnings), baseSnap, "simulation", vm.SimulationId, 0)); // 基準歷史
        }
        await _history.AddAsync(snaps, histories, ct); // 寫入快照與歷史
        await _history.AddScenariosAsync(records, ct); // 寫入 scenarios.csv
        return View(vm); // 顯示結果
    }

    /// <summary>把 API 回傳的實際變更套用到 DTO（只處理開放調整的欄位）。</summary>
    private static void ApplyChanges(ListingDto d, Dictionary<string, object?> changes) // 套用變更
    {
        foreach (var (key, value) in changes) // 逐一變更
        {
            var text = value?.ToString(); // 轉字串（JsonElement 也可轉）
            switch (key) // 依欄位
            {
                case "price": d.Price = double.Parse(text!, System.Globalization.CultureInfo.InvariantCulture); break; // 價格
                case "minimum_nights": d.MinimumNights = int.Parse(text!, System.Globalization.CultureInfo.InvariantCulture); break; // 晚數
                case "room_type": d.RoomType = text ?? ""; break; // 房型
                case "bedrooms": d.Bedrooms = text is null ? null : int.Parse(text, System.Globalization.CultureInfo.InvariantCulture); break; // 臥室
                case "beds": d.Beds = text is null ? null : int.Parse(text, System.Globalization.CultureInfo.InvariantCulture); break; // 床
                case "baths": d.Baths = text is null ? null : double.Parse(text, System.Globalization.CultureInfo.InvariantCulture); break; // 浴室
            }
        }
    }

    /// <summary>以模擬結果組成歷史用的推論回應。</summary>
    private static PredictResponseDto ToResponse(SimulateResponseDto r, double pLow, double pHigh, int label, string cls, List<WarningDto> warnings) => new() // 建立回應
    {
        RequestId = r.RequestId, ExperimentId = r.ExperimentId, RunId = r.RunId, Calibration = r.Calibration, ThresholdLow = r.ThresholdLow, // 版本
        ProbLow = pLow, ProbHigh = pHigh, PredictedRatingLabel = label, PredictedClass = cls, SchemaHash = r.SchemaHash, Warnings = warnings, // 結果
    }; // 結束建立
}
