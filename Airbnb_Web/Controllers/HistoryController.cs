// =============================================================================
// HistoryController.cs
// 用途：歷史 /History：依日期、模型、房源、類型篩選；檢視輸入、結果、版本；匯出 CSV；建立修訂版本
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 歷史、7.9 CSV 讀寫與編輯規則）
// 原則：歷史不覆蓋；修訂時更新 working copy（revision + 1）並以新 prediction_id 重新預測
// =============================================================================

using Airbnb_Web.Models; // 設定
using Airbnb_Web.Models.DTOs; // DTO
using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC
using Microsoft.Extensions.Options; // IOptions

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>推論歷史。</summary>
public class HistoryController : AppControllerBase // 繼承共用基底
{
    private readonly HistoryCsvService _history; // 歷史
    private readonly ListingCsvService _listings; // 房源
    private readonly LimitOptions _limits; // 限制

    /// <summary>注入相依服務。</summary>
    public HistoryController(PredictionApiClient api, HistoryCsvService history, ListingCsvService listings, IOptions<LimitOptions> limits) : base(api) // 建構子
    {
        _history = history; // 保存歷史
        _listings = listings; // 保存房源
        _limits = limits.Value; // 保存限制
    }

    /// <summary>歷史列表（分頁）。</summary>
    public async Task<IActionResult> Index([FromQuery] HistoryFilter filter, int page = 1, CancellationToken ct = default) // GET /History
    {
        var rows = await _history.QueryAsync(filter, ct); // 查詢
        var vm = new HistoryViewModel { Filter = filter, Total = rows.Count, Page = Math.Max(1, page), PageSize = _limits.HistoryPageSize }; // 檢視模型
        vm.Rows = rows.Skip((vm.Page - 1) * vm.PageSize).Take(vm.PageSize).ToList(); // 本頁資料
        try // 模型清單（篩選用）
        {
            vm.Models = (await Api.GetModelsAsync(ct)).Models; // 模型
        }
        catch (PredictionApiException) // API 不可用時仍可瀏覽歷史
        {
            vm.Models = new(); // 空清單
        }
        return View(vm); // 回傳 View
    }

    /// <summary>單筆明細：輸入快照、結果、版本與同房源紀錄。</summary>
    public async Task<IActionResult> Details(string id, CancellationToken ct) // GET /History/Details/{id}
    {
        if (!AppPaths.IsValidId(id)) return BadRequest(); // 非法 ID
        var found = await _history.GetAsync(id, ct); // 查找
        if (found is null) return NotFound(); // 不存在
        var (h, s) = found.Value; // 拆解
        var vm = new HistoryDetailsViewModel { History = h, Snapshot = s, Listing = await _listings.FindAsync(h.ListingKey, ct) }; // 檢視模型
        if (!string.IsNullOrEmpty(h.ListingKey)) vm.Related = (await _history.QueryAsync(new HistoryFilter { ListingKey = h.ListingKey }, ct)).Where(x => x.PredictionId != id).Take(20).ToList(); // 同房源紀錄
        return View(vm); // 回傳 View
    }

    /// <summary>匯出符合條件的歷史 CSV（Exports/{export_id}.csv）。</summary>
    public async Task<IActionResult> Export([FromQuery] HistoryFilter filter, CancellationToken ct) // GET /History/Export
    {
        var (exportId, path) = await _history.ExportAsync(filter, ct); // 產生匯出檔
        return PhysicalFile(path, "text/csv", $"prediction_history_{exportId}.csv"); // 下載
    }

    /// <summary>建立修訂版本：以歷史快照帶入表單。</summary>
    [HttpGet] // GET
    public async Task<IActionResult> Revise(string id, CancellationToken ct) // GET /History/Revise/{id}
    {
        if (!AppPaths.IsValidId(id)) return BadRequest(); // 非法 ID
        var found = await _history.GetAsync(id, ct); // 查找
        if (found is null) return NotFound(); // 不存在
        var (h, s) = found.Value; // 拆解
        var listing = await _listings.FindAsync(h.ListingKey, ct); // 目前房源
        var vm = new ReviseViewModel // 檢視模型
        {
            PredictionId = id, ListingKey = h.ListingKey, ExperimentId = h.ExperimentId, // 來源
            CurrentRevision = listing?.Revision ?? 0, Listing = ListingFormModel.FromDto(s.ToDto()), // 版本與表單
        }; // 結束檢視模型
        await FillModelsAsync(vm, ct); // 模型選單
        return View(vm); // 回傳 View
    }

    /// <summary>送出修訂：有房源時更新工作副本（revision + 1），再以新 prediction_id 重新預測。</summary>
    [HttpPost] // POST
    [ValidateAntiForgeryToken] // 防 CSRF
    public async Task<IActionResult> Revise(ReviseViewModel vm, CancellationToken ct) // POST /History/Revise
    {
        await FillModelsAsync(vm, ct); // 模型選單
        if (!ModelState.IsValid) return View(vm); // 表單驗證失敗
        var dto = vm.Listing.ToDto(); // 轉 DTO
        PredictResponseDto result; // 推論結果
        try // 先推論（驗證通過才更新房源）
        {
            result = await Api.PredictAsync(new PredictRequestDto { ExperimentId = vm.ExperimentId, RunId = vm.RunId, Listing = dto }, ct); // 推論
        }
        catch (PredictionApiException ex) // API 錯誤
        {
            ModelState.AddApiErrors(ex, "Listing"); // 對應欄位錯誤
            return View(vm); // 保留表單
        }
        ListingRecord? source = null; // 更新後房源
        if (!string.IsNullOrEmpty(vm.ListingKey) && await _listings.FindAsync(vm.ListingKey, ct) is not null) // 既有房源
        {
            source = await _listings.UpdateAsync(vm.ListingKey, dto, ct); // 更新工作副本並遞增 revision
        }
        var snap = HistoryCsvService.CreateSnapshot(dto, source); // 新快照
        var hist = HistoryCsvService.CreateHistory(result, snap, "revision"); // 新歷史（新 prediction_id）
        await _history.AddAsync(new[] { snap }, new[] { hist }, ct); // 寫入
        return RedirectToAction(nameof(Details), new { id = hist.PredictionId }); // 前往新紀錄
    }
}
