// =============================================================================
// PredictionController.cs
// 用途：單筆預測 /Prediction/Single、批次預測 /Prediction/Batch（範本下載、上傳預覽、執行、結果下載）、模型切換
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 單筆、批次、模型切換）
// 原則：Controller 只處理 HTTP 與 ModelState；推論、CSV 與歷史由 Services 負責
// =============================================================================

using System.Text; // Encoding
using Airbnb_Web.Models; // 設定與 CSV 資料列
using Airbnb_Web.Models.DTOs; // DTO
using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC
using Microsoft.Extensions.Options; // IOptions

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>單筆與批次預測。</summary>
public class PredictionController : AppControllerBase // 繼承共用基底
{
    private readonly ListingCsvService _listings; // 房源
    private readonly HistoryCsvService _history; // 歷史
    private readonly BatchPredictionService _batch; // 批次
    private readonly CsvStore _store; // CSV
    private readonly AppPaths _paths; // 路徑
    private readonly LimitOptions _limits; // 限制

    /// <summary>注入相依服務。</summary>
    public PredictionController(PredictionApiClient api, ListingCsvService listings, HistoryCsvService history, BatchPredictionService batch,
                                CsvStore store, AppPaths paths, IOptions<LimitOptions> limits) : base(api) // 建構子
    {
        _listings = listings; // 保存房源
        _history = history; // 保存歷史
        _batch = batch; // 保存批次
        _store = store; // 保存 CSV
        _paths = paths; // 保存路徑
        _limits = limits.Value; // 保存限制
    }

    /// <summary>單筆表單（可由 listingKey 帶入既有房源）。</summary>
    [HttpGet] // GET
    public async Task<IActionResult> Single(string? listingKey, string? experimentId, CancellationToken ct) // GET /Prediction/Single
    {
        var vm = new SinglePredictionViewModel { ExperimentId = experimentId }; // 檢視模型
        var listing = await _listings.FindAsync(listingKey, ct); // 查找房源
        if (listing is not null) // 找到房源
        {
            vm.ListingKey = listing.ListingKey; // 房源鍵
            vm.Listing = ListingFormModel.FromDto(listing.ToDto()); // 帶入 14 欄
        }
        await FillModelsAsync(vm, ct); // 模型選單
        return View(vm); // 回傳 View
    }

    /// <summary>送出單筆預測：成功寫入快照與歷史；失敗保留表單並顯示欄位錯誤。</summary>
    [HttpPost] // POST
    [ValidateAntiForgeryToken] // 防 CSRF
    public async Task<IActionResult> Single(SinglePredictionViewModel vm, CancellationToken ct) // POST /Prediction/Single
    {
        await FillModelsAsync(vm, ct); // 模型選單（失敗時保留表單）
        if (!ModelState.IsValid) return View(vm); // 表單驗證失敗
        var dto = vm.Listing.ToDto(); // 轉 DTO
        try // 呼叫 API
        {
            vm.Result = await Api.PredictAsync(new PredictRequestDto { ExperimentId = vm.ExperimentId, RunId = vm.RunId, Listing = dto }, ct); // 推論
        }
        catch (PredictionApiException ex) // API 錯誤
        {
            ModelState.AddApiErrors(ex, "Listing"); // 對應欄位錯誤
            return View(vm); // 保留表單
        }
        var source = await _listings.FindAsync(vm.ListingKey, ct); // 來源房源
        var snap = HistoryCsvService.CreateSnapshot(dto, source); // 輸入快照
        var hist = HistoryCsvService.CreateHistory(vm.Result, snap, "single"); // 歷史
        await _history.AddAsync(new[] { snap }, new[] { hist }, ct); // 寫入
        vm.PredictionId = hist.PredictionId; // 供 XAI 連結
        return View(vm); // 顯示結果
    }

    /// <summary>批次頁。</summary>
    [HttpGet] // GET
    public async Task<IActionResult> Batch(string? experimentId, CancellationToken ct) // GET /Prediction/Batch
    {
        var vm = NewBatchVm(experimentId); // 檢視模型
        await FillModelsAsync(vm, ct); // 模型選單
        return View(vm); // 回傳 View
    }

    /// <summary>下載批次範本。</summary>
    [HttpGet] // GET
    public IActionResult Template() // GET /Prediction/Template
        => File(Encoding.UTF8.GetPreamble().Concat(Encoding.UTF8.GetBytes(BatchPredictionService.TemplateCsv())).ToArray(), "text/csv", "batch_template.csv"); // UTF-8 BOM

    /// <summary>上傳 CSV → 保存 → 預覽驗證。</summary>
    [HttpPost] // POST
    [ValidateAntiForgeryToken] // 防 CSRF
    public async Task<IActionResult> Upload(IFormFile? file, string? experimentId, CancellationToken ct) // POST /Prediction/Upload
    {
        var vm = NewBatchVm(experimentId); // 檢視模型
        await FillModelsAsync(vm, ct); // 模型選單
        if (file is null) // 沒有檔案
        {
            ModelState.AddModelError(string.Empty, "請選擇 CSV 檔"); // 錯誤
            return View("Batch", vm); // 回到批次頁
        }
        try // 保存與解析
        {
            vm.Preview = await _batch.SaveUploadAsync(file, ct); // 預覽
        }
        catch (Exception ex) when (ex is InvalidDataException or CsvHelper.CsvHelperException) // 檔案不合法
        {
            ModelState.AddModelError(string.Empty, ex is InvalidDataException ? ex.Message : "CSV 格式無法解析"); // 錯誤
        }
        return View("Batch", vm); // 顯示預覽
    }

    /// <summary>執行批次（同一 job 重複送出只回傳既有結果）。</summary>
    [HttpPost] // POST
    [ValidateAntiForgeryToken] // 防 CSRF
    public async Task<IActionResult> Run(string jobId, string? experimentId, CancellationToken ct) // POST /Prediction/Run
    {
        if (!AppPaths.IsValidId(jobId)) return BadRequest(); // 非法 job_id
        var vm = NewBatchVm(experimentId); // 檢視模型
        await FillModelsAsync(vm, ct); // 模型選單
        if (!ModelState.IsValid) return View("Batch", vm); // 指定模型不可用：不執行、不改用其他模型
        try // 執行
        {
            vm.Job = await _batch.RunAsync(jobId, vm.ExperimentId, ct); // 執行批次
            var dir = _paths.PredictionDir(jobId); // 結果資料夾
            vm.ResultPreview = (await _store.ReadAllAsync<BatchResultRecord>(Path.Combine(dir, "results.csv"), ct)).Take(_limits.PreviewRows).ToList(); // 結果預覽
            vm.ErrorPreview = (await _store.ReadAllAsync<BatchErrorRecord>(Path.Combine(dir, "errors.csv"), ct)).Take(_limits.PreviewRows).ToList(); // 錯誤預覽
        }
        catch (PredictionApiException ex) // API 錯誤
        {
            ModelState.AddModelError(string.Empty, $"{ex.Error.Message}（{ex.Error.ErrorCode}）；可重新執行，已完成的列不會重複寫入"); // 顯示可重試
        }
        catch (Exception ex) when (ex is InvalidDataException or FileNotFoundException) // 檔案問題
        {
            ModelState.AddModelError(string.Empty, ex.Message); // 顯示錯誤
        }
        return View("Batch", vm); // 顯示結果
    }

    /// <summary>下載批次結果或錯誤列。</summary>
    [HttpGet] // GET
    public IActionResult Download(string jobId, string kind) // GET /Prediction/Download
    {
        if (!AppPaths.IsValidId(jobId) || kind is not ("results" or "errors")) return BadRequest(); // 白名單檢查
        var path = Path.Combine(_paths.PredictionDir(jobId), kind + ".csv"); // 檔案路徑
        if (!System.IO.File.Exists(path)) return NotFound(); // 不存在
        return PhysicalFile(path, "text/csv", $"{kind}_{jobId}.csv"); // 下載
    }

    /// <summary>建立批次檢視模型並帶入限制。</summary>
    private BatchViewModel NewBatchVm(string? experimentId) => new() // 建立
    {
        ExperimentId = experimentId, MaxUploadBytes = _limits.MaxUploadBytes, MaxBatchRows = _limits.MaxBatchRows, // 模型與限制
    }; // 結束建立
}
