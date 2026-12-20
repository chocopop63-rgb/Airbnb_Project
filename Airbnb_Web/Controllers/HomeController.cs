// =============================================================================
// HomeController.cs
// 用途：首頁 /Home：預設模型、版本、主要功能入口及模型限制；錯誤頁
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 首頁）
// =============================================================================

using System.Diagnostics; // Activity
using Airbnb_Web.Models; // ErrorViewModel
using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>首頁與錯誤頁。</summary>
public class HomeController : AppControllerBase // 繼承共用基底
{
    private readonly MetricsReportService _reports; // Step 6 報表

    /// <summary>注入相依服務。</summary>
    public HomeController(PredictionApiClient api, MetricsReportService reports) : base(api) => _reports = reports; // 保存報表服務

    /// <summary>首頁。</summary>
    public async Task<IActionResult> Index(CancellationToken ct) // GET /Home/Index
    {
        var vm = new HomeViewModel { ApiReady = await Api.IsReadyAsync(ct), Report = _reports.Get() }; // 就緒狀態與報表摘要
        try // 取得模型清單
        {
            vm.Models = await Api.GetModelsAsync(ct); // 模型清單
        }
        catch (PredictionApiException ex) // API 不可用
        {
            vm.ApiMessage = ex.Error.Message; // 顯示提示
        }
        return View(vm); // 回傳 View
    }

    /// <summary>錯誤頁（不顯示例外細節）。</summary>
    [ResponseCache(Duration = 0, Location = ResponseCacheLocation.None, NoStore = true)] // 不快取
    public IActionResult Error() // GET /Home/Error
        => View(new ErrorViewModel { RequestId = Activity.Current?.Id ?? HttpContext.TraceIdentifier }); // 只顯示 Request ID
}
