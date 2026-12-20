// =============================================================================
// DashboardController.cs
// 用途：模型效能儀表板 /Dashboard：模型比較、Validation / Test、混淆矩陣、ROC、PR、校準與模型版本
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 儀表板、7.11 模型效能儀表板）
// 原則：只讀固定 run_id 的 Step 6 報告；圖檔以白名單提供，不暴露伺服器路徑
// =============================================================================

using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>模型效能儀表板。</summary>
public class DashboardController : Controller // 不需呼叫 Python API
{
    private readonly MetricsReportService _reports; // 報表服務

    /// <summary>注入報表服務。</summary>
    public DashboardController(MetricsReportService reports) => _reports = reports; // 保存服務

    /// <summary>儀表板頁（experiment 切換校準與閾值圖）。</summary>
    public IActionResult Index(string? experiment) // GET /Dashboard
    {
        var data = _reports.Get(); // 讀取報表
        var experiments = data.ModelComparison.Select(r => r.S("experiment_id")).ToList(); // 候選清單（依名次）
        var selected = experiments.Contains(experiment ?? "") ? experiment! : experiments.FirstOrDefault() ?? ""; // 選定候選
        return View(new DashboardViewModel { Data = data, Experiments = experiments, SelectedExperiment = selected }); // 回傳 View
    }

    /// <summary>提供 Step 6 靜態圖（白名單檔名）。</summary>
    [ResponseCache(Duration = 3600)] // 快取一小時（固定批次）
    public IActionResult Figure(string name) // GET /Dashboard/Figure?name=01_roc_validation.png
    {
        var path = _reports.FigurePath(name); // 白名單解析
        return path is null ? NotFound() : PhysicalFile(path, "image/png"); // 回傳圖檔
    }
}
