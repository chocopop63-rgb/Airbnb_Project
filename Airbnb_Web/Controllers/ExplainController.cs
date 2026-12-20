// =============================================================================
// ExplainController.cs
// 用途：XAI /Explain/Details/{prediction_id}：以歷史紀錄的原始輸入與原模型版本取得 SHAP 主要影響特徵
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 XAI、7.10 XAI 實作方式）
// 原則：歷史解釋必須對應原版本（同 experiment_id 與 run_id）；版本不符時由 API 回 409
// =============================================================================

using Airbnb_Web.Models.DTOs; // DTO
using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>可解釋性分析。</summary>
public class ExplainController : AppControllerBase // 繼承共用基底
{
    private readonly HistoryCsvService _history; // 歷史

    /// <summary>注入相依服務。</summary>
    public ExplainController(PredictionApiClient api, HistoryCsvService history) : base(api) => _history = history; // 保存歷史

    /// <summary>解釋單筆歷史紀錄。</summary>
    public async Task<IActionResult> Details(string id, CancellationToken ct) // GET /Explain/Details/{id}
    {
        if (!AppPaths.IsValidId(id)) return BadRequest(); // 非法 ID
        var found = await _history.GetAsync(id, ct); // 查找歷史
        if (found is null) return NotFound(); // 不存在
        var (h, s) = found.Value; // 拆解
        var vm = new ExplainViewModel { History = h, Snapshot = s }; // 檢視模型
        try // 呼叫 API
        {
            vm.Explain = await Api.ExplainAsync(new ExplainRequestDto { ExperimentId = h.ExperimentId, RunId = h.RunId, Listing = s.ToDto(), TopK = 10 }, ct); // 原模型、原版本
        }
        catch (PredictionApiException ex) // API 錯誤（含版本不符 409）
        {
            vm.ApiMessage = $"{ex.Error.Message}（{ex.Error.ErrorCode}）"; // 顯示提示
        }
        return View(vm); // 回傳 View
    }
}
