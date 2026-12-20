// =============================================================================
// AppControllerBase.cs
// 用途：Controller 共用功能：載入模型選單 / 下拉選項，API 失敗時改為顯示提示而非整頁錯誤
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.3 MVC 分層規則、7.7 共用 UX）
// =============================================================================

using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // Controller

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>共用基底 Controller。</summary>
public abstract class AppControllerBase : Controller // 繼承 MVC Controller
{
    protected readonly PredictionApiClient Api; // 推論 API

    /// <summary>注入 API。</summary>
    protected AppControllerBase(PredictionApiClient api) => Api = api; // 保存 API

    /// <summary>填入模型清單、預設模型與下拉選項；失敗時寫入 ApiMessage。</summary>
    protected async Task FillModelsAsync(ModelChoiceViewModel vm, CancellationToken ct) // 填入選單
    {
        try // 捕捉 API 錯誤
        {
            var models = await Api.GetModelsAsync(ct); // 取得模型清單
            vm.Models = models.Models.Where(m => m.Status == "ready").ToList(); // 只列出可用模型
            vm.Options = models.Options; // 下拉選項
            vm.RunId = models.RunId; // 版本
            if (string.IsNullOrEmpty(vm.ExperimentId)) vm.ExperimentId = models.DefaultExperiment; // 未指定模型時才用預設
            else if (vm.Models.All(m => m.ExperimentId != vm.ExperimentId)) // 指定的模型不存在或未就緒
            {
                if (HttpMethods.IsPost(Request.Method)) // 送出推論時：不可默默改用其他模型（08 文件規則）
                    ModelState.AddModelError(nameof(vm.ExperimentId), $"模型 {vm.ExperimentId} 目前不可用，請改選其他模型；系統不會自動改用其他模型"); // 顯示錯誤並停止推論
                else // 開啟頁面時（連結帶入的模型不可用）：下拉選單改為預設模型，使用者看得到實際選擇
                    vm.ExperimentId = models.DefaultExperiment; // 選單預選預設模型
            }
        }
        catch (PredictionApiException ex) // API 不可用
        {
            vm.ApiMessage = $"{ex.Error.Message}（{ex.Error.ErrorCode}）"; // 顯示提示
        }
    }

    /// <summary>取得預設模型 ID（API 不可用時回傳空字串）。</summary>
    protected async Task<string> DefaultExperimentAsync(CancellationToken ct) // 預設模型
    {
        try // 捕捉 API 錯誤
        {
            return (await Api.GetModelsAsync(ct)).DefaultExperiment; // 回傳預設模型
        }
        catch (PredictionApiException) // API 不可用
        {
            return ""; // 空字串
        }
    }
}
