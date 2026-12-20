// =============================================================================
// MapController.cs
// 用途：房源分布地圖 /Map：篩選介面與點位 JSON（行政區、房型、價格、模型、實際 / 預測類別）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 地圖、7.9 房源分布地圖）
// =============================================================================

using Airbnb_Web.Services; // 服務
using Airbnb_Web.ViewModels; // 檢視模型
using Microsoft.AspNetCore.Mvc; // MVC

namespace Airbnb_Web.Controllers; // 命名空間：控制器

/// <summary>房源地圖。</summary>
public class MapController : AppControllerBase // 繼承共用基底
{
    private readonly MapDataService _map; // 地圖資料

    /// <summary>注入相依服務。</summary>
    public MapController(PredictionApiClient api, MapDataService map) : base(api) => _map = map; // 保存地圖服務

    /// <summary>地圖頁。</summary>
    public async Task<IActionResult> Index(CancellationToken ct) // GET /Map
    {
        var vm = new MapViewModel(); // 檢視模型
        await FillModelsAsync(vm, ct); // 模型選單
        return View(vm); // 回傳 View
    }

    /// <summary>點位資料（JSON）。</summary>
    [HttpGet] // GET
    public async Task<IActionResult> Data([FromQuery] MapFilter filter, CancellationToken ct) // GET /Map/Data
    {
        var defaultId = await DefaultExperimentAsync(ct); // 預設模型
        if (string.IsNullOrEmpty(defaultId)) return StatusCode(503, new { message = "推論服務未就緒" }); // API 不可用
        try // 取得資料
        {
            return Json(await _map.GetAsync(filter, defaultId, ct)); // 回傳 JSON
        }
        catch (ArgumentException) // 非法模型 ID
        {
            return BadRequest(new { message = "非法的模型 ID" }); // 400
        }
        catch (PredictionApiException ex) // 重新推論失敗
        {
            return StatusCode(ex.StatusCode, new { message = ex.Error.Message }); // 轉送狀態碼
        }
    }
}
