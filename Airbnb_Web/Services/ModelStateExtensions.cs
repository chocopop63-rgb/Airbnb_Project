// =============================================================================
// ModelStateExtensions.cs
// 用途：把 Python API 的 field_errors（snake_case 路徑）對應回表單欄位，失敗時保留表單並顯示具體欄位錯誤
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 共用 UX：顯示具體欄位錯誤）
// =============================================================================

using System.Globalization; // CultureInfo
using Microsoft.AspNetCore.Mvc.ModelBinding; // ModelStateDictionary

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>ModelState 擴充方法。</summary>
public static class ModelStateExtensions // 靜態類別
{
    /// <summary>snake_case 轉 PascalCase（is_Studio → IsStudio、availability_365 → Availability365）。</summary>
    public static string ToPascal(string snake) // 轉換
        => string.Concat(snake.Split('_', StringSplitOptions.RemoveEmptyEntries) // 依底線切分
                              .Select(p => char.ToUpper(p[0], CultureInfo.InvariantCulture) + p[1..])); // 每段首字大寫

    /// <summary>加入 API 錯誤：有欄位者對應到 {prefix}.{Property}，否則為整體錯誤。</summary>
    public static void AddApiErrors(this ModelStateDictionary state, PredictionApiException ex, string prefix) // 加入錯誤
    {
        if (ex.Error.FieldErrors.Count == 0) // 沒有欄位錯誤
        {
            state.AddModelError(string.Empty, $"{ex.Error.Message}（{ex.Error.ErrorCode}）"); // 整體錯誤
            return; // 結束
        }
        foreach (var fe in ex.Error.FieldErrors) // 逐一欄位錯誤
        {
            var last = fe.Field.Split('.').Last(); // 取最後一段欄位名稱
            var key = string.IsNullOrEmpty(last) ? string.Empty : $"{prefix}.{ToPascal(last)}"; // 表單鍵
            state.AddModelError(key, fe.Message); // 欄位錯誤
            state.AddModelError(string.Empty, $"{fe.Field}：{fe.Message}"); // 摘要中也列出（含情境前綴）
        }
    }
}
