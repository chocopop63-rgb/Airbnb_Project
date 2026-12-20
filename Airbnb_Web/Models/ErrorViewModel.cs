// =============================================================================
// ErrorViewModel.cs
// 用途：錯誤頁的檢視模型（只顯示 Request ID，不顯示例外細節或伺服器路徑）
// =============================================================================

namespace Airbnb_Web.Models; // 命名空間：模型

/// <summary>錯誤頁檢視模型。</summary>
public class ErrorViewModel // 錯誤頁資料
{
    public string? RequestId { get; set; } // 追蹤用 Request ID

    public bool ShowRequestId => !string.IsNullOrEmpty(RequestId); // 是否顯示 Request ID
}
