// =============================================================================
// ListingFormModel.cs
// 用途：14 欄房源表單（DataAnnotations 前端 / 伺服器端驗證）與 DTO 互轉
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.6 表單規則、7.7 失敗時保留表單）
// 原則：只收業務原始欄位；跨欄位與分布檢查以 Python InputValidation 為準
// =============================================================================

using System.ComponentModel.DataAnnotations; // 驗證屬性
using Airbnb_Web.Models.DTOs; // ListingDto

namespace Airbnb_Web.ViewModels; // 命名空間：檢視模型

/// <summary>14 欄房源表單。</summary>
public sealed class ListingFormModel // 表單模型
{
    [Display(Name = "緯度")][Required(ErrorMessage = "請輸入緯度")][Range(-90, 90, ErrorMessage = "緯度須介於 -90 至 90")] public double? Latitude { get; set; } // 緯度
    [Display(Name = "經度")][Required(ErrorMessage = "請輸入經度")][Range(-180, 180, ErrorMessage = "經度須介於 -180 至 180")] public double? Longitude { get; set; } // 經度
    [Display(Name = "每晚價格（USD）")][Required(ErrorMessage = "請輸入價格")][Range(0, 1_000_000, ErrorMessage = "價格須為非負數")] public double? Price { get; set; } // 價格
    [Display(Name = "浴室數")][Range(0, 50, ErrorMessage = "浴室數須為非負數")] public double? Baths { get; set; } // 浴室（可空）
    [Display(Name = "最低入住晚數")][Required(ErrorMessage = "請輸入最低入住晚數")][Range(1, 10_000, ErrorMessage = "至少 1 晚")] public int? MinimumNights { get; set; } // 最低晚數
    [Display(Name = "房東房源數")][Required(ErrorMessage = "請輸入房東房源數")][Range(1, 100_000, ErrorMessage = "至少 1")] public int? CalculatedHostListingsCount { get; set; } // 房東房源數
    [Display(Name = "可出租天數（365）")][Required(ErrorMessage = "請輸入可出租天數")][Range(0, 365, ErrorMessage = "須介於 0 至 365")] public int? Availability365 { get; set; } // 可訂天數
    [Display(Name = "臥室數")][Range(0, 100, ErrorMessage = "臥室數須為非負整數")] public int? Bedrooms { get; set; } // 臥室（Studio 留空）
    [Display(Name = "床數")][Range(0, 100, ErrorMessage = "床數須為非負整數")] public int? Beds { get; set; } // 床（可空）
    [Display(Name = "行政區")][Required(ErrorMessage = "請選擇行政區")] public string? NeighbourhoodGroup { get; set; } // 行政區
    [Display(Name = "社區")][Required(ErrorMessage = "請選擇社區")][StringLength(100)] public string? Neighbourhood { get; set; } // 社區
    [Display(Name = "房型")][Required(ErrorMessage = "請選擇房型")] public string? RoomType { get; set; } // 房型
    [Display(Name = "營業許可")][Required(ErrorMessage = "請選擇營業許可")] public string? License { get; set; } // 許可
    [Display(Name = "Studio")][Range(0, 1)] public int IsStudio { get; set; } // Studio（0 / 1）

    /// <summary>轉為 API DTO（必填欄位已由 ModelState 驗證）。</summary>
    public ListingDto ToDto() => new() // 建立 DTO
    {
        Latitude = Latitude ?? 0, Longitude = Longitude ?? 0, Price = Price ?? 0, Baths = Baths, // 位置、價格、浴室
        MinimumNights = MinimumNights ?? 1, CalculatedHostListingsCount = CalculatedHostListingsCount ?? 1, // 晚數、房東房源數
        Availability365 = Availability365 ?? 0, Bedrooms = IsStudio == 1 ? null : Bedrooms, Beds = Beds, // 可訂、臥室（Studio 一律為空）、床
        NeighbourhoodGroup = NeighbourhoodGroup ?? "", Neighbourhood = Neighbourhood ?? "", // 地區
        RoomType = RoomType ?? "", License = License ?? "", IsStudio = IsStudio, // 房型、許可、Studio
    }; // 結束 DTO

    /// <summary>由 DTO 建立表單。</summary>
    public static ListingFormModel FromDto(ListingDto d) => new() // 建立表單
    {
        Latitude = d.Latitude, Longitude = d.Longitude, Price = d.Price, Baths = d.Baths, // 位置、價格、浴室
        MinimumNights = d.MinimumNights, CalculatedHostListingsCount = d.CalculatedHostListingsCount, // 晚數、房東房源數
        Availability365 = d.Availability365, Bedrooms = d.Bedrooms, Beds = d.Beds, // 可訂、臥室、床
        NeighbourhoodGroup = d.NeighbourhoodGroup, Neighbourhood = d.Neighbourhood, // 地區
        RoomType = d.RoomType, License = d.License, IsStudio = d.IsStudio, // 房型、許可、Studio
    }; // 結束表單

    /// <summary>08 文件 7.8 的範例房源（新房源預設值）。</summary>
    public static ListingFormModel Sample() => new() // 範例
    {
        Latitude = 40.76068, Longitude = -73.90926, Price = 120, Baths = 1, MinimumNights = 30, // 位置、價格、浴室、晚數
        CalculatedHostListingsCount = 1, Availability365 = 365, Bedrooms = 1, Beds = 2, // 房東房源數、可訂、臥室、床
        NeighbourhoodGroup = "Queens", Neighbourhood = "Astoria", RoomType = "Private room", License = "No License", IsStudio = 0, // 類別欄位
    }; // 結束範例
}
