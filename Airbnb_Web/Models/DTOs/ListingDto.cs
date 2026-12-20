// =============================================================================
// ListingDto.cs
// 用途：14 欄房源輸入 DTO（與 Python schemas/listing.py 契約一致，JSON 欄名 snake_case）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.6 單筆及批次輸入資料契約）
// 原則：C# 端不複製特徵工程；只傳業務原始欄位
// =============================================================================

using System.Text.Json.Serialization; // JsonPropertyName 屬性

namespace Airbnb_Web.Models.DTOs; // 命名空間：DTO

/// <summary>14 欄房源業務原始輸入。</summary>
public sealed class ListingDto // 對應 Python ListingInput
{
    public double Latitude { get; set; } // 緯度
    public double Longitude { get; set; } // 經度
    public double Price { get; set; } // 每晚價格（USD）
    public double? Baths { get; set; } // 浴室數（可空）
    public int MinimumNights { get; set; } // 最低入住晚數
    public int CalculatedHostListingsCount { get; set; } // 房東房源數
    [JsonPropertyName("availability_365")] public int Availability365 { get; set; } // 365 天可出租天數（snake_case 不會自動在數字前加底線）
    public int? Bedrooms { get; set; } // 臥室數（Studio 為空）
    public int? Beds { get; set; } // 床數（可空）
    public string NeighbourhoodGroup { get; set; } = ""; // 行政區
    public string Neighbourhood { get; set; } = ""; // 社區
    public string RoomType { get; set; } = ""; // 房型
    public string License { get; set; } = ""; // 營業許可
    [JsonPropertyName("is_Studio")] public int IsStudio { get; set; } // Studio 標記（契約欄名保留大寫 S）

    /// <summary>建立淺層複本（模擬情境使用，不修改基準）。</summary>
    public ListingDto Clone() => (ListingDto)MemberwiseClone(); // 回傳複本
}
