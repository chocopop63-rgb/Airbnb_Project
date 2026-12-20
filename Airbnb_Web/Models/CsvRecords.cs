// =============================================================================
// CsvRecords.cs
// 用途：App_Data 各 CSV 的資料列結構（欄名 snake_case，與 08 文件 7.9 欄位表一致）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 CSV 資料管理）
// =============================================================================

using CsvHelper.Configuration.Attributes; // Name / Optional 屬性
using Airbnb_Web.Models.DTOs; // ListingDto

namespace Airbnb_Web.Models; // 命名空間：模型

/// <summary>14 欄業務欄位（多個 CSV 共用）。</summary>
public abstract class ListingFieldsRecord // 共用欄位基底
{
    [Name("latitude")] public double Latitude { get; set; } // 緯度
    [Name("longitude")] public double Longitude { get; set; } // 經度
    [Name("price")] public double Price { get; set; } // 價格
    [Name("baths")] public double? Baths { get; set; } // 浴室
    [Name("minimum_nights")] public int MinimumNights { get; set; } // 最低晚數
    [Name("calculated_host_listings_count")] public int CalculatedHostListingsCount { get; set; } // 房東房源數
    [Name("availability_365")] public int Availability365 { get; set; } // 可訂天數
    [Name("bedrooms")] public int? Bedrooms { get; set; } // 臥室
    [Name("beds")] public int? Beds { get; set; } // 床
    [Name("neighbourhood_group")] public string NeighbourhoodGroup { get; set; } = ""; // 行政區
    [Name("neighbourhood")] public string Neighbourhood { get; set; } = ""; // 社區
    [Name("room_type")] public string RoomType { get; set; } = ""; // 房型
    [Name("license")] public string License { get; set; } = ""; // 許可
    [Name("is_Studio")] public int IsStudio { get; set; } // Studio

    /// <summary>轉為 API DTO。</summary>
    public ListingDto ToDto() => new() // 建立 DTO
    {
        Latitude = Latitude, Longitude = Longitude, Price = Price, Baths = Baths, // 位置、價格、浴室
        MinimumNights = MinimumNights, CalculatedHostListingsCount = CalculatedHostListingsCount, // 晚數、房東房源數
        Availability365 = Availability365, Bedrooms = Bedrooms, Beds = Beds, // 可訂天數、臥室、床
        NeighbourhoodGroup = NeighbourhoodGroup, Neighbourhood = Neighbourhood, // 地區
        RoomType = RoomType, License = License, IsStudio = IsStudio, // 房型、許可、Studio
    }; // 結束 DTO

    /// <summary>從 DTO 複製 14 欄。</summary>
    public void CopyFrom(ListingDto d) // 寫入欄位
    {
        Latitude = d.Latitude; Longitude = d.Longitude; Price = d.Price; Baths = d.Baths; // 位置、價格、浴室
        MinimumNights = d.MinimumNights; CalculatedHostListingsCount = d.CalculatedHostListingsCount; // 晚數、房東房源數
        Availability365 = d.Availability365; Bedrooms = d.Bedrooms; Beds = d.Beds; // 可訂天數、臥室、床
        NeighbourhoodGroup = d.NeighbourhoodGroup; Neighbourhood = d.Neighbourhood; // 地區
        RoomType = d.RoomType; License = d.License; IsStudio = d.IsStudio; // 房型、許可、Studio
    }
}

/// <summary>Listings/listings_working.csv：可編輯房源副本。</summary>
public sealed class ListingRecord : ListingFieldsRecord // 房源工作副本
{
    [Name("listing_key")] public string ListingKey { get; set; } = ""; // 主鍵
    [Name("id")] public long? Id { get; set; } // 房源 id
    [Name("host_id")] public long? HostId { get; set; } // 房東 id
    [Name("rating")] public double? Rating { get; set; } // 實際評分（地圖實際類別用，不送入模型）
    [Name("rating_status")] public string RatingStatus { get; set; } = ""; // 評分狀態
    [Name("source_version")] public string SourceVersion { get; set; } = ""; // 來源版本
    [Name("revision")] public int Revision { get; set; } // 修訂版本
    [Name("updated_at")] public string UpdatedAt { get; set; } = ""; // 更新時間（ISO 8601）
}

/// <summary>History/input_snapshots.csv：推論輸入快照。</summary>
public sealed class SnapshotRecord : ListingFieldsRecord // 輸入快照
{
    [Name("snapshot_id")] public string SnapshotId { get; set; } = ""; // 主鍵
    [Name("listing_key")] public string ListingKey { get; set; } = ""; // 房源鍵（新房源為空）
    [Name("revision")] public int Revision { get; set; } // 房源修訂版本
    [Name("source_version")] public string SourceVersion { get; set; } = ""; // 來源版本
    [Name("created_at")] public string CreatedAt { get; set; } = ""; // 建立時間
}

/// <summary>History/prediction_history.csv：歷史索引與追溯。</summary>
public sealed class HistoryRecord // 推論歷史
{
    [Name("prediction_id")] public string PredictionId { get; set; } = ""; // 主鍵
    [Name("request_id")] public string RequestId { get; set; } = ""; // 請求 ID
    [Name("job_id")] public string JobId { get; set; } = ""; // 批次任務 ID
    [Name("row_number")] public int RowNumber { get; set; } // 列序
    [Name("listing_key")] public string ListingKey { get; set; } = ""; // 房源鍵
    [Name("snapshot_id")] public string SnapshotId { get; set; } = ""; // 快照 ID
    [Name("created_at")] public string CreatedAt { get; set; } = ""; // 建立時間
    [Name("source")] public string Source { get; set; } = ""; // single / batch / simulation / revision
    [Name("experiment_id")] public string ExperimentId { get; set; } = ""; // 模型 ID
    [Name("run_id")] public string RunId { get; set; } = ""; // 版本
    [Name("schema_hash")] public string SchemaHash { get; set; } = ""; // schema 指紋
    [Name("prob_low")] public double ProbLow { get; set; } // 低分機率
    [Name("prob_high")] public double ProbHigh { get; set; } // 高分機率
    [Name("predicted_rating_label")] public int PredictedRatingLabel { get; set; } // 預測類別
    [Name("threshold_low")] public double ThresholdLow { get; set; } // 閾值
    [Name("calibration")] public string Calibration { get; set; } = ""; // 校準方式
    [Name("status")] public string Status { get; set; } = ""; // 狀態
    [Name("warning_codes")] public string WarningCodes { get; set; } = ""; // 警示代碼（分號分隔）
}

/// <summary>Simulation/scenarios.csv：基準與情境結果。</summary>
public sealed class ScenarioRecord // 模擬紀錄
{
    [Name("simulation_id")] public string SimulationId { get; set; } = ""; // 模擬 ID
    [Name("scenario_name")] public string ScenarioName { get; set; } = ""; // 情境名稱
    [Name("baseline_snapshot_id")] public string BaselineSnapshotId { get; set; } = ""; // 基準快照
    [Name("scenario_snapshot_id")] public string ScenarioSnapshotId { get; set; } = ""; // 情境快照
    [Name("experiment_id")] public string ExperimentId { get; set; } = ""; // 模型
    [Name("run_id")] public string RunId { get; set; } = ""; // 版本
    [Name("changed_fields")] public string ChangedFields { get; set; } = ""; // 變更欄位
    [Name("base_prob_low")] public double BaseProbLow { get; set; } // 基準低分機率
    [Name("new_prob_low")] public double NewProbLow { get; set; } // 情境低分機率
    [Name("delta_pp")] public double DeltaPp { get; set; } // 差值（百分點）
    [Name("crosses_threshold")] public bool CrossesThreshold { get; set; } // 是否跨閾值
    [Name("created_at")] public string CreatedAt { get; set; } = ""; // 建立時間
}

/// <summary>Predictions/{job_id}/results.csv：批次成功列。</summary>
public sealed class BatchResultRecord // 批次成功列
{
    [Name("row_number")] public int RowNumber { get; set; } // 原始列序
    [Name("id")] public long? Id { get; set; } // 房源 id
    [Name("host_id")] public long? HostId { get; set; } // 房東 id
    [Name("prediction_id")] public string PredictionId { get; set; } = ""; // 歷史 ID
    [Name("experiment_id")] public string ExperimentId { get; set; } = ""; // 模型
    [Name("run_id")] public string RunId { get; set; } = ""; // 版本
    [Name("calibration")] public string Calibration { get; set; } = ""; // 校準
    [Name("threshold_low")] public double ThresholdLow { get; set; } // 閾值
    [Name("prob_low")] public double ProbLow { get; set; } // 低分機率
    [Name("prob_high")] public double ProbHigh { get; set; } // 高分機率
    [Name("predicted_rating_label")] public int PredictedRatingLabel { get; set; } // 類別
    [Name("predicted_class")] public string PredictedClass { get; set; } = ""; // 類別名稱
    [Name("warning_codes")] public string WarningCodes { get; set; } = ""; // 警示
}

/// <summary>Predictions/{job_id}/errors.csv：批次失敗列。</summary>
public sealed class BatchErrorRecord // 批次失敗列
{
    [Name("row_number")] public int RowNumber { get; set; } // 原始列序
    [Name("id")] public long? Id { get; set; } // 房源 id
    [Name("host_id")] public long? HostId { get; set; } // 房東 id
    [Name("error_code")] public string ErrorCode { get; set; } = ""; // 錯誤代碼
    [Name("field")] public string Field { get; set; } = ""; // 欄位
    [Name("message")] public string Message { get; set; } = ""; // 原因
}

/// <summary>Step 2 清洗後 CSV（唯讀來源，建立工作副本用）。</summary>
public sealed class CleanedListingRecord : ListingFieldsRecord // 清洗後 18 欄
{
    [Name("id")] public long Id { get; set; } // 房源 id
    [Name("host_id")] public long HostId { get; set; } // 房東 id
    [Name("rating")] public double? Rating { get; set; } // 評分
    [Name("rating_status")] public string RatingStatus { get; set; } = ""; // 評分狀態
}

/// <summary>Step 6 predict_results.csv（唯讀，地圖預設模型圖層）。</summary>
public sealed class Step6PredictionRecord // 既有預測
{
    [Name("id")] public long Id { get; set; } // 房源 id
    [Name("prob_low")] public double ProbLow { get; set; } // 低分機率
    [Name("predicted_rating_label")] public int PredictedRatingLabel { get; set; } // 類別
    [Name("experiment_id")] public string ExperimentId { get; set; } = ""; // 模型
}
