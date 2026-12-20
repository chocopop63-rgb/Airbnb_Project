// =============================================================================
// ListingCsvService.cs
// 用途：房源工作副本：首次使用時由 cleaned.csv 建立 listings_working.csv；讀取、查找、編輯（revision 遞增）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 listings_working、CSV 讀寫與編輯規則）
// 原則：原始 cleaned.csv 唯讀；編輯只更新工作副本並遞增 revision；記憶體快取 + 原子寫檔
// =============================================================================

using System.Globalization; // CultureInfo
using System.Security.Cryptography; // SHA256
using Airbnb_Web.Models; // CSV 資料列
using Airbnb_Web.Models.DTOs; // ListingDto

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>房源工作副本服務（Singleton）。</summary>
public sealed class ListingCsvService // 房源讀取與編輯
{
    private readonly CsvStore _store; // CSV 儲存
    private readonly AppPaths _paths; // 路徑
    private readonly SemaphoreSlim _gate = new(1, 1); // 快取載入與更新鎖
    private List<ListingRecord>? _cache; // 記憶體快取
    private Dictionary<string, ListingRecord> _byKey = new(); // 依 listing_key 索引

    /// <summary>注入相依服務。</summary>
    public ListingCsvService(CsvStore store, AppPaths paths) // 建構子
    {
        _store = store; // 保存儲存服務
        _paths = paths; // 保存路徑
    }

    /// <summary>取得全部房源（必要時先建立工作副本）。</summary>
    public async Task<IReadOnlyList<ListingRecord>> GetAllAsync(CancellationToken ct = default) // 讀取全部
    {
        await EnsureLoadedAsync(ct); // 確保已載入
        return _cache!; // 回傳快取
    }

    /// <summary>依 listing_key 查找（不存在回傳 null）。</summary>
    public async Task<ListingRecord?> FindAsync(string? listingKey, CancellationToken ct = default) // 查找
    {
        if (string.IsNullOrWhiteSpace(listingKey)) return null; // 空鍵
        await EnsureLoadedAsync(ct); // 確保已載入
        return _byKey.GetValueOrDefault(listingKey); // 回傳結果
    }

    /// <summary>編輯房源 14 欄：revision + 1、更新時間，原子寫回工作副本。</summary>
    public async Task<ListingRecord> UpdateAsync(string listingKey, ListingDto dto, CancellationToken ct = default) // 編輯
    {
        await EnsureLoadedAsync(ct); // 確保已載入
        await _gate.WaitAsync(ct); // 取得更新鎖
        try // 確保釋放
        {
            if (!_byKey.TryGetValue(listingKey, out var rec)) throw new KeyNotFoundException("找不到房源"); // 不存在
            rec.CopyFrom(dto); // 寫入 14 欄
            rec.Revision += 1; // 遞增修訂版本
            rec.UpdatedAt = DateTimeOffset.Now.ToString("o", CultureInfo.InvariantCulture); // 更新時間
            await _store.WriteAllAsync(_paths.ListingsWorking, _cache!, ct: ct); // 原子寫回
            return rec; // 回傳更新後資料
        }
        finally // 釋放
        {
            _gate.Release(); // 釋放鎖
        }
    }

    /// <summary>首次載入：工作副本不存在時由 cleaned.csv 建立。</summary>
    private async Task EnsureLoadedAsync(CancellationToken ct) // 載入
    {
        if (_cache is not null) return; // 已載入
        await _gate.WaitAsync(ct); // 取得鎖
        try // 確保釋放
        {
            if (_cache is not null) return; // 雙重檢查
            if (!File.Exists(_paths.ListingsWorking)) await CreateWorkingCopyAsync(ct); // 建立工作副本
            _cache = await _store.ReadAllAsync<ListingRecord>(_paths.ListingsWorking, ct); // 讀取
            _byKey = _cache.ToDictionary(r => r.ListingKey); // 建立索引
        }
        finally // 釋放
        {
            _gate.Release(); // 釋放鎖
        }
    }

    /// <summary>由唯讀 cleaned.csv 建立 listings_working.csv（revision=1）。</summary>
    private async Task CreateWorkingCopyAsync(CancellationToken ct) // 建立副本
    {
        var cleaned = await _store.ReadAllAsync<CleanedListingRecord>(_paths.CleanedCsv, ct); // 讀取清洗後資料
        var version = "cleaned@" + Convert.ToHexString(SHA256.HashData(await File.ReadAllBytesAsync(_paths.CleanedCsv, ct)))[..12].ToLowerInvariant(); // 來源版本（檔案雜湊前 12 碼）
        var now = DateTimeOffset.Now.ToString("o", CultureInfo.InvariantCulture); // 建立時間
        var records = cleaned.Select(c => // 逐筆轉換
        {
            var r = new ListingRecord // 建立工作副本列
            {
                ListingKey = c.Id.ToString(CultureInfo.InvariantCulture), // 以 id 作為 listing_key
                Id = c.Id, HostId = c.HostId, Rating = c.Rating, RatingStatus = c.RatingStatus, // 識別與評分（評分不送入模型）
                SourceVersion = version, Revision = 1, UpdatedAt = now, // 版本資訊
            }; // 結束建立
            r.CopyFrom(c.ToDto()); // 複製 14 欄
            return r; // 回傳
        }).ToList(); // 轉清單
        await _store.WriteAllAsync(_paths.ListingsWorking, records, ct: ct); // 原子寫入
    }
}
