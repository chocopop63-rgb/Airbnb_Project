// =============================================================================
// CsvStoreTests.cs
// 用途：驗證 CSV 單一寫入服務：往返一致、原子替換保留 .bak、依鍵防重、下載檔公式注入防護、並行附加不遺失
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（QC7-05 CSV 寫入）
// =============================================================================

using Airbnb_Web.Models; // CSV 資料列
using Airbnb_Web.Services; // CsvStore

namespace Airbnb_Web.Tests; // 命名空間：測試

/// <summary>CsvStore 測試。</summary>
public sealed class CsvStoreTests : IDisposable // 每個測試使用獨立暫存資料夾
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "airbnb_web_tests_" + Guid.NewGuid().ToString("N")); // 暫存資料夾
    private readonly CsvStore _store = new(); // 受測服務

    /// <summary>測試結束刪除暫存資料夾。</summary>
    public void Dispose() { if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true); } // 清理

    /// <summary>建立測試用歷史列。</summary>
    private static HistoryRecord H(string request, int row, string warn = "") => new() // 建立資料列
    {
        PredictionId = Guid.NewGuid().ToString("N"), RequestId = request, RowNumber = row, CreatedAt = "2026-12-20T21:00:00+08:00", // 識別
        Source = "batch", ExperimentId = "A1-M03-A", RunId = "20261220_211228", ProbLow = 0.123456789, ProbHigh = 0.876543211, // 模型與機率
        PredictedRatingLabel = 1, ThresholdLow = 0.22, Calibration = "raw", Status = "success", WarningCodes = warn, // 類別與警示
    }; // 結束建立

    [Fact] // 往返一致（含小數精度、InvariantCulture）
    public async Task WriteThenRead_RoundTrips() // 測試
    {
        var path = Path.Combine(_dir, "h.csv"); // 檔案路徑
        await _store.WriteAllAsync(path, new[] { H("r1", 0), H("r1", 1) }); // 寫入兩筆
        var rows = await _store.ReadAllAsync<HistoryRecord>(path); // 讀回
        Assert.Equal(2, rows.Count); // 筆數一致
        Assert.Equal(0.123456789, rows[0].ProbLow, 12); // 機率精度一致
        var bytes = await File.ReadAllBytesAsync(path); // 原始位元組
        Assert.True(bytes.Length > 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF); // UTF-8 BOM
    }

    [Fact] // 覆寫時保留 .bak 且不留暫存檔
    public async Task Overwrite_KeepsBackup_NoTempLeft() // 測試
    {
        var path = Path.Combine(_dir, "h.csv"); // 檔案路徑
        await _store.WriteAllAsync(path, new[] { H("a", 0) }); // 第一次寫入
        await _store.WriteAllAsync(path, new[] { H("b", 0), H("b", 1) }); // 第二次覆寫
        Assert.True(File.Exists(path + ".bak")); // 有備份
        Assert.Single(await _store.ReadAllAsync<HistoryRecord>(path + ".bak")); // 備份為上一版
        Assert.Empty(Directory.GetFiles(_dir, "*.tmp")); // 無殘留暫存檔
    }

    [Fact] // 依 request_id + row_number 防重
    public async Task Append_SkipsDuplicateKeys() // 測試
    {
        var path = Path.Combine(_dir, "h.csv"); // 檔案路徑
        string Key(HistoryRecord h) => $"{h.RequestId}#{h.RowNumber}"; // 防重鍵
        Assert.Equal(2, await _store.AppendAsync(path, new[] { H("job", 0), H("job", 1) }, Key)); // 第一次新增 2 筆
        Assert.Equal(1, await _store.AppendAsync(path, new[] { H("job", 1), H("job", 2), H("job", 2) }, Key)); // 重送只新增 1 筆
        Assert.Equal(3, (await _store.ReadAllAsync<HistoryRecord>(path)).Count); // 總數 3
    }

    [Fact] // 並行附加不遺失資料
    public async Task ConcurrentAppend_LosesNothing() // 測試
    {
        var path = Path.Combine(_dir, "h.csv"); // 檔案路徑
        await Task.WhenAll(Enumerable.Range(0, 20).Select(i => _store.AppendAsync(path, new[] { H("c" + i, 0) }, h => h.RequestId))); // 20 個並行寫入
        Assert.Equal(20, (await _store.ReadAllAsync<HistoryRecord>(path)).Count); // 全部保留
    }

    [Theory] // 公式注入防護
    [InlineData("=HYPERLINK(\"x\")", "'=HYPERLINK(\"x\")")] // 等號開頭
    [InlineData("+cmd", "'+cmd")] // 加號開頭
    [InlineData("@SUM(A1)", "'@SUM(A1)")] // @ 開頭
    [InlineData("-73.95", "-73.95")] // 負數不處理
    [InlineData("Queens", "Queens")] // 一般文字不處理
    public void Sanitize_PrefixesFormulas(string input, string expected) // 測試
        => Assert.Equal(expected, CsvStore.Sanitize(input)); // 比對結果

    [Fact] // 下載檔實際寫出時套用防護
    public async Task WriteSanitized_EscapesStringCells() // 測試
    {
        var path = Path.Combine(_dir, "e.csv"); // 檔案路徑
        await _store.WriteAllAsync(path, new[] { H("r", 0, "=1+1") }, sanitize: true); // 寫入含公式的字串
        var text = await File.ReadAllTextAsync(path); // 讀出文字
        Assert.Contains("'=1+1", text); // 已加上單引號
    }
}
