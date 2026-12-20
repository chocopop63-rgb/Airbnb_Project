// =============================================================================
// ServiceTests.cs
// 用途：路徑白名單、批次 CSV 解析、snake_case 欄位對應、Step 6 報表讀取（實際檔案）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 防路徑穿越、QC7-04、QC7-07）
// =============================================================================

using Airbnb_Web.Models; // 設定
using Airbnb_Web.Services; // 服務

namespace Airbnb_Web.Tests; // 命名空間：測試

/// <summary>服務層測試。</summary>
public sealed class ServiceTests // 測試類別
{
    /// <summary>指向實際專案的 AppPaths（由測試輸出資料夾往上找到 Airbnb_Web）。</summary>
    private static AppPaths RealPaths() // 建立路徑
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory); // 測試輸出資料夾
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "Airbnb_Web.csproj"))) dir = dir.Parent; // 往上找網站專案
        Assert.NotNull(dir); // 必須找到
        return new AppPaths(new DataPathOptions { TrainingRoot = "../Airbnb_DataCleaning", RunId = "20261220_211228", AppDataRoot = "App_Data" }, dir!.FullName); // 與 appsettings 相同
    }

    [Theory] // 非法 ID 一律拒絕（防路徑穿越）
    [InlineData("../../etc/passwd")] // 相對路徑
    [InlineData("ABCDEF0123456789ABCDEF0123456789")] // 大寫（非伺服器產生格式）
    [InlineData("")] // 空字串
    [InlineData("0123456789abcdef0123456789abcde")] // 31 位
    public void RequireId_RejectsUnsafe(string id) => Assert.Throws<ArgumentException>(() => AppPaths.RequireId(id)); // 擲例外

    [Fact] // 合法 GUID 通過
    public void RequireId_AcceptsGuid() // 測試
    {
        var id = Guid.NewGuid().ToString("N"); // 伺服器格式
        Assert.Equal(id, AppPaths.RequireId(id)); // 原樣回傳
    }

    [Theory] // 圖檔白名單
    [InlineData("01_roc_validation.png", true)] // 合法
    [InlineData("08_test_selected.png", true)] // 合法
    [InlineData("../qc_report.csv", false)] // 路徑穿越
    [InlineData("09_other.png", false)] // 非報告圖
    [InlineData("01_roc_validation.png/../x", false)] // 夾帶路徑
    public void FigureWhitelist(string name, bool ok) => Assert.Equal(ok, MetricsReportService.IsAllowedFigure(name)); // 比對結果

    [Fact] // 批次解析：缺欄、額外欄、數值轉換、rating 被忽略
    public void BatchParse_HandlesColumns() // 測試
    {
        var path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".csv"); // 暫存檔
        File.WriteAllText(path, BatchPredictionService.TemplateCsv().TrimEnd() + "\r\n1,2,40.7,-73.9,$120,,30,1,365,,,Queens,Astoria,Private room,No License,1\r\n"); // 範本 + 一列非法價格
        try // 確保刪除
        {
            var (rows, missing, extra) = BatchPredictionService.Parse(path); // 解析
            Assert.Empty(missing); // 不缺欄
            Assert.Empty(extra); // 無額外欄
            Assert.Equal(2, rows.Count); // 兩列
            Assert.Equal(120L, rows[0].Listing["price"]); // 整數轉換
            Assert.Equal(-73.90926, rows[0].Listing["longitude"]); // 小數轉換（InvariantCulture）
            Assert.Equal("$120", rows[1].Listing["price"]); // 無法解析保留字串交由 API 回報
            Assert.Null(rows[1].Listing["baths"]); // 空值 → null
            Assert.Equal(1L, rows[1].Id); // id 追溯
        }
        finally { File.Delete(path); } // 刪除暫存檔
    }

    [Fact] // 缺少必要欄位、rating 列為額外欄位
    public void BatchParse_ReportsMissingAndLeakage() // 測試
    {
        var path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".csv"); // 暫存檔
        File.WriteAllText(path, "latitude,longitude,rating\r\n40.7,-73.9,4.9\r\n"); // 缺 12 欄、含 rating
        try // 確保刪除
        {
            var (_, missing, extra) = BatchPredictionService.Parse(path); // 解析
            Assert.Equal(12, missing.Count); // 缺 12 欄
            Assert.Contains("rating", extra); // rating 被忽略
        }
        finally { File.Delete(path); } // 刪除暫存檔
    }

    [Theory] // API field_errors → 表單屬性
    [InlineData("is_Studio", "IsStudio")] // 大小寫混合
    [InlineData("availability_365", "Availability365")] // 數字
    [InlineData("calculated_host_listings_count", "CalculatedHostListingsCount")] // 多段
    public void SnakeToPascal(string snake, string pascal) => Assert.Equal(pascal, ModelStateExtensions.ToPascal(snake)); // 比對結果

    [Fact] // QC7-07：儀表板讀取的數字與 Step 6 報告一致
    public void MetricsReport_ReadsStep6() // 測試
    {
        var paths = RealPaths(); // 實際路徑
        if (!Directory.Exists(paths.Step6ReportDir)) return; // 無報告時略過（例如 CI 無資料）
        var data = new MetricsReportService(paths).Get(); // 讀取
        Assert.Equal(4, data.ModelComparison.Count); // 4 個候選
        var top = data.ModelComparison[0]; // 第 1 名
        Assert.Equal("A1-M03-A", top.S("experiment_id")); // 選定模型
        Assert.True(top.B("selected")); // 標記選定
        Assert.Equal(0.22, top.D("threshold_low"), 6); // 閾值
        Assert.True(data.TestReused); // Test 重用已標示
        Assert.Equal(3752, data.PredictRows); // Predict 筆數
        Assert.Equal(8, data.Figures.Count); // 8 張報告圖
        Assert.Equal(4, data.ValidationBest.Count); // 每個候選一列 tuned_best
    }
}
