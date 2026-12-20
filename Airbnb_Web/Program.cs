// =============================================================================
// Program.cs
// 用途：Airbnb Step 7 網頁應用進入點：DI、MVC、typed HttpClient、設定繫結、上傳限制、錯誤處理
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.3 Program.cs：DI、MVC、HttpClient、設定）
// 原則：不使用資料庫（無 EF Core / DbContext / 連線字串）；CSV 由單一寫入服務管理
// =============================================================================

using System.Globalization; // CultureInfo
using Airbnb_Web.Models; // 設定類別
using Airbnb_Web.Services; // 服務
using Microsoft.AspNetCore.Http.Features; // FormOptions
using Microsoft.AspNetCore.Localization; // RequestLocalizationOptions
using Microsoft.Extensions.Options; // IOptions

var builder = WebApplication.CreateBuilder(args); // 建立主機建構器

builder.Services.Configure<PredictionApiOptions>(builder.Configuration.GetSection(PredictionApiOptions.Section)); // 繫結 API 設定
builder.Services.Configure<DataPathOptions>(builder.Configuration.GetSection(DataPathOptions.Section)); // 繫結資料路徑
builder.Services.Configure<LimitOptions>(builder.Configuration.GetSection(LimitOptions.Section)); // 繫結資源限制

var limits = builder.Configuration.GetSection(LimitOptions.Section).Get<LimitOptions>() ?? new LimitOptions(); // 讀取限制（設定上傳上限用）
builder.Services.Configure<FormOptions>(o => o.MultipartBodyLengthLimit = limits.MaxUploadBytes + 64 * 1024); // 表單上傳上限（含邊界餘量）
builder.WebHost.ConfigureKestrel(o => o.Limits.MaxRequestBodySize = limits.MaxUploadBytes + 1024 * 1024); // Kestrel 請求大小上限

builder.Services.AddControllersWithViews(o => // 註冊 MVC
    o.SuppressImplicitRequiredAttributeForNonNullableReferenceTypes = true); // 必填只依明確的 [Required]（隱藏欄位如 ListingKey 可為空）
var onHuggingFace = !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("SPACE_ID")); // 是否執行於 Hugging Face Spaces（平台會設定 SPACE_ID）
if (onHuggingFace) // Spaces 會把網站嵌入 huggingface.co 的 iframe，且由平台負責 HTTPS
{
    builder.Services.AddAntiforgery(o => // 調整防偽 Cookie 以支援 iframe
    {
        o.SuppressXFrameOptionsHeader = true; // 不送 X-Frame-Options，允許被 huggingface.co 嵌入
        o.Cookie.SameSite = SameSiteMode.None; // 跨站 iframe 需 SameSite=None
        o.Cookie.SecurePolicy = CookieSecurePolicy.Always; // SameSite=None 必須搭配 Secure（瀏覽器端為 HTTPS）
        o.Cookie.Extensions.Add("Partitioned"); // CHIPS：第三方 Cookie 受限的瀏覽器仍可在 iframe 內使用
    }); // 結束設定
}
builder.Services.AddMemoryCache(); // 記憶體快取（模型清單）
builder.Services.AddSingleton<AppPaths>(); // 路徑解析
builder.Services.AddSingleton<CsvStore>(); // CSV 單一寫入服務
builder.Services.AddSingleton<ListingCsvService>(); // 房源工作副本
builder.Services.AddSingleton<HistoryCsvService>(); // 歷史與快照
builder.Services.AddSingleton<MetricsReportService>(); // Step 6 報表
builder.Services.AddScoped<BatchPredictionService>(); // 批次預測
builder.Services.AddScoped<MapDataService>(); // 地圖資料

builder.Services.AddHttpClient<PredictionApiClient>((sp, http) => // 註冊 typed HttpClient
{
    var o = sp.GetRequiredService<IOptions<PredictionApiOptions>>().Value; // 讀取 API 設定
    http.BaseAddress = new Uri(o.BaseUrl); // 基底位址
    http.Timeout = TimeSpan.FromSeconds(o.TimeoutSeconds); // 逾時
}); // 結束註冊

var app = builder.Build(); // 建立應用程式

var culture = new CultureInfo("zh-TW"); // 介面文化（小數點為「.」）
app.UseRequestLocalization(new RequestLocalizationOptions // 固定請求文化
{
    DefaultRequestCulture = new RequestCulture(culture), // 預設文化
    SupportedCultures = new[] { culture }, // 支援文化
    SupportedUICultures = new[] { culture }, // 支援 UI 文化
}); // 結束設定

if (!app.Environment.IsDevelopment()) // 正式環境
{
    app.UseExceptionHandler("/Home/Error"); // 統一錯誤頁（不顯示例外細節）
    app.UseHsts(); // HSTS
}

if (!onHuggingFace) app.UseHttpsRedirection(); // HTTP 轉 HTTPS（Spaces 由平台終止 TLS，容器內為 HTTP，不需轉址）
app.UseRouting(); // 路由
app.UseAuthorization(); // 授權（本專案 Authentication=None）
app.MapStaticAssets(); // 靜態資源（wwwroot；App_Data 不在其中，不可直接存取）

app.MapControllerRoute( // 預設路由
    name: "default", // 路由名稱
    pattern: "{controller=Home}/{action=Index}/{id?}") // 路由樣板
    .WithStaticAssets(); // 套用靜態資源指紋

app.Run(); // 啟動
