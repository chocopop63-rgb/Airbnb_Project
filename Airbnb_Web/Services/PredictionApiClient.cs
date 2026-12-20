// =============================================================================
// PredictionApiClient.cs
// 用途：呼叫 Python 內部推論 API 的 typed HttpClient（/api/v1、JSON snake_case）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.3 Services、7.8 REST API）
// 原則：瀏覽器不直接存取 Python 或模型檔；錯誤轉為 PredictionApiException 供 Controller 顯示
// =============================================================================

using System.Net; // HttpStatusCode
using System.Net.Http.Json; // PostAsJsonAsync / ReadFromJsonAsync
using System.Text.Json; // JsonSerializerOptions
using System.Text.Json.Serialization; // JsonIgnoreCondition
using Airbnb_Web.Models.DTOs; // DTO
using Microsoft.Extensions.Caching.Memory; // IMemoryCache

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>推論 API 呼叫失敗。</summary>
public sealed class PredictionApiException : Exception // 自訂例外
{
    public int StatusCode { get; } // HTTP 狀態碼
    public ApiErrorDto Error { get; } // API 錯誤內容

    /// <summary>建立例外。</summary>
    public PredictionApiException(int statusCode, ApiErrorDto error) : base(error.Message) // 呼叫父類別
    {
        StatusCode = statusCode; // 保存狀態碼
        Error = error; // 保存錯誤內容
    }
}

/// <summary>Python 推論 API 的 typed HttpClient。</summary>
public sealed class PredictionApiClient // 由 AddHttpClient 註冊
{
    /// <summary>JSON 選項：snake_case、忽略 null 以外的預設值不省略。</summary>
    public static readonly JsonSerializerOptions JsonOptions = new() // 共用序列化設定
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower, // 屬性名稱轉 snake_case
        DictionaryKeyPolicy = null, // 字典鍵保持原樣（14 欄鍵已是 snake_case）
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull, // 省略 null 的選填欄位（例如 experiment_id）
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals, // 容許特殊浮點字面值
    }; // 結束設定

    private const string ModelsCacheKey = "prediction-api-models"; // 模型清單快取鍵
    private readonly HttpClient _http; // HttpClient
    private readonly IMemoryCache _cache; // 記憶體快取

    /// <summary>注入 HttpClient 與快取。</summary>
    public PredictionApiClient(HttpClient http, IMemoryCache cache) // 建構子
    {
        _http = http; // 保存 HttpClient
        _cache = cache; // 保存快取
    }

    /// <summary>GET /health/ready：是否就緒（連線失敗回傳 false）。</summary>
    public async Task<bool> IsReadyAsync(CancellationToken ct = default) // 就緒檢查
    {
        try // 捕捉連線錯誤
        {
            using var resp = await _http.GetAsync("health/ready", ct); // 呼叫 API
            return resp.IsSuccessStatusCode; // 200 即就緒
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException) // 連線失敗或逾時
        {
            return false; // 視為未就緒
        }
    }

    /// <summary>GET /api/v1/models（快取 5 分鐘；註冊表啟動後唯讀）。</summary>
    public async Task<ModelsResponseDto> GetModelsAsync(CancellationToken ct = default) // 模型清單
    {
        if (_cache.TryGetValue(ModelsCacheKey, out ModelsResponseDto? cached) && cached is not null) return cached; // 命中快取
        var models = await SendAsync<ModelsResponseDto>(HttpMethod.Get, "api/v1/models", null, ct); // 呼叫 API
        _cache.Set(ModelsCacheKey, models, TimeSpan.FromMinutes(5)); // 寫入快取
        return models; // 回傳
    }

    /// <summary>POST /api/v1/predict。</summary>
    public Task<PredictResponseDto> PredictAsync(PredictRequestDto req, CancellationToken ct = default) // 單筆推論
        => SendAsync<PredictResponseDto>(HttpMethod.Post, "api/v1/predict", req, ct); // 呼叫 API

    /// <summary>POST /api/v1/predict/batch。</summary>
    public Task<BatchResponseDto> PredictBatchAsync(BatchRequestDto req, CancellationToken ct = default) // 批次推論
        => SendAsync<BatchResponseDto>(HttpMethod.Post, "api/v1/predict/batch", req, ct); // 呼叫 API

    /// <summary>POST /api/v1/simulate。</summary>
    public Task<SimulateResponseDto> SimulateAsync(SimulateRequestDto req, CancellationToken ct = default) // 條件模擬
        => SendAsync<SimulateResponseDto>(HttpMethod.Post, "api/v1/simulate", req, ct); // 呼叫 API

    /// <summary>POST /api/v1/explain。</summary>
    public Task<ExplainResponseDto> ExplainAsync(ExplainRequestDto req, CancellationToken ct = default) // XAI
        => SendAsync<ExplainResponseDto>(HttpMethod.Post, "api/v1/explain", req, ct); // 呼叫 API

    /// <summary>送出請求並解析回應；非 2xx 轉為 PredictionApiException。</summary>
    private async Task<T> SendAsync<T>(HttpMethod method, string path, object? body, CancellationToken ct) // 共用送出
    {
        HttpResponseMessage resp; // 回應
        try // 捕捉連線錯誤
        {
            using var request = new HttpRequestMessage(method, path); // 建立請求
            if (body is not null) request.Content = JsonContent.Create(body, body.GetType(), options: JsonOptions); // 加入 JSON 內容
            request.Headers.Add("X-Request-ID", Guid.NewGuid().ToString()); // 追蹤 ID
            resp = await _http.SendAsync(request, ct); // 送出
        }
        catch (TaskCanceledException) when (!ct.IsCancellationRequested) // 逾時（非使用者取消）
        {
            throw new PredictionApiException(504, new ApiErrorDto { ErrorCode = "API_TIMEOUT", Message = "推論服務逾時，請稍後重試" }); // 轉為例外
        }
        catch (HttpRequestException) // 連線失敗
        {
            throw new PredictionApiException(503, new ApiErrorDto { ErrorCode = "API_UNAVAILABLE", Message = "無法連線推論服務，請確認 Python API 已啟動" }); // 轉為例外
        }
        using (resp) // 確保釋放回應
        {
            if (resp.IsSuccessStatusCode) // 2xx
            {
                return (await resp.Content.ReadFromJsonAsync<T>(JsonOptions, ct))!; // 解析並回傳
            }
            ApiErrorDto error; // 錯誤內容
            try // 嘗試解析錯誤格式
            {
                error = await resp.Content.ReadFromJsonAsync<ApiErrorDto>(JsonOptions, ct) ?? new ApiErrorDto(); // 解析
            }
            catch (JsonException) // 非 JSON
            {
                error = new ApiErrorDto { ErrorCode = "API_ERROR", Message = $"推論服務回應 {(int)resp.StatusCode}" }; // 一般錯誤
            }
            if (string.IsNullOrEmpty(error.Message)) error.Message = resp.StatusCode == HttpStatusCode.ServiceUnavailable ? "模型未就緒" : "推論服務錯誤"; // 補預設訊息
            throw new PredictionApiException((int)resp.StatusCode, error); // 擲出
        }
    }
}
