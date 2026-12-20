// =============================================================================
// CsvStore.cs
// 用途：CSV 單一寫入服務：檔案鎖、暫存寫入後原子替換、保留備份、依鍵防重、下載防公式注入
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 CSV 讀寫與編輯規則、QC7-05）
// 原則：UTF-8 BOM（Excel 可開）、InvariantCulture 數值；單一程序內以 SemaphoreSlim 鎖定，
//       多實例部署前需改為集中式檔案鎖
// =============================================================================

using System.Collections.Concurrent; // ConcurrentDictionary
using System.Globalization; // CultureInfo
using System.Text; // UTF8Encoding
using CsvHelper; // CsvReader / CsvWriter
using CsvHelper.Configuration; // CsvConfiguration
using CsvHelper.TypeConversion; // StringConverter

namespace Airbnb_Web.Services; // 命名空間：服務

/// <summary>CSV 讀寫與原子替換。</summary>
public sealed class CsvStore // 註冊為 Singleton
{
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> Locks = new(StringComparer.OrdinalIgnoreCase); // 每個檔案一把鎖
    private static readonly UTF8Encoding Utf8Bom = new(encoderShouldEmitUTF8Identifier: true); // UTF-8 BOM 編碼

    /// <summary>CsvHelper 共同設定（InvariantCulture、缺欄不擲例外以相容舊檔）。</summary>
    internal static CsvConfiguration Config => new(CultureInfo.InvariantCulture) // 建立設定
    {
        HeaderValidated = null, // 不因檔案多出欄位而失敗
        MissingFieldFound = null, // 缺少選填欄位時給預設值
        TrimOptions = TrimOptions.Trim, // 去除欄位首尾空白
    }; // 結束設定

    /// <summary>取得檔案鎖。</summary>
    private static SemaphoreSlim LockOf(string path) => Locks.GetOrAdd(Path.GetFullPath(path), _ => new SemaphoreSlim(1, 1)); // 依完整路徑取鎖

    /// <summary>讀取全部資料列（檔案不存在回傳空清單）。</summary>
    public async Task<List<T>> ReadAllAsync<T>(string path, CancellationToken ct = default) // 讀檔
    {
        var gate = LockOf(path); // 取得鎖
        await gate.WaitAsync(ct); // 等待鎖
        try // 確保釋放鎖
        {
            return ReadUnlocked<T>(path); // 讀取
        }
        finally // 釋放
        {
            gate.Release(); // 釋放鎖
        }
    }

    /// <summary>不加鎖讀取（呼叫端已持有鎖）。</summary>
    internal static List<T> ReadUnlocked<T>(string path) // 讀檔核心
    {
        if (!File.Exists(path)) return new List<T>(); // 不存在回傳空清單
        using var reader = new StreamReader(path, Utf8Bom, detectEncodingFromByteOrderMarks: true); // 開啟檔案（自動略過 BOM）
        using var csv = new CsvReader(reader, Config); // 建立 CSV 讀取器
        return csv.GetRecords<T>().ToList(); // 讀出全部資料列
    }

    /// <summary>覆寫整個檔案（暫存寫入後原子替換，並保留 .bak）。</summary>
    public async Task WriteAllAsync<T>(string path, IEnumerable<T> records, bool sanitize = false, CancellationToken ct = default) // 寫檔
    {
        var gate = LockOf(path); // 取得鎖
        await gate.WaitAsync(ct); // 等待鎖
        try // 確保釋放鎖
        {
            WriteUnlocked(path, records, sanitize); // 寫入
        }
        finally // 釋放
        {
            gate.Release(); // 釋放鎖
        }
    }

    /// <summary>附加資料列：依鍵防重（已存在的鍵略過），回傳實際新增筆數。</summary>
    public async Task<int> AppendAsync<T>(string path, IEnumerable<T> records, Func<T, string> keyOf, CancellationToken ct = default) // 附加
    {
        var gate = LockOf(path); // 取得鎖
        await gate.WaitAsync(ct); // 等待鎖
        try // 確保釋放鎖
        {
            var existing = ReadUnlocked<T>(path); // 讀取既有資料
            var keys = new HashSet<string>(existing.Select(keyOf)); // 既有鍵
            var added = new List<T>(); // 新增清單
            foreach (var r in records) // 逐筆檢查
            {
                if (keys.Add(keyOf(r))) added.Add(r); // 新鍵才加入（同時防止本次重複）
            }
            if (added.Count == 0) return 0; // 沒有新資料不寫檔
            WriteUnlocked(path, existing.Concat(added), sanitize: false); // 合併後原子寫入
            return added.Count; // 回傳新增筆數
        }
        finally // 釋放
        {
            gate.Release(); // 釋放鎖
        }
    }

    /// <summary>寫入核心：temp → File.Replace（保留 .bak）或 File.Move。</summary>
    internal static void WriteUnlocked<T>(string path, IEnumerable<T> records, bool sanitize) // 原子寫入
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!); // 確保資料夾存在
        var temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp"; // 暫存檔名（同資料夾，確保同磁碟可原子替換）
        try // 失敗時清除暫存
        {
            using (var writer = new StreamWriter(temp, false, Utf8Bom)) // 以 UTF-8 BOM 寫入暫存檔
            using (var csv = new CsvWriter(writer, Config)) // 建立 CSV 寫入器
            {
                if (sanitize) csv.Context.TypeConverterCache.AddConverter<string>(new SafeStringConverter()); // 下載檔啟用公式注入防護
                csv.WriteRecords(records); // 寫入全部資料列
            } // 關閉並排清
            if (File.Exists(path)) File.Replace(temp, path, path + ".bak", ignoreMetadataErrors: true); // 已存在：原子替換並保留備份
            else File.Move(temp, path); // 不存在：直接移入
        }
        finally // 清理
        {
            if (File.Exists(temp)) File.Delete(temp); // 刪除殘留暫存檔
        }
    }

    /// <summary>防公式注入：字串以 = + - @ Tab CR 開頭且不是數字時，前面加上單引號。</summary>
    internal static string? Sanitize(string? value) // 清理單一值
    {
        if (string.IsNullOrEmpty(value)) return value; // 空值不處理
        var first = value[0]; // 第一個字元
        var risky = first is '=' or '+' or '-' or '@' or '\t' or '\r'; // 是否為危險開頭
        if (!risky) return value; // 安全值原樣回傳
        if (double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out _)) return value; // 純數字（例如負經度）不處理
        return "'" + value; // 加上單引號使試算表視為文字
    }

    /// <summary>CsvHelper 字串轉換器：輸出時套用 Sanitize。</summary>
    private sealed class SafeStringConverter : StringConverter // 自訂轉換器
    {
        /// <summary>輸出字串時清理。</summary>
        public override string? ConvertToString(object? value, IWriterRow row, MemberMapData memberMapData) // 轉換
            => Sanitize(value as string); // 回傳清理後字串
    }
}
