using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace HooleyGPT.Data;

public static class C4Downloader
{
    private const int TotalC4Shards = 1024;
    private const string C4BaseUrl = "https://huggingface.co/datasets/allenai/c4/resolve/main/en";
    private const string HfRowsApi = "https://datasets-server.huggingface.co/rows";
    private const int ApiPageDelayMs = 350;

    private sealed class ProgressState
    {
        public int CurrentStage { get; set; } = 0; // 0 = C4, 1 = UltraChat, 2 = Gutenberg, 3 = Done
        public long TotalLinesWritten { get; set; } = 0;

        public int NextChunkFile { get; set; } = 1;
        public int NextRefinedFile { get; set; } = 1;

        public int C4NextRemoteShard { get; set; } = 0;
        public long UltraChatOffset { get; set; } = 0;
        public long GutenbergOffset { get; set; } = 0;
    }

    public static async Task DownloadAsync(string projectDir, long targetLines = 1_000_000, int linesPerChunk = 100_000)
    {
        string chunksDir = Path.Combine(projectDir, "Chunks");
        string refinedDir = Path.Combine(projectDir, "RefinedData");
        Directory.CreateDirectory(chunksDir);
        Directory.CreateDirectory(refinedDir);

        string progressPath = Path.Combine(projectDir, "progress.json");
        var state = File.Exists(progressPath)
            ? JsonSerializer.Deserialize<ProgressState>(File.ReadAllText(progressPath)) ?? new ProgressState()
            : new ProgressState();

        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("HooleyGPT/1.0");

        string? hfToken = Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrWhiteSpace(hfToken))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", hfToken.Trim());
            Console.WriteLine("Using HF_TOKEN for authenticated Hugging Face requests.");
        }
        else
        {
            Console.WriteLine("No HF_TOKEN found. Using anonymous rate limits (set HF_TOKEN env var for higher limits).");
        }

        Console.WriteLine($"Starting multi-dataset download (global target: {targetLines:N0} lines, resuming at {state.TotalLinesWritten:N0})...");

        // Stage 0: AllenAI C4 -> Chunks/*.txt
        if (state.CurrentStage == 0 && state.TotalLinesWritten < targetLines)
        {
            long stageTarget = ComputeStageTarget(state.TotalLinesWritten, targetLines, remainingDatasets: 3);
            Console.WriteLine($"\n[Stage 1/3] C4 -> target global lines: {stageTarget:N0}");
            await DownloadC4Async(http, chunksDir, progressPath, state, stageTarget, linesPerChunk);
            state.CurrentStage = 1;
            SaveProgress(progressPath, state);
        }

        // Stage 1: HuggingFaceH4/ultrachat_200k (train_sft) -> RefinedData/*.jsonl
        if (state.CurrentStage == 1 && state.TotalLinesWritten < targetLines)
        {
            long stageTarget = ComputeStageTarget(state.TotalLinesWritten, targetLines, remainingDatasets: 2);
            Console.WriteLine($"\n[Stage 2/3] UltraChat 200k -> target global lines: {stageTarget:N0}");
            await DownloadUltraChatAsync(http, refinedDir, progressPath, state, stageTarget, linesPerChunk);
            state.CurrentStage = 2;
            SaveProgress(progressPath, state);
        }

        // Stage 2: common-pile/project_gutenberg (train) -> Chunks/*.txt
        if (state.CurrentStage == 2 && state.TotalLinesWritten < targetLines)
        {
            long stageTarget = targetLines;
            Console.WriteLine($"\n[Stage 3/3] Project Gutenberg -> target global lines: {stageTarget:N0}");
            await DownloadGutenbergAsync(http, chunksDir, progressPath, state, stageTarget, linesPerChunk);
            state.CurrentStage = 3;
            SaveProgress(progressPath, state);
        }

        Console.WriteLine($"\nAll dataset downloads complete. Total global lines written: {state.TotalLinesWritten:N0}");
    }

    private static long ComputeStageTarget(long currentTotal, long globalTarget, int remainingDatasets)
    {
        long remaining = Math.Max(0, globalTarget - currentTotal);
        long quota = (remaining + remainingDatasets - 1) / remainingDatasets;
        return Math.Min(globalTarget, currentTotal + quota);
    }

    private static async Task DownloadC4Async(
        HttpClient http,
        string chunksDir,
        string progressPath,
        ProgressState state,
        long stageTarget,
        int linesPerChunk)
    {
        int linesInCurrentChunk = 0;
        string currentChunkPath = Path.Combine(chunksDir, $"data_{state.NextChunkFile:D5}.txt");
        StreamWriter? writer = new(currentChunkPath, append: true, Encoding.UTF8);

        try
        {
            while (state.TotalLinesWritten < stageTarget && state.C4NextRemoteShard < TotalC4Shards)
            {
                string url = $"{C4BaseUrl}/c4-train.{state.C4NextRemoteShard:D5}-of-{TotalC4Shards:D5}.json.gz";
                Console.WriteLine($"  Streaming C4 shard {state.C4NextRemoteShard:D5}...");

                using var response = await GetStreamWithRetryAsync(http, url);
                if (response == null)
                    throw new HttpRequestException($"Failed to download C4 shard after retries: {url}");

                await using var netStream = await response.Content.ReadAsStreamAsync();
                await using var gzip = new GZipStream(netStream, CompressionMode.Decompress);
                using var reader = new StreamReader(gzip, Encoding.UTF8);

                string? line;
                while ((line = await reader.ReadLineAsync()) != null && state.TotalLinesWritten < stageTarget)
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;

                    string? text = null;
                    try
                    {
                        using var doc = JsonDocument.Parse(line);
                        if (doc.RootElement.TryGetProperty("text", out var prop))
                            text = prop.GetString();
                    }
                    catch (JsonException) { continue; }

                    if (string.IsNullOrWhiteSpace(text)) continue;

                    string cleaned = text.Replace("\r\n", "\n").Replace("\r", "\n").TrimEnd('\n');
                    await writer.WriteLineAsync(cleaned);

                    linesInCurrentChunk++;
                    state.TotalLinesWritten++;

                    if (linesInCurrentChunk >= linesPerChunk)
                    {
                        await RotateWriterAsync(writer, currentChunkPath, state.TotalLinesWritten);
                        state.NextChunkFile++;
                        linesInCurrentChunk = 0;
                        currentChunkPath = Path.Combine(chunksDir, $"data_{state.NextChunkFile:D5}.txt");
                        writer = new StreamWriter(currentChunkPath, append: false, Encoding.UTF8);
                        SaveProgress(progressPath, state);
                    }
                }

                state.C4NextRemoteShard++;
                SaveProgress(progressPath, state);
            }
        }
        finally
        {
            writer?.Flush();
            writer?.Dispose();
            SaveProgress(progressPath, state);
        }
    }

    private static async Task DownloadUltraChatAsync(
        HttpClient http,
        string refinedDir,
        string progressPath,
        ProgressState state,
        long stageTarget,
        int linesPerChunk)
    {
        const int pageSize = 100;
        int linesInCurrentFile = 0;
        string currentPath = Path.Combine(refinedDir, $"ultrachat_{state.NextRefinedFile:D5}.jsonl");
        StreamWriter? writer = new(currentPath, append: true, Encoding.UTF8);

        try
        {
            while (state.TotalLinesWritten < stageTarget)
            {
                string url = $"{HfRowsApi}?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft&offset={state.UltraChatOffset}&length={pageSize}";
                using var doc = await GetJsonWithRetryAsync(http, url);
                if (doc == null || !doc.RootElement.TryGetProperty("rows", out var rows) || rows.GetArrayLength() == 0)
                {
                    Console.WriteLine("  UltraChat reached end of dataset.");
                    break;
                }

                foreach (var item in rows.EnumerateArray())
                {
                    if (state.TotalLinesWritten >= stageTarget) break;
                    if (!item.TryGetProperty("row", out var row)) continue;
                    if (!row.TryGetProperty("messages", out var messages) || messages.ValueKind != JsonValueKind.Array) continue;

                    string? pendingUser = null;
                    foreach (var msg in messages.EnumerateArray())
                    {
                        if (state.TotalLinesWritten >= stageTarget) break;

                        string role = msg.TryGetProperty("role", out var r) ? r.GetString() ?? "" : "";
                        string content = msg.TryGetProperty("content", out var c) ? c.GetString() ?? "" : "";
                        if (string.IsNullOrWhiteSpace(content)) continue;

                        if (role.Equals("user", StringComparison.OrdinalIgnoreCase))
                        {
                            pendingUser = content.Trim();
                        }
                        else if (role.Equals("assistant", StringComparison.OrdinalIgnoreCase) && pendingUser != null)
                        {
                            string jsonLine = JsonSerializer.Serialize(new
                            {
                                user = pendingUser,
                                assistant = content.Trim()
                            });

                            await writer.WriteLineAsync(jsonLine);
                            pendingUser = null;
                            linesInCurrentFile++;
                            state.TotalLinesWritten++;

                            if (linesInCurrentFile >= linesPerChunk)
                            {
                                await RotateWriterAsync(writer, currentPath, state.TotalLinesWritten);
                                state.NextRefinedFile++;
                                linesInCurrentFile = 0;
                                currentPath = Path.Combine(refinedDir, $"ultrachat_{state.NextRefinedFile:D5}.jsonl");
                                writer = new StreamWriter(currentPath, append: false, Encoding.UTF8);
                                SaveProgress(progressPath, state);
                            }
                        }
                    }
                }

                state.UltraChatOffset += rows.GetArrayLength();
                if (state.UltraChatOffset % 1000 == 0)
                    Console.WriteLine($"  UltraChat offset {state.UltraChatOffset:N0} | Global lines: {state.TotalLinesWritten:N0}");
                SaveProgress(progressPath, state);

                await Task.Delay(ApiPageDelayMs);
            }
        }
        finally
        {
            writer?.Flush();
            writer?.Dispose();
            SaveProgress(progressPath, state);
        }
    }

    private static async Task DownloadGutenbergAsync(
        HttpClient http,
        string chunksDir,
        string progressPath,
        ProgressState state,
        long stageTarget,
        int linesPerChunk)
    {
        const int pageSize = 20;
        int linesInCurrentChunk = 0;
        string currentChunkPath = Path.Combine(chunksDir, $"data_{state.NextChunkFile:D5}.txt");
        StreamWriter? writer = new(currentChunkPath, append: true, Encoding.UTF8);

        try
        {
            while (state.TotalLinesWritten < stageTarget)
            {
                string url = $"{HfRowsApi}?dataset=common-pile%2Fproject_gutenberg&config=default&split=train&offset={state.GutenbergOffset}&length={pageSize}";
                using var doc = await GetJsonWithRetryAsync(http, url);
                if (doc == null || !doc.RootElement.TryGetProperty("rows", out var rows) || rows.GetArrayLength() == 0)
                {
                    Console.WriteLine("  Project Gutenberg reached end of dataset.");
                    break;
                }

                foreach (var item in rows.EnumerateArray())
                {
                    if (state.TotalLinesWritten >= stageTarget) break;
                    if (!item.TryGetProperty("row", out var row)) continue;
                    if (!row.TryGetProperty("text", out var textProp)) continue;

                    string? text = textProp.GetString();
                    if (string.IsNullOrWhiteSpace(text)) continue;

                    using var sr = new StringReader(text);
                    string? bookLine;
                    while ((bookLine = sr.ReadLine()) != null && state.TotalLinesWritten < stageTarget)
                    {
                        if (string.IsNullOrWhiteSpace(bookLine)) continue;

                        await writer.WriteLineAsync(bookLine.Trim());
                        linesInCurrentChunk++;
                        state.TotalLinesWritten++;

                        if (linesInCurrentChunk >= linesPerChunk)
                        {
                            await RotateWriterAsync(writer, currentChunkPath, state.TotalLinesWritten);
                            state.NextChunkFile++;
                            linesInCurrentChunk = 0;
                            currentChunkPath = Path.Combine(chunksDir, $"data_{state.NextChunkFile:D5}.txt");
                            writer = new StreamWriter(currentChunkPath, append: false, Encoding.UTF8);
                            SaveProgress(progressPath, state);
                        }
                    }
                }

                state.GutenbergOffset += rows.GetArrayLength();
                Console.WriteLine($"  Gutenberg offset {state.GutenbergOffset:N0} | Global lines: {state.TotalLinesWritten:N0}");
                SaveProgress(progressPath, state);

                await Task.Delay(ApiPageDelayMs);
            }
        }
        finally
        {
            writer?.Flush();
            writer?.Dispose();
            SaveProgress(progressPath, state);
        }
    }

    private static async Task RotateWriterAsync(StreamWriter writer, string path, long totalLines)
    {
        await writer.FlushAsync();
        writer.Dispose();
        Console.WriteLine($"  -> Completed {path} ({totalLines:N0} total global lines)");
    }

    private static async Task<HttpResponseMessage?> GetStreamWithRetryAsync(HttpClient http, string url, int maxRetries = 8)
    {
        for (int attempt = 1; attempt <= maxRetries; attempt++)
        {
            var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead);
            if (response.IsSuccessStatusCode)
                return response;

            if (response.StatusCode == HttpStatusCode.TooManyRequests || (int)response.StatusCode >= 500)
            {
                TimeSpan delay = GetRetryDelay(response, attempt);
                Console.WriteLine($"  HTTP {(int)response.StatusCode} from HF. Waiting {delay.TotalSeconds:F0}s (attempt {attempt}/{maxRetries})...");
                response.Dispose();
                await Task.Delay(delay);
                continue;
            }

            response.EnsureSuccessStatusCode();
        }

        return null;
    }

    private static async Task<JsonDocument?> GetJsonWithRetryAsync(HttpClient http, string url, int maxRetries = 8)
    {
        for (int attempt = 1; attempt <= maxRetries; attempt++)
        {
            using var response = await http.GetAsync(url);

            if (response.IsSuccessStatusCode)
            {
                await using var stream = await response.Content.ReadAsStreamAsync();
                return await JsonDocument.ParseAsync(stream);
            }

            if (response.StatusCode == HttpStatusCode.TooManyRequests || (int)response.StatusCode >= 500)
            {
                TimeSpan delay = GetRetryDelay(response, attempt);
                Console.WriteLine($"  HTTP {(int)response.StatusCode} from HF API. Waiting {delay.TotalSeconds:F0}s (attempt {attempt}/{maxRetries})...");
                await Task.Delay(delay);
                continue;
            }

            response.EnsureSuccessStatusCode();
        }

        return null;
    }

    private static TimeSpan GetRetryDelay(HttpResponseMessage response, int attempt)
    {
        if (response.Headers.RetryAfter != null)
        {
            if (response.Headers.RetryAfter.Delta.HasValue)
                return response.Headers.RetryAfter.Delta.Value + TimeSpan.FromSeconds(1);

            if (response.Headers.RetryAfter.Date.HasValue)
            {
                var diff = response.Headers.RetryAfter.Date.Value - DateTimeOffset.UtcNow;
                if (diff > TimeSpan.Zero)
                    return diff + TimeSpan.FromSeconds(1);
            }
        }

        int backoffSeconds = Math.Min(120, 10 * (1 << Math.Min(attempt - 1, 4)));
        return TimeSpan.FromSeconds(backoffSeconds);
    }

    private static void SaveProgress(string path, ProgressState state)
    {
        File.WriteAllText(path, JsonSerializer.Serialize(state, new JsonSerializerOptions { WriteIndented = true }));
    }
}