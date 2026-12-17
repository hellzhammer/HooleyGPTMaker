using System.Runtime.InteropServices;
using System.Text.Json;
using HooleyGPT.Tokenization;

namespace HooleyGPT.Data;

public static class ShardMaker
{
    private const int ChunkTokens = 5_000_000;

    public static void BuildShards(string projectDir, string tokenizerPath)
    {
        string chunksDir = Path.Combine(projectDir, "Chunks");
        string refinedDir = Path.Combine(projectDir, "RefinedData");
        string shardsDir = Path.Combine(projectDir, "ShardsBin");
        Directory.CreateDirectory(shardsDir);

        var tokenizer = BpeTokenizer.Load(tokenizerPath);
        var buffer = new List<int>(ChunkTokens + 4096);
        int shardIdx = 0;
        long totalTokens = 0;

        void Flush(string prefix)
        {
            if (buffer.Count == 0) return;
            string outPath = Path.Combine(shardsDir, $"{prefix}_{shardIdx:D5}.bin");
            var span = CollectionsMarshal.AsSpan(buffer);
            var bytes = MemoryMarshal.AsBytes(span);
            using (var fs = File.Create(outPath))
            {
                fs.Write(bytes);
            }
            Console.WriteLine($"Wrote {outPath} ({buffer.Count:N0} tokens)");
            totalTokens += buffer.Count;
            shardIdx++;
            buffer.Clear();
        }

        if (Directory.Exists(chunksDir))
        {
            var txtFiles = Directory.GetFiles(chunksDir, "*.txt").OrderBy(f => f).ToArray();
            Console.WriteLine($"Processing {txtFiles.Length} raw chunk files...");
            foreach (var file in txtFiles)
            {
                foreach (var line in File.ReadLines(file))
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    buffer.AddRange(tokenizer.Encode(line + "\n"));
                    if (buffer.Count >= ChunkTokens)
                        Flush("raw");
                }
            }
            Flush("raw");
        }

        if (Directory.Exists(refinedDir))
        {
            var jsonlFiles = Directory.GetFiles(refinedDir, "*.jsonl").OrderBy(f => f).ToArray();
            Console.WriteLine($"Processing {jsonlFiles.Length} refined JSONL files...");
            foreach (var file in jsonlFiles)
            {
                foreach (var line in File.ReadLines(file))
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    try
                    {
                        using var doc = JsonDocument.Parse(line);
                        var root = doc.RootElement;
                        string user = root.TryGetProperty("user", out var u) ? u.GetString() ?? "" : "";
                        string assistant = root.TryGetProperty("assistant", out var a) ? a.GetString() ?? "" : "";

                        string formatted = $"[USER]: {user}\n[ASSISTANT]: {assistant}[EOS]\n";
                        buffer.AddRange(tokenizer.Encode(formatted));

                        if (buffer.Count >= ChunkTokens)
                            Flush("chat");
                    }
                    catch (JsonException) { }
                }
            }
            Flush("chat");
        }

        Console.WriteLine($"Sharding complete: {shardIdx} shards, {totalTokens:N0} total tokens.");
    }
}