using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace HooleyGPT.Tokenization;

public sealed partial class BpeTokenizer
{
    public static readonly string[] DefaultSpecialTokens =
    {
        "[UNK]", "[PAD]", "[BOS]", "[EOS]", "[SEP]", "[COPY]", "[USER]", "[ASSISTANT]"
    };

    // Splits text into words/numbers/punctuation/whitespace chunks before BPE
    [GeneratedRegex(@"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", RegexOptions.Compiled)]
    private static partial Regex PreTokenRegex();

    private readonly Dictionary<string, int> _specialToId = new();
    private readonly Dictionary<int, string> _idToSpecial = new();
    private readonly Dictionary<(int, int), int> _merges = new();
    private readonly List<(int Left, int Right, int NewId)> _mergeOrder = new();
    private readonly Dictionary<int, byte[]> _idToBytes = new();
    private Regex? _specialSplitRegex;

    public int VocabSize => 256 + _specialToId.Count + _mergeOrder.Count;

    private sealed class SavedTokenizer
    {
        public List<string> SpecialTokens { get; set; } = new();
        public List<int[]> Merges { get; set; } = new(); // [left, right, newId]
    }

    public int? GetSpecialTokenId(string token) =>
        _specialToId.TryGetValue(token, out int id) ? id : null;

    public static BpeTokenizer Train(
        IEnumerable<string> textFiles,
        int targetVocabSize = 16_000,
        int maxLinesToSample = 150_000,
        int minPairFreq = 2)
    {
        var tok = new BpeTokenizer();
        tok.InitBaseVocab(DefaultSpecialTokens);

        // 1. Count unique pre-tokenized byte chunks
        var wordCounts = new Dictionary<string, int>(100_000);
        int linesRead = 0;

        foreach (var file in textFiles)
        {
            if (linesRead >= maxLinesToSample) break;
            foreach (var line in File.ReadLines(file))
            {
                if (linesRead >= maxLinesToSample) break;
                if (string.IsNullOrEmpty(line)) continue;
                linesRead++;

                foreach (Match m in PreTokenRegex().Matches(line + "\n"))
                {
                    string piece = m.Value;
                    wordCounts[piece] = wordCounts.TryGetValue(piece, out int c) ? c + 1 : 1;
                }
            }
        }

        Console.WriteLine($"Sampled {linesRead:N0} lines -> {wordCounts.Count:N0} unique chunks. Training BPE to {targetVocabSize:N0} tokens...");

        var words = new List<(int[] Tokens, int Count)>(wordCounts.Count);
        foreach (var kv in wordCounts)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(kv.Key);
            var ids = new int[bytes.Length];
            for (int i = 0; i < bytes.Length; i++) ids[i] = bytes[i];
            words.Add((ids, kv.Value));
        }

        int numMerges = targetVocabSize - tok.VocabSize;
        var pairCounts = new Dictionary<(int, int), long>(65536);

        for (int step = 0; step < numMerges; step++)
        {
            pairCounts.Clear();

            foreach (var (tokens, count) in words)
            {
                for (int i = 0; i < tokens.Length - 1; i++)
                {
                    var pair = (tokens[i], tokens[i + 1]);
                    pairCounts[pair] = pairCounts.TryGetValue(pair, out long c) ? c + count : count;
                }
            }

            if (pairCounts.Count == 0) break;

            (int, int) bestPair = default;
            long bestFreq = -1;
            foreach (var kv in pairCounts)
            {
                if (kv.Value > bestFreq)
                {
                    bestFreq = kv.Value;
                    bestPair = kv.Key;
                }
            }

            if (bestFreq < minPairFreq) break;

            int newId = tok.VocabSize;
            tok.AddMerge(bestPair.Item1, bestPair.Item2, newId);

            // Apply merge across all unique words
            for (int w = 0; w < words.Count; w++)
            {
                var (tokens, count) = words[w];
                if (tokens.Length < 2) continue;

                bool hasPair = false;
                for (int i = 0; i < tokens.Length - 1; i++)
                {
                    if (tokens[i] == bestPair.Item1 && tokens[i + 1] == bestPair.Item2)
                    {
                        hasPair = true;
                        break;
                    }
                }
                if (!hasPair) continue;

                var merged = new List<int>(tokens.Length);
                for (int i = 0; i < tokens.Length; i++)
                {
                    if (i < tokens.Length - 1 && tokens[i] == bestPair.Item1 && tokens[i + 1] == bestPair.Item2)
                    {
                        merged.Add(newId);
                        i++;
                    }
                    else
                    {
                        merged.Add(tokens[i]);
                    }
                }
                words[w] = (merged.ToArray(), count);
            }

            if ((step + 1) % 500 == 0 || step == numMerges - 1)
                Console.WriteLine($"  Merge {step + 1:N0}/{numMerges:N0} | Vocab: {tok.VocabSize:N0} | Top pair freq: {bestFreq:N0}");
        }

        tok.BuildSpecialRegex();
        return tok;
    }

    public int[] Encode(string text)
    {
        if (string.IsNullOrEmpty(text)) return Array.Empty<int>();
        var output = new List<int>(text.Length / 3 + 8);

        string[] segments = _specialSplitRegex != null
            ? _specialSplitRegex.Split(text)
            : new[] { text };

        foreach (var seg in segments)
        {
            if (string.IsNullOrEmpty(seg)) continue;
            if (_specialToId.TryGetValue(seg, out int specialId))
            {
                output.Add(specialId);
                continue;
            }

            foreach (Match m in PreTokenRegex().Matches(seg))
            {
                EncodeChunk(m.Value, output);
            }
        }

        return output.ToArray();
    }

    private void EncodeChunk(string chunk, List<int> output)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(chunk);
        if (bytes.Length == 0) return;

        var ids = new List<int>(bytes.Length);
        for (int i = 0; i < bytes.Length; i++) ids.Add(bytes[i]);

        while (ids.Count >= 2)
        {
            int bestIdx = -1;
            int bestNewId = int.MaxValue;

            for (int i = 0; i < ids.Count - 1; i++)
            {
                if (_merges.TryGetValue((ids[i], ids[i + 1]), out int mergedId) && mergedId < bestNewId)
                {
                    bestNewId = mergedId;
                    bestIdx = i;
                }
            }

            if (bestIdx == -1) break;

            ids[bestIdx] = bestNewId;
            ids.RemoveAt(bestIdx + 1);
        }

        output.AddRange(ids);
    }

    public string Decode(int[] ids)
    {
        var sb = new StringBuilder();
        var byteBuf = new List<byte>();

        void FlushBytes()
        {
            if (byteBuf.Count == 0) return;
            sb.Append(Encoding.UTF8.GetString(byteBuf.ToArray()));
            byteBuf.Clear();
        }

        foreach (int id in ids)
        {
            if (_idToSpecial.TryGetValue(id, out string? special))
            {
                FlushBytes();
                sb.Append(special);
            }
            else if (_idToBytes.TryGetValue(id, out byte[]? bytes))
            {
                byteBuf.AddRange(bytes);
            }
        }

        FlushBytes();
        return sb.ToString();
    }

    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var model = new SavedTokenizer
        {
            SpecialTokens = _specialToId.OrderBy(kv => kv.Value).Select(kv => kv.Key).ToList(),
            Merges = _mergeOrder.Select(m => new[] { m.Left, m.Right, m.NewId }).ToList()
        };
        File.WriteAllText(path, JsonSerializer.Serialize(model));
    }

    public static BpeTokenizer Load(string path)
    {
        var model = JsonSerializer.Deserialize<SavedTokenizer>(File.ReadAllText(path))
            ?? throw new InvalidOperationException($"Failed to load tokenizer from {path}");

        var tok = new BpeTokenizer();
        tok.InitBaseVocab(model.SpecialTokens);
        foreach (var m in model.Merges)
            tok.AddMerge(m[0], m[1], m[2]);
        tok.BuildSpecialRegex();
        return tok;
    }

    private void InitBaseVocab(IEnumerable<string> specialTokens)
    {
        for (int b = 0; b < 256; b++)
            _idToBytes[b] = new[] { (byte)b };

        int nextId = 256;
        foreach (var st in specialTokens)
        {
            _specialToId[st] = nextId;
            _idToSpecial[nextId] = st;
            nextId++;
        }
    }

    private void AddMerge(int left, int right, int newId)
    {
        _merges[(left, right)] = newId;
        _mergeOrder.Add((left, right, newId));

        byte[] lb = _idToBytes[left];
        byte[] rb = _idToBytes[right];
        byte[] combined = new byte[lb.Length + rb.Length];
        Buffer.BlockCopy(lb, 0, combined, 0, lb.Length);
        Buffer.BlockCopy(rb, 0, combined, lb.Length, rb.Length);
        _idToBytes[newId] = combined;
    }

    private void BuildSpecialRegex()
    {
        if (_specialToId.Count == 0) return;
        string pattern = "(" + string.Join("|", _specialToId.Keys.Select(Regex.Escape)) + ")";
        _specialSplitRegex = new Regex(pattern, RegexOptions.Compiled);
    }
}