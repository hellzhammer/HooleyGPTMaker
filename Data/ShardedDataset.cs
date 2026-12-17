using System.Runtime.InteropServices;
using TorchSharp;
using static TorchSharp.torch;

namespace HooleyGPT.Data;

public sealed class ShardedDataset
{
    private readonly string[] _shardPaths;
    private readonly int[] _shardLengths;
    private readonly Dictionary<int, int[]> _cache = new();
    private readonly LinkedList<int> _lru = new();
    private readonly int _cacheCap;
    private readonly Random _rng;

    public long TotalTokens { get; }
    public int ShardCount => _shardPaths.Length;

    public ShardedDataset(string[] shardPaths, int cacheCap = 4, int? seed = null)
    {
        if (shardPaths.Length == 0)
            throw new InvalidOperationException("No .bin shards found. Run 'shard' first.");

        _shardPaths = shardPaths;
        _cacheCap = cacheCap;
        _rng = seed.HasValue ? new Random(seed.Value) : new Random();
        _shardLengths = new int[shardPaths.Length];

        long total = 0;
        for (int i = 0; i < shardPaths.Length; i++)
        {
            var bytes = new FileInfo(shardPaths[i]).Length;
            _shardLengths[i] = (int)(bytes / sizeof(int));
            total += _shardLengths[i];
        }
        TotalTokens = total;
    }

    private int[] LoadShard(int idx)
    {
        if (_cache.TryGetValue(idx, out var cached))
        {
            _lru.Remove(idx);
            _lru.AddLast(idx);
            return cached;
        }

        byte[] raw = File.ReadAllBytes(_shardPaths[idx]);
        var tokens = new int[raw.Length / sizeof(int)];
        MemoryMarshal.Cast<byte, int>(raw).CopyTo(tokens);

        _cache[idx] = tokens;
        _lru.AddLast(idx);

        if (_lru.Count > _cacheCap)
        {
            int evict = _lru.First!.Value;
            _lru.RemoveFirst();
            _cache.Remove(evict);
        }

        return tokens;
    }

    public (Tensor X, Tensor Y) GetBatch(int batchSize, int blockSize, Device device)
    {
        var xFlat = new long[batchSize * blockSize];
        var yFlat = new long[batchSize * blockSize];

        for (int b = 0; b < batchSize; b++)
        {
            int shardIdx = _rng.Next(_shardPaths.Length);
            int shardLen = _shardLengths[shardIdx];
            if (shardLen <= blockSize + 1)
                throw new InvalidOperationException($"Shard {_shardPaths[shardIdx]} is smaller than blockSize+1.");

            int start = _rng.Next(0, shardLen - blockSize - 1);
            int[] data = LoadShard(shardIdx);

            int rowOffset = b * blockSize;
            for (int t = 0; t < blockSize; t++)
            {
                xFlat[rowOffset + t] = data[start + t];
                yFlat[rowOffset + t] = data[start + t + 1];
            }
        }

        var x = tensor(xFlat, new long[] { batchSize, blockSize }, dtype: ScalarType.Int64, device: device);
        var y = tensor(yFlat, new long[] { batchSize, blockSize }, dtype: ScalarType.Int64, device: device);
        return (x, y);
    }
}