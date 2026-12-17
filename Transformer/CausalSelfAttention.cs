using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace HooleyGPT.Transformer;

public sealed class CausalSelfAttention : nn.Module<Tensor, Tensor>
{
    private readonly int _nHeads;
    private readonly int _headSize;
    private readonly float _dropout;
    private readonly Linear _qkv;
    private readonly Linear _proj;
    private readonly Tensor _ropeCos;
    private readonly Tensor _ropeSin;

    public CausalSelfAttention(int nEmbed, int nHeads, int blockSize, float dropout = 0.1f)
        : base(nameof(CausalSelfAttention))
    {
        if (nEmbed % nHeads != 0)
            throw new ArgumentException("NEmbed must be divisible by NHeads.");

        _nHeads = nHeads;
        _headSize = nEmbed / nHeads;
        _dropout = dropout;

        _qkv = nn.Linear(nEmbed, 3 * nEmbed, hasBias: false);
        _proj = nn.Linear(nEmbed, nEmbed, hasBias: false);

        // Precompute RoPE tables once: [1, 1, blockSize, headSize / 2]
        using (var scope = NewDisposeScope())
        {
            var halfDim = _headSize / 2;
            var theta = pow(10000.0, arange(0, _headSize, 2, dtype: ScalarType.Float32) / _headSize);
            var pos = arange(0, blockSize, dtype: ScalarType.Float32).unsqueeze(1);
            var freqs = pos / theta; // [T, headSize/2]

            _ropeCos = cos(freqs).view(1, 1, blockSize, halfDim).DetachFromDisposeScope();
            _ropeSin = sin(freqs).view(1, 1, blockSize, halfDim).DetachFromDisposeScope();
        }

        register_buffer("_ropeCos", _ropeCos);
        register_buffer("_ropeSin", _ropeSin);
        RegisterComponents();
    }

    private Tensor ApplyRope(Tensor x, long seqLen)
    {
        // x: [B, nHeads, T, headSize]
        var cosSlice = _ropeCos.narrow(2, 0, seqLen);
        var sinSlice = _ropeSin.narrow(2, 0, seqLen);

        var x1 = x.slice(-1, 0, _headSize, 2);
        var x2 = x.slice(-1, 1, _headSize, 2);

        return cat(new[] { x1 * cosSlice - x2 * sinSlice, x1 * sinSlice + x2 * cosSlice }, dim: -1);
    }

    public override Tensor forward(Tensor x)
    {
        using var scope = NewDisposeScope();
        long B = x.shape[0];
        long T = x.shape[1];
        long C = x.shape[2];

        var qkv = _qkv.call(x).chunk(3, dim: -1);
        var q = qkv[0].view(B, T, _nHeads, _headSize).transpose(1, 2);
        var k = qkv[1].view(B, T, _nHeads, _headSize).transpose(1, 2);
        var v = qkv[2].view(B, T, _nHeads, _headSize).transpose(1, 2);

        q = ApplyRope(q, T);
        k = ApplyRope(k, T);

        double attnDrop = training ? _dropout : 0.0;
        var y = nn.functional.scaled_dot_product_attention(q, k, v, null, attnDrop, true);
        y = y.transpose(1, 2).contiguous().view(B, T, C);

        return _proj.call(y).MoveToOuterDisposeScope();
    }
}