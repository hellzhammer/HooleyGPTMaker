using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace HooleyGPT.Transformer;

public sealed class TransformerBlock : nn.Module<Tensor, (Tensor Output, Tensor AuxLoss)>
{
    private readonly LayerNorm _ln1;
    private readonly LayerNorm _ln2;
    private readonly CausalSelfAttention _attn;
    private readonly MoELayer _moe;

    public TransformerBlock(GptConfig cfg) : base(nameof(TransformerBlock))
    {
        _ln1 = nn.LayerNorm(cfg.NEmbed);
        _ln2 = nn.LayerNorm(cfg.NEmbed);
        _attn = new CausalSelfAttention(cfg.NEmbed, cfg.NHeads, cfg.BlockSize, cfg.Dropout);
        _moe = new MoELayer(cfg.NEmbed, cfg.ExpertFfnHidden, cfg.NumExperts, cfg.TopKExperts);
        RegisterComponents();
    }

    public override (Tensor Output, Tensor AuxLoss) forward(Tensor x)
    {
        using var scope = NewDisposeScope();
        var h = x + _attn.call(_ln1.call(x));
        var (moeOut, auxLoss) = _moe.call(_ln2.call(h));
        var outTensor = h + moeOut;
        return (outTensor.MoveToOuterDisposeScope(), auxLoss.MoveToOuterDisposeScope());
    }
}