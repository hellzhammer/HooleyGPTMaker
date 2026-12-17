using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace HooleyGPT.Transformer;

public sealed class SwiGLU : nn.Module<Tensor, Tensor>
{
    private readonly Linear _fc1;
    private readonly Linear _fc2;

    public SwiGLU(int nEmbed, int ffnHidden) : base(nameof(SwiGLU))
    {
        _fc1 = nn.Linear(nEmbed, ffnHidden, hasBias: false);
        _fc2 = nn.Linear(ffnHidden / 2, nEmbed, hasBias: false);
        RegisterComponents();
    }

    public override Tensor forward(Tensor x)
    {
        using var scope = NewDisposeScope();
        var proj = _fc1.call(x);
        var chunks = proj.chunk(2, dim: -1);
        var gated = nn.functional.silu(chunks[0]) * chunks[1];
        return _fc2.call(gated).MoveToOuterDisposeScope();
    }
}