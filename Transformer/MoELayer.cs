using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace HooleyGPT.Transformer;

public sealed class MoELayer : nn.Module<Tensor, (Tensor Output, Tensor AuxLoss)>
{
    private readonly int _numExperts;
    private readonly int _topK;
    private readonly Linear _router;
    private readonly ModuleList<SwiGLU> _experts;

    public MoELayer(int nEmbed, int expertFfnHidden, int numExperts, int topK)
        : base(nameof(MoELayer))
    {
        if (numExperts < 1)
            throw new ArgumentException("NumExperts must be at least 1.");
        if (topK < 1 || topK > numExperts)
            throw new ArgumentException("TopKExperts must be between 1 and NumExperts.");

        _numExperts = numExperts;
        _topK = topK;

        _router = nn.Linear(nEmbed, numExperts, hasBias: false);
        _experts = nn.ModuleList(
            Enumerable.Range(0, numExperts)
                .Select(_ => new SwiGLU(nEmbed, expertFfnHidden))
                .ToArray()
        );

        RegisterComponents();
    }

    public override (Tensor Output, Tensor AuxLoss) forward(Tensor x)
    {
        using var scope = NewDisposeScope();

        long B = x.shape[0];
        long T = x.shape[1];
        long C = x.shape[2];
        long N = B * T;

        var flatX = x.reshape(N, C); // [N, C]

        // 1. Router probabilities over all experts
        var routerLogits = _router.call(flatX); // [N, E]
        var routerProbs = nn.functional.softmax(routerLogits, dim: -1); // [N, E]

        // 2. Pick top-K experts per token and renormalize their weights
        var (topKWeights, topKIndices) = topk(routerProbs, _topK, dim: -1); // [N, K], [N, K]
        topKWeights = topKWeights / (topKWeights.sum(dim: -1, keepdim: true) + 1e-9f);

        // 3. Switch Transformer load-balancing auxiliary loss:
        //    E * sum_i (mean_prob_i * dispatch_fraction_i)
        var meanProbs = routerProbs.mean(new long[] { 0 }); // [E]
        var dispatchMask = nn.functional.one_hot(topKIndices, _numExperts)
            .to(ScalarType.Float32)
            .sum(dim: 1) / _topK; // [N, E]
        var dispatchFraction = dispatchMask.mean(new long[] { 0 }); // [E]
        var auxLoss = _numExperts * (meanProbs * dispatchFraction).sum();

        // 4. Dispatch tokens to each expert and accumulate weighted outputs
        var outFlat = zeros_like(flatX); // [N, C]

        for (int e = 0; e < _numExperts; e++)
        {
            using var expertScope = NewDisposeScope();

            var isExpert = topKIndices.eq(e); // [N, K] bool
            var tokenMask = isExpert.any(dim: -1); // [N] bool
            var tokenIdx = tokenMask.nonzero().squeeze(-1); // [M]

            if (tokenIdx.numel() == 0)
                continue;

            var expertIn = flatX.index_select(0, tokenIdx); // [M, C]
            var expertOut = _experts[e].call(expertIn); // [M, C]

            // Sum weights for this expert across the K slots for each selected token
            var weightMask = isExpert.index_select(0, tokenIdx).to(topKWeights.dtype); // [M, K]
            var tokenWeights = (topKWeights.index_select(0, tokenIdx) * weightMask)
                .sum(dim: -1, keepdim: true); // [M, 1]

            outFlat.index_add_(0, tokenIdx, expertOut * tokenWeights, 1.0f);
        }

        var output = outFlat.view(B, T, C);
        return (output.MoveToOuterDisposeScope(), auxLoss.MoveToOuterDisposeScope());
    }
}