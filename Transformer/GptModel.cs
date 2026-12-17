using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace HooleyGPT.Transformer;

public sealed class GptModel : nn.Module<Tensor, Tensor>
{
    public GptConfig Config { get; }

    private readonly Embedding _tokenEmbedding;
    private readonly ModuleList<TransformerBlock> _blocks;
    private readonly LayerNorm _lnF;
    private readonly Dropout _dropout;

    public GptModel(GptConfig cfg) : base(nameof(GptModel))
    {
        Config = cfg;
        _tokenEmbedding = nn.Embedding(cfg.VocabSize, cfg.NEmbed);
        _blocks = nn.ModuleList(
            Enumerable.Range(0, cfg.NLayers).Select(_ => new TransformerBlock(cfg)).ToArray()
        );
        _lnF = nn.LayerNorm(cfg.NEmbed);
        _dropout = nn.Dropout(cfg.Dropout);

        RegisterComponents();
    }

    private (Tensor Logits, Tensor AvgAuxLoss) ForwardInternal(Tensor idx)
    {
        using var scope = NewDisposeScope();
        var x = _tokenEmbedding.call(idx);
        Tensor totalAuxLoss = zeros(Array.Empty<long>(), dtype: ScalarType.Float32, device: idx.device);

        foreach (var block in _blocks)
        {
            var (blockOut, auxLoss) = block.call(x);
            x = blockOut;
            totalAuxLoss = totalAuxLoss + auxLoss;
        }

        x = _dropout.call(_lnF.call(x));

        // Weight-tied LM head: reuses _tokenEmbedding.weight directly (0 extra params)
        var logits = nn.functional.linear(x, _tokenEmbedding.weight!);
        var avgAuxLoss = totalAuxLoss / _blocks.Count;

        return (logits.MoveToOuterDisposeScope(), avgAuxLoss.MoveToOuterDisposeScope());
    }

    public override Tensor forward(Tensor idx)
    {
        using var scope = NewDisposeScope();
        var (logits, _) = ForwardInternal(idx);
        return logits.MoveToOuterDisposeScope();
    }

    public (Tensor Logits, Tensor Loss) ForwardWithLoss(Tensor idx, Tensor targets)
    {
        using var scope = NewDisposeScope();
        var (logits, avgAuxLoss) = ForwardInternal(idx);
        long B = logits.shape[0];
        long T = logits.shape[1];
        long C = logits.shape[2];

        var ceLoss = nn.functional.cross_entropy(logits.view(B * T, C), targets.view(B * T));
        var totalLoss = ceLoss + Config.AuxLossWeight * avgAuxLoss;

        return (logits.MoveToOuterDisposeScope(), totalLoss.MoveToOuterDisposeScope());
    }

    public int[] Generate(int[] promptIds, int maxNewTokens, Device device, int? eosTokenId = null, float temperature = 0.8f, int topK = 40)
    {
        eval();
        var result = new List<int>(promptIds);

        using var noGrad = no_grad();
        for (int step = 0; step < maxNewTokens; step++)
        {
            using var scope = NewDisposeScope();

            int start = Math.Max(0, result.Count - Config.BlockSize);
            int len = result.Count - start;
            var window = new long[len];
            for (int i = 0; i < len; i++)
                window[i] = result[start + i];

            var idx = tensor(window, dtype: ScalarType.Int64, device: device).unsqueeze(0);
            var logits = forward(idx);
            var lastLogits = logits[0, -1, TensorIndex.Colon] / temperature;

            if (topK > 0 && topK < Config.VocabSize)
            {
                var (topVals, _) = topk(lastLogits, topK);
                var threshold = topVals[-1];
                lastLogits = where(lastLogits < threshold, float.NegativeInfinity, lastLogits);
            }

            var probs = nn.functional.softmax(lastLogits, dim: -1);
            var nextToken = (int)multinomial(probs, num_samples: 1).item<long>();
            result.Add(nextToken);

            if (eosTokenId.HasValue && nextToken == eosTokenId.Value)
                break;
        }

        return result.ToArray();
    }
}