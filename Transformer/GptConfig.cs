namespace HooleyGPT.Transformer;

public sealed record GptConfig
{
    public int VocabSize { get; init; } = 16_000;
    public int BlockSize { get; init; } = 256;
    public int NEmbed { get; init; } = 512;
    public int NHeads { get; init; } = 8;
    public int NLayers { get; init; } = 8;
    public float Dropout { get; init; } = 0.1f;

    // Mixture of Experts settings
    public int NumExperts { get; init; } = 8;
    public int TopKExperts { get; init; } = 2;
    public float AuxLossWeight { get; init; } = 0.01f;

    // Half-width per expert (~86M total / ~34M active with 8 experts, Top-2).
    // Change 4.0 / 3.0 to 8.0 / 3.0 for full-width experts (~155M total / ~51M active).
    public int ExpertFfnHidden => ((int)(NEmbed * 4.0 / 3.0) + 63) / 64 * 64 * 2;
}