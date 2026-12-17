using TorchSharp;
using HooleyGPT.Data;
using HooleyGPT.Tokenization;
using HooleyGPT.Transformer;
using static TorchSharp.torch;

namespace HooleyGPT.Training;

public sealed record TrainOptions
{
    public int BatchSize { get; init; } = 16;
    public int GradAccumSteps { get; init; } = 8;
    public int MaxIters { get; init; } = 200_000;
    public int EvalInterval { get; init; } = 500;
    public int EvalBatches { get; init; } = 20;
    public double BaseLr { get; init; } = 3e-4;
    public double MinLr { get; init; } = 1e-5;
    public int WarmupSteps { get; init; } = 500;
    public double MaxGradNorm { get; init; } = 1.0;
    public int MaxPatience { get; init; } = 200;
}

public static class Trainer
{
    public static void Run(
        GptModel model,
        ShardedDataset trainData,
        ShardedDataset valData,
        BpeTokenizer tokenizer,
        string savePath,
        Device device,
        TrainOptions opts)
    {
        var optimizer = optim.AdamW(model.parameters(), lr: opts.BaseLr, weight_decay: 0.01);
        int? eosId = tokenizer.GetSpecialTokenId("[EOS]");

        double bestValLoss = double.PositiveInfinity;
        int patience = 0;

        Console.WriteLine($"Starting training on {device} | Train tokens: {trainData.TotalTokens:N0} | Val tokens: {valData.TotalTokens:N0}");
        model.train();
        optimizer.zero_grad();

        double runningLoss = 0.0;
        int microCount = 0;

        for (int iter = 0; iter < opts.MaxIters; iter++)
        {
            using (var scope = NewDisposeScope())
            {
                var (xb, yb) = trainData.GetBatch(opts.BatchSize, model.Config.BlockSize, device);
                var (_, loss) = model.ForwardWithLoss(xb, yb);

                runningLoss += loss.item<float>();
                microCount++;

                var scaledLoss = loss / opts.GradAccumSteps;
                scaledLoss.backward();
            }

            if ((iter + 1) % opts.GradAccumSteps == 0)
            {
                int optStep = (iter + 1) / opts.GradAccumSteps;
                int totalOptSteps = opts.MaxIters / opts.GradAccumSteps;
                double lr = CosineLr(optStep, totalOptSteps, opts.WarmupSteps, opts.BaseLr, opts.MinLr);

                foreach (var pg in optimizer.ParamGroups)
                    pg.LearningRate = lr;

                nn.utils.clip_grad_norm_(model.parameters(), opts.MaxGradNorm);
                optimizer.step();
                optimizer.zero_grad();
            }

            if (iter > 0 && iter % opts.EvalInterval == 0)
            {
                double avgTrainLoss = runningLoss / Math.Max(1, microCount);
                runningLoss = 0.0;
                microCount = 0;

                double valLoss = Evaluate(model, valData, opts.BatchSize, opts.EvalBatches, device);
                double currentLr = optimizer.ParamGroups.First().LearningRate;

                Console.WriteLine($"Iter {iter:N0} | Train Loss: {avgTrainLoss:F4} | Val Loss: {valLoss:F4} | LR: {currentLr:E2}");

                if (valLoss < bestValLoss)
                {
                    bestValLoss = valLoss;
                    patience = 0;
                    model.save(savePath);
                    Console.WriteLine($"  -> Saved new best weights to {savePath} (val {bestValLoss:F4})");
                }
                else
                {
                    patience++;
                }

                PrintSamples(model, tokenizer, device, eosId);
                model.train();

                if (patience >= opts.MaxPatience)
                {
                    Console.WriteLine($"Early stopping at iter {iter:N0}: no val improvement for {opts.MaxPatience} evals.");
                    break;
                }
            }
        }

        string finalPath = Path.ChangeExtension(savePath, null) + "_final.dat";
        model.save(finalPath);
        Console.WriteLine($"Training finished. Final weights saved to {finalPath}");
    }

    private static double Evaluate(GptModel model, ShardedDataset valData, int batchSize, int evalBatches, Device device)
    {
        model.eval();
        double total = 0.0;

        using var noGrad = no_grad();
        for (int i = 0; i < evalBatches; i++)
        {
            using var scope = NewDisposeScope();
            var (xb, yb) = valData.GetBatch(batchSize, model.Config.BlockSize, device);
            var (_, loss) = model.ForwardWithLoss(xb, yb);
            total += loss.item<float>();
        }

        return total / evalBatches;
    }

    private static void PrintSamples(GptModel model, BpeTokenizer tokenizer, Device device, int? eosId)
    {
        string[] prompts =
        {
            "Hello, how are you today?",
            "The capital of France is",
            "[USER]: What is your favorite color?\n[ASSISTANT]:"
        };

        Console.WriteLine("--- SAMPLES ---");
        foreach (var prompt in prompts)
        {
            var ids = tokenizer.Encode(prompt);
            var generated = model.Generate(ids, maxNewTokens: 64, device: device, eosTokenId: eosId);
            Console.WriteLine(tokenizer.Decode(generated).Trim());
            Console.WriteLine();
        }
        Console.WriteLine("---------------");
    }

    private static double CosineLr(int step, int maxSteps, int warmupSteps, double baseLr, double minLr)
    {
        if (step < warmupSteps)
            return baseLr * (step + 1) / warmupSteps;
        if (step >= maxSteps)
            return minLr;
        double progress = (double)(step - warmupSteps) / Math.Max(1, maxSteps - warmupSteps);
        return minLr + 0.5 * (baseLr - minLr) * (1.0 + Math.Cos(Math.PI * progress));
    }
}