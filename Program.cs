using TorchSharp;
using HooleyGPT.Data;
using HooleyGPT.Tokenization;
using HooleyGPT.Training;
using HooleyGPT.Transformer;
using static TorchSharp.torch;

backends.cuda.matmul.allow_tf32 = true;

string docsDir = Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments);
string projectDir = Path.Combine(docsDir, "HooleyGPTProject", "My Baby");
string chunksDir = Path.Combine(projectDir, "Chunks");
string tokenizerPath = Path.Combine(projectDir, "tokenizer", "bpe_tokenizer.json");
string shardsDir = Path.Combine(projectDir, "ShardsBin");
string trainerDir = Path.Combine(projectDir, "Trainer");
string fineTuneDir = Path.Combine(projectDir, "Fine_Tuned");

Directory.CreateDirectory(trainerDir);
Directory.CreateDirectory(fineTuneDir);

string baseWeightsPath = Path.Combine(trainerDir, "tinygpt_best.dat");
string ftWeightsPath = Path.Combine(fineTuneDir, "tinygpt_finetuned.dat");

if (args.Length == 0)
{
    Console.WriteLine("Usage:");
    Console.WriteLine("  dotnet run -- download [targetLines]");
    Console.WriteLine("  dotnet run -- train-tokenizer [vocabSize]");
    Console.WriteLine("  dotnet run -- shard");
    Console.WriteLine("  dotnet run -- train");
    Console.WriteLine("  dotnet run -- finetune");
    Console.WriteLine("  dotnet run -- generate \"Your prompt here\"");
    return;
}

string cmd = args[0].ToLowerInvariant();

if (cmd == "download")
{
    long targetLines = args.Length > 1 && long.TryParse(args[1], out var n) ? n : 1_000_000;
    await C4Downloader.DownloadAsync(projectDir, targetLines);
    return;
}

if (cmd == "train-tokenizer")
{
    int vocabSizeArg = args.Length > 1 && int.TryParse(args[1], out var v) ? v : 16_000;
    var txtFiles = Directory.GetFiles(chunksDir, "*.txt").OrderBy(f => f).ToArray();
    if (txtFiles.Length == 0)
        throw new InvalidOperationException($"No .txt files in {chunksDir}. Run 'download' first.");

    var tok = BpeTokenizer.Train(txtFiles, targetVocabSize: vocabSizeArg);
    tok.Save(tokenizerPath);
    Console.WriteLine($"Saved tokenizer ({tok.VocabSize:N0} tokens) to {tokenizerPath}");
    return;
}

if (cmd == "shard")
{
    ShardMaker.BuildShards(projectDir, tokenizerPath);
    return;
}

var device = cuda.is_available() ? CUDA : CPU;
Console.WriteLine($"Using device: {device}");

var tokenizer = BpeTokenizer.Load(tokenizerPath);
var config = new GptConfig
{
    VocabSize = tokenizer.VocabSize,
    BlockSize = 256,
    NEmbed = 512,
    NHeads = 8,
    NLayers = 8,
    Dropout = 0.1f
};

var model = new GptModel(config).to(device);
long paramCount = model.parameters().Sum(p => p.numel());
Console.WriteLine($"Model initialized: {paramCount:N0} parameters (vocab: {tokenizer.VocabSize:N0})");

switch (cmd)
{
    case "train":
        {
            if (File.Exists(baseWeightsPath))
            {
                model.load(baseWeightsPath);
                Console.WriteLine($"Resumed weights from {baseWeightsPath}");
            }

            var (trainShards, valShards) = SplitShards(shardsDir);
            var trainDs = new ShardedDataset(trainShards);
            var valDs = new ShardedDataset(valShards);

            Trainer.Run(model, trainDs, valDs, tokenizer, baseWeightsPath, device, new TrainOptions());
            break;
        }

    case "finetune":
        {
            if (!File.Exists(baseWeightsPath))
                throw new FileNotFoundException($"Base weights not found at {baseWeightsPath}. Run 'train' first.");

            model.load(baseWeightsPath);
            Console.WriteLine($"Loaded base weights from {baseWeightsPath}");

            string ftTxt = Path.Combine(fineTuneDir, "fine_tune_data.txt");
            string ftBin = Path.Combine(fineTuneDir, "fine_tune_data.bin");
            BuildSingleBin(ftTxt, ftBin, tokenizer, config.BlockSize);

            var ftDs = new ShardedDataset(new[] { ftBin });
            var ftOpts = new TrainOptions
            {
                BatchSize = 8,
                GradAccumSteps = 4,
                MaxIters = 10_000,
                EvalInterval = 200,
                BaseLr = 2e-5,
                MinLr = 1e-6,
                WarmupSteps = 100
            };

            Trainer.Run(model, ftDs, ftDs, tokenizer, ftWeightsPath, device, ftOpts);
            break;
        }

    case "generate":
        {
            string weights = File.Exists(ftWeightsPath) ? ftWeightsPath : baseWeightsPath;
            if (!File.Exists(weights))
                throw new FileNotFoundException($"No weights found at {weights}");

            model.load(weights);
            string prompt = args.Length > 1 ? args[1] : "Hello, how are you today?";
            var promptIds = tokenizer.Encode(prompt);
            int? eosId = tokenizer.GetSpecialTokenId("[EOS]");

            var outIds = model.Generate(promptIds, maxNewTokens: 128, device: device, eosTokenId: eosId);
            Console.WriteLine("\n--- GENERATED ---");
            Console.WriteLine(tokenizer.Decode(outIds).Trim());
            Console.WriteLine("-----------------\n");
            break;
        }

    default:
        Console.WriteLine($"Unknown command: {cmd}");
        break;
}

static (string[] Train, string[] Val) SplitShards(string shardsDir)
{
    var raw = Directory.GetFiles(shardsDir, "raw_*.bin").OrderBy(f => f).ToArray();
    var chat = Directory.GetFiles(shardsDir, "chat_*.bin").OrderBy(f => f).ToArray();

    static (string[], string[]) SplitGroup(string[] files)
    {
        if (files.Length <= 1) return (files, files);
        int valCount = Math.Max(1, (int)(files.Length * 0.05));
        return (files[..^valCount], files[^valCount..]);
    }

    var (rTrain, rVal) = SplitGroup(raw);
    var (cTrain, cVal) = SplitGroup(chat);

    return (rTrain.Concat(cTrain).ToArray(), rVal.Concat(cVal).ToArray());
}

static void BuildSingleBin(string txtPath, string binPath, BpeTokenizer tokenizer, int blockSize)
{
    if (!File.Exists(txtPath))
        File.WriteAllText(txtPath, "Hello! This is sample fine-tuning data.\n");

    var ids = tokenizer.Encode(File.ReadAllText(txtPath)).ToList();
    while (ids.Count <= blockSize + 1)
        ids.AddRange(ids.ToArray());

    var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(
        System.Runtime.InteropServices.CollectionsMarshal.AsSpan(ids)
    );
    File.WriteAllBytes(binPath, bytes.ToArray());
}