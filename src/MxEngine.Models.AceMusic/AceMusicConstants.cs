namespace MxEngine.Models.AceMusic;

/// <summary>
/// Verified ACE-Music-V1-Flash constants (docs/model-spec/ace-music.md §0, §3).
/// </summary>
public static class AceMusicConstants
{
    /// <summary>System instruction embedded in the LM chat template.</summary>
    public const string Instruction = "Generate audio semantic tokens based on the given conditions:";

    /// <summary>First music token id (<c>&lt;|00000|&gt;</c>).</summary>
    public const int MusicStart = 248077;

    /// <summary>LM vocabulary size (<see cref="MusicStart"/> + 32768).</summary>
    public const int Vocab = 280845;

    /// <summary><c>&lt;|endoftext|&gt;</c> stop token id (also the ABC head row count).</summary>
    public const int StopEndOfText = 248044;

    /// <summary><c>&lt;|im_start|&gt;</c> token id.</summary>
    public const int ImStart = 248045;

    /// <summary><c>&lt;|im_end|&gt;</c> stop token id.</summary>
    public const int StopImEnd = 248046;

    /// <summary><c>&lt;think&gt;</c> token id.</summary>
    public const int ThinkStart = 248068;

    /// <summary><c>&lt;/think&gt;</c> token id.</summary>
    public const int ThinkEnd = 248069;

    /// <summary>Latent frames per second (25 fps -> 1920 audio samples per frame).</summary>
    public const int FramesPerSecond = 25;

    /// <summary>Stop token ids in ascending order.</summary>
    public static readonly int[] Stops = { StopEndOfText, StopImEnd };

    /// <summary>FlashLM hidden size.</summary>
    public const int Hidden = 2048;

    /// <summary>FlashLM MLP intermediate size.</summary>
    public const int MlpDim = 6144;

    /// <summary>FlashLM transformer layer count.</summary>
    public const int NumLayers = 24;

    /// <summary>Number of core loop repetitions for layers 8..15.</summary>
    public const int LoopDepth = 2;

    /// <summary>Number of layer visits per forward pass (8 + 8*2 + 8 = 32).</summary>
    public const int VisitCount = 32;

    /// <summary>Q attention heads.</summary>
    public const int QHeads = 8;

    /// <summary>KV heads.</summary>
    public const int KvHeads = 2;

    /// <summary>Self-attention head dim (partial RoPE on first 64 dims).</summary>
    public const int HeadDim = 256;

    /// <summary>Linear-attention (Gated DeltaNet) value head count.</summary>
    public const int ValueHeads = 16;

    /// <summary>Linear-attention head dim.</summary>
    public const int ValueHeadDim = 128;

    /// <summary>Gated DeltaNet conv dimension (Q 2048 + K 2048 + V 2048).</summary>
    public const int ConvDim = 6144;

    /// <summary>Gated DeltaNet depthwise conv kernel size.</summary>
    public const int ConvKernel = 4;

    /// <summary>Maximum loop position table rows (<c>initial_state</c> embedding size).</summary>
    public const int MaxCapacity = 24576;

    /// <summary>RMSNorm epsilon used throughout the LM.</summary>
    public const float RmsNormEps = 1e-6f;

    /// <summary>State-injection anchor epsilon (<c>norm = sum(anchor^2) + 1e-6</c>).</summary>
    public const float StateInjectEps = 1e-6f;

    /// <summary>Returns the 32 visited layer indices: layers 0..7, layers 8..15 twice, layers 16..23.</summary>
    public static int[] BuildVisitLayers(int loopDepth = LoopDepth)
    {
        var layers = new int[8 + 8 * loopDepth + 8];
        int k = 0;
        for (int i = 0; i < 8; i++) layers[k++] = i;
        for (int r = 0; r < loopDepth; r++)
        {
            for (int i = 8; i < 16; i++) layers[k++] = i;
        }
        for (int i = 16; i < 24; i++) layers[k++] = i;
        return layers;
    }

    /// <summary>Returns true when <paramref name="layer"/> is a full GQA attention layer (3, 7, 11, 15, 19, 23).</summary>
    public static bool IsSelfAttentionLayer(int layer) => (layer + 1) % 4 == 0;

    /// <summary>Returns the 8 injection visit indices (8 and 16 for loop depth 2).</summary>
    public static int[] BuildCoreStarts(int loopDepth = LoopDepth)
    {
        int visits = 8 + 8 * loopDepth + 8;
        var starts = new List<int>();
        for (int v = 8; v < visits - 8; v += 8) starts.Add(v);
        return starts.ToArray();
    }
}
