using MxEngine.Nodes.Sdk;

namespace MxEngine.Worker;

/// <summary>
/// Standalone LongCat-Video-Avatar host service boundary (Audit P0-01, P0-02, P2-03).
/// LongCat-Avatar is honestly classified as <see cref="ModelMaturityLevel.KernelVerifiedOnly"/>:
/// Whisper-Large-V3, UMT5-XXL, and the Wan 2.1 channel-projection stage are real GPU-backed handles,
/// while 3D video diffusion sampling raises <see cref="NotSupportedException"/> until full 3D RoPE/AdaLN
/// denoising and full 8x/4x Wan 2.1 spatiotemporal upsampling are implemented and golden-verified.
/// </summary>
internal static class LongCatAvatarHostService
{
    public static IModelHandle CreateHandle(ModelFamilyLoadContext context) =>
        new KernelVerifiedModelHandle(ModelFamilyKind.LongCatAvatar, context.FilePath);
}
