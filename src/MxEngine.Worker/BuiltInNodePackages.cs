using MxEngine.Nodes.Core;
using MxEngine.Plugins.MossImage;
using MxEngine.Nodes.QwenImage;
using MxEngine.Nodes.Sdk;
using MxEngine.Nodes.ZImage;

namespace MxEngine.Worker;

/// <summary>
/// Modular node-package registration keeping core Worker free of a monolithic hardcoded node dictionary (Guide P2-6).
/// Built-in core nodes are registered by <see cref="CoreNodePackage"/>; model-specific packages self-register
/// via <see cref="INodePackageRegistrar"/> and external plugins append dynamically via <c>PluginHost</c>.
/// </summary>
public static class BuiltInNodePackages
{
    private static readonly INodePackageRegistrar[] s_packages =
    [
        new CoreNodePackage(),
        new BundledMossImagePluginBridgePackage(),
        new ZImageCompatNodePackage(),
        new QwenImageCompatNodePackage(),
    ];

    /// <summary>Builds the initial node factory dictionary by invoking each registered <see cref="INodePackageRegistrar"/>.</summary>
    public static Dictionary<string, Func<NodeBase>> CreateDefaultNodeFactories()
    {
        var map = new Dictionary<string, Func<NodeBase>>(StringComparer.Ordinal);
        foreach (INodePackageRegistrar pkg in s_packages)
        {
            pkg.RegisterNodes(map);
        }
        return map;
    }

    private sealed class CoreNodePackage : INodePackageRegistrar
    {
        public string PackageId => "core";
        public void RegisterNodes(IDictionary<string, Func<NodeBase>> r)
        {
            r["core.lora_loader"] = static () => new LoraLoaderNode();
            r["core.text_encode"] = static () => new TextEncodeNode();
            r["core.empty_latent"] = static () => new EmptyLatentNode();
            r["core.load_image"] = static () => new LoadImageNode();
            r["core.vae_encode"] = static () => new VaeEncodeNode();
            r["core.ksampler"] = static () => new KSamplerNode();
            r["core.vae_decode"] = static () => new VaeDecodeNode();
            r["core.save_image"] = static () => new SaveImageNode();
            r["core.primitive_string"] = static () => new PrimitiveStringNode();
            r["core.primitive_int"] = static () => new PrimitiveIntNode();
            r["core.primitive_float"] = static () => new PrimitiveFloatNode();
            r["core.primitive_bool"] = static () => new PrimitiveBooleanNode();
            r["core.seed"] = static () => new SeedNode();
            r["core.conditioning_zero_out"] = static () => new MxEngine.Nodes.Core.ConditioningZeroOutNode();
            r["core.load_audio"] = static () => new LoadAudioNode();
            r["core.save_audio"] = static () => new SaveAudioNode();
            r["core.get_audio_duration"] = static () => new GetAudioDurationNode();
            r["core.audio_encoder_loader"] = static () => new AudioEncoderLoaderNode();
            r["core.audio_encode"] = static () => new AudioEncodeNode();
            r["core.create_video"] = static () => new CreateVideoNode();
            r["core.concatenate_video"] = static () => new ConcatenateVideoNode();
            r["core.save_video"] = static () => new SaveVideoNode();
            r["core.split_sigmas"] = static () => new SplitSigmasNode();
        }
    }

    /// <summary>
    /// Compatibility bridge delegating to the factory table exported by plugins/moss-image (ADR-0006).
    /// The node implementations and factory dictionary live solely in the plugin; this bridge keeps the
    /// WebUI preset/node-catalog parity check on Program.RegisteredNodeFactories satisfied without plugins-dir.
    /// </summary>
    private sealed class BundledMossImagePluginBridgePackage : INodePackageRegistrar
    {
        public string PackageId => "moss_image_plugin_bridge";
        public void RegisterNodes(IDictionary<string, Func<NodeBase>> r)
        {
            foreach (KeyValuePair<string, Func<NodeBase>> kv in MossImagePluginNodes.NodeFactories)
            {
                r.TryAdd(kv.Key, kv.Value);
            }
        }
    }

    private sealed class ZImageCompatNodePackage : INodePackageRegistrar
    {
        public string PackageId => "zimage_nodes_compat";
        public void RegisterNodes(IDictionary<string, Func<NodeBase>> r)
        {
            r["zimage.sampling_auraflow"] = static () => new ModelSamplingAuraFlowNode();
            r["zimage.conditioning_zero_out"] = static () => new MxEngine.Nodes.ZImage.ConditioningZeroOutNode();
            r["zimage.controlnet_apply"] = static () => new ZImageControlNetApplyNode();
            r["zimage.nunchaku_dit_loader"] = static () => new NunchakuZImageDiTLoaderNode();
            r["zimage.nunchaku_lora_loader"] = static () => new NunchakuZImageLoraLoaderNode();
        }
    }

    private sealed class QwenImageCompatNodePackage : INodePackageRegistrar
    {
        public string PackageId => "qwen_image_nodes_compat";
        public void RegisterNodes(IDictionary<string, Func<NodeBase>> r)
        {
            r["qwen_image.text_encode_21"] = static () => new TextEncodeQwenImage21Node();
            r["qwen_image.cache_21"] = static () => new QwenImage21CacheNode();
        }
    }
}
