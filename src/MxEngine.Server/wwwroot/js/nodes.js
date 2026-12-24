import { MxNodeBase, MxNodeRegistry } from './node-base.js';

/**
 * Built-in MxEngine WebUI Nodes — ALL inherit from MxNodeBase (1:1 with backend NodeBase classes).
 */

export class MxTextEncoderLoaderNode extends MxNodeBase {
    static typeId = 'moss_image.text_encoder_loader';
    static title = 'Qwen3.5 Text Encoder';
    static category = 'Loaders';
    static headerColor = '#f59e0b';
    static inputPorts = [];
    static outputPorts = [{ name: 'text_encoder', type: 'TEXT_ENCODER' }];
    static widgetSpecs = [
        { name: 'text_encoder_path', label: 'Checkpoint Path', control: 'text', default: 'qwen3.5_9b_w4a8_gptq.safetensors' },
        { name: 'tokenizer_dir', label: 'Tokenizer Dir', control: 'text', default: 'qwen35_tokenizer' },
    ];
}

export class MxDitLoaderNode extends MxNodeBase {
    static typeId = 'moss_image.dit_loader';
    static title = 'MOSS-Image DiT Loader';
    static category = 'Loaders';
    static headerColor = '#8b5cf6';
    static inputPorts = [];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [
        { name: 'checkpoint_path', label: 'DiT Checkpoint', control: 'text', default: '1111_hina_MOSSImage_R4_int8-convrot.safetensors' },
    ];
}

export class MxLoraLoaderNode extends MxNodeBase {
    static typeId = 'core.lora_loader';
    static title = 'LoRA Loader (WeightPatch)';
    static category = 'Loaders';
    static headerColor = '#a855f7';
    static inputPorts = [{ name: 'model', type: 'MODEL' }];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [
        { name: 'lora_path', label: 'LoRA Path', control: 'text', default: 'MOSS-Image-Base-8-steps-dmd.safetensors' },
        { name: 'strength', label: 'Strength', control: 'number', default: 1.0, min: -2.0, max: 2.0, step: 0.05 },
    ];
}

export class MxVaeLoaderNode extends MxNodeBase {
    static typeId = 'moss_image.vae_loader';
    static title = 'FLUX.2 Small VAE';
    static category = 'Loaders';
    static headerColor = '#f43f5e';
    static inputPorts = [];
    static outputPorts = [{ name: 'vae', type: 'VAE' }];
    static widgetSpecs = [
        { name: 'vae_path', label: 'VAE Checkpoint', control: 'text', default: 'flux2-vae_small.safetensors' },
    ];
}

export class MxLayoutPromptNode extends MxNodeBase {
    static typeId = 'moss_image.layout_prompt';
    static title = 'MOSS Layout Prompt';
    static category = 'Conditioning';
    static headerColor = '#10b981';
    static inputPorts = [];
    static outputPorts = [{ name: 'prompt', type: 'STRING' }];
    static widgetSpecs = [
        {
            name: 'layout_json',
            label: 'Layout Draft JSON (abs xyxy)',
            control: 'textarea',
            default: '{"width":1024,"height":1024,"bbox_coord_space":"abs","bbox_format":"xyxy","summary":"A red apple","items":[{"bbox":[256,256,768,768],"desc":"red apple"}]}',
        },
    ];
}

export class MxTextEncodeNode extends MxNodeBase {
    static typeId = 'core.text_encode';
    static title = 'Text Encode';
    static category = 'Conditioning';
    static headerColor = '#f97316';
    static inputPorts = [
        { name: 'text_encoder', type: 'TEXT_ENCODER' },
        { name: 'text', type: 'STRING', optional: true },
    ];
    static outputPorts = [{ name: 'conditioning', type: 'CONDITIONING' }];
    static widgetSpecs = [
        { name: 'text', label: 'Prompt', control: 'textarea', default: 'A cinematic close-up photograph of a red apple with water droplets on a rustic wooden table, morning sunlight' },
    ];
}

export class MxEmptyLatentNode extends MxNodeBase {
    static typeId = 'core.empty_latent';
    static title = 'Empty Latent';
    static category = 'Latent';
    static headerColor = '#ec4899';
    static inputPorts = [];
    static outputPorts = [{ name: 'latent', type: 'LATENT' }];
    static widgetSpecs = [
        { name: 'width', label: 'Width (×16)', control: 'int', default: 1024, min: 64, max: 2048, step: 16 },
        { name: 'height', label: 'Height (×16)', control: 'int', default: 1024, min: 64, max: 2048, step: 16 },
    ];
}

export class MxLoadImageNode extends MxNodeBase {
    static typeId = 'core.load_image';
    static title = 'Load Image (PNG)';
    static category = 'Image';
    static headerColor = '#0ea5e9';
    static inputPorts = [];
    static outputPorts = [{ name: 'image', type: 'IMAGE' }];
    static widgetSpecs = [
        { name: 'image_path', label: 'PNG File Path', control: 'text', default: '' },
    ];
}

export class MxVaeEncodeNode extends MxNodeBase {
    static typeId = 'core.vae_encode';
    static title = 'VAE Encode';
    static category = 'VAE';
    static headerColor = '#e11d48';
    static inputPorts = [
        { name: 'image', type: 'IMAGE' },
        { name: 'vae', type: 'VAE' },
    ];
    static outputPorts = [{ name: 'latent', type: 'LATENT' }];
    static widgetSpecs = [];
}

export class MxKSamplerNode extends MxNodeBase {
    static typeId = 'core.ksampler';
    static title = 'KSampler (GPU Flow)';
    static category = 'Sampling';
    static headerColor = '#6366f1';
    static inputPorts = [
        { name: 'model', type: 'MODEL' },
        { name: 'positive', type: 'CONDITIONING' },
        { name: 'negative', type: 'CONDITIONING' },
        { name: 'latent', type: 'LATENT' },
    ];
    static outputPorts = [{ name: 'latent', type: 'LATENT' }];
    static widgetSpecs = [
        { name: 'seed', label: 'Seed', control: 'int', default: 42, min: 0, max: 2147483647, step: 1 },
        { name: 'steps', label: 'Steps', control: 'int', default: 8, min: 1, max: 100, step: 1 },
        { name: 'cfg', label: 'CFG Scale', control: 'number', default: 1.0, min: 1.0, max: 15.0, step: 0.5 },
        { name: 'shift', label: 'Flow Shift', control: 'number', default: 5.0, min: 0.5, max: 10.0, step: 0.5 },
        { name: 'denoise', label: 'Denoise', control: 'number', default: 1.0, min: 0.05, max: 1.0, step: 0.05 },
        { name: 'skip_layers', label: 'Uncond Skip Layers', control: 'text', default: '22' },
        { name: 'sampler_name', label: 'Sampler', control: 'text', default: 'euler' },
        { name: 'scheduler', label: 'Scheduler', control: 'text', default: 'simple' },
    ];
}

export class MxVaeDecodeNode extends MxNodeBase {
    static typeId = 'core.vae_decode';
    static title = 'VAE Decode';
    static category = 'VAE';
    static headerColor = '#e11d48';
    static inputPorts = [
        { name: 'latent', type: 'LATENT' },
        { name: 'vae', type: 'VAE' },
    ];
    static outputPorts = [{ name: 'image', type: 'IMAGE' }];
    static widgetSpecs = [];
}

export class MxSaveImageNode extends MxNodeBase {
    static typeId = 'core.save_image';
    static title = 'Save Image & Preview';
    static category = 'Image';
    static headerColor = '#06b6d4';
    static inputPorts = [{ name: 'image', type: 'IMAGE' }];
    static outputPorts = [];
    static widgetSpecs = [
        { name: 'output_path', label: 'Output PNG Path', control: 'text', default: 'output/moss_preview.png' },
    ];

    renderCustomBody(container) {
        this._previewImg = document.createElement('img');
        this._previewImg.className = 'mx-preview-img';
        this._previewImg.alt = 'Generated preview';
        this._previewImg.style.display = 'none';
        container.appendChild(this._previewImg);
    }

    setPreviewUrl(url) {
        if (!this._previewImg) return;
        this._previewImg.src = url;
        this._previewImg.style.display = 'block';
    }
}

export class MxLoadAudioNode extends MxNodeBase {
    static typeId = 'core.load_audio';
    static title = 'Load Audio';
    static category = 'Audio';
    static headerColor = '#0f766e';
    static inputPorts = [];
    static outputPorts = [{ name: 'audio', type: 'AUDIO' }];
    static widgetSpecs = [{ name: 'audio_path', label: 'Audio Path (.wav)', control: 'text', default: '' }];
}

export class MxSaveAudioNode extends MxNodeBase {
    static typeId = 'core.save_audio';
    static title = 'Save Audio';
    static category = 'Audio';
    static headerColor = '#0f766e';
    static inputPorts = [{ name: 'audio', type: 'AUDIO' }];
    static outputPorts = [{ name: 'saved_path', type: 'STRING' }];
    static widgetSpecs = [{ name: 'output_path', label: 'Output Path (.wav)', control: 'text', default: 'output.wav' }];
}

export class MxGetAudioDurationNode extends MxNodeBase {
    static typeId = 'core.get_audio_duration';
    static title = 'Get Audio Duration';
    static category = 'Audio';
    static headerColor = '#0f766e';
    static inputPorts = [{ name: 'audio', type: 'AUDIO' }];
    static outputPorts = [
        { name: 'duration_sec', type: 'FLOAT' },
        { name: 'frame_count', type: 'INT' },
    ];
    static widgetSpecs = [{ name: 'fps', label: 'FPS', control: 'number', default: 25.0, min: 1, max: 120, step: 1 }];
}

export class MxAudioEncoderLoaderNode extends MxNodeBase {
    static typeId = 'core.audio_encoder_loader';
    static title = 'Audio Encoder Loader';
    static category = 'Loaders';
    static headerColor = '#b45309';
    static inputPorts = [];
    static outputPorts = [{ name: 'audio_encoder', type: 'AUDIO_ENCODER' }];
    static widgetSpecs = [{ name: 'model_path', label: 'Audio Encoder Path', control: 'text', default: '' }];
}

export class MxAudioEncodeNode extends MxNodeBase {
    static typeId = 'core.audio_encode';
    static title = 'Audio Encode';
    static category = 'Audio';
    static headerColor = '#c2410c';
    static inputPorts = [
        { name: 'audio_encoder', type: 'AUDIO_ENCODER' },
        { name: 'audio', type: 'AUDIO' },
    ];
    static outputPorts = [{ name: 'audio_cond', type: 'AUDIO_COND' }];
    static widgetSpecs = [];
}

export class MxCreateVideoNode extends MxNodeBase {
    static typeId = 'core.create_video';
    static title = 'Create Video';
    static category = 'Video';
    static headerColor = '#7e22ce';
    static inputPorts = [
        { name: 'images', type: 'IMAGE' },
        { name: 'audio', type: 'AUDIO', optional: true },
    ];
    static outputPorts = [{ name: 'video', type: 'VIDEO' }];
    static widgetSpecs = [{ name: 'fps', label: 'FPS', control: 'number', default: 25.0, min: 1, max: 120, step: 1 }];
}

export class MxConcatenateVideoNode extends MxNodeBase {
    static typeId = 'core.concatenate_video';
    static title = 'Concatenate Video';
    static category = 'Video';
    static headerColor = '#7e22ce';
    static inputPorts = [
        { name: 'video_a', type: 'VIDEO' },
        { name: 'video_b', type: 'VIDEO' },
    ];
    static outputPorts = [{ name: 'video', type: 'VIDEO' }];
    static widgetSpecs = [];
}

export class MxSaveVideoNode extends MxNodeBase {
    static typeId = 'core.save_video';
    static title = 'Save Video';
    static category = 'Video';
    static headerColor = '#6b21a8';
    static inputPorts = [{ name: 'video', type: 'VIDEO' }];
    static outputPorts = [{ name: 'saved_path', type: 'STRING' }];
    static widgetSpecs = [
        { name: 'output_path', label: 'Output Path (.mp4 / .avi)', control: 'text', default: 'output.mp4' },
    ];
}

export class MxSplitSigmasNode extends MxNodeBase {
    static typeId = 'core.split_sigmas';
    static title = 'Split Sigmas';
    static category = 'Sampling';
    static headerColor = '#be185d';
    static inputPorts = [{ name: 'sigmas', type: 'SIGMAS' }];
    static outputPorts = [
        { name: 'high_sigmas', type: 'SIGMAS' },
        { name: 'low_sigmas', type: 'SIGMAS' },
    ];
    static widgetSpecs = [{ name: 'step', label: 'Split Step', control: 'int', default: 4, min: 1, max: 100 }];
}

export class MxModelSamplingAuraFlowNode extends MxNodeBase {
    static typeId = 'zimage.sampling_auraflow';
    static title = 'Model Sampling AuraFlow';
    static category = 'Z-Image';
    static headerColor = '#0284c7';
    static inputPorts = [{ name: 'model', type: 'MODEL' }];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [{ name: 'shift', label: 'Shift', control: 'number', default: 3.0, min: 0.1, max: 20, step: 0.1 }];
}

export class MxConditioningZeroOutNode extends MxNodeBase {
    static typeId = 'core.conditioning_zero_out';
    static title = 'Conditioning Zero Out';
    static category = 'Conditioning';
    static headerColor = '#fb923c';
    static inputPorts = [{ name: 'conditioning', type: 'CONDITIONING' }];
    static outputPorts = [{ name: 'conditioning', type: 'CONDITIONING' }];
    static widgetSpecs = [];
}

export class MxLegacyConditioningZeroOutNode extends MxNodeBase {
    static typeId = 'zimage.conditioning_zero_out';
    static experimental = true;
    static experimentalNote = 'Legacy alias of core.conditioning_zero_out kept for old saved workflows.';
    static title = 'Conditioning Zero Out (legacy zimage alias)';
    static category = 'Z-Image';
    static headerColor = '#0284c7';
    static inputPorts = [{ name: 'conditioning', type: 'CONDITIONING' }];
    static outputPorts = [{ name: 'conditioning', type: 'CONDITIONING' }];
    static widgetSpecs = [];
}

export class MxZImageControlNetApplyNode extends MxNodeBase {
    static typeId = 'zimage.controlnet_apply';
    static title = 'Z-Image ControlNet Apply';
    static category = 'Z-Image';
    static headerColor = '#0284c7';
    static inputPorts = [
        { name: 'model', type: 'MODEL' },
        { name: 'vae', type: 'VAE' },
        { name: 'control_image', type: 'IMAGE' },
    ];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [
        { name: 'strength', label: 'Strength', control: 'number', default: 0.85, min: 0, max: 2, step: 0.05 },
        { name: 'control_type', label: 'Type', control: 'text', default: 'depth' },
    ];
}

export class MxNunchakuZImageDiTLoaderNode extends MxNodeBase {
    static typeId = 'zimage.nunchaku_dit_loader';
    static title = 'Nunchaku Z-Image DiT Loader';
    static category = 'Z-Image';
    static headerColor = '#0284c7';
    static inputPorts = [];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [
        { name: 'model_path', label: 'SVDQ Model Path', control: 'text', default: '' },
        { name: 'cache_threshold', label: 'Cache Threshold', control: 'number', default: 0.0, min: 0, max: 1, step: 0.01 },
    ];
}

export class MxNunchakuZImageLoraLoaderNode extends MxNodeBase {
    static typeId = 'zimage.nunchaku_lora_loader';
    static title = 'Nunchaku Z-Image LoRA Loader';
    static category = 'Z-Image';
    static headerColor = '#0284c7';
    static inputPorts = [{ name: 'model', type: 'MODEL' }];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [
        { name: 'lora_path', label: 'LoRA Path', control: 'text', default: '' },
        { name: 'strength', label: 'Strength', control: 'number', default: 1.0, min: -2, max: 2, step: 0.05 },
    ];
}

export class MxTextEncodeQwenImage21Node extends MxNodeBase {
    static typeId = 'qwen_image.text_encode_21';
    static title = 'Text Encode Qwen-Image 2.1';
    static category = 'Qwen-Image';
    static headerColor = '#d97706';
    static inputPorts = [
        { name: 'text_encoder', type: 'TEXT_ENCODER' },
        { name: 'ref_image', type: 'IMAGE', optional: true },
        { name: 'vae', type: 'VAE', optional: true },
    ];
    static outputPorts = [{ name: 'conditioning', type: 'CONDITIONING' }];
    static widgetSpecs = [{ name: 'prompt', label: 'Prompt', control: 'textarea', default: '' }];
}

export class MxQwenImage21CacheNode extends MxNodeBase {
    static typeId = 'qwen_image.cache_21';
    static title = 'Qwen-Image 2.1 Cache';
    static category = 'Qwen-Image';
    static headerColor = '#d97706';
    static inputPorts = [{ name: 'model', type: 'MODEL' }];
    static outputPorts = [{ name: 'model', type: 'MODEL' }];
    static widgetSpecs = [{ name: 'threshold', label: 'Threshold', control: 'number', default: 0.1, min: 0, max: 1, step: 0.01 }];
}

export class MxPrimitiveStringNode extends MxNodeBase {
    static typeId = 'core.primitive_string';
    static title = 'String (Multiline)';
    static category = 'Primitives';
    static headerColor = '#10b981';
    static inputPorts = [];
    static outputPorts = [{ name: 'value', type: 'STRING' }];
    static widgetSpecs = [{ name: 'value', label: 'Value', control: 'textarea', default: '' }];
}

export class MxPrimitiveIntNode extends MxNodeBase {
    static typeId = 'core.primitive_int';
    static title = 'Int';
    static category = 'Primitives';
    static headerColor = '#3b82f6';
    static inputPorts = [];
    static outputPorts = [{ name: 'value', type: 'INT' }];
    static widgetSpecs = [{ name: 'value', label: 'Value', control: 'int', default: 0, step: 1 }];
}

export class MxPrimitiveFloatNode extends MxNodeBase {
    static typeId = 'core.primitive_float';
    static title = 'Float';
    static category = 'Primitives';
    static headerColor = '#6366f1';
    static inputPorts = [];
    static outputPorts = [{ name: 'value', type: 'FLOAT' }];
    static widgetSpecs = [{ name: 'value', label: 'Value', control: 'number', default: 0, step: 0.1 }];
}

export class MxPrimitiveBoolNode extends MxNodeBase {
    static typeId = 'core.primitive_bool';
    static title = 'Boolean';
    static category = 'Primitives';
    static headerColor = '#64748b';
    static inputPorts = [];
    static outputPorts = [{ name: 'value', type: 'BOOL' }];
    static widgetSpecs = [{ name: 'value', label: 'Value', control: 'bool', default: false }];
}

export class MxSeedNode extends MxNodeBase {
    static typeId = 'core.seed';
    static title = 'Seed';
    static category = 'Primitives';
    static headerColor = '#3b82f6';
    static inputPorts = [];
    static outputPorts = [{ name: 'seed', type: 'INT' }];
    static widgetSpecs = [{ name: 'seed', label: 'Seed', control: 'int', default: 42, min: 0, step: 1 }];
}

export function registerBuiltInNodes() {
    [
        MxTextEncoderLoaderNode,
        MxDitLoaderNode,
        MxLoraLoaderNode,
        MxVaeLoaderNode,
        MxAudioEncoderLoaderNode,
        MxLayoutPromptNode,
        MxTextEncodeNode,
        MxEmptyLatentNode,
        MxLoadImageNode,
        MxVaeEncodeNode,
        MxLoadAudioNode,
        MxGetAudioDurationNode,
        MxAudioEncodeNode,
        MxSplitSigmasNode,
        MxKSamplerNode,
        MxVaeDecodeNode,
        MxSaveImageNode,
        MxSaveAudioNode,
        MxCreateVideoNode,
        MxConcatenateVideoNode,
        MxSaveVideoNode,
        MxModelSamplingAuraFlowNode,
        MxConditioningZeroOutNode,
        MxLegacyConditioningZeroOutNode,
        MxPrimitiveStringNode,
        MxPrimitiveIntNode,
        MxPrimitiveFloatNode,
        MxPrimitiveBoolNode,
        MxSeedNode,
        MxZImageControlNetApplyNode,
        MxNunchakuZImageDiTLoaderNode,
        MxNunchakuZImageLoraLoaderNode,
        MxTextEncodeQwenImage21Node,
        MxQwenImage21CacheNode,
    ].forEach(cls => MxNodeRegistry.register(cls));
}
