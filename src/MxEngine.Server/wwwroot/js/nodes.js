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

export function registerBuiltInNodes() {
    [
        MxTextEncoderLoaderNode,
        MxDitLoaderNode,
        MxLoraLoaderNode,
        MxVaeLoaderNode,
        MxLayoutPromptNode,
        MxTextEncodeNode,
        MxEmptyLatentNode,
        MxLoadImageNode,
        MxVaeEncodeNode,
        MxKSamplerNode,
        MxVaeDecodeNode,
        MxSaveImageNode,
    ].forEach(cls => MxNodeRegistry.register(cls));
}
