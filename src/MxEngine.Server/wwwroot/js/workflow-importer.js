/**
 * Universal Workflow Importer for MxEngine WebUI.
 * Supports:
 *   1) MxEngine native workflow JSON (schema_version: 1)
 *   2) ComfyUI UI graph JSON (nodes[] + links[], e.g. official moss-image.json)
 *   3) ComfyUI API prompt JSON ({ "1": { class_type, inputs } }, e.g. official moss-image-api.json)
 */

export function importAnyWorkflow(rawJson, options = {}) {
    if (!rawJson || typeof rawJson !== 'object') {
        throw new Error('Invalid JSON: expected an object.');
    }
    if (rawJson.schema_version === 1 && Array.isArray(rawJson.nodes)) {
        return { format: 'mxengine', workflow: rawJson, unmapped: [] };
    }
    if (Array.isArray(rawJson.nodes) && Array.isArray(rawJson.links)) {
        const wf = translateComfyUiGraph(rawJson, options);
        return { format: 'comfyui_ui', workflow: wf, unmapped: wf.unmapped || [] };
    }
    const vals = Object.values(rawJson);
    if (vals.length > 0 && vals.every(v => v && typeof v === 'object' && typeof v.class_type === 'string')) {
        const wf = translateComfyApiPrompt(rawJson, new Map(), options);
        return { format: 'comfyui_api', workflow: wf, unmapped: wf.unmapped || [] };
    }
    throw new Error('Unrecognized workflow JSON format. Expected MxEngine v1, ComfyUI UI JSON, or ComfyUI API JSON.');
}

function translateComfyUiGraph(comfy, options = {}) {
    // Convert ComfyUI UI format into a normalized API-like node map first, preserving positions!
    const linkById = new Map();
    for (const l of comfy.links) {
        // [link_id, from_node_id, from_slot, to_node_id, to_slot, type]
        if (Array.isArray(l) && l.length >= 5) {
            linkById.set(l[0], { fromNode: String(l[1]), fromSlot: l[2], toNode: String(l[3]), toSlot: l[4] });
        }
    }

    const primitiveValues = new Map();
    for (const n of comfy.nodes) {
        if (n.type === 'PrimitiveNode' && Array.isArray(n.widgets_values) && n.widgets_values.length > 0) {
            primitiveValues.set(String(n.id), n.widgets_values[0]);
        }
    }

    const CONTROL_AFTER_GEN = new Set(['randomize', 'fixed', 'increment', 'decrement']);
    const apiMap = {};
    const posMap = new Map();
    for (const n of comfy.nodes) {
        const id = String(n.id);
        posMap.set(id, {
            x: Array.isArray(n.pos) ? n.pos[0] : 100,
            y: Array.isArray(n.pos) ? n.pos[1] : 100,
        });
        const inputs = {};
        if (n.widgets_values_named && typeof n.widgets_values_named === 'object') {
            Object.assign(inputs, n.widgets_values_named);
        } else if (Array.isArray(n.widgets_values)) {
            const widgetInputs = (n.inputs || []).filter(i => i.widget && i.widget.name);
            let wIdx = 0;
            for (const wi of widgetInputs) {
                if (wIdx >= n.widgets_values.length) break;
                inputs[wi.name] = n.widgets_values[wIdx++];
                if ((wi.name === 'seed' || wi.name === 'noise_seed') &&
                    wIdx < n.widgets_values.length &&
                    typeof n.widgets_values[wIdx] === 'string' &&
                    CONTROL_AFTER_GEN.has(n.widgets_values[wIdx])) {
                    wIdx++; // skip ComfyUI UI-only control_after_generate slot
                }
            }
            // Fallback for classic ComfyUI nodes where widgets aren't listed in inputs[]
            if (widgetInputs.length === 0) {
                mapPositionalWidgets(n.type, n.widgets_values, inputs);
            }
        }
        for (const inp of (n.inputs || [])) {
            if (inp.link !== null && inp.link !== undefined && linkById.has(inp.link)) {
                const lk = linkById.get(inp.link);
                if (primitiveValues.has(lk.fromNode)) {
                    inputs[inp.name] = primitiveValues.get(lk.fromNode);
                } else {
                    inputs[inp.name] = [lk.fromNode, lk.fromSlot];
                }
            }
        }
        apiMap[id] = { class_type: n.type, inputs };
    }

    return translateComfyApiPrompt(apiMap, posMap, options);
}

// Built-in ComfyUI primitive / utility mappings (E-13). Plugin manifest `comfyMappings` can override these.
const BUILTIN_COMFY_MAPPINGS = {
    PrimitiveStringMultiline: { type_id: 'core.primitive_string', outputs: ['value'] },
    PrimitiveString: { type_id: 'core.primitive_string', outputs: ['value'] },
    PrimitiveFloat: { type_id: 'core.primitive_float', outputs: ['value'] },
    PrimitiveInt: { type_id: 'core.primitive_int', outputs: ['value'] },
    PrimitiveBoolean: { type_id: 'core.primitive_bool', outputs: ['value'] },
    SeedNode: { type_id: 'core.seed', outputs: ['seed'] },
};

// UI-only ComfyUI node types that carry no executable semantics and are intentionally skipped.
const IGNORED_COMFY_TYPES = new Set([
    'MarkdownNote', 'Note', 'Reroute', 'PrimitiveNode',
    'PreviewAny', 'Image Comparer (rgthree)', 'GetImageSize',
]);

function stripDynamicComboPrefix(name) {
    const idx = name.indexOf('.');
    return idx >= 0 ? name.slice(idx + 1) : name;
}

function matchWhen(when, inputs) {
    if (!when) return true;
    for (const [key, patterns] of Object.entries(when)) {
        const raw = inputs[key];
        if (raw === undefined || raw === null || Array.isArray(raw)) return false;
        const val = String(raw);
        const list = Array.isArray(patterns) ? patterns : [patterns];
        const matched = list.some(pattern => {
            const pat = String(pattern);
            if (pat.includes('*')) {
                const escaped = pat.split('*').map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('.*');
                return new RegExp(`^${escaped}$`, 'i').test(val);
            }
            return val.toLowerCase() === pat.toLowerCase();
        });
        if (!matched) return false;
    }
    return true;
}

function resolveComfyMapping(classType, inputs, effectiveMappings) {
    const direct = effectiveMappings[classType];
    if (direct && direct.type_id && matchWhen(direct.when, inputs)) return direct;
    for (const mapping of Object.values(effectiveMappings)) {
        if (mapping && mapping.class_type === classType && mapping.type_id && matchWhen(mapping.when, inputs)) {
            return mapping;
        }
    }
    return null;
}

function createNodeFromMapping(id, mapping, inputs, pos, nodes, outMap, catalogByType) {
    const typeId = mapping.type_id;
    const catalogNode = catalogByType.get(typeId);
    const inputPortNames = new Set((catalogNode?.inputs || []).map(p => p.name));
    const widgets = {};
    for (const [inName, val] of Object.entries(inputs || {})) {
        if (Array.isArray(val) && val.length >= 2) continue; // linked value handled in edge pass
        if (val === null || val === undefined) continue;
        if (inName === 'control_after_generate' || inName === 'audioUI') continue;
        let target = mapping.widget_map?.[inName];
        if (!target) {
            const stripped = stripDynamicComboPrefix(inName);
            if (inputPortNames.size === 0 || inputPortNames.has(inName)) target = inName;
            else if (inputPortNames.has(stripped)) target = stripped;
            else target = stripped;
        }
        widgets[target] = val;
    }
    nodes.push({ id, type_id: typeId, x: pos.x, y: pos.y, widgets });
    const outputNames = mapping.outputs || (catalogNode?.outputs || []).map(p => p.name);
    outputNames.forEach((portName, idx) => {
        if (portName) outMap.set(`${id}:${idx}`, { nodeId: id, portName });
    });
}

function mapPositionalWidgets(type, vals, out) {
    if (type === 'CLIPTextEncode' && vals.length >= 1) out.text = vals[0];
    else if (type === 'KSampler' && vals.length >= 7) {
        out.seed = vals[0]; out.steps = vals[2]; out.cfg = vals[3]; out.denoise = vals[6];
    } else if (type === 'KSamplerAdvanced' && vals.length >= 9) {
        out.noise_seed = vals[1]; out.steps = vals[3]; out.cfg = vals[4]; out.start_at_step = vals[7]; out.end_at_step = vals[8];
    } else if ((type === 'EmptyFlux2LatentImage' || type === 'EmptyLatentImage' || type === 'EmptySD3LatentImage') && vals.length >= 2) {
        out.width = vals[0]; out.height = vals[1];
        if (vals.length >= 3) out.batch_size = vals[2];
    } else if ((type === 'ModelSamplingSD3' || type === 'ModelSamplingAuraFlow') && vals.length >= 1) out.shift = vals[0];
    else if (type === 'SkipLayerGuidanceDiTSimple' && vals.length >= 2) out.single_layers = vals[1];
    else if ((type === 'SaveImage' || type === 'SaveImageAdvanced') && vals.length >= 1) out.filename_prefix = vals[0];
    else if ((type === 'MOSSImageUNETLoader' || type === 'UNETLoader' || type === 'UnetLoaderGGUF') && vals.length >= 1) out.unet_name = vals[0];
    else if ((type === 'MOSSImageCLIPLoader' || type === 'CLIPLoader' || type === 'CLIPLoaderGGUF') && vals.length >= 1) {
        out.clip_name = vals[0];
        if (vals.length >= 2) out.type = vals[1];
    } else if (type === 'VAELoader' && vals.length >= 1) out.vae_name = vals[0];
    else if (type === 'CheckpointLoaderSimple' && vals.length >= 1) out.ckpt_name = vals[0];
    else if (type === 'ModelPatchLoader' && vals.length >= 1) out.name = vals[0];
    else if (type === 'QwenImageDiffsynthControlnet' && vals.length >= 1) out.strength = vals[0];
    else if ((type === 'NunchakuZImageDiTLoader' || type === 'NunchakuQwenImageDiTLoader') && vals.length >= 1) out.model_name = vals[0];
    else if (type === 'NunchakuZImageLoraLoader' && vals.length >= 2) { out.lora_name = vals[0]; out.lora_strength = vals[1]; }
    else if (type === 'LoadImage' && vals.length >= 1) out.image = vals[0];
    else if (type === 'LoadAudio' && vals.length >= 1) out.audio = vals[0];
    else if (type === 'AudioEncoderLoader' && vals.length >= 1) out.audio_encoder_name = vals[0];
    else if ((type === 'LoraLoader' || type === 'LoraLoaderModelOnly') && vals.length >= 2) {
        out.lora_name = vals[0]; out.strength_model = vals[1];
    }
}

function translateComfyApiPrompt(apiMap, posMap = new Map(), options = {}) {
    const nodes = [];
    const edges = [];
    const unmapped = [];
    const catalogByType = new Map((options.catalog || []).map(n => [n.type_id, n]));
    const effectiveMappings = { ...BUILTIN_COMFY_MAPPINGS, ...(options.comfyMappings || {}) };

    // Resolve passthrough modifier/routing nodes (ModelSamplingSD3, SkipLayerGuidanceDiTSimple,
    // Reroute, ComfySwitchNode, ImageScaleToTotalPixels).
    const passthroughSource = new Map(); // nodeId -> [srcNodeId, srcSlot]
    for (const [id, spec] of Object.entries(apiMap)) {
        const ct = spec.class_type;
        if ((ct === 'ModelSamplingSD3' || ct === 'SkipLayerGuidanceDiTSimple') && Array.isArray(spec.inputs?.model)) {
            passthroughSource.set(id, spec.inputs.model);
        } else if (ct === 'ImageScaleToTotalPixels' && Array.isArray(spec.inputs?.image)) {
            passthroughSource.set(id, spec.inputs.image);
        } else if (ct === 'ComfySwitchNode') {
            const pick = spec.inputs?.switch ? spec.inputs?.on_true : spec.inputs?.on_false;
            const fallback = Array.isArray(spec.inputs?.on_true) ? spec.inputs.on_true : spec.inputs?.on_false;
            if (Array.isArray(pick)) passthroughSource.set(id, pick);
            else if (Array.isArray(fallback)) passthroughSource.set(id, fallback);
        } else if (ct === 'Reroute') {
            const firstLink = Object.values(spec.inputs || {}).find(v => Array.isArray(v) && v.length >= 2);
            if (firstLink) passthroughSource.set(id, firstLink);
        }
    }

    function resolveModifiersForModel(modelLink) {
        let shift = null;
        let skipLayers = null;
        let cur = modelLink;
        let guard = 0;
        while (Array.isArray(cur) && guard++ < 32) {
            const src = apiMap[String(cur[0])];
            if (!src) break;
            if (src.class_type === 'ModelSamplingSD3') {
                if (typeof src.inputs?.shift === 'number') shift = src.inputs.shift;
                cur = src.inputs?.model;
                continue;
            }
            if (src.class_type === 'SkipLayerGuidanceDiTSimple') {
                if (typeof src.inputs?.single_layers === 'string') skipLayers = src.inputs.single_layers;
                cur = src.inputs?.model;
                continue;
            }
            break;
        }
        return { shift, skipLayers };
    }

    function resolveLink(link) {
        let cur = link;
        let guard = 0;
        while (Array.isArray(cur) && passthroughSource.has(String(cur[0])) && guard++ < 10) {
            cur = passthroughSource.get(String(cur[0]));
        }
        return cur;
    }

    // Track output mapping: `${origId}:${slot}` -> { nodeId, portName }
    const outMap = new Map();
    let autoCol = 0;
    const getPos = (id, fallbackCol, fallbackRow) => {
        if (posMap.has(id)) return posMap.get(id);
        return { x: 40 + fallbackCol * 320, y: 40 + fallbackRow * 240 };
    };

    // Pass 1: Create MxEngine nodes
    for (const [id, spec] of Object.entries(apiMap)) {
        const ct = spec.class_type;
        const inp = spec.inputs || {};
        if (ct === 'ModelSamplingSD3' || ct === 'SkipLayerGuidanceDiTSimple' ||
            ct === 'ComfySwitchNode' || ct === 'ImageScaleToTotalPixels') continue;

        // E-13: plugin manifest comfyMappings and built-in primitive mappings take precedence over legacy branches.
        const mappedSpec = resolveComfyMapping(ct, inp, effectiveMappings);
        if (mappedSpec) {
            createNodeFromMapping(id, mappedSpec, inp, getPos(id, 0, 0), nodes, outMap, catalogByType);
            continue;
        }

        if (ct === 'MOSSImageHFLoader') {
            // Split combined HF loader into 3 modular MxEngine loaders
            const p = getPos(id, 0, 0);
            const ditId = `${id}_dit`, teId = `${id}_te`, vaeId = `${id}_vae`;
            nodes.push({ id: teId, type_id: 'moss_image.text_encoder_loader', x: p.x, y: p.y - 180, widgets: {} });
            nodes.push({ id: ditId, type_id: 'moss_image.dit_loader', x: p.x, y: p.y, widgets: {} });
            nodes.push({ id: vaeId, type_id: 'moss_image.vae_loader', x: p.x, y: p.y + 180, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: ditId, portName: 'model' });
            outMap.set(`${id}:1`, { nodeId: teId, portName: 'text_encoder' });
            outMap.set(`${id}:2`, { nodeId: vaeId, portName: 'vae' });
        } else if (ct === 'MOSSImageUNETLoader' || ct === 'UNETLoader' || ct === 'UnetLoaderGGUF' || ct === 'MOSSImageHFDiTLoader') {
            const p = getPos(id, 0, 1);
            const w = {};
            if (inp.unet_name) w.checkpoint_path = inp.unet_name;
            nodes.push({ id, type_id: 'moss_image.dit_loader', x: p.x, y: p.y, widgets: w });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'MOSSImageCLIPLoader' || ct === 'CLIPLoader' || ct === 'CLIPLoaderGGUF' || ct === 'MOSSImageHFTextEncoderLoader') {
            const p = getPos(id, 0, 0);
            const w = {};
            if (inp.clip_name) w.text_encoder_path = inp.clip_name;
            nodes.push({ id, type_id: 'moss_image.text_encoder_loader', x: p.x, y: p.y, widgets: w });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'text_encoder' });
        } else if (ct === 'AudioEncoderLoader') {
            const p = getPos(id, 0, 3);
            nodes.push({ id, type_id: 'core.audio_encoder_loader', x: p.x, y: p.y, widgets: { model_path: inp.audio_encoder_name || '' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'audio_encoder' });
        } else if (ct === 'LoadAudio') {
            const p = getPos(id, 0, 4);
            nodes.push({ id, type_id: 'core.load_audio', x: p.x, y: p.y, widgets: { audio_path: inp.audio || '' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'audio' });
        } else if (ct === 'AudioEncoderEncode') {
            const p = getPos(id, 1, 3);
            nodes.push({ id, type_id: 'core.audio_encode', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'audio_cond' });
        } else if (ct === 'LongCatAvatarToVideo') {
            const p = getPos(id, 2, 1);
            nodes.push({ id, type_id: 'longcat.avatar_to_video', x: p.x, y: p.y, widgets: { width: inp.width || 768, height: inp.height || 512, length: inp.length || 125 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'positive' });
            outMap.set(`${id}:1`, { nodeId: id, portName: 'negative' });
            outMap.set(`${id}:2`, { nodeId: id, portName: 'latent' });
        } else if (ct === 'LongCatCache') {
            const p = getPos(id, 1, 2);
            nodes.push({ id, type_id: 'longcat.cache', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'HyperFlowSigmas') {
            const p = getPos(id, 2, 0);
            nodes.push({ id, type_id: 'minimax.hyperflow_sigmas', x: p.x, y: p.y, widgets: { steps: inp.steps || 6 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'sigmas' });
        } else if (ct === 'MiniMaxH3ImageToVideo') {
            const p = getPos(id, 2, 1);
            nodes.push({ id, type_id: 'minimax.image_to_video', x: p.x, y: p.y, widgets: { width: inp.width || 1344, height: inp.height || 768, length: inp.length || 124 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'positive' });
            outMap.set(`${id}:1`, { nodeId: id, portName: 'video_latent' });
            outMap.set(`${id}:2`, { nodeId: id, portName: 'audio_latent' });
        } else if (ct === 'MiniMaxH3ReferenceToVideo') {
            const p = getPos(id, 2, 1);
            nodes.push({ id, type_id: 'minimax.reference_to_video', x: p.x, y: p.y, widgets: { width: inp.width || 1344, height: inp.height || 768, length: inp.length || 124 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'positive' });
            outMap.set(`${id}:1`, { nodeId: id, portName: 'video_latent' });
            outMap.set(`${id}:2`, { nodeId: id, portName: 'audio_latent' });
        } else if (ct === 'SplitSigmas') {
            const p = getPos(id, 2, 2);
            nodes.push({ id, type_id: 'core.split_sigmas', x: p.x, y: p.y, widgets: { step: inp.step || 4 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'high_sigmas' });
            outMap.set(`${id}:1`, { nodeId: id, portName: 'low_sigmas' });
        } else if (ct === 'CreateVideo') {
            const p = getPos(id, 4, 1);
            nodes.push({ id, type_id: 'core.create_video', x: p.x, y: p.y, widgets: { fps: inp.fps || 25 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'video' });
        } else if (ct === 'ConcatenateVideo') {
            const p = getPos(id, 4, 2);
            nodes.push({ id, type_id: 'core.concatenate_video', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'video' });
        } else if (ct === 'SaveVideo') {
            const p = getPos(id, 5, 1);
            nodes.push({ id, type_id: 'core.save_video', x: p.x, y: p.y, widgets: { output_path: inp.filename_prefix || 'output.mp4' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'saved_path' });
        } else if (ct === 'ModelSamplingAuraFlow') {
            const p = getPos(id, 1, 1);
            nodes.push({ id, type_id: 'zimage.sampling_auraflow', x: p.x, y: p.y, widgets: { shift: inp.shift || 3.0 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'ConditioningZeroOut') {
            const p = getPos(id, 2, 2);
            nodes.push({ id, type_id: 'core.conditioning_zero_out', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'conditioning' });
        } else if (ct === 'QwenImageDiffsynthControlnet') {
            const p = getPos(id, 2, 1);
            nodes.push({ id, type_id: 'zimage.controlnet_apply', x: p.x, y: p.y, widgets: { strength: inp.strength || 0.85 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'NunchakuZImageDiTLoader' || ct === 'NunchakuQwenImageDiTLoader') {
            const p = getPos(id, 0, 1);
            nodes.push({ id, type_id: 'zimage.nunchaku_dit_loader', x: p.x, y: p.y, widgets: { model_path: inp.model_path || '' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'NunchakuZImageLoraLoader') {
            const p = getPos(id, 1, 1);
            nodes.push({ id, type_id: 'zimage.nunchaku_lora_loader', x: p.x, y: p.y, widgets: { lora_path: inp.lora_name || '', strength: inp.lora_strength || 1.0 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'TextEncodeQwenImage21') {
            const p = getPos(id, 1, 0);
            nodes.push({ id, type_id: 'qwen_image.text_encode_21', x: p.x, y: p.y, widgets: { prompt: inp.prompt || '' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'conditioning' });
        } else if (ct === 'QwenImage21Cache') {
            const p = getPos(id, 1, 2);
            nodes.push({ id, type_id: 'qwen_image.cache_21', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'EmptyYuE2LatentAudio') {
            const p = getPos(id, 2, 2);
            nodes.push({ id, type_id: 'yue2.empty_latent_audio', x: p.x, y: p.y, widgets: { duration_sec: inp.seconds || 30 } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'latent' });
        } else if (ct === 'SheetSage2AudioToABC') {
            const p = getPos(id, 1, 3);
            nodes.push({ id, type_id: 'yue2.sheetsage2_audio_to_abc', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'abc_notation' });
        } else if (ct === 'YuE2GenerateABC') {
            const p = getPos(id, 1, 1);
            nodes.push({ id, type_id: 'yue2.generate_abc', x: p.x, y: p.y, widgets: { tags: inp.tags || '', lyrics: inp.lyrics || '' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'abc_notation' });
        } else if (ct === 'YuE2GenerateMusic') {
            const p = getPos(id, 2, 1);
            nodes.push({ id, type_id: 'yue2.generate_music', x: p.x, y: p.y, widgets: { tags: inp.tags || '', lyrics: inp.lyrics || '' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'positive' });
            outMap.set(`${id}:1`, { nodeId: id, portName: 'negative' });
        } else if (ct === 'SaveAudioAdvanced') {
            const p = getPos(id, 5, 1);
            nodes.push({ id, type_id: 'core.save_audio', x: p.x, y: p.y, widgets: { output_path: inp.filename_prefix || 'output.wav' } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'saved_path' });
        } else if (ct === 'VAELoader' || ct === 'MOSSImageHFVAELoader') {
            const p = getPos(id, 0, 2);
            const w = {};
            if (inp.vae_name) w.vae_path = inp.vae_name;
            nodes.push({ id, type_id: 'moss_image.vae_loader', x: p.x, y: p.y, widgets: w });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'vae' });
        } else if (ct === 'LoraLoader' || ct === 'LoraLoaderModelOnly') {
            const p = getPos(id, 1, 1);
            nodes.push({
                id, type_id: 'core.lora_loader', x: p.x, y: p.y,
                widgets: {
                    lora_path: inp.lora_name || 'MOSS-Image-Base-8-steps-dmd.safetensors',
                    strength: typeof inp.strength_model === 'number' ? inp.strength_model : 1.0,
                },
            });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'model' });
        } else if (ct === 'CLIPTextEncode') {
            const p = getPos(id, 1, autoCol++ % 2);
            nodes.push({ id, type_id: 'core.text_encode', x: p.x, y: p.y, widgets: { text: String(inp.text ?? '') } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'conditioning' });
        } else if (ct === 'EmptyFlux2LatentImage' || ct === 'EmptyLatentImage' || ct === 'EmptySD3LatentImage') {
            const p = getPos(id, 1, 2);
            nodes.push({
                id, type_id: 'core.empty_latent', x: p.x, y: p.y,
                widgets: { width: Number(inp.width || 1024), height: Number(inp.height || 1024) },
            });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'latent' });
        } else if (ct === 'LoadImage') {
            const p = getPos(id, 0, 2);
            nodes.push({ id, type_id: 'core.load_image', x: p.x, y: p.y, widgets: { image_path: String(inp.image || '') } });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'image' });
        } else if (ct === 'VAEEncode') {
            const p = getPos(id, 1, 2);
            nodes.push({ id, type_id: 'core.vae_encode', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'latent' });
        } else if (ct === 'KSampler' || ct === 'KSamplerAdvanced') {
            const p = getPos(id, 2, 0);
            const mods = resolveModifiersForModel(inp.model);
            const rawSeed = ct === 'KSamplerAdvanced' ? (inp.noise_seed ?? inp.seed ?? 42) : (inp.seed ?? 42);
            const stepsVal = Number.isFinite(Number(inp.steps)) ? Number(inp.steps) : 50;
            let denoiseVal = Number.isFinite(Number(inp.denoise)) ? Number(inp.denoise) : 1.0;
            if (ct === 'KSamplerAdvanced' && typeof inp.start_at_step === 'number' && stepsVal > 0 && inp.start_at_step > 0) {
                denoiseVal = Math.max(0.05, Math.min(1.0, (stepsVal - inp.start_at_step) / stepsVal));
            }
            nodes.push({
                id, type_id: 'core.ksampler', x: p.x, y: p.y,
                widgets: {
                    seed: Number.isFinite(Number(rawSeed)) ? Number(rawSeed) : 42,
                    steps: stepsVal,
                    cfg: Number.isFinite(Number(inp.cfg)) ? Number(inp.cfg) : 3.0,
                    shift: mods.shift !== null ? mods.shift : 5.0,
                    denoise: denoiseVal,
                    skip_layers: mods.skipLayers !== null ? mods.skipLayers : '22',
                },
            });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'latent' });
        } else if (ct === 'VAEDecode') {
            const p = getPos(id, 3, 0);
            nodes.push({ id, type_id: 'core.vae_decode', x: p.x, y: p.y, widgets: {} });
            outMap.set(`${id}:0`, { nodeId: id, portName: 'image' });
        } else if (ct === 'SaveImage' || ct === 'SaveImageAdvanced' || ct === 'PreviewImage') {
            const p = getPos(id, 4, 0);
            const prefix = String(inp.filename_prefix || 'moss_image');
            nodes.push({ id, type_id: 'core.save_image', x: p.x, y: p.y, widgets: { output_path: `output/${prefix}.png` } });
        } else if (catalogByType.has(ct)) {
            // E-13: exact typeId match in the dynamic node catalog (built-in or plugin node).
            createNodeFromMapping(id, { type_id: ct }, inp, getPos(id, 0, 0), nodes, outMap, catalogByType);
        } else if (!IGNORED_COMFY_TYPES.has(ct)) {
            unmapped.push({ id, class_type: ct, reason: 'No MxEngine node or plugin mapping for this ComfyUI class_type.' });
        }
    }

    // Pass 2: Wire edges
    const portAliases = {
        clip: 'text_encoder',
        latent_image: 'latent',
        samples: 'latent',
        images: 'image',
        pixels: 'image',
    };

    const nodeTypeById = new Map(nodes.map(n => [n.id, n.type_id]));
    const resolveTargetPort = (inName, targetTypeId) => {
        const catalogNode = catalogByType.get(targetTypeId);
        const ports = catalogNode?.inputs || [];
        const stripped = stripDynamicComboPrefix(inName);
        const candidates = [inName, stripped, portAliases[inName], portAliases[stripped]].filter(Boolean);
        if (ports.length === 0) return candidates[0] || inName;
        for (const candidate of candidates) {
            if (ports.some(p => p.name === candidate)) return candidate;
        }
        return null;
    };

    for (const [id, spec] of Object.entries(apiMap)) {
        if (spec.class_type === 'ModelSamplingSD3' || spec.class_type === 'SkipLayerGuidanceDiTSimple' ||
            spec.class_type === 'ComfySwitchNode' || spec.class_type === 'ImageScaleToTotalPixels') continue;
        const targetTypeId = nodeTypeById.get(id);
        if (!targetTypeId) continue;
        for (const [inName, val] of Object.entries(spec.inputs || {})) {
            if (!Array.isArray(val) || val.length < 2) continue;
            const resolved = resolveLink(val);
            const srcKey = `${resolved[0]}:${resolved[1]}`;
            const mapped = outMap.get(srcKey);
            if (!mapped) continue;
            const targetPort = resolveTargetPort(inName, targetTypeId);
            if (!targetPort) {
                unmapped.push({
                    id,
                    class_type: spec.class_type,
                    port: inName,
                    reason: `Target node '${targetTypeId}' has no input port matching '${inName}'.`,
                });
                continue;
            }
            edges.push({
                from_node: mapped.nodeId,
                from_port: mapped.portName,
                to_node: id,
                to_port: targetPort,
            });
        }
    }

    return { schema_version: 1, nodes, edges, unmapped };
}
