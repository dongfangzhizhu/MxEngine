import { MxNodeBase, MxNodeRegistry } from './node-base.js';
import { registerBuiltInNodes } from './nodes.js';
import { MxGraphCanvas } from './graph-canvas.js';
import { importAnyWorkflow } from './workflow-importer.js';

registerBuiltInNodes();

let nodeCatalog = [];
let comfyMappings = {};

const LITERAL_PORT_TYPES = new Set(['STRING', 'INT', 'FLOAT', 'BOOL']);

function registerDynamicNodes(entries) {
    for (const entry of entries) {
        if (!entry || !entry.type_id || MxNodeRegistry.has(entry.type_id)) continue;
        const DynamicNode = class extends MxNodeBase {};
        DynamicNode.typeId = entry.type_id;
        DynamicNode.title = entry.title || entry.type_id;
        DynamicNode.category = entry.category || 'Plugins';
        DynamicNode.headerColor = entry.source && entry.source !== 'builtin' ? '#7c3aed' : '#334155';
        DynamicNode.inputPorts = (entry.inputs || []).map(p => ({
            name: p.name,
            type: p.port_type,
            optional: Boolean(p.optional) || LITERAL_PORT_TYPES.has(p.port_type),
        }));
        DynamicNode.outputPorts = (entry.outputs || []).map(p => ({ name: p.name, type: p.port_type }));
        const widgets = (entry.widgets && entry.widgets.length > 0)
            ? entry.widgets
            : (entry.inputs || []).filter(p => LITERAL_PORT_TYPES.has(p.port_type)).map(p => ({
                name: p.name,
                control: p.port_type === 'STRING' ? 'text' : p.port_type === 'INT' ? 'int' : p.port_type === 'FLOAT' ? 'number' : 'bool',
                default: p.default_value,
            }));
        DynamicNode.widgetSpecs = widgets.map(w => ({
            name: w.name,
            label: w.label || w.name,
            control: w.control || 'text',
            default: w.default,
            min: w.min,
            max: w.max,
            step: w.step,
        }));
        MxNodeRegistry.register(DynamicNode);
    }
}

function getStoredApiKey() {
    return (typeof sessionStorage !== 'undefined' && sessionStorage.getItem('mxengine_api_key'))
        || (typeof localStorage !== 'undefined' && localStorage.getItem('mxengine_api_key'))
        || '';
}

function getAuthHeaders(extra = {}) {
    const key = getStoredApiKey();
    return key ? { ...extra, 'X-API-Key': key } : { ...extra };
}

function updateApiKeyButtonState(state = null) {
    const btn = document.getElementById('btn-api-key');
    if (!btn) return;
    btn.classList.remove('authed', 'auth-needed');
    if (state === 'needed') {
        btn.classList.add('auth-needed');
        btn.textContent = '⚠ Auth Required';
    } else if (getStoredApiKey()) {
        btn.classList.add('authed');
        btn.textContent = '🔒 API Key';
    } else {
        btn.textContent = '🔑 API Key';
    }
}

function openAuthModal(reason = '') {
    const modal = document.getElementById('auth-modal');
    const input = document.getElementById('auth-api-key-input');
    const errEl = document.getElementById('auth-modal-error');
    if (!modal || !input) return;
    input.value = getStoredApiKey();
    if (errEl) {
        errEl.textContent = reason;
        errEl.style.display = reason ? 'block' : 'none';
    }
    modal.style.display = 'flex';
    setTimeout(() => input.focus(), 10);
}

function closeAuthModal() {
    const modal = document.getElementById('auth-modal');
    if (modal) modal.style.display = 'none';
}

// Audit F07: centralized authenticated fetch that injects X-API-Key on EVERY API call and opens
// the login modal automatically if the server returns 401 Unauthorized.
async function apiFetch(url, options = {}) {
    const opts = { ...options, headers: getAuthHeaders(options.headers || {}) };
    const resp = await fetch(url, opts);
    if (resp.status === 401) {
        updateApiKeyButtonState('needed');
        openAuthModal('Authentication required (HTTP 401). Please enter the server --api-key.');
    }
    return resp;
}

async function loadNodeCatalog() {
    try {
        const r = await apiFetch('/api/v1/nodes');
        if (!r.ok) return;
        const data = await r.json();
        nodeCatalog = data.nodes || [];
        comfyMappings = data.comfy_mappings || {};
        registerDynamicNodes(nodeCatalog);
        updateApiKeyButtonState();
    } catch {
        // offline server: built-in WebUI nodes still work
    }
}

const logMsgEl = document.getElementById('log-msg');
const statsEl = document.getElementById('log-stats');
const statusPill = document.getElementById('worker-status');
const activeWfNameEl = document.getElementById('active-wf-name');
const ctxMenuEl = document.getElementById('context-menu');
const runBtn = document.getElementById('btn-run');

let activeWorkflowName = 'moss_8step_dmd';
const runHistory = [];

// Audit P3-01, E02: real-time SSE progress stream using single-use short-TTL stream ticket when --api-key is enabled
let activeEventSource = null;
async function connectProgressEvents() {
    if (typeof EventSource === 'undefined') return;
    try {
        activeEventSource?.close();
        let eventsUrl = '/api/v1/events';
        const authHeaders = getAuthHeaders();
        if (authHeaders['X-API-Key']) {
            const tr = await fetch('/api/v1/auth/stream-ticket', { method: 'POST', headers: authHeaders });
            if (tr.ok) {
                const td = await tr.json();
                if (td && td.ticket) {
                    eventsUrl = `/api/v1/events?ticket=${encodeURIComponent(td.ticket)}`;
                }
            }
        }
        activeEventSource = new EventSource(eventsUrl);
        activeEventSource.addEventListener('progress', (e) => {
            try {
                const evt = JSON.parse(e.data);
                const pct = evt.total_steps > 0 ? Math.round((evt.step / evt.total_steps) * 100) : 0;
                log(`Node ${evt.node_id || '...'} (${evt.step || 0}/${evt.total_steps || 0}, ${pct}%)`, evt.message || '');
            } catch { /* ignore malformed event */ }
        });
        activeEventSource.addEventListener('job_cancelled', (e) => {
            try {
                const evt = JSON.parse(e.data);
                log(`Job ${evt.job_id} cancelled cooperatively.`);
            } catch { /* ignore */ }
        });
    } catch {
        // offline or unsupported environment
    }
}

function log(msg, stats = '') {
    logMsgEl.textContent = msg;
    if (stats) statsEl.textContent = stats;
}

connectProgressEvents();

function setActiveWorkflowName(name) {
    activeWorkflowName = name;
    activeWfNameEl.textContent = name;
}

const canvas = new MxGraphCanvas(
    document.getElementById('canvas-viewport'),
    document.getElementById('canvas-world'),
    document.getElementById('wire-layer'),
    log
);

// Sidebar tabs
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
});

// Node palette (all subclasses of MxNodeBase)
function renderPalette(filter = '') {
    const listEl = document.getElementById('palette-list');
    listEl.innerHTML = '';
    const q = filter.trim().toLowerCase();
    const byCat = new Map();
    for (const cls of MxNodeRegistry.listAll()) {
        if (q && !cls.title.toLowerCase().includes(q) && !cls.typeId.toLowerCase().includes(q)) continue;
        if (!byCat.has(cls.category)) byCat.set(cls.category, []);
        byCat.get(cls.category).push(cls);
    }

    for (const [cat, classes] of byCat) {
        const hdr = document.createElement('div');
        hdr.className = 'palette-cat';
        hdr.textContent = cat;
        listEl.appendChild(hdr);
        for (const cls of classes) {
            const item = document.createElement('div');
            item.className = 'palette-item';
            item.draggable = true;
            const swatch = document.createElement('span');
            swatch.className = 'palette-swatch';
            swatch.style.background = cls.headerColor;
            const titleSpan = document.createElement('span');
            titleSpan.textContent = cls.experimental ? `${cls.title} (experimental)` : cls.title;
            if (cls.experimental) {
                item.title = cls.experimentalNote || 'Kernel-verified only: end-to-end workflow not executable yet.';
            }
            item.append(swatch, titleSpan);
            item.addEventListener('click', () => {
                canvas.pushHistory();
                const center = canvas.screenToWorld(window.innerWidth / 2, window.innerHeight / 2);
                const n = canvas.addNode(cls.typeId, center.x - 130 + (Math.random() * 40 - 20), center.y - 60 + (Math.random() * 40 - 20));
                canvas.selectNode(n.id);
                canvas.pushHistory();
                log(`Added node: ${cls.title} (${n.id})`);
            });
            item.addEventListener('dragstart', (e) => e.dataTransfer.setData('text/mx-node', cls.typeId));
            listEl.appendChild(item);
        }
    }
}

document.getElementById('node-search').addEventListener('input', (e) => renderPalette(e.target.value));

// Canvas drag-and-drop: supports BOTH dragging nodes from palette AND dropping ComfyUI/MxEngine .json files!
const viewport = document.getElementById('canvas-viewport');
viewport.addEventListener('dragover', (e) => e.preventDefault());
viewport.addEventListener('drop', async (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file && file.name.toLowerCase().endsWith('.json')) {
        await importWorkflowFromText(await file.text(), file.name.replace(/\.json$/i, ''));
        return;
    }
    const typeId = e.dataTransfer.getData('text/mx-node') || e.dataTransfer.getData('text/plain');
    if (!typeId) return;
    canvas.pushHistory();
    const pt = canvas.screenToWorld(e.clientX, e.clientY);
    const n = canvas.addNode(typeId, pt.x - 130, pt.y - 20);
    canvas.selectNode(n.id);
    canvas.pushHistory();
    log(`Dropped node: ${n.title} (${n.id})`);
});

// Built-in MOSS-Image preset workflows
const PRESETS = [
    {
        id: 'moss_8step_dmd',
        title: 'MOSS-Image 8-Step DMD (1024×1024)',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 40, widgets: {} },
                { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 240, widgets: {} },
                { id: 'n3', type_id: 'core.lora_loader', x: 340, y: 240, widgets: { strength: 1.0 } },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 420, widgets: {} },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'A cinematic close-up photograph of a red apple with water droplets on a rustic wooden table, warm morning sunlight, 8k uhd' } },
                { id: 'n6', type_id: 'core.text_encode', x: 340, y: 440, widgets: { text: '' } },
                { id: 'n7', type_id: 'core.empty_latent', x: 660, y: 440, widgets: { width: 1024, height: 1024 } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 70, widgets: { seed: 42, steps: 8, cfg: 1.0, shift: 5.0, denoise: 1.0, skip_layers: '22' } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/moss_1024_dmd8.png' } },
            ],
            edges: [
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n6', to_port: 'text_encoder' },
                { from_node: 'n2', from_port: 'model', to_node: 'n3', to_port: 'model' },
                { from_node: 'n3', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n7', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
    {
        id: 'moss_50step_cfg3',
        title: 'MOSS-Image Official 50-Step CFG=3',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 40, widgets: {} },
                { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 240, widgets: {} },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 400, widgets: {} },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'A serene Japanese garden with cherry blossoms falling over a koi pond, soft golden hour light' } },
                { id: 'n6', type_id: 'core.text_encode', x: 340, y: 240, widgets: { text: '' } },
                { id: 'n7', type_id: 'core.empty_latent', x: 340, y: 440, widgets: { width: 1024, height: 1024 } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 80, widgets: { seed: 42, steps: 50, cfg: 3.0, shift: 5.0, denoise: 1.0, skip_layers: '22' } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/moss_1024_cfg3.png' } },
            ],
            edges: [
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n6', to_port: 'text_encoder' },
                { from_node: 'n2', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n7', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
    {
        id: 'moss_img2img',
        title: 'MOSS-Image Img2Img (VAE Encode, latest output)',
        description: 'Leave image_path empty to automatically use the most recent PNG in output/ (or set an explicit path).',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 30, widgets: {} },
                { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 220, widgets: {} },
                { id: 'n3', type_id: 'core.lora_loader', x: 340, y: 220, widgets: { strength: 1.0 } },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 410, widgets: {} },
                { id: 'n11', type_id: 'core.load_image', x: 30, y: 560, widgets: { image_path: '' } },
                { id: 'n12', type_id: 'core.vae_encode', x: 340, y: 500, widgets: {} },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'A golden crystal apple glowing on dark marble' } },
                { id: 'n6', type_id: 'core.text_encode', x: 660, y: 470, widgets: { text: '' } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 80, widgets: { seed: 123, steps: 8, cfg: 1.0, shift: 5.0, denoise: 0.65, skip_layers: '22' } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/moss_1024_img2img.png' } },
            ],
            edges: [
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n6', to_port: 'text_encoder' },
                { from_node: 'n2', from_port: 'model', to_node: 'n3', to_port: 'model' },
                { from_node: 'n3', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n11', from_port: 'image', to_node: 'n12', to_port: 'image' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n12', to_port: 'vae' },
                { from_node: 'n12', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
    {
        id: 'moss_layout',
        title: 'MOSS-Image Layout Control',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n0', type_id: 'moss_image.layout_prompt', x: 30, y: 20, widgets: {} },
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 240, widgets: {} },
                { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 430, widgets: {} },
                { id: 'n3', type_id: 'core.lora_loader', x: 340, y: 430, widgets: { strength: 1.0 } },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 600, widgets: {} },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: '' } },
                { id: 'n6', type_id: 'core.text_encode', x: 340, y: 220, widgets: { text: '' } },
                { id: 'n7', type_id: 'core.empty_latent', x: 660, y: 440, widgets: { width: 1024, height: 1024 } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 80, widgets: { seed: 42, steps: 8, cfg: 1.0, shift: 5.0, denoise: 1.0, skip_layers: '22' } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/moss_1024_layout.png' } },
            ],
            edges: [
                { from_node: 'n0', from_port: 'prompt', to_node: 'n5', to_port: 'text' },
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n6', to_port: 'text_encoder' },
                { from_node: 'n2', from_port: 'model', to_node: 'n3', to_port: 'model' },
                { from_node: 'n3', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n7', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
    {
        id: 'zimage_v6_1step',
        title: 'Z-Image V6 NitroFusion2 (1-Step 512×512)',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 40, widgets: { text_encoder_path: 'qwen_3_4b.safetensors' } },
                { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 240, widgets: { checkpoint_path: 'nitrofusion2_int8_convrot_gptq.safetensors' } },
                { id: 'n3', type_id: 'zimage.sampling_auraflow', x: 340, y: 240, widgets: { shift: 3.0 } },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 420, widgets: { vae_path: 'ae.safetensors' } },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'A cinematic portrait under cherry blossoms, soft filmic lighting' } },
                { id: 'n6', type_id: 'core.conditioning_zero_out', x: 650, y: 20, widgets: {} },
                { id: 'n7', type_id: 'core.empty_latent', x: 340, y: 420, widgets: { width: 512, height: 512 } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 180, widgets: { seed: 42, steps: 2, cfg: 1.0, shift: 3.0, denoise: 1.0 } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/zimage_v6.png' } },
            ],
            edges: [
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n6', to_port: 'conditioning' },
                { from_node: 'n2', from_port: 'model', to_node: 'n3', to_port: 'model' },
                { from_node: 'n3', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n7', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
    {
        id: 'zimage_nunchaku_svdq',
        title: 'Z-Image Nunchaku SVDQuant INT4 (512×512)',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 40, widgets: { text_encoder_path: 'qwen_3_4b.safetensors' } },
                { id: 'n2', type_id: 'zimage.nunchaku_dit_loader', x: 30, y: 240, widgets: { model_path: 'svdq-int4_r32-z-image-turbo.safetensors' } },
                { id: 'n3', type_id: 'zimage.sampling_auraflow', x: 340, y: 240, widgets: { shift: 3.0 } },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 420, widgets: { vae_path: 'ae.safetensors' } },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'Editorial fashion portrait, dramatic studio rim lighting, sharp skin texture' } },
                { id: 'n6', type_id: 'core.conditioning_zero_out', x: 650, y: 20, widgets: {} },
                { id: 'n7', type_id: 'core.empty_latent', x: 340, y: 420, widgets: { width: 512, height: 512 } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 180, widgets: { seed: 42, steps: 8, cfg: 1.0, shift: 3.0, denoise: 1.0 } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/zimage_nunchaku.png' } },
            ],
            edges: [
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n6', to_port: 'conditioning' },
                { from_node: 'n2', from_port: 'model', to_node: 'n3', to_port: 'model' },
                { from_node: 'n3', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n7', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
    {
        id: 'qwen_image_21_t2i',
        title: 'Qwen-Image 2.1 T2I (512×512)',
        wf: {
            schema_version: 1,
            nodes: [
                { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 40, widgets: { text_encoder_path: 'qwen3vl_8b_int8_convrot.safetensors' } },
                { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 240, widgets: { checkpoint_path: 'qwen_image_2.1_int8_convrot.safetensors' } },
                { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 420, widgets: { vae_path: 'qwen_image_2.1_vae_bf16.safetensors' } },
                { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'Avant-garde editorial fashion portrait, clean studio lighting, high detail' } },
                { id: 'n6', type_id: 'core.text_encode', x: 340, y: 220, widgets: { text: '' } },
                { id: 'n7', type_id: 'core.empty_latent', x: 340, y: 420, widgets: { width: 512, height: 512 } },
                { id: 'n8', type_id: 'core.ksampler', x: 660, y: 140, widgets: { seed: 42, steps: 8, cfg: 1.0, shift: 3.0, denoise: 1.0 } },
                { id: 'n9', type_id: 'core.vae_decode', x: 980, y: 180, widgets: {} },
                { id: 'n10', type_id: 'core.save_image', x: 1280, y: 120, widgets: { output_path: 'output/qwen_image_21.png' } },
            ],
            edges: [
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n5', to_port: 'text_encoder' },
                { from_node: 'n1', from_port: 'text_encoder', to_node: 'n6', to_port: 'text_encoder' },
                { from_node: 'n2', from_port: 'model', to_node: 'n8', to_port: 'model' },
                { from_node: 'n5', from_port: 'conditioning', to_node: 'n8', to_port: 'positive' },
                { from_node: 'n6', from_port: 'conditioning', to_node: 'n8', to_port: 'negative' },
                { from_node: 'n7', from_port: 'latent', to_node: 'n8', to_port: 'latent' },
                { from_node: 'n8', from_port: 'latent', to_node: 'n9', to_port: 'latent' },
                { from_node: 'n4', from_port: 'vae', to_node: 'n9', to_port: 'vae' },
                { from_node: 'n9', from_port: 'image', to_node: 'n10', to_port: 'image' },
            ],
        },
    },
];

function renderPresets() {
    const el = document.getElementById('preset-list');
    el.innerHTML = '';
    for (const p of PRESETS) {
        const row = document.createElement('div');
        row.className = 'wf-row';
        const nameSpan = document.createElement('span');
        nameSpan.className = 'wf-row-name';
        nameSpan.textContent = `⚡ ${p.title}`;
        if (p.description) row.title = p.description;
        row.appendChild(nameSpan);
        row.addEventListener('click', () => {
            canvas.loadWorkflow(p.wf);
            setActiveWorkflowName(p.id);
            log(`Loaded preset: ${p.title}`);
        });
        el.appendChild(row);
    }
}

async function refreshSavedWorkflows() {
    const el = document.getElementById('saved-wf-list');
    try {
        const r = await apiFetch('/api/v1/workflows');
        if (!r.ok) return;
        const data = await r.json();
        const names = data.workflows || [];
        el.innerHTML = '';
        if (names.length === 0) {
            el.innerHTML = '<div class="empty-note">No saved workflows yet. Click 💾 Save.</div>';
            return;
        }
        for (const name of names) {
            const row = document.createElement('div');
            row.className = 'wf-row';
            const span = document.createElement('span');
            span.className = 'wf-row-name';
            span.textContent = `📄 ${name}`;
            const del = document.createElement('button');
            del.className = 'wf-del-btn';
            del.textContent = '✕';
            del.title = 'Delete workflow';
            del.addEventListener('click', async (e) => {
                e.stopPropagation();
                await apiFetch(`/api/v1/workflows/${encodeURIComponent(name)}`, { method: 'DELETE' });
                log(`Deleted workflow '${name}'.`);
                refreshSavedWorkflows();
            });
            row.append(span, del);
            row.addEventListener('click', async () => {
                const res = await apiFetch(`/api/v1/workflows/${encodeURIComponent(name)}`);
                if (res.ok) {
                    await importWorkflowFromText(await res.text(), name);
                }
            });
            el.appendChild(row);
        }
    } catch {
        el.innerHTML = '<div class="empty-note">Server offline.</div>';
    }
}

async function saveWorkflowToServer(name) {
    const wf = canvas.serializeWorkflow();
    const r = await apiFetch(`/api/v1/workflows/${encodeURIComponent(name)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(wf, null, 2),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    setActiveWorkflowName(name);
    log(`Saved workflow '${name}' to server.`);
    refreshSavedWorkflows();
}

async function importWorkflowFromText(text, label = 'imported') {
    try {
        const raw = JSON.parse(text);
        const { format, workflow, unmapped } = importAnyWorkflow(raw, { catalog: nodeCatalog, comfyMappings });
        canvas.loadWorkflow(workflow);
        setActiveWorkflowName(label);
        let msg = `Imported '${label}' (format: ${format}, ${workflow.nodes.length} nodes, ${workflow.edges.length} edges).`;
        if (unmapped && unmapped.length > 0) {
            const summary = unmapped.slice(0, 6).map(u => `${u.id}:${u.class_type}${u.port ? '.' + u.port : ''}`).join(', ');
            msg += ` Unmapped ${unmapped.length}: ${summary}${unmapped.length > 6 ? '…' : ''}`;
            console.warn('[MxEngine] Unmapped ComfyUI nodes/ports:', unmapped);
        }
        log(msg);
    } catch (err) {
        log(`Import failed: ${err.message}`);
    }
}

function renderHistory() {
    const el = document.getElementById('history-list');
    if (runHistory.length === 0) {
        el.innerHTML = '<div class="empty-note">No runs yet. Click ▶ Queue Prompt to generate.</div>';
        return;
    }
    el.innerHTML = '';
    for (const item of runHistory) {
        const card = document.createElement('div');
        card.className = 'history-card';
        let media;
        if (item.kind === 'audio') {
            media = document.createElement('audio');
            media.controls = true;
            media.src = item.url;
            media.style.width = '100%';
        } else if (item.kind === 'video') {
            media = document.createElement('video');
            media.controls = true;
            media.src = item.url;
            media.style.width = '100%';
        } else {
            media = document.createElement('img');
            media.src = item.url;
            media.alt = item.path;
            media.addEventListener('click', () => window.open(item.url, '_blank', 'noopener,noreferrer'));
        }
        const meta = document.createElement('div');
        meta.className = 'history-meta';
        const timeSpan = document.createElement('span');
        timeSpan.textContent = item.time;
        const elapsedSpan = document.createElement('span');
        elapsedSpan.textContent = item.elapsed;
        meta.append(timeSpan, elapsedSpan);
        card.append(media, meta);
        el.appendChild(card);
    }
}

// Context menu (ComfyUI-style right-click)
function hideContextMenu() { ctxMenuEl.style.display = 'none'; }
window.addEventListener('click', hideContextMenu);
canvas.onContextMenu = (cx, cy, nodeId) => {
    ctxMenuEl.innerHTML = '';
    const addItem = (label, fn) => {
        const div = document.createElement('div');
        div.className = 'ctx-item';
        div.textContent = label;
        div.addEventListener('click', () => { hideContextMenu(); fn(); });
        ctxMenuEl.appendChild(div);
    };
    const addSep = () => {
        const d = document.createElement('div');
        d.className = 'ctx-sep';
        ctxMenuEl.appendChild(d);
    };

    if (nodeId) {
        addItem('Duplicate Node', () => canvas.duplicateNode(nodeId));
        addItem('Delete Node', () => { canvas.pushHistory(); canvas.removeNode(nodeId); canvas.pushHistory(); });
        addSep();
    } else {
        const pt = canvas.screenToWorld(cx, cy);
        for (const cls of MxNodeRegistry.listAll()) {
            addItem(`+ ${cls.title}`, () => {
                canvas.pushHistory();
                const n = canvas.addNode(cls.typeId, pt.x, pt.y);
                canvas.selectNode(n.id);
                canvas.pushHistory();
            });
        }
        addSep();
    }
    addItem('Fit to View', () => canvas.fitToView());
    addItem('Clear Canvas', () => { canvas.pushHistory(); canvas.clear(); canvas.pushHistory(); });

    ctxMenuEl.style.left = `${Math.min(cx, window.innerWidth - 210)}px`;
    ctxMenuEl.style.top = `${Math.min(cy, window.innerHeight - 300)}px`;
    ctxMenuEl.style.display = 'flex';
};

// Toolbar buttons
document.getElementById('btn-new-wf').addEventListener('click', () => {
    canvas.clear();
    setActiveWorkflowName('untitled');
    log('Created new empty workflow.');
});
document.getElementById('btn-save-wf').addEventListener('click', () => saveWorkflowToServer(activeWorkflowName).catch(e => log(e.message)));
document.getElementById('btn-save-as-wf').addEventListener('click', () => {
    const name = prompt('Save workflow as:', activeWorkflowName);
    if (name && name.trim()) saveWorkflowToServer(name.trim()).catch(e => log(e.message));
});
document.getElementById('btn-undo').addEventListener('click', () => canvas.undo());
document.getElementById('btn-redo').addEventListener('click', () => canvas.redo());
document.getElementById('btn-fit-view').addEventListener('click', () => canvas.fitToView());
document.getElementById('btn-clear-history').addEventListener('click', () => { runHistory.length = 0; renderHistory(); });

document.getElementById('btn-export').addEventListener('click', () => {
    const json = JSON.stringify(canvas.serializeWorkflow(), null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${activeWorkflowName}.json`;
    a.click();
    log(`Exported ${activeWorkflowName}.json.`);
});

document.getElementById('btn-import').addEventListener('click', () => document.getElementById('file-import').click());
document.getElementById('file-import').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await importWorkflowFromText(await file.text(), file.name.replace(/\.json$/i, ''));
    e.target.value = '';
});

document.getElementById('btn-api-key')?.addEventListener('click', () => openAuthModal());
document.getElementById('btn-auth-cancel')?.addEventListener('click', () => closeAuthModal());
document.getElementById('btn-auth-clear')?.addEventListener('click', () => {
    try { sessionStorage.removeItem('mxengine_api_key'); } catch {}
    try { localStorage.removeItem('mxengine_api_key'); } catch {}
    const input = document.getElementById('auth-api-key-input');
    if (input) input.value = '';
    updateApiKeyButtonState();
    log('Cleared stored API key.');
    closeAuthModal();
});
document.getElementById('btn-auth-submit')?.addEventListener('click', async () => {
    const input = document.getElementById('auth-api-key-input');
    const remember = document.getElementById('auth-remember-key');
    const errEl = document.getElementById('auth-modal-error');
    const key = (input?.value || '').trim();
    if (!key) {
        if (errEl) { errEl.textContent = 'Please enter a non-empty API key.'; errEl.style.display = 'block'; }
        return;
    }
    try {
        const probe = await fetch('/api/v1/auth/stream-ticket', {
            method: 'POST',
            headers: { 'X-API-Key': key },
        });
        if (probe.status === 401) {
            if (errEl) { errEl.textContent = 'Invalid API key (HTTP 401 Unauthorized).'; errEl.style.display = 'block'; }
            return;
        }
        try { sessionStorage.removeItem('mxengine_api_key'); } catch {}
        try { localStorage.removeItem('mxengine_api_key'); } catch {}
        if (remember && remember.checked) {
            localStorage.setItem('mxengine_api_key', key);
        } else {
            sessionStorage.setItem('mxengine_api_key', key);
        }
        closeAuthModal();
        updateApiKeyButtonState();
        await connectProgressEvents();
        await loadNodeCatalog();
        renderPalette();
        await refreshSavedWorkflows();
        log('Authenticated with server API key and reconnected live stream.');
    } catch (err) {
        if (errEl) { errEl.textContent = `Connection failed: ${err.message}`; errEl.style.display = 'block'; }
    }
});

document.getElementById('btn-restart').addEventListener('click', async () => {
    log('Restarting isolated GPU Worker...');
    try {
        const r = await apiFetch('/api/v1/worker/restart', { method: 'POST' });
        const data = await r.json();
        log(`Worker restarted (PID=${data.worker_pid}).`);
        pollHealth();
    } catch (err) {
        log(`Restart failed: ${err.message}`);
    }
});

runBtn.addEventListener('click', async () => {
    const errs = canvas.validateAll();
    if (errs.length > 0) {
        log(`Validation error: ${errs[0]}`);
        return;
    }

    const wf = canvas.serializeWorkflow();
    runBtn.disabled = true;
    for (const n of canvas.nodes.values()) n.onExecuteStart();
    log('Executing workflow on isolated GPU Worker...');

    try {
        const resp = await apiFetch('/api/v1/workflow', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(wf),
        });
        const data = await resp.json();
        if (!resp.ok || !data.success) {
            throw new Error(data.error_message || data.error || `HTTP ${resp.status}`);
        }

        const artifacts = (data.artifacts && data.artifacts.length > 0)
            ? data.artifacts
            : (data.output_path ? [{ path: data.output_path, kind: inferMediaKind(data.output_path) }] : []);
        const mediaUrl = (p) => `/api/v1/media?path=${encodeURIComponent(p)}&t=${Date.now()}`;
        const firstImage = artifacts.find(a => a.kind === 'image');
        for (const n of canvas.nodes.values()) {
            n.onExecuteDone(data);
            if (n.typeId === 'core.save_image' && firstImage && typeof n.setPreviewUrl === 'function') {
                n.setPreviewUrl(mediaUrl(firstImage.path));
            }
        }
        for (const artifact of artifacts) {
            runHistory.unshift({
                url: mediaUrl(artifact.path),
                path: artifact.path,
                kind: artifact.kind || inferMediaKind(artifact.path),
                time: new Date().toLocaleTimeString(),
                elapsed: `${(data.elapsed_ms / 1000).toFixed(2)}s`,
            });
        }
        if (artifacts.length > 0) {
            renderHistory();
        }
        const wGib = (data.weight_vram_bytes / (1024 ** 3)).toFixed(2);
        const aMib = (data.act_peak_vram_bytes / (1024 ** 2)).toFixed(1);
        log(`Done in ${(data.elapsed_ms / 1000).toFixed(2)} s -> ${data.output_path}`, `VRAM: ${wGib} GiB weights | ${aMib} MiB act`);
    } catch (err) {
        for (const n of canvas.nodes.values()) n.onExecuteError(err.message);
        log(`Execution failed: ${err.message}`);
    } finally {
        runBtn.disabled = false;
    }
});

async function pollHealth() {
    try {
        const r = await fetch('/healthz');
        if (!r.ok) throw new Error();
        const d = await r.json();
        statusPill.className = 'status-pill online';
        statusPill.querySelector('.status-text').textContent = `Worker PID ${d.worker_pid}`;
    } catch {
        statusPill.className = 'status-pill offline';
        statusPill.querySelector('.status-text').textContent = 'Worker Offline';
    }
}

function inferMediaKind(path) {
    const ext = String(path || '').toLowerCase().split('.').pop();
    if (['wav', 'mp3', 'flac', 'opus', 'ogg'].includes(ext)) return 'audio';
    if (['mp4', 'webm', 'avi', 'mov', 'mkv'].includes(ext)) return 'video';
    return 'image';
}

(async function initUi() {
    await loadNodeCatalog();
    renderPresets();
    renderPalette();
    refreshSavedWorkflows();
    canvas.loadWorkflow(PRESETS[0].wf);
    pollHealth();
    setInterval(pollHealth, 5000);
})();
