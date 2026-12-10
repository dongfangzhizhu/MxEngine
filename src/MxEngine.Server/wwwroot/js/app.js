import { MxNodeRegistry } from './node-base.js';
import { registerBuiltInNodes } from './nodes.js';
import { MxGraphCanvas } from './graph-canvas.js';

registerBuiltInNodes();

const logMsgEl = document.getElementById('log-msg');
const statsEl = document.getElementById('log-stats');
const statusPill = document.getElementById('worker-status');
const runBtn = document.getElementById('btn-run');

function log(msg, stats = '') {
    logMsgEl.textContent = msg;
    if (stats) statsEl.textContent = stats;
}

const canvas = new MxGraphCanvas(
    document.getElementById('canvas-viewport'),
    document.getElementById('canvas-world'),
    document.getElementById('wire-layer'),
    log
);

// Build categorized left node palette from MxNodeRegistry (all subclasses of MxNodeBase)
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
            item.innerHTML = `<span class="palette-swatch" style="background:${cls.headerColor}"></span><span>${cls.title}</span>`;
            item.addEventListener('click', () => {
                const center = canvas.screenToWorld(window.innerWidth / 2, window.innerHeight / 2);
                const n = canvas.addNode(cls.typeId, center.x - 130 + (Math.random() * 40 - 20), center.y - 60 + (Math.random() * 40 - 20));
                canvas.selectNode(n.id);
                log(`Added node: ${cls.title} (${n.id})`);
            });
            item.addEventListener('dragstart', (e) => e.dataTransfer.setData('text/plain', cls.typeId));
            listEl.appendChild(item);
        }
    }
}

document.getElementById('node-search').addEventListener('input', (e) => renderPalette(e.target.value));
document.getElementById('canvas-viewport').addEventListener('dragover', (e) => e.preventDefault());
document.getElementById('canvas-viewport').addEventListener('drop', (e) => {
    e.preventDefault();
    const typeId = e.dataTransfer.getData('text/plain');
    if (!typeId) return;
    const pt = canvas.screenToWorld(e.clientX, e.clientY);
    const n = canvas.addNode(typeId, pt.x - 130, pt.y - 20);
    canvas.selectNode(n.id);
    log(`Dropped node: ${n.title} (${n.id})`);
});

// Built-in MOSS-Image preset workflows
const PRESETS = {
    dmd8: {
        schema_version: 1,
        nodes: [
            { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 40, widgets: {} },
            { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 240, widgets: {} },
            { id: 'n3', type_id: 'core.lora_loader', x: 340, y: 240, widgets: { strength: 1.0 } },
            { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 420, widgets: {} },
            { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'A cinematic close-up photograph of a red apple with water droplets on a rustic wooden table, warm morning sunlight, 8k uhd' } },
            { id: 'n6', type_id: 'core.text_encode', x: 340, y: 440, widgets: { text: '' } },
            { id: 'n7', type_id: 'core.empty_latent', x: 660, y: 440, widgets: { width: 1024, height: 1024 } },
            { id: 'n8', type_id: 'core.ksampler', x: 660, y: 90, widgets: { seed: 42, steps: 8, cfg: 1.0, shift: 5.0, denoise: 1.0 } },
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
    img2img: {
        schema_version: 1,
        nodes: [
            { id: 'n1', type_id: 'moss_image.text_encoder_loader', x: 30, y: 30, widgets: {} },
            { id: 'n2', type_id: 'moss_image.dit_loader', x: 30, y: 220, widgets: {} },
            { id: 'n3', type_id: 'core.lora_loader', x: 340, y: 220, widgets: { strength: 1.0 } },
            { id: 'n4', type_id: 'moss_image.vae_loader', x: 30, y: 410, widgets: {} },
            { id: 'n11', type_id: 'core.load_image', x: 30, y: 560, widgets: { image_path: 'output/moss_1024_dmd8.png' } },
            { id: 'n12', type_id: 'core.vae_encode', x: 340, y: 500, widgets: {} },
            { id: 'n5', type_id: 'core.text_encode', x: 340, y: 20, widgets: { text: 'A golden crystal apple glowing with warm bioluminescent light on a dark marble table' } },
            { id: 'n6', type_id: 'core.text_encode', x: 660, y: 470, widgets: { text: '' } },
            { id: 'n8', type_id: 'core.ksampler', x: 660, y: 80, widgets: { seed: 123, steps: 8, cfg: 1.0, shift: 5.0, denoise: 0.65 } },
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
};

document.getElementById('preset-select').addEventListener('change', (e) => {
    const key = e.target.value;
    if (PRESETS[key]) {
        canvas.loadWorkflow(PRESETS[key]);
        log(`Loaded preset workflow: ${key}`);
    }
});

document.getElementById('btn-reset-view').addEventListener('click', () => canvas.resetView());

document.getElementById('btn-export').addEventListener('click', () => {
    const json = JSON.stringify(canvas.serializeWorkflow(), null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'mxengine_workflow.json';
    a.click();
    log('Exported workflow JSON.');
});

document.getElementById('btn-import').addEventListener('click', () => document.getElementById('file-import').click());
document.getElementById('file-import').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
        const wf = JSON.parse(await file.text());
        canvas.loadWorkflow(wf);
        log(`Imported workflow: ${file.name}`);
    } catch (err) {
        log(`Import failed: ${err.message}`);
    }
});

document.getElementById('btn-restart').addEventListener('click', async () => {
    log('Restarting isolated GPU Worker...');
    try {
        const r = await fetch('/api/v1/worker/restart', { method: 'POST' });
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
        const resp = await fetch('/api/v1/workflow', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(wf),
        });
        const data = await resp.json();
        if (!resp.ok || !data.success) {
            throw new Error(data.error_message || data.error || `HTTP ${resp.status}`);
        }

        for (const n of canvas.nodes.values()) {
            n.onExecuteDone(data);
            if (n.typeId === 'core.save_image' && data.output_path && typeof n.setPreviewUrl === 'function') {
                n.setPreviewUrl(`/api/v1/image?path=${encodeURIComponent(data.output_path)}&t=${Date.now()}`);
            }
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

renderPalette();
canvas.loadWorkflow(PRESETS.dmd8);
pollHealth();
setInterval(pollHealth, 5000);
