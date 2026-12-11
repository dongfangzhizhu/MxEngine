import { MxNodeBase, MxNodeRegistry, PORT_COLORS } from './node-base.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const WIRE_ORIGIN = 10000;

/**
 * Interactive ComfyUI-style visual workflow canvas (pan, zoom, node drag, Bezier wire connect/disconnect).
 */
export class MxGraphCanvas {
    constructor(viewportEl, worldEl, wireSvgEl, onLog) {
        this.viewportEl = viewportEl;
        this.worldEl = worldEl;
        this.wireSvgEl = wireSvgEl;
        this.onLog = onLog || (() => {});

        this.nodes = new Map(); // id -> MxNodeBase
        this.edges = [];        // [{ id, fromNode, fromPort, toNode, toPort, color }]
        this.nextNodeNum = 1;
        this.nextEdgeNum = 1;
        this.selectedNodeId = null;

        this._undoStack = [];
        this._redoStack = [];
        this._restoringHistory = false;
        this.onContextMenu = null;

        this.panX = 40;
        this.panY = 40;
        this.scale = 0.88;

        this._panState = null;
        this._dragNode = null;
        this._wireDraft = null; // { fromNode, fromPort, portType, pathEl }

        this._bindViewportEvents();
        this._applyTransform();
    }

    _bindViewportEvents() {
        this.viewportEl.addEventListener('pointerdown', (e) => {
            if (e.target === this.viewportEl || e.target === this.worldEl || e.target === this.wireSvgEl) {
                this.selectNode(null);
                this._panState = { startX: e.clientX, startY: e.clientY, origPanX: this.panX, origPanY: this.panY };
                this.viewportEl.classList.add('panning');
            }
        });

        window.addEventListener('pointermove', (e) => {
            if (this._panState) {
                this.panX = this._panState.origPanX + (e.clientX - this._panState.startX);
                this.panY = this._panState.origPanY + (e.clientY - this._panState.startY);
                this._applyTransform();
            } else if (this._dragNode) {
                const dx = (e.clientX - this._dragNode.startX) / this.scale;
                const dy = (e.clientY - this._dragNode.startY) / this.scale;
                const n = this._dragNode.node;
                n.x = this._dragNode.origX + dx;
                n.y = this._dragNode.origY + dy;
                n.el.style.left = `${n.x}px`;
                n.el.style.top = `${n.y}px`;
                this.renderWires();
            } else if (this._wireDraft) {
                const pt = this.screenToWorld(e.clientX, e.clientY);
                const start = this._getPortWorldCenter(this._wireDraft.fromNode, 'out', this._wireDraft.fromPort);
                if (start) {
                    this._wireDraft.pathEl.setAttribute('d', this._bezier(start.x, start.y, pt.x, pt.y));
                }
            }
        });

        window.addEventListener('pointerup', () => {
            if (this._panState) {
                this._panState = null;
                this.viewportEl.classList.remove('panning');
            }
            this._dragNode = null;
            if (this._wireDraft) {
                this._wireDraft.pathEl.remove();
                this._wireDraft = null;
            }
        });

        this.viewportEl.addEventListener('wheel', (e) => {
            e.preventDefault();
            const rect = this.viewportEl.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const prev = this.scale;
            const factor = e.deltaY < 0 ? 1.1 : 0.91;
            this.scale = Math.max(0.35, Math.min(2.0, this.scale * factor));
            this.panX = mx - ((mx - this.panX) * (this.scale / prev));
            this.panY = my - ((my - this.panY) * (this.scale / prev));
            this._applyTransform();
        }, { passive: false });

        window.addEventListener('keydown', (e) => {
            const tag = document.activeElement?.tagName;
            if (tag === 'INPUT' || tag === 'TEXTAREA') return;
            if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedNodeId) {
                this.removeNode(this.selectedNodeId);
            } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
                e.preventDefault();
                this.undo();
            } else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) {
                e.preventDefault();
                this.redo();
            }
        });

        this.viewportEl.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            if (this.onContextMenu) {
                const nodeEl = e.target.closest?.('.mx-node');
                const nodeId = nodeEl?.dataset?.nodeId || null;
                this.onContextMenu(e.clientX, e.clientY, nodeId);
            }
        });
    }

    pushHistory() {
        if (this._restoringHistory) return;
        const snap = JSON.stringify(this.serializeWorkflow());
        if (this._undoStack.length > 0 && this._undoStack[this._undoStack.length - 1] === snap) return;
        this._undoStack.push(snap);
        if (this._undoStack.length > 40) this._undoStack.shift();
        this._redoStack = [];
    }

    undo() {
        if (this._undoStack.length <= 1) return;
        const cur = this._undoStack.pop();
        this._redoStack.push(cur);
        const prev = JSON.parse(this._undoStack[this._undoStack.length - 1]);
        this._restoringHistory = true;
        try { this.loadWorkflow(prev, false); } finally { this._restoringHistory = false; }
        this.onLog('Undo');
    }

    redo() {
        if (this._redoStack.length === 0) return;
        const next = this._redoStack.pop();
        this._undoStack.push(next);
        this._restoringHistory = true;
        try { this.loadWorkflow(JSON.parse(next), false); } finally { this._restoringHistory = false; }
        this.onLog('Redo');
    }

    duplicateNode(id) {
        const n = this.nodes.get(id);
        if (!n) return null;
        this.pushHistory();
        const copy = this.addNode(n.typeId, n.x + 40, n.y + 40, { ...n.widgets });
        this.selectNode(copy.id);
        this.pushHistory();
        return copy;
    }

    fitToView() {
        if (this.nodes.size === 0) { this.resetView(); return; }
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const n of this.nodes.values()) {
            minX = Math.min(minX, n.x);
            minY = Math.min(minY, n.y);
            maxX = Math.max(maxX, n.x + n.width);
            maxY = Math.max(maxY, n.y + 220);
        }
        const rect = this.viewportEl.getBoundingClientRect();
        const pad = 60;
        const sx = (rect.width - pad * 2) / Math.max(200, maxX - minX);
        const sy = (rect.height - pad * 2) / Math.max(200, maxY - minY);
        this.scale = Math.max(0.4, Math.min(1.15, Math.min(sx, sy)));
        this.panX = pad - minX * this.scale;
        this.panY = pad - minY * this.scale;
        this._applyTransform();
    }

    screenToWorld(clientX, clientY) {
        const rect = this.viewportEl.getBoundingClientRect();
        return {
            x: (clientX - rect.left - this.panX) / this.scale,
            y: (clientY - rect.top - this.panY) / this.scale,
        };
    }

    _applyTransform() {
        this.worldEl.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.scale})`;
    }

    resetView() {
        this.panX = 40;
        this.panY = 40;
        this.scale = 0.88;
        this._applyTransform();
    }

    addNode(typeId, x, y, widgets = {}, explicitId = null) {
        const id = explicitId || `n${this.nextNodeNum++}`;
        if (explicitId) {
            const num = parseInt(explicitId.replace(/\D/g, ''), 10);
            if (!Number.isNaN(num) && num >= this.nextNodeNum) this.nextNodeNum = num + 1;
        }
        const node = MxNodeRegistry.create(typeId, id, x, y, widgets);
        const el = node.mountDom({
            onNodeSelect: (n, e) => { e.stopPropagation(); this.selectNode(n.id); },
            onNodeDragStart: (n, e) => {
                e.stopPropagation();
                this.selectNode(n.id);
                this._dragNode = { node: n, startX: e.clientX, startY: e.clientY, origX: n.x, origY: n.y };
            },
            onPortPointerDown: (n, dir, port, e) => {
                e.stopPropagation();
                if (dir === 'out') {
                    const path = document.createElementNS(SVG_NS, 'path');
                    path.setAttribute('class', 'mx-wire-draft');
                    path.setAttribute('stroke', PORT_COLORS[port.type] || '#cbd5e1');
                    this.wireSvgEl.appendChild(path);
                    this._wireDraft = { fromNode: n, fromPort: port.name, portType: port.type, pathEl: path };
                } else if (dir === 'in') {
                    // Clicking an existing input port detaches its current wire
                    const existingIdx = this.edges.findIndex(ed => ed.toNode === n.id && ed.toPort === port.name);
                    if (existingIdx >= 0) {
                        this.edges.splice(existingIdx, 1);
                        this.renderWires();
                    }
                }
            },
            onPortPointerUp: (n, dir, port, e) => {
                e.stopPropagation();
                if (dir === 'in' && this._wireDraft) {
                    const { fromNode, fromPort, pathEl } = this._wireDraft;
                    pathEl.remove();
                    this._wireDraft = null;
                    this.connect(fromNode.id, fromPort, n.id, port.name);
                }
            },
            onLayoutChanged: () => this.renderWires(),
        });

        this.worldEl.appendChild(el);
        this.nodes.set(id, node);
        return node;
    }

    removeNode(id) {
        const node = this.nodes.get(id);
        if (!node) return;
        node.el?.remove();
        this.nodes.delete(id);
        this.edges = this.edges.filter(ed => ed.fromNode !== id && ed.toNode !== id);
        if (this.selectedNodeId === id) this.selectedNodeId = null;
        this.renderWires();
    }

    selectNode(id) {
        for (const n of this.nodes.values()) {
            n.selected = n.id === id;
            n.el?.classList.toggle('selected', n.selected);
        }
        this.selectedNodeId = id;
    }

    connect(fromNodeId, fromPort, toNodeId, toPort) {
        const src = this.nodes.get(fromNodeId);
        const dst = this.nodes.get(toNodeId);
        if (!MxNodeBase.canConnect(src, fromPort, dst, toPort)) {
            this.onLog(`Incompatible port connection: ${fromNodeId}.${fromPort} -> ${toNodeId}.${toPort}`);
            return false;
        }
        // Replace existing edge on the same target input port
        this.edges = this.edges.filter(ed => !(ed.toNode === toNodeId && ed.toPort === toPort));
        const pSpec = src.outputPorts.find(p => p.name === fromPort);
        this.edges.push({
            id: `e${this.nextEdgeNum++}`,
            fromNode: fromNodeId,
            fromPort,
            toNode: toNodeId,
            toPort,
            color: PORT_COLORS[pSpec.type] || '#cbd5e1',
        });
        this.renderWires();
        return true;
    }

    clear() {
        for (const n of this.nodes.values()) n.el?.remove();
        this.nodes.clear();
        this.edges = [];
        this.selectedNodeId = null;
        this.nextNodeNum = 1;
        this.nextEdgeNum = 1;
        this.renderWires();
    }

    _getPortWorldCenter(node, dir, portName) {
        const anchor = node.getPortAnchorEl(dir, portName);
        if (!anchor) return null;
        const aRect = anchor.getBoundingClientRect();
        const cx = aRect.left + aRect.width / 2;
        const cy = aRect.top + aRect.height / 2;
        return this.screenToWorld(cx, cy);
    }

    _bezier(x1, y1, x2, y2) {
        const dx = Math.max(50, Math.abs(x2 - x1) * 0.5);
        return `M ${x1 + WIRE_ORIGIN} ${y1 + WIRE_ORIGIN} C ${x1 + dx + WIRE_ORIGIN} ${y1 + WIRE_ORIGIN}, ${x2 - dx + WIRE_ORIGIN} ${y2 + WIRE_ORIGIN}, ${x2 + WIRE_ORIGIN} ${y2 + WIRE_ORIGIN}`;
    }

    renderWires() {
        const existing = this.wireSvgEl.querySelectorAll('path.mx-wire');
        existing.forEach(p => p.remove());

        for (const ed of this.edges) {
            const src = this.nodes.get(ed.fromNode);
            const dst = this.nodes.get(ed.toNode);
            if (!src || !dst) continue;
            const p1 = this._getPortWorldCenter(src, 'out', ed.fromPort);
            const p2 = this._getPortWorldCenter(dst, 'in', ed.toPort);
            if (!p1 || !p2) continue;

            const path = document.createElementNS(SVG_NS, 'path');
            path.setAttribute('class', 'mx-wire');
            path.setAttribute('stroke', ed.color);
            path.setAttribute('d', this._bezier(p1.x, p1.y, p2.x, p2.y));
            path.addEventListener('click', () => {
                this.edges = this.edges.filter(x => x.id !== ed.id);
                this.renderWires();
            });
            this.wireSvgEl.appendChild(path);
        }
    }

    validateAll() {
        const errors = [];
        for (const n of this.nodes.values()) {
            const connected = new Set(this.edges.filter(e => e.toNode === n.id).map(e => e.toPort));
            errors.push(...n.validate(connected));
        }
        return errors;
    }

    serializeWorkflow() {
        return {
            schema_version: 1,
            nodes: Array.from(this.nodes.values()).map(n => n.serialize()),
            edges: this.edges.map(e => ({
                from_node: e.fromNode,
                from_port: e.fromPort,
                to_node: e.toNode,
                to_port: e.toPort,
            })),
        };
    }

    loadWorkflow(wf, recordHistory = true) {
        if (!wf || wf.schema_version !== 1) {
            throw new Error('Unsupported workflow schema_version (expected 1).');
        }
        this.clear();
        for (const n of wf.nodes) {
            this.addNode(n.type_id, n.x, n.y, n.widgets || {}, n.id);
        }
        for (const e of wf.edges) {
            this.connect(e.from_node, e.from_port, e.to_node, e.to_port);
        }
        if (recordHistory) this.pushHistory();
        requestAnimationFrame(() => {
            this.renderWires();
            this.fitToView();
        });
    }
}
