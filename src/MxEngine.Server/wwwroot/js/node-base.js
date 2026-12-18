/**
 * MxNodeBase — Mandatory abstract base class for ALL MxEngine WebUI nodes.
 * Every built-in and future custom/plugin WebUI node MUST extend MxNodeBase and register via MxNodeRegistry.
 */

export const PORT_COLORS = Object.freeze({
    MODEL:        '#a78bfa',
    TEXT_ENCODER: '#fbbf24',
    VAE:          '#fb7185',
    CONDITIONING: '#fb923c',
    LATENT:       '#f472b6',
    IMAGE:        '#38bdf8',
    STRING:       '#34d399',
    INT:          '#60a5fa',
    FLOAT:        '#818cf8',
    BOOL:         '#94a3b8',
    AUDIO:        '#2dd4bf',
    AUDIO_ENCODER:'#f59e0b',
    AUDIO_COND:   '#f97316',
    VIDEO:        '#c084fc',
    SIGMAS:       '#ec4899',
});

const CUSTOM_PORT_COLORS = new Map();

/** Registers a color for a plugin/custom port type (E-12 dynamic node catalog). */
export function registerPortColor(portType, color) {
    if (portType && color) CUSTOM_PORT_COLORS.set(portType, color);
}

/** Resolves a port color, falling back to registered custom colors or a neutral default. */
export function getPortColor(portType) {
    return PORT_COLORS[portType] || CUSTOM_PORT_COLORS.get(portType) || '#cbd5e1';
}

export class MxNodeBase {
    // Subclasses MUST override these static metadata properties
    static typeId = '';
    static title = 'Unnamed Node';
    static category = 'General';
    static headerColor = '#334155';
    static inputPorts = [];   // [{ name, type, optional? }]
    static outputPorts = [];  // [{ name, type }]
    static widgetSpecs = [];  // [{ name, label, control: 'text'|'textarea'|'int'|'number', default, min?, max?, step? }]
    static experimental = false; // true for kernel-verified-only families whose end-to-end sampling pipeline is not wired
    static experimentalNote = '';

    constructor(id, x = 100, y = 100, initialWidgets = {}) {
        if (new.target === MxNodeBase) {
            throw new TypeError('MxNodeBase is abstract and cannot be instantiated directly. Extend MxNodeBase instead.');
        }
        const ctor = new.target;
        if (!ctor.typeId || typeof ctor.typeId !== 'string') {
            throw new TypeError(`Node class '${ctor.name}' must define a non-empty static typeId.`);
        }

        this.id = id;
        this.typeId = ctor.typeId;
        this.title = ctor.title;
        this.category = ctor.category;
        this.x = x;
        this.y = y;
        this.width = 270;
        this.collapsed = false;
        this.selected = false;
        this.status = 'idle'; // 'idle' | 'running' | 'done' | 'error'
        this.errorMessage = null;
        this.el = null;
        this._portEls = { in: new Map(), out: new Map() };
        this._customBodyEl = null;

        this.widgets = {};
        for (const spec of ctor.widgetSpecs) {
            this.widgets[spec.name] = initialWidgets[spec.name] !== undefined
                ? initialWidgets[spec.name]
                : spec.default;
        }
    }

    get inputPorts() { return this.constructor.inputPorts; }
    get outputPorts() { return this.constructor.outputPorts; }
    get widgetSpecs() { return this.constructor.widgetSpecs; }

    /**
     * Enforces strict port-type compatibility (matching backend PortTypeRegistry).
     */
    static canConnect(sourceNode, sourcePortName, targetNode, targetPortName) {
        if (!sourceNode || !targetNode || sourceNode.id === targetNode.id) return false;
        const src = sourceNode.outputPorts.find(p => p.name === sourcePortName);
        const dst = targetNode.inputPorts.find(p => p.name === targetPortName);
        if (!src || !dst) return false;
        return src.type === dst.type;
    }

    /**
     * Validates required widget values before workflow dispatch. Subclasses may override and call super.validate().
     * @returns {string[]} List of validation error messages (empty = valid).
     */
    validate(connectedInputNames = new Set()) {
        const errors = [];
        for (const port of this.inputPorts) {
            if (!port.optional && !connectedInputNames.has(port.name)) {
                errors.push(`${this.title} (${this.id}): missing connection on '${port.name}' (${port.type})`);
            }
        }
        for (const spec of this.widgetSpecs) {
            const val = this.widgets[spec.name];
            if ((spec.control === 'int' || spec.control === 'number') && (typeof val !== 'number' || Number.isNaN(val))) {
                errors.push(`${this.title} (${this.id}): invalid number for '${spec.name}'`);
            }
        }
        return errors;
    }

    /**
     * Serializes node state into versioned workflow JSON.
     */
    serialize() {
        return {
            id: this.id,
            type_id: this.typeId,
            x: Math.round(this.x),
            y: Math.round(this.y),
            collapsed: this.collapsed,
            widgets: { ...this.widgets },
        };
    }

    /**
     * Lifecycle hooks invoked by the workflow runner.
     */
    onExecuteStart() {
        this.status = 'running';
        this.errorMessage = null;
        this._syncStatusClass();
    }

    onExecuteDone(_result) {
        this.status = 'done';
        this.errorMessage = null;
        this._syncStatusClass();
    }

    onExecuteError(message) {
        this.status = 'error';
        this.errorMessage = message;
        this._syncStatusClass();
    }

    resetStatus() {
        this.status = 'idle';
        this.errorMessage = null;
        this._syncStatusClass();
    }

    _syncStatusClass() {
        if (!this.el) return;
        this.el.classList.remove('status-idle', 'status-running', 'status-done', 'status-error');
        this.el.classList.add(`status-${this.status}`);
        this.el.title = this.errorMessage || '';
    }

    /**
     * Optional override hook for subclasses that render custom visuals (e.g. SaveImage inline preview).
     */
    renderCustomBody(_container) {
        // Default: no custom body
    }

    /**
     * Builds the standardized DOM card for this node.
     */
    mountDom(callbacks) {
        const el = document.createElement('div');
        el.className = 'mx-node status-idle';
        el.dataset.nodeId = this.id;
        el.style.left = `${this.x}px`;
        el.style.top = `${this.y}px`;
        el.style.width = `${this.width}px`;

        // Header
        const header = document.createElement('div');
        header.className = 'mx-node-header';
        header.style.borderTopColor = this.constructor.headerColor;

        const titleSpan = document.createElement('span');
        titleSpan.className = 'mx-node-title';
        titleSpan.textContent = this.title;

        const badge = document.createElement('span');
        badge.className = 'mx-node-id';
        badge.textContent = `#${this.id}`;

        const collapseBtn = document.createElement('button');
        collapseBtn.className = 'mx-node-btn';
        collapseBtn.textContent = '−';
        collapseBtn.title = 'Collapse / Expand';
        collapseBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            this.collapsed = !this.collapsed;
            el.classList.toggle('collapsed', this.collapsed);
            collapseBtn.textContent = this.collapsed ? '+' : '−';
            callbacks.onLayoutChanged();
        });

        if (this.constructor.experimental) {
            const expBadge = document.createElement('span');
            expBadge.className = 'mx-node-badge-exp';
            expBadge.textContent = 'EXPERIMENTAL';
            expBadge.title = this.constructor.experimentalNote || 'Kernel-verified only: end-to-end workflow not executable yet.';
            expBadge.style.cssText = 'font-size:9px;padding:1px 4px;border-radius:4px;background:#7c2d12;color:#fed7aa;margin-left:4px;white-space:nowrap;';
            header.append(titleSpan, expBadge, badge, collapseBtn);
        } else {
            header.append(titleSpan, badge, collapseBtn);
        }
        header.addEventListener('pointerdown', (e) => callbacks.onNodeDragStart(this, e));
        el.appendChild(header);

        // Body
        const body = document.createElement('div');
        body.className = 'mx-node-body';

        // Ports grid (Inputs left, Outputs right)
        const portsRow = document.createElement('div');
        portsRow.className = 'mx-ports-grid';

        const inCol = document.createElement('div');
        inCol.className = 'mx-ports-col mx-ports-in';
        for (const p of this.inputPorts) {
            const row = document.createElement('div');
            row.className = 'mx-port-row';
            const dot = document.createElement('div');
            dot.className = 'mx-port-dot';
            dot.style.backgroundColor = getPortColor(p.type);
            dot.dataset.portDir = 'in';
            dot.dataset.portName = p.name;
            dot.dataset.portType = p.type;
            dot.dataset.nodeId = this.id;
            dot.title = `${p.name} (${p.type}${p.optional ? ', optional' : ''})`;
            dot.addEventListener('pointerdown', (e) => callbacks.onPortPointerDown(this, 'in', p, e));
            dot.addEventListener('pointerup', (e) => callbacks.onPortPointerUp(this, 'in', p, e));

            const lbl = document.createElement('span');
            lbl.className = 'mx-port-label';
            lbl.textContent = p.name;
            row.append(dot, lbl);
            inCol.appendChild(row);
            this._portEls.in.set(p.name, dot);
        }

        const outCol = document.createElement('div');
        outCol.className = 'mx-ports-col mx-ports-out';
        for (const p of this.outputPorts) {
            const row = document.createElement('div');
            row.className = 'mx-port-row';
            const lbl = document.createElement('span');
            lbl.className = 'mx-port-label';
            lbl.textContent = p.name;

            const dot = document.createElement('div');
            dot.className = 'mx-port-dot';
            dot.style.backgroundColor = getPortColor(p.type);
            dot.dataset.portDir = 'out';
            dot.dataset.portName = p.name;
            dot.dataset.portType = p.type;
            dot.dataset.nodeId = this.id;
            dot.title = `${p.name} (${p.type})`;
            dot.addEventListener('pointerdown', (e) => callbacks.onPortPointerDown(this, 'out', p, e));
            dot.addEventListener('pointerup', (e) => callbacks.onPortPointerUp(this, 'out', p, e));

            row.append(lbl, dot);
            outCol.appendChild(row);
            this._portEls.out.set(p.name, dot);
        }

        portsRow.append(inCol, outCol);
        body.appendChild(portsRow);

        // Widgets
        if (this.widgetSpecs.length > 0) {
            const wWrap = document.createElement('div');
            wWrap.className = 'mx-widgets';
            for (const spec of this.widgetSpecs) {
                const field = document.createElement('label');
                field.className = 'mx-widget-field';
                const lbl = document.createElement('span');
                lbl.className = 'mx-widget-label';
                lbl.textContent = spec.label || spec.name;

                let input;
                if (spec.control === 'textarea') {
                    input = document.createElement('textarea');
                    input.rows = 3;
                    input.value = String(this.widgets[spec.name] ?? '');
                    input.addEventListener('input', () => { this.widgets[spec.name] = input.value; });
                } else if (spec.control === 'bool') {
                    input = document.createElement('input');
                    input.type = 'checkbox';
                    input.checked = Boolean(this.widgets[spec.name]);
                    input.addEventListener('change', () => { this.widgets[spec.name] = input.checked; });
                } else {
                    input = document.createElement('input');
                    input.type = (spec.control === 'int' || spec.control === 'number') ? 'number' : 'text';
                    if (spec.min !== undefined) input.min = String(spec.min);
                    if (spec.max !== undefined) input.max = String(spec.max);
                    if (spec.step !== undefined) input.step = String(spec.step);
                    input.value = String(this.widgets[spec.name] ?? '');
                    input.addEventListener('input', () => {
                        if (spec.control === 'int') {
                            this.widgets[spec.name] = parseInt(input.value, 10);
                        } else if (spec.control === 'number') {
                            this.widgets[spec.name] = parseFloat(input.value);
                        } else {
                            this.widgets[spec.name] = input.value;
                        }
                    });
                }
                input.className = 'mx-widget-input';
                input.addEventListener('pointerdown', (e) => e.stopPropagation());
                field.append(lbl, input);
                wWrap.appendChild(field);
            }
            body.appendChild(wWrap);
        }

        // Custom body hook (subclasses can override renderCustomBody)
        this._customBodyEl = document.createElement('div');
        this._customBodyEl.className = 'mx-custom-body';
        this.renderCustomBody(this._customBodyEl);
        if (this._customBodyEl.childNodes.length > 0) {
            body.appendChild(this._customBodyEl);
        }

        el.appendChild(body);
        el.addEventListener('pointerdown', (e) => callbacks.onNodeSelect(this, e));
        this.el = el;
        return el;
    }

    getPortAnchorEl(dir, portName) {
        return this._portEls[dir]?.get(portName) || null;
    }
}

/**
 * Central node registry enforcing that ALL registered WebUI node classes inherit from MxNodeBase.
 */
export class MxNodeRegistry {
    static _classes = new Map();

    static register(NodeClass) {
        if (typeof NodeClass !== 'function' || !(NodeClass.prototype instanceof MxNodeBase)) {
            throw new TypeError(`Cannot register '${NodeClass?.name || NodeClass}': every WebUI node MUST extend MxNodeBase.`);
        }
        if (!NodeClass.typeId) {
            throw new TypeError(`Cannot register '${NodeClass.name}': missing static typeId.`);
        }
        this._classes.set(NodeClass.typeId, NodeClass);
    }

    static create(typeId, id, x, y, widgets) {
        const Ctor = this._classes.get(typeId);
        if (!Ctor) {
            throw new Error(`Unknown WebUI node type '${typeId}'.`);
        }
        return new Ctor(id, x, y, widgets);
    }

    static has(typeId) {
        return this._classes.has(typeId);
    }

    static listAll() {
        return Array.from(this._classes.values());
    }
}
