// Verifies E-13 workflow importer against a live Worker node catalog + plugin comfyMappings.
// Usage: node verify-importer.mjs <workflow.json> <catalog.json> <out.json>
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';

const [workflowPath, catalogPath, outPath] = process.argv.slice(2);
const importerUrl = pathToFileURL(resolve('src/MxEngine.Server/wwwroot/js/workflow-importer.js')).href;
const { importAnyWorkflow } = await import(importerUrl);

const raw = JSON.parse(readFileSync(workflowPath, 'utf-8'));
const catalog = JSON.parse(readFileSync(catalogPath, 'utf-8'));
const result = importAnyWorkflow(raw, { catalog: catalog.nodes || [], comfyMappings: catalog.comfy_mappings || {} });
const summary = {
    format: result.format,
    nodes: result.workflow.nodes.map(n => ({ id: n.id, type_id: n.type_id, widgets: Object.keys(n.widgets || {}) })),
    edge_count: result.workflow.edges.length,
    unmapped: result.unmapped,
};
writeFileSync(outPath, JSON.stringify(result.workflow, null, 2));
console.log(JSON.stringify(summary, null, 2));
