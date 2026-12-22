# Plugin Security Architecture, Offline Licensing & Multi-Architecture GPU Verification Matrix

> Covers Audit Findings **E01, E02, E05, E08, E09, E11**.

## 1. Plugin Trust & Isolation Model (Audit E01, E09)

MxEngine enforces defense-in-depth across three distinct boundaries:

1. **Process Boundary (`MxEngine.Server` ↔ `MxEngine.Worker`, AGENTS.md C-17)**
   - The HTTP/WebSocket/SSE API server never loads CUDA or executes plugin code.
   - All plugin assemblies, PTX modules, native op libraries, and GPU allocations live exclusively inside the isolated `MxEngine.Worker` OS process.
   - When `--api-key` is configured, browser `/ws` and `/api/v1/events` clients exchange a Header-Only API key at `POST /api/v1/auth/stream-ticket` for a single-use, 30-second CSPRNG stream ticket (`?ticket=`), preventing API keys from ever appearing in URLs or logs (Audit E02).

2. **Pre-Load Verification Gate (`PluginLoader`, Audit D06, E09)**
   Before any `.dll` is loaded into a collectible `AssemblyLoadContext`:
   - **Whole-directory SHA-256 & ECDSA/RSA-PSS signature verification**: covers entry DLL, sidecar DLLs, `.so`/`.dylib`, `.ptx`, and WebUI `.js`/`.mjs`/`.css`/`.html` assets; unlisted executable or web files are rejected.
   - **Permission allow-list (`AllowedPermissions`)**: enforces `nodes.register`, `model_family.register`, `native.ptx`, and `native.ops`.
   - **Offline commercial license & CRL verification (`license.json`, Audit E09)**:
     - Validates `licenseVersion == 1`, `pluginId`, `versionRange`, `issuedUtc <= now <= expiresUtc`, optional `machineFingerprint` binding, `entitlements`, and ECDSA/RSA-PSS issuer signature.
     - Enforces offline Certificate Revocation Lists (`--revoked-plugin-keys`, `--revoked-license-ids`) with zero runtime network access (C-06).

3. **Per-Plugin Scoped GPU SDK (`ScopedPluginGpuComputeService`, Audit E01, E05)**
   - `IGpuComputeService` never exposes `LoadNativeOpLibrary` or `LoadPtxModule*`; those exist strictly on host-only `IHostNativeExtensionLoader` invoked by `PluginHost.LoadNativeExtensions`.
   - Each plugin receives its own `ScopedPluginGpuComputeService` scoped to that plugin's verified permissions and declared `moduleId` allow-list.
   - `GetVramStatus()` and `RequestVramHeadroom(ulong requiredBytes)` coordinate VRAM allocation with host LRU model caches (`MossImageHostServices.EvictCachesForVramHeadroom`).

### Two-Tier Plugin Isolation Model (Audit E09, F03)
1. **Tier A — Cooperative In-Process Isolation (`AssemblyLoadContext` + `ScopedPluginGpuComputeService`)**:
   - Designed for **signed first-party and verified partner plugins**.
   - Provides assembly/type isolation, unloadability, whole-directory SHA-256/ECDSA/RSA-PSS signing, offline commercial `license.json` + CRL verification, and per-node/per-provider DI GPU permission scoping (`INodeGpuComputeScopeResolver`, Audit F04) with zero direct `_inner` reference to `IHostNativeExtensionLoader`.
   - Note: managed/native code inside the same `MxEngine.Worker` OS process shares virtual address space.
2. **Tier B — Out-of-Process OS Sandbox (`IsolatedPluginProcess` / `MxEngine.Worker --plugin-sandbox <pluginDir>`, Audit F03)**:
   - Designed for **untrusted third-party or multi-tenant plugins**.
   - Spawns a **dedicated child OS process** per plugin (separate virtual address space and distinct OS PID) with host secrets (`MXENGINE_API_KEY`, `MXENGINE_TRUSTED_PLUGIN_KEYS`, `MXENGINE_TRUSTED_LICENSE_KEYS`, `MXENGINE_CORS_ORIGIN`) scrubbed from the child environment, communicating strictly over NDJSON stdin/stdout IPC. Reflection or `NativeLibrary.Load` inside the child sandbox cannot access host memory, host signing keys, or sibling plugins.

---

## 2. Multi-Architecture CUDA Verification Matrix (Audit E08, E11)

| Architecture | Target GPUs | Linux Multi-Arch CI Build (`sm_80;86;89;90`) | Windows Multi-Arch CI Build (`sm_80;86;89;90`) | Physical GPU Runtime Verification |
|---|---|---|---|---|
| `sm_89` (Ada) | RTX 4090 / L40S | Verified (`native-cuda-multiarch-linux`) | Verified (`native-cuda-multiarch-windows`) | **Physically verified** on Windows 11 + WSL2 Debian 12 (RTX 4090 24 GB): `mxengine_native_smoke`, `mxengine_dit_block_test`, full real-weight tests |
| `sm_80` (Ampere DC) | A100 | Verified (fatbin + PTX) | Verified (fatbin + PTX) | Offline fatbin verified; run `workflow_dispatch` (`gpu-multiarch-runtime-regression`) on self-hosted A100 runner |
| `sm_86` (Ampere) | RTX 3090 / A10 | Verified (fatbin + PTX) | Verified (fatbin + PTX) | Offline fatbin verified; run `workflow_dispatch` (`gpu-multiarch-runtime-regression`) on self-hosted Ampere runner |
| `sm_90` (Hopper) | H100 / H200 | Verified (fatbin + PTX) | Verified (fatbin + PTX) | Offline fatbin verified; run `workflow_dispatch` (`gpu-multiarch-runtime-regression`) on self-hosted Hopper runner |
