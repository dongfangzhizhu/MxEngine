# 第三方依赖与许可证登记册 (`docs/licenses/ledger.md`)

> 受保护文件（AGENTS.md §15.2、C-04、C-16）。
> 任何新增 NuGet / Native / Header-only 依赖必须经人类批准并登记在此表后方可合入。

## 1. 托管依赖（NuGet，位于 `Directory.Packages.props`）

| 名称 | 版本 | 许可证 | 用途 | 作用域 | 批准来源 |
|---|---|---|---|---|---|
| `Microsoft.NET.Test.Sdk` | `17.11.1` | MIT | 单元测试宿主 | 仅测试项目 | AGENTS.md §16.5 + M0 初始化 |
| `xunit` | `2.9.2` | Apache-2.0 | 单元测试与架构测试框架 | 仅测试项目 | AGENTS.md §16.5 + M0 初始化 |
| `xunit.runner.visualstudio` | `2.8.2` | Apache-2.0 | 测试运行器适配器 | 仅测试项目 | AGENTS.md §16.5 + M0 初始化 |

## 2. 原生依赖（L0）

| 名称 | 版本 | 许可证 | 用途 | 作用域 | 批准来源 |
|---|---|---|---|---|---|
| CUDA Runtime / Driver API / cuBLASLt / NVTX | 见 `docs/toolchain.lock.md` | NVIDIA CUDA EULA | L0 GPU 运行时、GEMM、Profiling | `native/` | AGENTS.md §16.5 |
| cuDNN | `v9.17`（D-01） | NVIDIA cuDNN EULA | SDPA / Attention（M0 spike 验证） | `native/` | AGENTS.md §16.5 + 用户 M0 确认 |
| `libsodium` | `1.0.20-RELEASE` | ISC | 静态链接跨平台加密（RFC-8032 Ed25519 验签、ChaCha20-Poly1305-IETF、AES-256-GCM、`sodium_memzero`），消除 DLL 劫持（Audit J04） | `native/third_party/libsodium/` | 用户指令执行 `mxengine_audit_and_architecture_guide_ba1ca46.md`（2026-12-24） |
| NVIDIA CUTLASS | `v3.6.0` | BSD-3-Clause | Header-only CuTe Tensor Core MMA / `cp.async` / Hopper 模板库，用于融合量化 GEMM（Audit J05） | `native/third_party/cutlass/` | 用户指令执行 `mxengine_audit_and_architecture_guide_ba1ca46.md`（2026-12-24） |

## 3. 开发期 Python 依赖（仅 `tools/`，不进入运行时，C-01）

| 名称 | 版本 | 许可证 | 用途 | 作用域 | 批准来源 |
|---|---|---|---|---|---|
| *(待 `tools/golden/` 建立时登记并生成 `tools/requirements.lock`)* | - | - | - | `tools/` | AGENTS.md §16.5 |

## 4. 禁止清单（C-02 / C-14 / §16.5）

- 禁止：TorchSharp、libtorch、ONNX Runtime（Phase 1）、ILGPU、ManagedCuda、任何运行期 Python 组件。
- 禁止：复制或翻译 ComfyUI `comfy/`（GPL-3.0）源码。

## 5. 偏离登记（人类批准的例外）

| 编号 | 偏离条款 | 范围 | 批准来源 | 约束 |
|---|---|---|---|---|
| ADR-0005 | C-14（禁止阅读 ComfyUI GPL 源码） | 仅 ACE-Music-V1-Flash：允许阅读 `ComfyUI/comfy_extras/nodes_ace.py`、`comfy/ldm/ace/*`、`comfy/text_encoders/{ace_music_flash,qwen35,llama}.py` 及采样/VAE/量化接线段，提取算法规格 | 2026-12-17 人类指令「先按照 ComfyUI 官方实现来精准实现」 | 只提取规格与数值行为，用自有语言重写实现；仓库不得包含 GPL 代码片段；ComfyUI 不得成为构建/运行/测试前置依赖（仅 `tools/golden/` 开发期生成数值 fixture） |
