# ADR-0001: Phase 1 优先支持本地量化权重路径并兼顾 bf16

- 状态：已接受
- 日期：2026-12-10
- 决策者：项目负责人（用户）

## 背景

`AGENTS.md` §14 原规划 M1/M2 先完成 bf16 全流程对齐，M3 再引入 `int8 ConvRot`。但在本机 `ComfyUI_MOSS-Image-V3` 工作流环境中，实际可用的本地权重资产为：
1. DiT：`1111_hina_MOSSImage_R4_int8-convrot.safetensors`（5.41 GB，`int8-convrot`）
2. 文本编码器：`qwen3.5_9b_w4a8_gptq.safetensors`（7.34 GB，`W4A8 GPTQ`）
3. LoRA：`MOSS-Image-Base-8-steps-dmd.safetensors`（1.19 GB）
4. VAE：`flux2-vae_small.safetensors`（249 MB）与 `flux2-vae.safetensors`（336 MB）

本地暂未下载 bf16 的 DiT 与 Qwen3.5-9B 权重。

## 选项

- **选项 A**：等待下载完整 bf16 权重（~26 GB）后再按原顺序启动 M1/M2。
- **选项 B**：模型定义与 Plan 层同时保持 bf16 与量化路径共用同一套代码（遵守 **A-34、A-37**），但开发与验证优先级调整为优先打通本地已有的量化权重（`int8-convrot` DiT、`w4a8_gptq` Qwen3.5、`8-steps-dmd` LoRA、`flux2-vae_small`），并在架构与算子注册表中完整保留 bf16 实现，待后续下载 bf16 权重后补跑 bf16 对齐测试。

## 决策

采用 **选项 B**。

具体约束：
1. `QuantScheme` 描述符（**A-34**）在 Phase 1 同时支持 `None (bf16)`、`Int8ConvRot` 与 `W4A8Gptq`（不新增独立算子名，统一挂在 `Linear` 算子的 `QuantScheme` 属性下）。
2. 模型定义代码对 bf16 / `Int8ConvRot` / `W4A8Gptq` 完全共用（**A-37**）。
3. 数值验收遵守 **N-04**：量化路径的验收对象是同一份量化权重在参考实现/黑盒基线中的输出；bf16 算子与单层测试仍须用合成张量或后续下载的 bf16 权重完成对齐。
4. 仍严格遵守 **C-14**：绝不阅读或复制 ComfyUI `comfy/` 源码；量化格式元数据通过直接读取 `.safetensors` 头部与公开模型规格核实。

## 后果（含对 §12、§13 的影响）

- 不破坏 §13.1 中的 15 项高返工风险决策；`mx_quant_scheme` 枚举在 F-ABI-1 冻结前即纳入 `W4A8_GPTQ`，避免后续破坏性变更。
- M1~M3 的实际交付顺序可由本地已有权重先行验证端到端通路，bf16 整模型 golden 对齐在权重下载后补齐。

## 验证方式

- 从本地 `.safetensors` 头部完整解析 `Int8ConvRot` 与 `W4A8Gptq` 的权重布局、scale、元数据并写入 `docs/model-spec/moss-image.md`。
- L-op / L-block / L-model 测试同时覆盖 bf16（合成/下载权重）与本地量化权重。
