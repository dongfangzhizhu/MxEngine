# ADR-0005: 用户批准 ACE-Music 阶段 3 偏离 C-14（允许阅读 ComfyUI 官方 ACE-Music 实现做精准复刻）

- 状态：已接受（人类在对话中明确批准）
- 日期：2026-12-17
- 决策者：项目人类负责人
- 关联：`AGENTS.md` C-14、`docs/model-spec/ace-music.md`、`docs/audit/plugin-migration-ace-music-feasibility.md` §9.4 / §10.3

## 背景

阶段 2 完成后，`docs/model-spec/ace-music.md` §7 列出 V-ACE-01..06/08 六项阻塞：ACE-Music-V1-Flash 的精确前向语义（Tokenizer 模板、FlashLM 的 `loop_depth`/状态注入、三编码器融合、DiT 的 `prepare`/`RefinerBlock`、`ab3` 采样器与 `simple` 调度器、音频 VAE 解码图、量化激活路径）**只存在于模型实现代码中**。本地唯一实现位于 `D:/AI/ComfyUI_ACE-Music-V1-Flash/ComfyUI/`（GPL-3.0），按 `AGENTS.md` C-14 禁止阅读。

按 `AGENTS.md` §0.3，人类可以显式批准对规范的偏离，但必须同步补 ADR。

## 人类决策

2026-12-17 人类给出两条指令：

1. **「按照推荐的路线来开发」** —— 采纳 `docs/audit/plugin-migration-ace-music-feasibility.md` 推荐的 **D-ACE-01 方案 C（混合过渡）**：先把 ACE-Music 作为内置模型家族在核心跑通（方案 A），后续再按 SDK Compute 抽成插件（方案 B）。
2. **「先按照 ComfyUI 官方实现来精准实现，如果有性能提升的空间再进行性能提升」** —— 明确批准**阅读 ComfyUI 官方（GPL-3.0）ACE-Music 实现**，以其数值行为为准逐层精确复刻，性能优化后置。

## 决策

1. **C-14 偏离范围（仅限本模型、仅限规格提取）**：
   - 允许阅读的路径：`ComfyUI/comfy_extras/nodes_ace.py`、`ComfyUI/comfy/ldm/ace/*`、`ComfyUI/comfy/text_encoders/{ace_music_flash,qwen35,llama}.py`、`ComfyUI/comfy/{samplers,model_sampling,model_base,supported_models,sd,latent_formats,ops,quant_ops,rmsnorm}.py`、`ComfyUI/comfy/k_diffusion/sampling.py`、`ComfyUI/tests-unit/comfy_test/ace_music_flash_test.py`，以及为确认算子语义而只读的 `comfy_kitchen` 已安装包。
   - 允许的行为：提取算法、常量、张量布局、算子顺序、dtype/舍入规则，写成**本项目自有语言**的规格文档（`docs/model-spec/ace-music.md`）与 C#/CUDA 实现。
2. **仍然禁止**：
   - 不得把 ComfyUI 的 GPL 源码（Python 或任何形式）复制、粘贴、逐行翻译进仓库；实现代码不得出现 GPL 源码片段或注释引用其行号。
   - 不得把 ComfyUI 作为运行期或构建期依赖；不得复制其前端/服务端代码（C-15 不变）。
   - 不得阅读 `comfy/` 中与 ACE-Music 无关的实现（例如其他模型家族）。
3. **记录与可追溯**：
   - 规格文档记录来源文件与函数名（不抄代码），作为数值行为的唯一真值来源。
   - 本 ADR 登记到 `docs/licenses/ledger.md` 的偏离记录（见该文件 §偏离登记）。
4. **验证方式**：用本机已安装的 PyTorch 环境（`D:/AI/ComfyUI_ACE-Music-V1-Flash/deepface/python.exe`，torch 2.13.0+cu130）运行官方实现导出 golden fixture（`tools/golden/generate_ace_golden.py`），与 MxEngine 实现逐层对拍（tokenizer、LM logits/token、conditioning、DiT 单步、采样轨迹、VAE 波形、最终音频）。

## 后果

- `docs/model-spec/ace-music.md` 的 V-ACE-01..06/08 由「阻塞」改为「已核实」，阶段 3 可以开始编码。
- 许可证合规仍成立：MxEngine 运行时零 Python、零 GPL 代码；仅规格与数值行为对齐 ComfyUI 官方实现。
- 若后续需要分发，需复核「参考 GPL 实现做数值对齐」的法律意见；当前仓库不包含任何 GPL 代码，仅包含自有实现与测试 fixture（fixture 为数值数据，不构成源码衍生）。
