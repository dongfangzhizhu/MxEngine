# ACE-Music-V1-Flash 插件

`ComfyUI_ACE-Music-V1-Flash` 的 MxEngine 迁移插件。11 个节点通过 `Worker --plugins-dir` 由宿主动态加载；节点插件程序集（`MxEngine.Plugins.AceMusic`）只引用 `MxEngine.Nodes.Sdk`（AGENTS.md A-03）。模型计算实现（FlashLM、三编码器、DiT、`ab3` 采样、音频 VAE）已按 Audit P1-2 / Phase 3 从核心 `src/` 彻底剥离，作为外部模型包同包交付于 `model/MxEngine.Models.AceMusic/`，由 `MxEngine.Worker` 作为宿主组合根链接加载（不再属于核心 `src/MxEngine.Models.*`）。

## 节点与能力

| 节点 `type_id` | 功能 |
|---|---|
| `ace_music.checkpoint_loader` | 组合检查点（DiT + LM + prompt/lyrics 编码器 + 音频 VAE + 内嵌 tokenizer） |
| `ace_music.string` / `float` / `seed` | ComfyUI 原语 |
| `ace_music.generate_abc` | 自回归生成 plan（YAML）与 ABC 乐谱 |
| `ace_music.text_encode` | 生成 audio codes，编码 prompt/lyrics 条件与真实时长 |
| `ace_music.empty_latent_audio` / `conditioning_zero_out` | 音频 latent 与 CFG 负条件 |
| `ace_music.ksampler` | `ab3` + `simple` 采样 |
| `ace_music.vae_decode_audio` | 48 kHz 立体声解码（128 帧分块 + 16 帧重叠） |
| `ace_music.save_audio` | WAV（纯托管）/ mp3、flac、opus（ffmpeg V0 等质量档） |

## 使用

```bash
# 构建宿主与插件
dotnet build MxEngine.sln -c Release

# Worker 直接执行工作流（GPU 自检需要显式原生库路径）
dotnet tests/unit/MxEngine.Tests.Unit/bin/Release/net8.0/MxEngine.Worker.dll \
  --ipc \
  --plugins-dir plugins/ace-music \
  --models-dir ../ComfyUI_ACE-Music-V1-Flash/ComfyUI/models \
  --native-lib native/build/win-release/mxengine_native.dll
```

通过 IPC 发送 `nodes` 可获取 54 个节点目录（其中 11 个 ACE 节点）与 7 条 `comfyMappings`；发送 `workflow`（`schema_version=1`）执行图，响应 `artifacts[]` 返回生成音频路径。WebUI 会从 `/api/v1/nodes` 自动注册这些节点，ComfyUI 工作流 JSON 经导入器映射后可执行。

## 迁移进度与验证证据

- 阶段 0（零核心改动探针）：证明纯插件迁移不可行，缺口固化为 `../../docs/audit/plugin-migration-ace-music-feasibility.md`、`probe/last-run.txt`、`probe/importer-result.json`。
- 阶段 1（E-01~E-05、E-12~E-15）：插件宿主、服务注入、端口注册、Widget 强转、节点目录与导入器；证据 `probe/last-run-phase1.txt`、`probe/catalog.json`、`probe/importer-result-phase1.json`。
- 阶段 2（E-06~E-11）：模型家族注册表、组合检查点、载荷/采样器契约、媒体编码；规格见 `../../docs/model-spec/ace-music.md`。
- 阶段 3（M3-1~M3-6，已完成）：按 ADR-0005 精准复刻并通过分层 golden 对齐（tokenizer、LM 贪心 logits/token、conditioning、DiT 层、采样轨迹、VAE 波形）；端到端单元测试 `AceMusicEndToEndTests`（3/3）通过。真实 Worker IPC 实测：54 节点目录 / 11 ACE 节点、1 秒 4 步工作流生成 `48000` 帧立体声 48 kHz WAV 与 mp3 V0 文件（响应 `artifacts[]` 可见）。
- 已知偏离：LM 随机采样使用自有 RNG（分布等价，非 CUDA Philox 逐位复刻）；详见 `docs/model-spec/ace-music.md` §9 与 `docs/audit/plugin-migration-ace-music-feasibility.md` §12。
