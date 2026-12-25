# MOSS-Image 外部模型包

本目录承载 MOSS-Image（V3）模型家族实现，按 Audit P1-2 / Phase 3 从核心 `src/` 彻底剥离：

- `model/MxEngine.Models.MossImage/`（7 个源文件）：MOSS-Image DiT 引擎、Flux2 VAE 编解码 Plan、Qwen3.5 文本编码 Plan、量化元数据解析与 `IModelFamily` 家族契约实现（`MossImageModelFamily`）。
- 该模型项目不再位于核心 `src/MxEngine.Models.*`（核心仅保留 `src/MxEngine.Models.Abstractions` 抽象契约），仅由宿主组合根 `MxEngine.Worker` 与单元测试直接链接；核心数据面库（Interop/Runtime/Formats/Tokenizers/Sampling/Engine/Server）不得引用它（架构守卫 `Rule_A01_A02` / `Rule_C1_C2` 强制）。
- 节点定义仍为内置节点项目 `src/MxEngine.Nodes.MossImage`（只引用公开 `MxEngine.Nodes.Sdk`，A-03）。

## 目录

```text
plugins/moss-image/
  README.md
  model/
    MxEngine.Models.MossImage/
      MxEngine.Models.MossImage.csproj   # <MxModelPackage>true</MxModelPackage>
      Flux2VaeDecoderPlan.cs
      Flux2VaeEncoderPlan.cs
      MossImageDitEngine.cs
      MossImageEmbeddings.cs
      MossImageModelFamily.cs
      QuantMetadataParser.cs
      Qwen35TextEncoderPlan.cs
```

## 依赖边界

`MxEngine.Models.MossImage` 只允许引用核心数据面库（`MxEngine.Interop`、`MxEngine.Runtime`、`MxEngine.Models.Abstractions`、`MxEngine.Formats`、`MxEngine.Tokenizers`），禁止引用 `MxEngine.Worker`、`MxEngine.Server`、`MxEngine.Engine`、`MxEngine.Plugins` 或任何 `MxEngine.Nodes.*`（架构守卫 `Rule_A03_ModelPackagesOnlyReferenceAllowedHostLayers` 强制）。
