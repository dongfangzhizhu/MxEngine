# ADR-0002: M0 人类决策项基线（D-01 ~ D-09）

- 状态：已接受
- 日期：2026-12-10
- 决策者：项目负责人（用户）

## 背景

`AGENTS.md` §14.1 要求在 M0 阶段关闭 D-01 ~ D-09 共 9 项人类决策，作为项目骨架、工具链、许可证与核心技术选型的依据。

## 决策汇总

| ID | 决策项 | 结论 | 备注 |
|---|---|---|---|
| D-01 | Attention 实现路径 | 优先评估 **cuDNN 9.17 SDPA**，M0 spike 对比 CUTLASS FMHA | 最终选择以实测为准 |
| D-02 | int8 GEMM 路径 | 优先 **cuBLASLt**，必要时补充 CUTLASS | 检查布局与对齐限制 |
| D-03 | Tokenizer 实现来源 | 纯托管自写 Qwen BPE | 零外部运行时依赖（A-41） |
| D-04 | IPC 与序列化方案 | Protobuf + 共享内存（A-62） | 需在引入 Protobuf 包前登记 ledger |
| D-05 | 图像编解码库 | 选用 MIT/Apache 许可库（引入前逐项审查登记 ledger） | 待 M2/M4 引入时确定 |
| D-06 | .NET / CUDA / 编译器 | `.NET 8 LTS (net8.0)`、CUDA `13.x`、cuDNN `9.17`、C++20 | 详见 `docs/toolchain.lock.md` |
| D-07 | 项目名与根命名空间 `{Root}` | **`MxEngine`**（C ABI 前缀 `mx_`，头文件目录 `native/include/mxengine/`） | 仓库位于独立子目录 `MxEngine/` |
| D-08 | 本项目许可证 | **Apache-2.0** | 与 OpenMOSS 参考实现兼容 |
| D-09 | 是否捆绑 ComfyUI 前端 | **不捆绑** | 规避 GPL-3.0 传染（C-15） |

## 后果（含对 §12、§13 的影响）

- 确定了全仓库命名空间 `MxEngine.*` 与 C ABI 前缀 `mx_`，为 F-ABI-1 与 F-SDK-1 奠定基础。
- 开发与双平台验证环境确定为：Windows 宿主机（RTX 4090）+ WSL2 Debian 12（RTX 4090 直通）。

## 验证方式

- `Directory.Build.props`、`global.json`、`native/CMakeLists.txt` 与 `docs/toolchain.lock.md` 均与上述决策一致。
- 架构测试校验项目命名与引用规则。
