# ADR-0004: M0 Spike 2（DiT 单 Block 算子与精度回路）验证结论

- 状态：已接受
- 日期：2026-12-10
- 决策者：M0 实测验证

## 背景

`AGENTS.md` §14 M0 门禁要求完成 Spike 2：用自研 CUDA 算子拼出 MOSS-Image DiT 的完整单 Block，在 CUDA Graph 下运行，并与参考实现做数值对拍与 `compute-sanitizer`（L-san）检查。

## 实现与覆盖范围（L0 Kernels，严格遵守 K-09 / K-15 / N-01 / N-03 / A-31）

| 算子文件 | 功能 | 累加/确定性 | 参考来源 |
|---|---|---|---|
| `native/src/kernels/norm/rmsnorm.cu` | `RMSNorm(eps=1e-6)`、`AdaLN` 调制、`QK-Norm`、`Residual+Gate` | FP32 规约，无 `atomicAdd`，100% 确定性 | `model.py:32-39, 76-83, 93-103` |
| `native/src/kernels/act/situ.cu` | MOSS-Image 自定义 `_situ(hidden, gate)` 激活 | FP32 超越函数，100% 确定性 | `model.py:8-9, 102-103` |
| `native/src/kernels/rope/rope4d.cu` | `SplitQKV` + 4D RoPE 对半切分旋转 | FP32 旋转，100% 确定性 | `model.py:12-17, 106-134` |
| `native/src/kernels/attn/sdpa.cu` | 在线 Softmax SDPA（K-15 朴素正确参考版） | FP32 点积与 Softmax，100% 确定性 | `model.py:20-25` |
| `native/src/kernels/quant/convrot_int8.cu` | 256 组快速 Walsh-Hadamard 变换（`FWHT-256`）+ 逐行 `Int8` 反量化参考版 | FP32 蝶形与缩放，100% 确定性 | `V-10` / `ADR-0001` |

## 实测结果（RTX 4090 `sm_89`）

| 测试项 | Windows (`MSVC 14.44 + CUDA 13.3`) | WSL2 Debian 12 (`GCC 12.2 + CUDA 13.0`) | 门禁阈值 (`tests/tolerances.toml`) |
|---|---|---|---|
| L-op `FWHT256` vs CPU FP64 | `rel_l2 = 7.810e-8`, 对合误差 `1.051e-7` | `rel_l2 = 7.810e-8`, 对合误差 `1.058e-7` | `<= 1e-5` ✔ |
| L-op `DequantI8` vs CPU FP64 | `rel_l2 = 0.000e+0` | `rel_l2 = 0.000e+0` | `<= 1e-5` ✔ |
| L-block 完整 15-op DiT Block（单次 CUDA Graph） | `cuda_graph = 1`, `cosine = 1.00000000`, `rel_l2 = 7.936e-7` | `cuda_graph = 1`, `cosine = 1.00000000`, `rel_l2 = 7.785e-7` | `cos >= 0.999` ✔ |
| L-san `compute-sanitizer --tool memcheck` | **0 errors** | **0 errors** | 0 errors ✔ |
| L-san `compute-sanitizer --tool racecheck` | **0 hazards (0 errors, 0 warnings)** | - | 0 errors ✔ |
| L-san `compute-sanitizer --tool synccheck` | **0 errors** | - | 0 errors ✔ |

## 关键工程发现

1. **CMake CUDA 方言兼容性（C-22）**：Debian 12 自带 CMake `3.25.1` 不识别 CUDA 13 的 `CUDA20` 方言；将 `CMAKE_CUDA_STANDARD` 设为 `17`（符合 **C-03**），主机 C++ 保持 `20`，双平台一次通过。
2. **整 Block 15 算子可无缝捕获进单个 CUDA Graph**：涵盖 `RMSNorm+AdaLN`、`cuBLASLt GEMM`、`SplitQKV`、`QK-Norm`、`4D RoPE`、`SDPA`、`_situ`、`ResidualGate`，验证了 M1 整模型 42 层 Plan 架构的可行性。
3. **Checkpoint 元数据校验（A-36 / A-38）**：`MxEngine.Models.MossImage` 已实现 `QuantMetadataParser` 与 `MossImageModelFamily.InspectDitHeader`，可同时解析 `BF16` 与本地 `1111_hina_MOSSImage_R4_int8-convrot.safetensors` 权重头并严格拦截未知量化格式。

## 后果

- M0 三个技术 Spike（Spike 1 / 2 / 3）已全部闭合，核心内核均已通过 L-op、L-block 与 L-san 验证。
- 进入 M1 下一阶段：实现完整 42 层 DiT（含 `text_embedder`、`time_embedding`、`shared_block_modulation`、`video_head_modulation`）的 `PlanBuilder` 与本地 `int8-convrot` 真实权重端到端单步推理。

## 验证方式

- `mxengine_native_smoke`、`mxengine_dit_block_test`、`compute-sanitizer`（Windows + WSL Debian）
- `dotnet test MxEngine.sln -c Release`（Windows + WSL Debian）
