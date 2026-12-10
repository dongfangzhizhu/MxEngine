# ADR-0003: M0 Spike 1（互操作 / Plan / CUDA Graph）与 Spike 3（三池分配器 / Pinned H2D）实测结论

- 状态：已接受
- 日期：2026-12-10
- 决策者：M0 实测验证

## 背景

`AGENTS.md` §14 M0 门禁要求完成三个 spike 并将结论写入 ADR。本 ADR 记录 Spike 1（C# → C ABI → cuBLASLt GEMM + CUDA Graph 捕获/重放 + 热路径零分配）与 Spike 3（三池显存管理 + WDDM 预算护栏 + Pinned Staging 异步 H2D 吞吐）在 RTX 4090 双平台上的实测结论。

## 实测数据（RTX 4090 `sm_89`，驱动 `621.14`）

| 指标 | Windows (`MSVC 14.44 + CUDA 13.3 + .NET 8.0.428`) | WSL2 Debian 12 (`GCC 12.2 + CUDA 13.0 + .NET 10 前滚`) |
|---|---|---|
| 原生 L0 冒烟 + WDDM 预算拦截 | PASS | PASS |
| Spike 1 CUDA Graph 捕获 | 成功 (`using_cuda_graph = 1`) | 成功 (`using_cuda_graph = 1`) |
| Spike 1 数值误差（FP32 GEMM vs FP64 CPU） | `rel_l2_err = 3.351e-7`, `max_abs_err = 8.941e-7` | `rel_l2_err = 3.574e-7`, `max_abs_err = 1.043e-6` |
| Spike 1 托管侧单次 `PlanRun` 开销 | **`7.51 µs/run`**（200 次连续重放均值） | PASS |
| Spike 1 热路径分配（托管 + 原生） | **`0 B` 托管 / `0` 次原生** | **`0 B` 托管 / `0` 次原生** |
| Spike 3 Pinned H2D 吞吐（64 MiB 分块） | **`15.40 GiB/s`**（`4.06 ms`） | PASS |

## 关键工程发现

1. **FP32 路径必须使用 `CUBLAS_COMPUTE_32F_PEDANTIC`**：在 Ada (`sm_89`) 上 `CUBLAS_COMPUTE_32F` 对 FP32 输入会默认启用 TF32（10-bit 尾数），导致精度退化；对纯 FP32 算子切换为 `CUBLAS_COMPUTE_32F_PEDANTIC`，对 BF16/FP16 保持 `CUBLAS_COMPUTE_32F`（FP32 累加，遵守 **N-01**）。
2. **CUDA Graph 捕获前需在流上完成一次 warmup**：确保 cuBLASLt 懒加载内部状态初始化完成后再进入 `cudaStreamBeginCapture`，避免捕获失败。
3. **热路径零分配可行**：`LibraryImport` + `SafeHandle` + 预分配固定 workspace 实现 0 字节托管分配与 `7.51 µs` 级调用开销，满足 **C-09、A-22、A-24**。
4. **Windows 构建工具链细节**：本机 VS 18 默认 MSVC `14.52` 触发 CUDA 13.3 `cudafe++` 崩溃，锁定使用 MSVC `14.44`（`-vcvars_ver=14.44`）并启用 `CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded` 避免 `mspdbsrv.exe` 锁死。

## 后果

- 确认 L0 C ABI（`mx_abi.h` v0.2）与三池显存模型可作为 M0 Spike 2（单 Block 对齐）与 M1 DiT 算子开发的直接底座。
- 下一步进入 **M0 Spike 2（DiT 单 Block 算子与精度回路）** 与 **ComfyUI 黑盒基线采集（P-01）**。

## 验证方式

- `native/build/{win-release,linux-release}/mxengine_native_smoke`
- `dotnet test MxEngine.sln -c Release`（`MxEngine.Tests.Arch` 6/6 + `MxEngine.Tests.Unit` 4/4）
