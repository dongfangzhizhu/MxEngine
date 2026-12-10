# Toolchain Lock (`docs/toolchain.lock.md`)

> 受保护文件（AGENTS.md §15.2、C-19、D-06）。所有版本均来自本机实测，禁止凭记忆填写。
> 更新日期：2026-12-10

## 1. 目标硬件与驱动

| 项目 | 锁定值 | 备注 |
|---|---|---|
| 目标 GPU | NVIDIA GeForce RTX 4090 (24 GB) | Compute Capability `sm_89`（CMake 架构列表可配置） |
| 实测驱动版本 | `621.14` | Windows 宿主机与 WSL2 共享 |
| 最低驱动版本 | `>= 570.00`（待随 CUDA 13.x 官方最低要求最终核定） | 启动自检校验项（§10.3） |

## 2. .NET 工具链（D-06）

| 平台 | 目标 TFM | 锁定 SDK 版本 | 备注 |
|---|---|---|---|
| Windows 11/10 x64 | `net8.0` | `8.0.428` | `global.json` 锁定 `8.0.428`（LTS） |
| Linux (WSL2 Debian 12 bookworm) | `net8.0` | `10.0.401`（通过 `rollForward: latestMajor` 构建 `net8.0`） | 建议后续在 Linux runner 补装 `8.0.428` 以完全一致 |

## 3. 原生工具链（L0: C++20 / CUDA）

| 组件 | Windows | Linux (WSL2 Debian 12) |
|---|---|---|
| C++ 标准 | C++20 | C++20 |
| 主机编译器 | MSVC `14.44.35207` / `14.52.37025`（Visual Studio 18 Professional） | `g++ 12.2.0` (Debian 12.2.0-14+deb12u1) |
| CUDA Toolkit | `13.3` (`V13.3.33`) | `13.0` (`/usr/local/cuda-13.0`) |
| cuDNN | `v9.17`（备选 `v9.8`） | 待核实路径 |
| CMake | `4.4.4` | `3.25.1`（CMakeLists 最低要求 `3.25`） |
| 构建生成器 | Ninja / Visual Studio | Ninja |
| 编译选项（Release） | `-lineinfo` 保留；**禁止**全局 `-use_fast_math`（K-17） | 同左 |

## 4. 校验说明

- 启动自检（§10.3）将校验 L0 ABI 版本、运行时 CUDA/cuBLASLt/cuDNN 版本、Compute Capability（`8.9`）与最低可用显存。
- 后续 Linux 与 Windows CI runner 统一 CUDA 13.x 小版本后，更新本文件并附变更说明。
