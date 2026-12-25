<p align="center">
  <img src="docs/images/banner.svg" alt="Edge AI Runtime v0.9.0 — 轻量本地 AI 推理运行时" width="100%">
</p>

**作者：Lei Meng** · **联系邮箱：** [evangel2022@163.com](mailto:evangel2022@163.com)

[![版本](https://img.shields.io/badge/version-v0.9.0-1f6feb)](https://github.com/evangel2022/Edge-AI-Runtime/releases/tag/v0.9.0)
[![许可证](https://img.shields.io/badge/license-Apache--2.0-6e40c9)](LICENSE)
[![ABI](https://img.shields.io/badge/ABI-5%20%2B%20legacy%204-238636)](docs/ABI_COMPATIBILITY.md)
[![平台](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-1b7c83)](#6-支持平台)
[![ONNX 算子](https://img.shields.io/badge/ONNX%20ops-14-9e6a03)](#3-核心功能)

> **Edge AI Runtime 是一个面向本地与边缘应用的轻量、自包含 CPU 推理运行时。**  
> 通过 **Rust API**、**生命周期安全的 C ABI** 和 **CLI**，把一个小而明确的 ONNX 子集直接带入原生应用——无需重型服务栈，不依赖任何第三方 Rust crate。

[English README](README.md) · [快速开始](#10-快速开始) · [安装](#8-安装) · [C API 集成](#12-c-api-集成) · [已知限制](#15-已知限制)

---

## 1. 项目介绍

Edge AI Runtime 为应用开发者提供一个可以嵌入的**本地 CPU 推理引擎**。它解析严格静态 Shape 的
ONNX 子集，一次规划计算图，通过确定性的 CPU Kernel 执行，并向应用暴露一个小巧的 C ABI 和分层的
Rust Workspace。

- **版本：** 0.9.0 · **C ABI：** 5（36 exports）· **Legacy ABI 4：** 35 exports · **许可证：** Apache-2.0
- **语言：** Rust（仅 `std`，无第三方 Rust crate），提供 C ABI 与 C/C++ 示例
- **体积：** 紧凑的原生二进制与库；不需要 Python 运行时、模型服务器或 GPU 栈
- **作者：** Lei Meng · **联系邮箱：** [evangel2022@163.com](mailto:evangel2022@163.com)

它**不是**完整 ONNX Runtime，也不是面向多租户的生产级服务；它是一个诚实、经过充分验证的构建模块，
适合需要对本地推理路径有可预期掌控的应用。

<p align="center"><img src="docs/images/architecture.svg" alt="Edge AI Runtime 架构图" width="100%"></p>

## 2. 解决的痛点

### 痛点一：跨平台部署复杂
把推理引擎从 Windows 迁到 Linux、从 glibc 迁到 musl，或换一个 CPU 架构，往往意味着不同的构建、
加载器和打包方式。Edge AI Runtime 提供**统一的运行时概念和一致的 C/Rust 接口**，并给出 Windows
x86-64、Linux x86-64（glibc 与 musl）、Linux ARM64、Linux RISC-V 的具体发行包——同时明确告诉你
哪些是真实主机验证、哪些只是 QEMU 验证。

### 痛点二：现有 C/C++ 应用集成 AI 推理成本高
原生应用接入推理通常要写大量 FFI 胶水、错误处理和所有权管理，还容易埋下生命周期 Bug。**ABI 5
C 接口** 使用不透明注册句柄：重复释放、过期/伪造/类型错误句柄以及 free-vs-run 竞争都有确定性处理；
释放函数幂等；`edge_live_handle_count()` 可用于泄漏检查。一个头文件、一个库、规则清晰。

### 痛点三：硬件能力差异造成性能适配困难
x86-64 桌面、ARM64 设备和 RISC-V 板卡并不能运行同一套 Kernel。Edge AI Runtime 提供真实的
**x86-64 AVX2+FMA MatMul 快速路径**、**ARM64 NEON Add/Mul/ReLU**（MatMul 仍为标量）以及**标量回退**；
RISC-V 仅标量（RVV 未实现）。能力报告保持诚实——不会把“检测到能力”宣传成“所有算子的实际加速”。

### 痛点四：运行时稳定性难以验证
原生代码里的生命周期和内存错误很难发现。0.9.0 的验证工作包括 Miri、ASan+LSan、TSan full、
Valgrind、FFI Fuzz、ABI 门禁、可复现构建检查、Debian/Alpine/QEMU 验证和 60 分钟压力测试；同时明确
列出**尚未完成**的部分（24 小时浸泡、真实 ARM64/RISC-V 硬件、物理 Linux、P4 大 MatMul Valgrind 为
PARTIAL）。

### 痛点五：开发者难以快速上手
安装发行包、运行 `edge-cli --version`、检查并运行内置 tiny MLP 示例，再编译一个 C/C++ 消费者——
本 README 给出全部命令，不依赖隐藏脚本或本机路径。

## 3. 核心功能

| 方面 | v0.9.0 提供的能力 |
|---|---|
| ONNX 子集 | **14 个算子**：Add、Concat、Constant、Flatten、Gemm、GlobalAveragePool、MatMul、Mul、ReduceMean、ReLU、Reshape、Sigmoid、Softmax、Transpose；静态 Shape；IR 4–14；受支持算子的 opset 13–28 |
| Rust API | 13 个 Workspace crate：core、graph、ops、engine、CPU backend、ONNX importer、runtime、C API、CLI、cross-arch bench、fuzz、allocator probe |
| C ABI 5 | 36 exports；不透明 Token 句柄；幂等释放；确定性 stale/busy 错误；借用输出 Buffer；`edge_live_handle_count`；`edge_session_new_ex` 选择 SIMD/线程数 |
| Legacy ABI 4 | 35 exports；Linux `.so.4`；Windows legacy DLL/import/static lib，服务 0.7 之前的旧二进制（不支持 double-free 安全；新代码请用 ABI 5） |
| CPU Kernel | x86-64 AVX2+FMA MatMul 快速路径与标量回退；ARM64 NEON Add/Mul/ReLU；RISC-V 标量；大尺寸 2-D F32 MatMul 可选线程池 |
| 工具 | `edge-cli`（inspect/validate/run）、`edge-cross`（fixtures/benchmark）、`edge-fuzz`、`edge-alloc-probe` |
| 打包 | Windows x86-64、Linux x86-64 glibc、Linux x86-64 musl、Linux aarch64、Linux riscv64；源码归档；SDK（头文件/示例/tiny 模型）；SBOM；校验和 |
| 文档与示例 | 双语 README、构建/快速开始/ABI/限制文档、C/C++/生命周期示例、真实运行截图 |

## 4. 系统架构

运行时分层设计，应用只依赖自己需要的最小接口：

- **接口层：** C ABI 5（`edge-capi`）、Rust API（`edge-runtime` 与 Workspace crate）、CLI/bench/fuzz。
- **运行时核心：** 图校验与规划、Session 状态、确定性执行、句柄注册表/生命周期、Workspace 规划、错误对象。
- **算子/Kernel：** 算子语义与 CPU Kernel（标量回退 + 选定 SIMD 快速路径）；可选独立 C11 Kernel（仅 Add/Mul/ReLU，不链接进默认后端）。
- **ONNX 前端：** 针对受支持子集的严格静态 Shape 解析/校验。
- **打包：** 平台包、SDK、源码归档、第三方声明与 SBOM。

<p align="center"><img src="docs/images/execution-flow.svg" alt="Edge AI Runtime 内部执行流程图" width="100%"></p>

执行路径刻意保持简单：**加载 ONNX → 严格解析/校验 → 规划确定性节点顺序 → 设置输入 → 执行 → 读取借用输出 → 释放**。
ABI 5 的句柄 Token 守护整个生命周期边界。完整契约见 `docs/C_API_QUICKSTART.md`。

## 5. 性能与验证

我们更愿意给出可核验的事实，而不是营销数字：

- **最终发布轮（Windows x86-64，基于最终公开源码树；另含 Linux QEMU 发行包冒烟）：** `cargo fmt --check`、
  strict Clippy、**Rust 96 项测试**、**Python 11 项测试**、Release 构建、C ABI smoke、C 消费者、C 生命周期、
  C++ 消费者、Windows 安装/使用/卸载、tiny 推理、资产与 SHA256 校验、启发式敏感信息扫描——**全部通过**。
  Linux 最终发行包（Ubuntu 24.04 glibc；Alpine 3.25 musl）在 **QEMU VM** 中通过安装 → `edge-cli 0.9.0`
  → tiny 推理 → 卸载（非物理 Linux）。
- **真实 CLI 结果**（6 节点 `tiny_mlp` fixture，开发主机单次运行）：平均约 28–98 µs，6 个节点，输出概率
  `[0.2624485, 0.4804634, 0.2570881]`（和为 1.0）。实际耗时随机器/运行波动；这不是 Benchmark 保证，
  也**不宣称优于 ONNX Runtime**。
- **0.9.0 早期资格验证证据（复用，最终轮未重跑）：** Miri 21/21；ASan+LSan 10 项；TSan full 211.10 s
  （0 race）；FFI Fuzz 6000 ops + 40 并发轮次；Valgrind core/graph（15）+ C/C++ 消费者（4）+ 小型并发套件；
  Debian 12/13、Ubuntu 24.04、Alpine QEMU VM；ARM64/RISC-V QEMU；原子升级/回滚；Debian 13 `.deb`；
  60 分钟压力（0 失败、无 live-handle 泄漏）。

<p align="center"><img src="docs/images/inference-result.png" alt="最终版本 edge-cli 的真实推理结果" width="100%"></p>

## 6. 支持平台

| 平台 | 架构 | 发行包 / 验证范围 |
|---|---|---|
| **Windows 11 x64** | x86-64 | `windows-x86_64.zip` · **真实主机验证**：C/C++/生命周期、安装/使用/卸载、源码构建；早期 Rust/ABI/复现性 |
| **Linux x86-64 glibc** | x86-64 | `linux-x86_64-glibc.tar.gz` · **QEMU VM**（Ubuntu 24.04 / Debian 12/13）；非物理 Linux |
| **Linux x86-64 musl** | x86-64 | `linux-x86_64-musl.tar.gz` · **QEMU VM**（Alpine 3.25）；非物理 Linux |
| **Linux ARM64** | aarch64, musl | `linux-aarch64.tar.gz` · **仅 QEMU**（模拟）；**非真实 ARM64 硬件** |
| **Linux RISC-V** | riscv64, musl | `linux-riscv64.tar.gz` · **仅 QEMU**（标量；RVV 未实现）；**非真实 RISC-V 硬件** |
| x86 QEMU | x86-64 | 最新轮未跑；x86 由 Linux VM 包覆盖 |
| 物理 Linux 主机 | — | **NOT RUN** |
| macOS / Windows ARM64 / 其他 | — | 不支持 / 未验证 |

QEMU 是模拟器，不是真实硬件。真实 ARM64/RISC-V 硬件与物理 Linux **尚未验证**。详见
`docs/KNOWN_LIMITATIONS.md` 与 `docs/VALIDATION_STATUS.md`。

## 7. 环境要求

- **使用预编译包：** Windows 10/11 x86-64（需已安装 VC++ Redistributable/UCRT）；Linux x86-64 glibc
  （Ubuntu 24.04 / Debian 12–13 基线，glibc 2.39 构建）或 musl（Alpine 3.25）；ARM64/RISC-V musl 包仅
  QEMU 验证。安装到用户自有 Prefix 无需管理员/root。磁盘空间见发布资产列表中的包大小。
- **从源码构建：** Rust **1.85+**（以 1.100.0 验证）、Cargo；Windows 需 MSVC Build Tools，Linux 需 C 工具链
  （gcc/clang）；Python 3.14 仅用于可选 Python 测试（`requirements-lock.txt`）。不需要任何第三方 Rust crate。
- 模型：使用你自己的、符合受支持子集的 ONNX 模型。二进制包内置一个 tiny `examples/tiny_mlp.onnx` 测试模型
  与输入用于快速体验；不捆绑模型库。

## 8. 安装

> 以下下载链接使用 v0.9.0 的 Tag 占位；负责人正式发布 GitHub Release 后生效。安装前请校验
> `SHA256SUMS.txt`。

### Windows x86-64

```powershell
# 1) 下载并校验（把 <URL> 替换为 Release 资产地址）
Invoke-WebRequest "<URL>/edge-ai-runtime-0.9.0-windows-x86_64.zip" -OutFile edge-ai-runtime-0.9.0-windows-x86_64.zip
Invoke-WebRequest "<URL>/SHA256SUMS.txt" -OutFile SHA256SUMS.txt
(Get-FileHash .\edge-ai-runtime-0.9.0-windows-x86_64.zip -Algorithm SHA256).Hash.ToLower()
# 与 SHA256SUMS.txt 对应行比对

# 2) 解压并安装到用户自有 Prefix
Expand-Archive .\edge-ai-runtime-0.9.0-windows-x86_64.zip -DestinationPath .
cd .\edge-ai-runtime-0.9.0-windows-x86_64
pwsh -File .\install.ps1 -Prefix "$env:LOCALAPPDATA\EdgeRuntime"

# 3) 验证并运行内置 tiny 示例
& "$env:LOCALAPPDATA\EdgeRuntime\bin\edge-cli.exe" --version
& "$env:LOCALAPPDATA\EdgeRuntime\bin\edge-cli.exe" run `
  --model "$env:LOCALAPPDATA\EdgeRuntime\examples\tiny_mlp.onnx" `
  --input "x=@$env:LOCALAPPDATA\EdgeRuntime\examples\tiny_mlp_input.etnf"

# 4) 卸载
pwsh -File .\uninstall.ps1 -Prefix "$env:LOCALAPPDATA\EdgeRuntime"
```

### Linux x86-64 glibc

```sh
tar -xzf edge-ai-runtime-0.9.0-linux-x86_64-glibc.tar.gz
cd edge-ai-runtime-0.9.0-linux-x86_64-glibc
PREFIX="$HOME/.local" sh ./install.sh
"$HOME/.local/bin/edge-cli" --version
"$HOME/.local/bin/edge-cli" run \
  --model "$HOME/.local/share/edge-runtime/examples/tiny_mlp.onnx" \
  --input "x=@$HOME/.local/share/edge-runtime/examples/tiny_mlp_input.etnf"
sh ./uninstall.sh            # 若使用其他 Prefix，请设置 PREFIX
```

### Linux x86-64 musl

```sh
tar -xzf edge-ai-runtime-0.9.0-linux-x86_64-musl.tar.gz
cd edge-ai-runtime-0.9.0-linux-x86_64-musl
PREFIX="$HOME/.local" sh ./install.sh
"$HOME/.local/bin/edge-cli" --version
# 运行命令同上
```

### Linux ARM64 / RISC-V（QEMU 验证，实验性）

`linux-aarch64` 与 `linux-riscv64` 是面向 ARM64/RISC-V Linux 的 musl 构建，0.9.0 **仅在 QEMU 下验证**，
**没有真实硬件验证**。请在匹配的系统上使用同样的 `install.sh`/`edge-cli` 流程并自行评估风险；如进行
实机测试欢迎反馈结果。RISC-V 仅标量（未实现 RVV）；ARM64 NEON 覆盖 Add/Mul/ReLU（MatMul 为标量）。

### 不经过解压的校验方式

```sh
sha256sum -c SHA256SUMS.txt          # Linux
```
或使用源码树中的 `python scripts/verify_release.py <含 SHA256SUMS.txt 的目录>`。

## 9. 部署

1. **选择发行包：** Windows x86-64、Linux x86-64 glibc、Linux x86-64 musl，或（仅 QEMU 验证、实验性）
   ARM64/RISC-V。部署到 x86-64/Windows 之外前请阅读平台矩阵与限制。
2. **校验：** 用 `SHA256SUMS.txt`（及发布页 SHA256）验证下载。发布资产清单记录每个资产的构建/测试
   范围和已知限制。
3. **安装** 到受控 Prefix（`install.ps1 -Prefix ...` / `PREFIX=... sh install.sh`）；用户自有 Prefix
   不需要管理员/root。
4. **运行库依赖：** Windows 目标需兼容的 **Microsoft Visual C++ Redistributable / UCRT**（未捆绑）；
   Linux glibc 包需要系统 **glibc、libgcc_s、libm**；musl 包需要 musl loader（或使用静态 CLI）。
   第三方声明与许可位于 `third-party/`（或 `licenses/`）。
5. **模型：** 二进制包仅内置 tiny 示例模型；部署你自己的、经过验证的 ONNX 模型/数据目录。不要在安全敏感
   进程中加载不可信模型。
6. **卸载：** `uninstall.ps1 -Prefix <prefix>` / `PREFIX=<prefix> sh ./uninstall.sh`。确认 Prefix 已移除，
   并清理你自行复制的模型/数据。
7. **应用内验证：** 调用 `edge_runtime_version()`/`edge_abi_version()`，生命周期测试后检查
   `edge_live_handle_count()`。

## 10. 快速开始

<p align="center"><img src="docs/images/cli-demo.png" alt="真实 edge-cli 输出：版本、inspect 与 run" width="100%"></p>

在解压后的源码树或 SDK 中（安装后的 Prefix 中 `examples/` 路径同理）：

```powershell
edge-cli --version
# edge-cli 0.9.0

edge-cli inspect --model models/tiny_mlp.onnx
# model: tiny_mlp_graph (onnx), plan: backend=cpu device=cpu-sequential nodes=6 ...
# inputs: x: f32 1x4 ; outputs: y: f32 1x3 ; execution order: 6 nodes

edge-cli run --model models/tiny_mlp.onnx --input x=@models/tiny_mlp_input.etnf
# model: tiny_mlp_graph
# backend: cpu (cpu-sequential) threads=1 profile=true
# inference: 1 run(s), 0 warmup; mean=28100 ns min=28100 ns max=28100 ns  （会随运行变化）
# last_run: nodes=6 kernel_ns=16200 total_ns=28100 workspace_peak_bytes=128 workspace_in_use_end=0
# outputs: y: f32 1x3 (12) bytes
```

写出结果并用机器可读 JSON：

```powershell
edge-cli run --model models/tiny_mlp.onnx --input x=@models/tiny_mlp_input.etnf --output-dir out --json
# status=ok; output_files: out/y.etnf; nodes_executed=6
# 解码 y.etnf 得到 y: f32 [1,3] = [0.2624485, 0.4804634, 0.2570881]（和为 1.0）
```

也支持内联输入：`--input x=0.2,-0.4,0.7,0.1 --shape x=1x4`。

## 11. 命令行使用

| 命令 | 用途 |
|---|---|
| `edge-cli --version` / `version` | 打印版本（`edge-cli 0.9.0`） |
| `edge-cli inspect --model <file>` | 显示模型、IR/opset、执行计划、输入输出、执行顺序 |
| `edge-cli validate --model <file>` | 校验模型是否受支持/可加载 |
| `edge-cli run --model <file> [--input NAME=@FILE | NAME=v1,v2,...] [--shape NAME=RxC] [--output-dir DIR] [--warmup N] [--runs N] [--threads N] [--no-profile] [--json]` | 执行推理；可选写 ETNF 输出；JSON 性能信息 |
| `edge-cli help` | 帮助 |

说明：`--threads` 作用于运行时 Session（默认 1；小模型通常 1 最快）；`--json` 输出耗时、节点耗时、
Workspace 统计与输出文件。模型路径相对于当前目录。二进制包包含 `examples/tiny_mlp.onnx`；源码树
`models/` 保留完整测试 fixture 集合。

## 12. C API 集成

<p align="center"><img src="docs/images/c-api-integration.svg" alt="C API 集成示意图" width="100%"></p>

头文件：`include/edge_runtime.h` · ABI 5：**36 exports** · SONAME `libedge_runtime_c.so.5` ·
Legacy ABI 4：35 exports。最小 C 程序：

```c
#include "edge_runtime.h"
#include <stdio.h>

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : ".";
    char model_path[512];
    snprintf(model_path, sizeof model_path, "%s/examples/tiny_mlp.onnx", root);
    EdgeError *err = NULL;
    EdgeRuntime *rt = edge_runtime_new(&err);
    if (!rt) { fprintf(stderr, "runtime: %s\n", err ? edge_error_code(err) : "?"); edge_error_free(err); return 1; }
    EdgeModel *model = edge_runtime_load_onnx_file(rt, model_path, &err);
    if (!model) { edge_error_free(err); edge_runtime_free(rt); return 2; }
    EdgeSession *s = edge_session_new_ex(rt, model, 1, 0, 0, &err); /* threads, workspace, simd_mode */
    if (!s) { edge_error_free(err); edge_model_free(model); edge_runtime_free(rt); return 3; }

    const uint64_t shape[2] = {1, 4};
    const float x[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    if (edge_session_set_input(s, "x", EDGE_DTYPE_F32, shape, 2,
                               (const uint8_t *)x, sizeof x, &err) != 0) return 4;
    EdgeResult *r = edge_session_run(s, &err);
    if (!r) { edge_error_free(err); edge_session_free(s); edge_model_free(model); edge_runtime_free(rt); return 5; }

    const char *name = NULL; size_t name_len = 0;
    const float *data = NULL; const uint64_t *out_shape = NULL; size_t rank = 0, len = 0;
    if (edge_result_output_name(r, 0, &name, &name_len, &err) == 0 &&
        edge_result_output_f32(r, name, &data, &out_shape, &rank, &len, &err) == 0) {
        printf("%s: f32", name);
        for (size_t i = 0; i < len; ++i) printf(" %.7f", data[i]);
        printf("\n");
    }
    edge_result_free(r);
    edge_session_free(s); edge_session_free(s); /* 幂等 */
    edge_model_free(model);
    edge_runtime_free(rt);
    printf("live_handles=%zu\n", edge_live_handle_count());
    return 0;
}
```

预期输出（内置 tiny MLP 实测）：`y: f32 0.2624485 0.4804634 0.2570881`、`live_handles=0`。

**Windows 编译/运行（Developer Command Prompt，已安装 Prefix）：**

```bat
cl /nologo /W4 /I"%PREFIX%\include" app.c "%PREFIX%\lib\edge_runtime_c.dll.lib" /Fe:app.exe
copy "%PREFIX%\lib\edge_runtime_c.dll" .
app.exe .
```

**Linux 编译/运行：**

```sh
cc -std=c11 -I"$PREFIX/include" app.c -L"$PREFIX/lib" -ledge_runtime_c -Wl,-rpath,"$PREFIX/lib" -lm -lpthread -ldl -o app
./app "$PREFIX"   # 或传入你自己的、包含 examples/tiny_mlp.onnx 的根目录
```

生命周期规则（ABI 5）：句柄是不透明 Token（绝不解引用/伪造）；释放函数幂等；stale/伪造/类型错误使用
确定性失败；同 Session 并发调用以 busy 拒绝；`edge_session_free` 等待在途调用；Runtime/Model 可在
Session 之前释放；Result/Error Buffer 为借用，随所有者释放而失效。Legacy ABI 4 为裸指针，不支持
double-free/stale 安全——新代码请用 ABI 5。详见 `docs/C_API_QUICKSTART.md` 与 `docs/ABI_COMPATIBILITY.md`。

## 13. 示例

源码树 / SDK / 发行包提供可直接编译的示例（见 `examples/`）：

- `examples/c_abi_consumer.c` — 静态 C 消费者：加载、设置输入、运行、读取输出；
- `examples/c_abi_dlopen_consumer.c` — Linux `dlopen` + 推理生命周期；
- `examples/c_abi_lifecycle_consumer.c` — ABI 5 重复释放/过期/伪造/busy/生命周期检查；
- `examples/cpp_abi_consumer_win.cpp` — Windows C++17 消费者（链接 import library）；
- `examples/cpp_abi_consumer.cpp` — Linux C++17 `dlopen` 消费者（RAII 封装）；
- `examples/tiny_mlp.onnx`、`examples/tiny_mlp_input.etnf` — tiny 示例模型/输入（源码树 `models/`
  另含完整 fixture 集合）。

最终轮 Windows x86-64 实测：C ABI smoke、C 消费者（`passed=1`）、C 生命周期（`LIFECYCLE_SAFE passed=1`、
`live_handles=0`）、C++ 消费者（`C++_ABI_CONSUMER_OK live_handles=0`）。编译命令见
`docs/BUILD_FROM_SOURCE.md`。

## 14. 测试方法

```powershell
# 在解压后的公开源码树中（Rust 1.85+）
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1
cargo build --release -p edge-capi -p edge-cli -p edge-cross
```

Python 参考/ABI 测试（可选；开发依赖见 `requirements-lock.txt`）：

```powershell
python -m pip install -r requirements-lock.txt
# 先构建可选 C11 Kernel DLL 才能跑满 11 项（见 docs/BUILD_FROM_SOURCE.md）
python -m unittest discover -s tests\python -p "test_*.py" -v
```

最终轮结果：**Rust 96 项通过**、**Python 11 项通过**（构建可选 C11 Kernel DLL 后）、C/C++/生命周期通过、
`cargo fmt`/strict Clippy 通过。早期资格证据与明确的未运行/PARTIAL 项见
`docs/VALIDATION_STATUS.md` 与 `docs/KNOWN_LIMITATIONS.md`。

## 15. 已知限制

集成前请阅读 [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md)。重点：

- **不是完整 ONNX：** 14 个算子、静态 Shape；不支持动态 Shape、量化、稀疏/外部数据、控制流、子图、
  自定义算子或训练信息；无 GPU/NPU。
- **SIMD 范围：** x86-64 AVX2+FMA MatMul；ARM64 仅 NEON Add/Mul/ReLU（MatMul 标量）；RISC-V 仅标量
  （**RVV 未实现**）。能力检测不代表每个 Kernel 都走 SIMD。
- **线程：** 线程池仅用于大尺寸 2-D F32 MatMul；图不并行；同 Session 调用串行/以 busy 拒绝。
- **验证缺口：** **24 小时浸泡 NOT RUN**（仅有早期 60 分钟压力）；**真实 ARM64/RISC-V 硬件 NOT RUN**；
  **物理 Linux NOT RUN**；x86 QEMU 未跑；**P4 大 MatMul Valgrind 为 PARTIAL**；RPM/APK **NOT
  IMPLEMENTED**；生产签名/KMS 与远程 CI **NOT CONFIGURED**；**独立归档治理（三主体身份分离/独立归档
  审计）未完成**。QEMU 不是真实硬件。
- **信任模型：** 仅面向可信模型与可信进程内调用者；不是沙箱/多租户服务。Legacy ABI 4 不支持
  double-free/stale 安全。无 `.symver`、无 ABI 4+5 同进程混载矩阵。二进制包未签名；无 SLA/保证。

## 16. 后续计划

非承诺事项，优先级来自真实用户反馈：

- 24 小时浸泡、物理 Linux、真实 ARM64/RISC-V 硬件验证；NEON MatMul 评估。
- RPM/APK 打包；远程 CI 与生产签名/attestation；发布自动化。
- 根据需求增加 ONNX 算子/opset；改进诊断与 Benchmark。
- 完成独立归档治理（三主体身份分离/独立审计）。
- 当前没有宣称或承诺 GPU/NPU 支持。

## 17. 贡献方式

欢迎以 **Apache-2.0** 贡献（见 [CONTRIBUTING.md](CONTRIBUTING.md)）。正式 DCO/CLA 政策尚未采用；
维护者可能在合并前要求签署确认。请保持 Workspace 仅依赖 `std`、保持 ABI 5/4 契约、补充测试、
不提交无来源/许可的第三方代码或资产、不包含密钥或本机路径。安全漏洞请按 [SECURITY.md](SECURITY.md)
私下报告，不要开公开 Issue。

## 18. 许可证

**Apache License, Version 2.0** — Copyright 2026 **Lei Meng**。

- 完整许可证文本：[LICENSE](LICENSE)；必要声明：[NOTICE](NOTICE)；状态：
  [LICENSE_STATUS.txt](LICENSE_STATUS.txt)。
- 项目自有源码文件带有 `SPDX-License-Identifier: Apache-2.0`。
- 第三方组件仍适用各自许可证与版权；见 [third-party/THIRD_PARTY_NOTICES.md](third-party/THIRD_PARTY_NOTICES.md)、
  [third-party/licenses/](third-party/licenses/) 与 [third-party/DEPENDENCY_LICENSE_MATRIX.csv](third-party/DEPENDENCY_LICENSE_MATRIX.csv)。
  再分发者应针对自身分发方式核对 glibc/LGPL、GCC exception、libunwind、musl、Microsoft runtime/UCRT
  义务。本说明不构成法律意见。
- Apache-2.0 含明确专利授权（第 3 节）与商标限制（第 6 节）；不授予项目名称/Logo 的商标权。

## 19. 作者和联系方式

**Created by Lei Meng**

- **作者：** Lei Meng
- **联系邮箱：** [evangel2022@163.com](mailto:evangel2022@163.com)
- **仓库：** https://github.com/evangel2022/Edge-AI-Runtime
- **发布：** https://github.com/evangel2022/Edge-AI-Runtime/releases/tag/v0.9.0

发布后欢迎通过 Issue Tracker 反馈集成问题与 Bug；安全问题请私下发送至上邮箱。支持为尽力而为，无 SLA。

<p align="center"><sub>Edge AI Runtime v0.9.0 · Apache-2.0 · Created by Lei Meng · <a href="mailto:evangel2022@163.com">evangel2022@163.com</a></sub></p>
