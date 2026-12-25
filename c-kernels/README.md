# Optional C11 kernels

This directory contains a small standalone C11 kernel library for `Add`, `Mul`
and `ReLU` on contiguous `f32` buffers. It exists to keep a tested C/C++ kernel
path in the repository and to make the ABI boundary concrete; it is **not**
linked into the default P0 CPU backend. The Rust safe kernels in
`crates/edge-backend-cpu` are the production reference and are what all runtime
tests and benchmarks exercise.

Build on Windows from a Visual Studio developer environment:

```powershell
pwsh -NoProfile -File scripts/build_c_kernels.ps1
```

The script only sets variables for its own process (via `VsDevCmd.bat`) and
writes under `build/c-kernels/` in this repository. The shared library exports
the functions declared in `include/edge_c_kernels.h`. Python tests load it with
`ctypes` and compare results with NumPy.

These kernels are optional and sequential; no SIMD or GPU claim is made.

