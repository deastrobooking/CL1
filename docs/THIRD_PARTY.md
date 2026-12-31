# Third-party projects

CL1 is MIT licensed and has no build-time dependencies. This page records which outside projects inform it, what may be brought in, and under what conditions.

## Rules

1. **Mechanisms, not code, by default.** A reference project's ideas are reimplemented here against our own tests. Nothing is copied unless its row below says so.
2. **Anything linked sits behind an adapter and a build option.** The default build stays dependency-free. An adapter ships with a parity test against the native scalar kernels, which remain the oracle.
3. **Pin by commit.** `tools/fetch_refs.sh` checks out the exact revisions the audit reviewed into `third_party/refs/` (gitignored). Reference checkouts are for reading and probing; the build never reads them.
4. **Record the license before the first line lands.** Copied or adapted code keeps its notice and is listed here.

## Verdicts

| Project | License | Toolchain | Verdict | Possible integration |
|---|---|---|---|---|
| [ZGML](https://github.com/candrewlee14/zgml) | MIT | Zig 0.16+ | Reference. Mechanisms adopted: explicit view rules, visited-set traversal, fusion legality checks | Port the fusion legality pass when fusion is built. License permits adapting code with notice |
| [Zigrad](https://github.com/Marco-Christiani/Zigrad) | LGPL v3 | Zig 0.14+ | **Clean-room reference only.** No Zigrad code is copied or adapted into this repository | None. Any future use needs a legal review first |
| [ZML](https://github.com/zml/zml) | Apache 2.0 | Zig 0.17.1, Bazel | Reference now. Same Zig version as CL1 | Optional compiled-region backend (roadmap increment 8), behind an adapter |
| [GGML](https://github.com/ggml-org/ggml) | MIT | C, CMake | Reference now. Strongest candidate for a first real integration because Zig builds C directly | Optional backend and GGUF weight loading through the C API |
| [Tinygrad](https://github.com/tinygrad/tinygrad) | MIT | Python | Reference and cross-check oracle only | None in the build. Useful as an external numeric reference in probes |
| Apple Accelerate | System framework | macOS | Used by `zig build bench` as the BLAS baseline (`-Dblas=false` disables it) | Optional `matmul` kernel behind the implementation table |

Clean-room statement: the tape, planner, kernels and schema in `src/` were written from the mechanism-level descriptions in [Zig_Engine_Source_Audit.md](Zig_Engine_Source_Audit.md) and from the prototype in [ZML_Tensor_Runtime.md](ZML_Tensor_Runtime.md). No source from the five reference projects was copied.

## Wider Zig ecosystem (reported, not verified)

The projects below come from a research survey supplied with the project notes. Nothing in this table has been checked from this repository: not the repositories' existence at the named locations, their licenses, their Zig versions, or the quoted results. Verify each before relying on it; record license and commit here when one is adopted.

| Project | Reported role | Stance |
|---|---|---|
| znn | Pure-Zig tape autodiff with arena activations, many layers | Read for design. Closest to this engine's shape |
| zigrad (AbdelStark) | Eager autograd plus lazy graph IR with optimization passes | Read for the IR pass pipeline. Reported as API-unstable |
| numbat | Full stack with a five-level verification protocol | Adopt the verification method, not the code |
| zoro, ZINC, TensorFold | Vulkan compute with kernels written in Zig | Read when a GPU backend is started. Reported as the better AMD route than ROCm |
| zcuda, cuda.zig | CUDA bindings; Zig-to-PTX kernels; dynamic loading with CPU fallback | Candidate for an Nvidia backend |
| onnxruntime.zig | ONNX Runtime wrapper | Candidate host-side reference runner |
| Zant | ONNX to static library compiler for microcontrollers, with CMSIS-NN | Candidate deployment backend instead of writing a runtime |
| CMSIS-NN | Arm int8 kernels | Benchmark against `quant.gemmI8` before hand-optimizing it. Arm only |
| model2vec-zig | Zero-copy embedded weights, quantizer byte-identical to its Python reference | The parity bar to aim for |

Note that the survey's "zigrad" (AbdelStark) is a different project from the Zigrad audited above (Marco-Christiani, LGPL v3).

## Not yet verified here

The quantizer and kernels have not been compared against PyTorch, tinygrad or any other outside implementation. The audit's probes against ZGML, Zigrad, GGML and Tinygrad (audit section 11) have not been rerun on this machine. The review's extra probe cases (GGML live view, Tinygrad `p+p`, ZGML nonzero offset) are still open.
