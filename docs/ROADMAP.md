# Roadmap

What is built, what is only a reference, and what comes next. "Built" means implemented in the unified engine (`src/` outside `src/guides/`) with tests that pass in Debug and ReleaseSafe on Zig 0.17.1, macOS arm64.

## Two layers of code

- **Guide modules** in `src/guides/`: the complete source from guides 02–06, kept verbatim apart from Zig 0.17 ports. Each is a standalone file with its own tensor types. They are the specification in executable form, and `zig build test` runs all of them (55 tests).
- **Unified engine** in the rest of `src/`: one set of core types shared by every layer. It reaches the guides' designs incrementally.

The structured operations (Clifford, tensor train, scan) reuse the same layout, lifetime, gradient and workspace contracts as dense ones. They add a signature family, not a second runtime.

## Guide-by-guide status

| Guide | Design | Unified engine today | Gap |
|---|---|---|---|
| 01 Runtime | Layouts, views, ownership | `src/core/` | — |
| 02 Tape | Logical gradients, epoch-checked ids, partial targets, replace/accumulate, atomic commit | `src/autograd/`: logical gradients, version checks, fan-in, view adjoints; partial targets in lowered programs | No accumulate mode, ids are not epoch-checked, no `reset` |
| 03 Ownership | Generational tickets, alias classification, schedule-derived lifetimes, session checks | Lifetimes derived from the schedule; a session holds every bound tensor, parameters must be uniquely owned, results expire by epoch | Whole-buffer ownership only: no ticket table and no strided alias classifier |
| 04 Plans | Graph → fused, scheduled, bound, allocation-free plan | `src/compile/`: dead-code elimination, matmul + bias (+ relu) fusion under `fma_allowed`, bound session | No `mul_add` fusion, no fusion under `strict` |
| 05 Kernels | Packed register-blocked GEMM, worker team | `src/ops/gemm.zig`: packed kernel, fused epilogue, optional worker team | Packs on every call (no cached packed weights); elementwise ops are not threaded |
| 06 Training engine | Lower a tape to a joint forward/backward plan, destroy the tape, run many updates | `src/compile/`, over all tape ops, with SGD and Adam / AdamW | — |

The unified engine's eager tape still allocates on every step. A `Session` does not allocate after `bind`, which is the path for a real-time thread; no audio-thread harness exists to prove the timing side.

## Built beyond the guides

| Piece | Where | Notes |
|---|---|---|
| Operator schema, stable 32-bit ids, numeric policy | `src/ops/schema.zig` | Policy is honoured by `Tape.policy` (`strict` or `fma_allowed`) |
| Ops: add, sub, mul, neg, relu, tanh, matmul, sum, mean | `src/ops/cpu.zig`, tape | Elementwise ops take any strided layout |
| Fused softmax cross-entropy | `src/ops/cpu.zig`, tape | Stable log-sum-exp; no probability tensor recorded |
| Clifford geometric product | `src/ops/clifford.zig`, tape | The structured-op gate: all 64 blade products against a scalar oracle |
| Linear, MSE, SGD, Adam, AdamW | `src/nn/` | |
| Quantization core | `src/quant/quant.zig` | One round-half-even function for both paths; fake-quant tape node with masked straight-through gradient; fixed-point multiplier; int8 product with transposed weights |
| Reference kernels | `src/research/` | Tensor train, latent refinement, optical readout, state-space scan with checkpointed backward (standalone, not tape ops) |

## Baseline

Apple M3 Pro, Zig 0.17.1, ReleaseFast, `zig build bench` on 2026-12-31. The engine is single-threaded; Accelerate uses its own threading and matrix hardware. Orders of magnitude, not benchmarks.

| Measurement | Result |
|---|---|
| `add`, contiguous, 2^20 elements | about 3,400 M elements/s (15x the per-element oracle) |
| `add`, transposed operand | about 625 M elements/s |
| `matmul` 256 x 256, strict scalar | 6.5 GFLOP/s |
| `matmul` 256 x 256, packed (guide 05, 8-lane tile, pack included) | 80 GFLOP/s |
| Same, 4-lane and 16-lane tiles | 59 and 55 GFLOP/s |
| `matmul` 256 x 256, Accelerate | about 1,400 GFLOP/s |
| MLP 64-256-16, batch 128, forward + backward, `strict` | 2.13 ms |
| Same, `fma_allowed` | 0.44 ms (4.8x faster) |
| Same, gradient payload | 368,648 bytes against 81,920 bytes of parameters |

The same step lowered to a program (measured the same day):

| Planned step, forward + backward | Result |
|---|---|
| `strict` | 2.09 ms |
| `fma_allowed` | 0.41 ms |
| `fma_allowed`, 4-lane team | 0.39 ms |
| Workspace (values, gradients and scratch) | 844,160 bytes |

Lowering barely changes speed at this size, because matmul dominates; what it buys is a fixed workspace and no allocation. The team helps little here because only the largest products pass the size threshold, which is a starting value and has not been tuned.

Readings: the packed kernel closes a factor of 12 of the matmul gap on one thread. The 8-lane tile wins on this machine even though NEON registers hold 4 lanes, so the default tile is chosen by measurement. Gradient payload is 4.5x the parameters because intermediate gradients live until `Grads.deinit`.

## Kernel notes: what was taken and what was changed

The "hard function" kernel notes were used as a specification, not copied. Differences worth knowing:

- **Shapes and alignment.** The notes use comptime shapes and 32-byte aligned pointers. The engine uses runtime shapes and unaligned vector loads, as guide 05 does. Comptime-shaped kernels remain an option for the embedded runtime.
- **Rounding.** The notes' `fakeQuantForward` calls `@round` (half away from zero) while describing half-to-even. `quant.roundHalfEven` is the only rounding used here.
- **Requantize.** The notes compute `1 << (shift - 1)`, which underflows at `shift = 0`. `quant.Multiplier` normalizes the multiplier so the shift is at least 31.
- **Int8 product.** The notes' `gemmI8` reads a strided column while its caller passes transposed weights. `quant.gemmI8` takes the transposed layout only.
- **Straight-through gradient.** The notes pass the gradient everywhere. The tape node zeroes it where the input was clamped, the behaviour the notes name as their PyTorch reference.
- **LayerNorm backward** in the notes contains a placeholder loop. LayerNorm is not implemented yet.

Not built from the notes: LayerNorm, conv2d (im2col/col2im), attention, Q-format fixed point, per-channel scales, the calibration loop over a dataset.

## Verification status

The plan in the research notes names four cross-checks. Where this repository stands:

| Gate | State |
|---|---|
| Operator gradients against finite differences | Done for every tape op |
| Kernel parity against an outside reference (PyTorch, tinygrad) | **Not done.** Every reference so far is in-repo: f64 loops, the scalar oracle, Accelerate for matmul |
| Data rendering / preprocessing parity | Not applicable yet: there is no data pipeline |
| Training trajectory against a reference run | Not done |
| Bit-exact quantizer against a Python reference | **Not done.** The quantizer is self-consistent and matches the documented conventions, but has not been compared byte-for-byte with one |

Until the second and fifth gates exist, "matches PyTorch" is a design intent, not a measured fact.

## Host / target split

The architecture notes propose a host trainer plus a freestanding runtime with a C ABI. Only the host side exists. Not built: the weight blob format, the `runtime/` root, cross-compilation, ONNX export. Whether to write that runtime or export ONNX to an existing MCU compiler (see [THIRD_PARTY.md](THIRD_PARTY.md)) is an open decision that depends on the target MCU.

## Still open from the audit review

Control flow in the tape (4.1), multithreaded determinism (4.3), audio publication and backpressure (4.5), shape polymorphism for prepared plans (4.12), and rerunning the audit's external probes.

## Suggested order

1. **Outside-reference parity harness**: a script that writes golden inputs and outputs from PyTorch or tinygrad, and tests that load them. It is cheap, and everything after it gets checked for free.
2. Gradient accumulation across micro-batches in a session (guide 02's accumulate mode).
3. Cache packed frozen weights in a program, and tune the team threshold by measurement.
4. Weight blob format with a fuzzed reader, then the freestanding int8 runtime for one MLP.
5. LayerNorm, conv2d, attention, each behind the parity harness.
6. Scan as a tape op (kernel and checkpointing already exist in `src/research/ssm.zig`).
