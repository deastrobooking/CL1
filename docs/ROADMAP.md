# Roadmap

Status of the build sequence from [Zig_Engine_Source_Audit.md](Zig_Engine_Source_Audit.md) section 9, with the changes its review recommended. "Built" means implemented in `src/` with tests that pass in Debug and ReleaseSafe on Zig 0.17.1, macOS arm64.

## Where the two documents meet

The runtime mechanics are representation-agnostic. Structured operations (Clifford, tensor train, scan) reuse the same layout, lifetime, gradient and workspace contracts as dense ones; they add a signature family, not a second runtime. The Clifford product is the first proof: it is a registered op with its own family and differentiates through the same tape as `matmul`.

## Increments

| # | Increment | State | Where | Remaining |
|---|---|---|---|---|
| 0 | Baseline harness | Built | `bench/baseline.zig` | Allocation counts; record construction and teardown timed separately |
| 1 | Layout and view maps | Built | `src/core/layout.zig` | Generated random view chains |
| 2 | Recorded operands, logical cotangents | Built, as part of the tape | `src/autograd/tape.zig` | — |
| 2.5 | Save masks | Partly | `ops/schema.zig` declares them; `add`/`sub` pullbacks read no payload (tested by poisoning) | The tape still pins every value until `deinit`. Releasing unneeded payloads early is not done |
| 3 | Tape with value IDs and fan-in | Built | `src/autograd/tape.zig` | Partial gradient targets (today: everything reachable from a trainable leaf) |
| 4 | Schema and CPU kernels | Partly | `src/ops/` | Separate implementation table; SIMD; axis reductions (`sum` is all-elements only); batched matmul |
| 4.5 | Scan / loop primitive | Kernel only | `src/research/ssm.zig` | Affine scan with checkpointed reverse pass is tested standalone. Not a tape op; no general `while`; no early exit |
| — | Structured-op gate | Passed | `src/ops/clifford.zig`, tape test | Rotor and equivariance tests; broadcast over leading axes |
| 5 | Graph lowering, effects, schedule | Not started | — | All of it |
| 6 | Workspace planner | Built standalone | `src/memory/plan.zig` | Not connected to execution: nothing derives lifetimes from a graph yet. In-place alias proofs |
| 7 | Prepared runner, audio thread | Not started | — | All of it, including the publication and backpressure policy |
| 8 | Compiled backend adapter | Not started | — | All of it |

Not started and not in the audit's sequence: datasets and batching, checkpoint save/load, dtypes other than `f32`, multithreading, fusion.

## Baseline (increment 0)

Apple M3 Pro, Zig 0.17.1, ReleaseFast, one run of `zig build bench` on 2026-12-31. The engine is single-threaded; Accelerate uses its own threading. Treat these as orders of magnitude, not benchmarks.

| Measurement | Result |
|---|---|
| `add`, contiguous, 2^20 elements | 3,460 M elements/s (15x the per-element oracle) |
| `add`, row bias / scalar / stride-2 | 3,250–3,380 M elements/s |
| `add`, reversed | 2,780 M elements/s |
| `add`, transposed operand | 625 M elements/s (3x the oracle) |
| `matmul` 256 x 256, scalar | 6.4 GFLOP/s |
| `matmul` 256 x 256, Accelerate | 1,340 GFLOP/s (211x) |
| `matmul` 512 x 512, Accelerate vs scalar | 223x |
| MLP 64-256-16, batch 128: forward | 1.07 ms |
| Same, forward + backward | 2.10 ms |
| Same, gradient payload | 368,648 bytes against 81,920 bytes of parameters |

What this says about priorities:

- Elementwise ops are already near memory bandwidth on non-transposed layouts. SIMD work there buys little. The transposed case is the one worth a packing or tiling decision.
- Matrix product is the performance debt: two orders of magnitude behind the platform BLAS. An optional BLAS kernel behind the implementation table closes most of it for less work than hand-written SIMD.
- The gradient payload is 4.5x the parameters because intermediate gradients live until `Grads.deinit`. Freeing each one after its last pullback is a small change with a measurable effect.

## Review items

How each gap in the review of the audit was handled.

| Item | Handling |
|---|---|
| Bridge to "beyond dense tensors" | Stated above. The audit's own section 1 is unchanged; the suggested sentence can be added there |
| Structured-op spike before fusion | Done. All 64 blade products and both derivatives against a scalar oracle, plus finite differences through the tape |
| 4.1 Control flow | Open. Scan kernel, checkpoint stride and chunk-invariance tests exist; schema fields and lowering do not |
| 4.2 Numerical policy, dtype promotion | `NumericPolicy` and `promote` defined in `ops/schema.zig`, default `strict`. No plan key exists yet to carry them |
| 4.3 Multithreaded determinism | Open. Single-threaded today; `sum` accumulates in `f64` in logical order |
| 4.4 Lower bound not constructive | Done. Adversarial alignment test; `WorkspaceTooSmall` at planning time |
| 4.5 Audio backpressure | Open (increment 7) |
| 4.6 View-parent mutation, double save | Done in `core/tensor.zig` tests |
| 4.7 ID widths | `OpId` and `ValueId` are 32-bit; extension range starts at `0x8000_0000` |
| 4.8 Version counter | 64-bit, bumped only through `Storage.bump` |
| 4.9 Zigrad LGPL | Clean-room statement in [THIRD_PARTY.md](THIRD_PARTY.md) |
| 4.10 Performance baseline | Done, above |
| 4.11 Experiment vs production | `backward` allocates per call. It does not meet the audio-thread requirement; that is increment 7 |
| 4.12 Shape polymorphism | Open. The eager tape handles any shape per step; there are no prepared plans to specialize |
| Strided upstream cotangent | Covered by the permute / stepped-slice / broadcast gradient test |
| Output aliasing in the record | Tape outputs are always freshly allocated; views are separate recorded values |
| External probes (GGML, Tinygrad, ZGML) | Open. Not rerun on this machine |

## Suggested order from here

1. Free intermediate gradients after their last use, and release unneeded saved payloads (finishes 2.5).
2. Axis reductions, softmax and cross-entropy, then a classification example on real data. This is the shortest path to a useful training suite.
3. Checkpoint save/load and a dataset/batch iterator.
4. Optional BLAS `matmul` behind an implementation table (finishes the split in increment 4).
5. Scan as a tape op using the existing checkpointed kernel (4.5).
6. Graph capture and lowering, then connect the planner (5 and 6).
7. Prepared runner and the audio contract (7).
