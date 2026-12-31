# CL1

A native Zig engine for model training and predictable inference. No Python, no package dependencies: `zig build test` is the entry point.

The design comes from two documents in [docs/](docs/): the [runtime guide](docs/ZML_Tensor_Runtime.md) (layouts, views, ownership) and the [source audit](docs/Zig_Engine_Source_Audit.md) (what to take from ZGML, Zigrad, ZML, GGML and Tinygrad). This repository turns their prototype into a tested source tree and carries it far enough to train a model.

## Quick start

Requires Zig 0.17.1. `tools/zig` finds it on `PATH` or in the VS Code Zig extension's download folder.

```sh
tools/zig build test                          # 59 tests, Debug
tools/zig build test -Doptimize=ReleaseSafe   # same tests, optimized with safety checks
tools/zig build example                       # train a 2-8-1 MLP on XOR
tools/zig build bench                         # baseline performance numbers
```

## A training step

```zig
const cl1 = @import("cl1");

var grads = step: {
    var tape = cl1.Tape.init(gpa);
    defer tape.deinit();                      // unpins the parameters
    const w = try tape.leaf(weights, true);   // trainable
    const x = try tape.leaf(inputs, false);
    const loss = try cl1.nn.layers.mse(&tape, try tape.matmul(x, w), try tape.leaf(targets, false));
    break :step try tape.backward(gpa, loss);
};
defer grads.deinit();
try (cl1.nn.optim.Sgd{ .lr = 0.1 }).step(weights, grads.get(w).?);
```

The tape pins every tensor it reads and records its version. `backward` refuses to run if any of them changed, and an optimizer cannot write to a parameter that a live tape still holds. Those two rules are the fix for the audit's first finding.

## Layout

| Path | Contents | Status |
|---|---|---|
| [src/core/](src/core/) | Signed strided layouts, storage, tensor handles, saved versions | Tested |
| [src/ops/](src/ops/) | Operator schema with stable IDs; scalar CPU kernels; Clifford product | Tested |
| [src/autograd/](src/autograd/) | Eager tape, logical gradients, view adjoints | Tested |
| [src/nn/](src/nn/) | Linear layer, MSE, SGD, Adam | Tested |
| [src/memory/](src/memory/) | Fixed-workspace planner and independent verifier | Tested, not yet wired to execution |
| [src/research/](src/research/) | Tensor train, latent refinement, state-space scan, optical readout | Reference kernels, outside the tape |
| [bench/](bench/) | Baseline harness | Runs |
| [examples/](examples/) | XOR training loop | Runs |

[docs/ROADMAP.md](docs/ROADMAP.md) lists what is built, what is not, and the order of the remaining work. [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) sets the rules for bringing in outside projects.

## Porting note

The documents validate their embedded source on Zig 0.15.2. This tree targets 0.17.1. The embedded source needs one change to compile there: `std.meta.fields(Op).len` becomes `@typeInfo(Op).@"enum".field_names.len`. With that change the documented 16 tests pass on 0.17.1 (macOS arm64).
