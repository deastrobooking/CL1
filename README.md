# CL1

A native Zig engine for model training and predictable inference. No Python, no package dependencies: `zig build test` is the entry point.

The design comes from the engineering guides in [docs/](docs/). Each guide carries a complete standalone Zig module. This repository keeps those modules in-tree as tested references and builds one unified engine from them.

## Quick start

Requires Zig 0.17.1. `tools/zig` finds it on `PATH` or in the VS Code Zig extension's download folder.

```sh
tools/zig build test                          # 153 tests: unified engine plus the five guide modules
tools/zig build test -Doptimize=ReleaseSafe   # same tests, optimized with safety checks
tools/zig build example                       # train a 2-8-1 MLP on XOR
tools/zig build classify                      # softmax classifier, then an int8 weight check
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

`tape.backwardTargets` returns gradients for chosen values only, `tape.seal` releases every payload no derivative needs, and `tape.reset` starts a new recording; ids from an earlier one are rejected. For micro-batches, `session.accumulate()` sums gradients and `session.apply()` steps on the sum.

The tape pins every tensor it reads and records its version. `backward` refuses to run if any of them changed, and an optimizer cannot write to a parameter that a live tape still holds. Those two rules are the fix for the audit's first finding.

## A prepared program

For repeated steps, record once and lower. The program is immutable, its workspace is planned ahead, and running it never allocates.

```zig
var w_id: cl1.ValueId = undefined;
var x_id: cl1.ValueId = undefined;
var t_id: cl1.ValueId = undefined;
var program = lowered: {
    var tape = cl1.Tape.init(gpa);
    defer tape.deinit();                      // the program does not need it
    w_id = try tape.leaf(weights, true);
    x_id = try tape.leaf(inputs, false);
    t_id = try tape.leaf(targets, false);
    const loss = try cl1.nn.layers.mse(&tape, try tape.matmul(x_id, w_id), t_id);
    break :lowered try cl1.Program.lower(gpa, &tape, .{ .loss = loss, .targets = &.{w_id} });
};
defer program.deinit();
var session = try cl1.Session.bind(gpa, &program, &.{
    .{ .id = w_id, .t = weights }, .{ .id = x_id, .t = inputs }, .{ .id = t_id, .t = targets },
});
defer session.deinit();                       // parameters are yours again
for (0..100) |_| _ = try session.train(.{ .sgd = .{ .lr = 0.1 } });
```

Parameters may be disjoint slices of one flat buffer, provided the ports are the only handles on it. While the session lives it owns every write: load the next batch with `session.input(id)` and new class labels with `session.labels(loss_id)`. Under `strict`, a program's results equal the eager tape's bit for bit.

## Layout

| Path | Contents | Status |
|---|---|---|
| [src/core/](src/core/) | Signed strided layouts, alias classifier, storage, tensor handles, saved versions | Tested |
| [src/ops/](src/ops/) | Operator schema with stable IDs; scalar CPU kernels; packed FMA matmul; softmax cross-entropy; Clifford product | Tested |
| [src/autograd/](src/autograd/) | Eager tape, logical gradients, view adjoints; the derivative rules both paths share | Tested |
| [src/compile/](src/compile/) | Lowers a tape to an immutable program; allocation-free session | Tested against the eager tape |
| [src/nn/](src/nn/) | Linear layer, MSE, SGD, Adam / AdamW | Tested |
| [src/quant/](src/quant/) | Round-half-even quantizer, fake-quant, fixed-point requantize, int8 product | Tested against in-repo references only |
| [src/guides/](src/guides/) | The five guide modules, verbatim apart from 0.17 ports | Tested; kept as references |
| [src/memory/](src/memory/) | Fixed-workspace planner and independent verifier | Tested; places every program's buffers |
| [src/research/](src/research/) | Tensor train, latent refinement, state-space scan, optical readout | Reference kernels, outside the tape |
| [bench/](bench/) | Baseline harness | Runs |
| [examples/](examples/) | XOR regression; three-class classifier with int8 check | Run |

[docs/ROADMAP.md](docs/ROADMAP.md) lists what is built, what is not, and the order of the remaining work. [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) sets the rules for bringing in outside projects.

## Guides

| Guide | Document | In-tree module | Used by the unified engine |
|---|---|---|---|
| 01 | [ZML_Tensor_Runtime.md](docs/ZML_Tensor_Runtime.md) | — | Yes: `src/core/` is its port |
| — | [Zig_Engine_Source_Audit.md](docs/Zig_Engine_Source_Audit.md) | — | Yes: drives `src/autograd/` and the roadmap |
| 02 | [Zig_Autograd_Tape.md](docs/Zig_Autograd_Tape.md) | `g02_tape.zig` | Yes: `src/autograd/`, with accumulation also in `src/compile/` |
| 03 | [Zig_Storage_Ownership.md](docs/Zig_Storage_Ownership.md) | `g03_ownership.zig` | Yes, except its ticket table: alias classifier, safe strided writes, schedule-derived lifetimes |
| 04 | [Zig_Immutable_Execution_Plans.md](docs/Zig_Immutable_Execution_Plans.md) | `g04_plans.zig` | Yes: `src/compile/`; fuses matmul + bias + relu and mul + add |
| 05 | [Zig_CPU_Kernels.md](docs/Zig_CPU_Kernels.md) | `g05_kernels.zig` | Yes: `src/ops/gemm.zig` binds its engine and worker team; sessions keep packed operands |
| 06 | [Zig_Training_Engine.md](docs/Zig_Training_Engine.md) | `g06_engine.zig` | Yes: `src/compile/` |

## Porting note

The guides validate their source on Zig 0.15.2; this tree targets 0.17.1. Guides 02, 03, 04 and 06 compile and pass unchanged. Guide 05 needed its worker team moved to `std.Io.Mutex` / `std.Io.Condition`, and the two benchmark `main` functions (guides 04 and 05) were dropped because they use the removed 0.15 timer and argument APIs. Guide 01's embedded source needs one change: `std.meta.fields(Op).len` becomes `@typeInfo(Op).@"enum".field_names.len`.
