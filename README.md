# CL1

A native Zig engine for model training and predictable inference. No package dependencies, and no Python at build or test time: `zig build test` is the entry point.

The design comes from the engineering guides in [docs/](docs/). Each guide carries a complete standalone Zig module. This repository keeps those modules in-tree as tested references and builds one unified engine from them.

[Symbiosis integration](docs/CL1_Symbiosis_Integration.md) · [Temporal neural networks](docs/CL1_Native_Temporal_Neural_Networks.md) · [External Dataset Studio](docs/CL1_External_Dataset_Studio.md)

[CL1 and Symbiosis design notes](docs/symbiosis/README.md) include a playable automation example, an analog filter calibration experiment, contextual help cases and a Protein Lab example.

## Quick start

Requires Zig 0.17.1. `tools/zig` finds it on `PATH` or in the VS Code Zig extension's download folder.

```sh
tools/zig build test                          # the engine, the guide modules, the int8 runtime and the applications
tools/zig build test -Doptimize=ReleaseSafe   # same tests, optimized with safety checks
tools/zig build example                       # train a 2-8-1 MLP on XOR
tools/zig build classify                      # softmax classifier, then int8 export and integer-only inference
tools/zig build runtime                       # the int8 runtime as a static library for a bare-metal Cortex-M4
tools/zig build mnist                         # train and test on MNIST (needs the data, see below)
tools/zig build cifar                         # residual network on CIFAR-10 (needs the data, see below)
tools/zig build audio -- midi in.wav out.mid  # a solo bass or lead to MIDI; no trained model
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

## Training state and checkpoints

`cl1.Optimizer` adds parameter groups, warmup and decay schedules, momentum, Adam and AdamW, global norm clipping and sample-weighted accumulation. A step is all or nothing, and a checkpoint resumes training bit for bit.

```zig
var opt = try cl1.Optimizer.init(gpa, .{
    .schema = 1,                              // names the model
    .algorithm = .adamw,
    .schedule = .{ .curve = .cosine, .peak = 0.003, .floor = 0.0002, .warm = 100, .span = 3339 },
    .groups = &.{ .{ .key = 101, .len = w_len, .decay = 0.01 }, .{ .key = 102, .len = b_len } },
    .clip = 5,
}, seed);
defer opt.deinit();

const r = try session.run();
try opt.add(&.{ try r.grad(w_id), try r.grad(b_id) }, batch_len, opt.rng);
_ = try session.step(&opt, &.{ w_id, b_id });      // parameters, in group order
try session.save(&opt, &.{ w_id, b_id }, io, dir, "state.bin");
```

`session.forward()` runs only the forward half of a training program, for validation. A class target of `cl1.cpu.ignore_label` removes that row from the cross-entropy, for the padding of a short batch. `session.accumulate()` / `apply()` remain as the simple route with `nn.optim`.

## Sequence operations

`tape.softmax` and `tape.layerNorm` work over the last axis, and `tape.scan(a, b, h0)` records the recurrence `h[t] = a[t] * h[t-1] + b[t]` as one node. `cl1.nn.layers.LayerNorm` adds the learned scale and shift, and `cl1.nn.layers.attention(&tape, q, k, v)` is scaled dot-product attention for one sequence. All of them lower to programs like every other operation.

`cl1.data.sampler.Sampler` gives batches as a pure function of `(seed, step)`: a run resumes by asking for the step it stopped at.

## Deployment: int8 blob and runtime

```zig
var range = cl1.quant.Calibrator{};
range.add(activations);                        // once per calibration batch
const blob = try cl1.exporter.mlp(gpa, input_params, &.{
    .{ .w = w1, .b = b1, .relu = true, .out = try hidden_range.affine() },
    .{ .w = w2, .b = b2, .out = try output_range.affine() },
});
const model = try cl1.runtime.Model.parse(blob);   // checks every field
const codes = try model.run(input_codes, &scratch);  // integers only, no allocation
```

[src/runtime/infer.zig](src/runtime/infer.zig) imports nothing from the engine and documents the blob format. `tools/zig build runtime` cross-compiles it with a C interface (`cl1_run`, `cl1_scratch_len`) to `zig-out/lib/libcl1rt.a`; the test step builds that target too. It has been compiled for the Cortex-M4 but not run on one. Only stacks of linear layers with optional ReLU can be exported.

## Outside reference

[src/golden.zig](src/golden.zig) compares the engine with outputs computed by NumPy: matrix product, softmax cross-entropy and its gradient, softmax, layer norm and its gradient, convolution, three AdamW steps, a 60-step training trajectory, IDX loading, and (exactly) the quantizer and the int8 product with fixed-point rescale. The reference file is committed; `python3 tools/golden.py` regenerates it and needs only NumPy. PyTorch has not been used as a reference.

## MNIST

`tools/zig build mnist -- [directory] [--cnn] [--strict | --fma]` is the application of guides 08 and 09: a 784-64-10 network, or with `--cnn` a convolutional one (5x5 convolution to 8 channels, 2x2 max pooling, ReLU, linear classifier). Both use a 55000/5000 split, the best validation checkpoint kept and restored, and the test set read only after that choice. The data is not in the repository. Unpack the four IDX files into `data/mnist/` (ignored by git); the guide lists where to get them and their checksums. The checkpoint (`mnist-best.bin` or `cnn-best.bin`) is written beside them.

A prepared program fuses the convolution, channel bias, max pooling and ReLU of the CNN into one kernel (guide 10). Its results are bit for bit those of the separate operations.

| | dense | convolutional |
|---|---|---|
| Parameters | 50,890 | 15,898 |
| Test errors out of 10,000 | 283 | 158 |

## CIFAR-10

`tools/zig build cifar -- [directory] [--epochs N] [--blocks N] [--width N]` trains a residual network of depth 6n+2 with batch norm, global average pooling, He initialization, SGD with warmup and cosine decay, and random shifts and mirroring. It splits the training set 45000/5000, restores the best validation epoch and then reads the test set. Unpack the binary version of CIFAR-10 into `data/cifar/` (ignored by git). There is no engineering guide for this step; the design is this repository's own.

On an Apple M3 Pro with 8 threads, `--epochs 20` with the default ResNet-8 (78,042 parameters) scored **84.71%** on the 10,000 test images (8,471 correct, cross-entropy 0.4516). Validation accuracy was still 84.00% and the last epoch was the one selected, so the run is not converged. Epochs took 80 to 125 s on a machine that was also compiling and testing.

## Audio and MIDI

The first stage of [the music model plan](docs/CL1_Music_Model_Plan.md), with no trained model in it:

- `tools/zig build audio -- midi in.wav out.mid [--bpm N] [--left | --right]` turns one pitched source into notes and pitch bends, using normalized autocorrelation.
- `tools/zig build audio -- oracle session-directory [output-directory]` reads `session.json` and its stem exports, checks them against the premaster, and scores passthrough, half gain and the oracle mask that a drum separator is to be measured against.

Both have only been run on synthesized audio. The note thresholds are untuned, and a slide comes out as several notes. Neither command replaces an existing file.

## Music model prototypes

[Repeat R1 and Memory R2](docs/CL1_Repeat.md) capture recent audio and repeat frequency bands on beat grids. Build the offline R2 editor with `python3 tools/memory_preview.py`.

[S5 Morph prototype](docs/CL1_Synth_S5.md) adds eight modulation routes, stereo unison, nonlinear filtering, modeled strings and resonators, scene exploration and a native Symbiosis rack instrument. It reuses the frozen S4 checkpoint.

[S4.3 Morph](docs/CL1_Synth_S43.md) adds a second neural oscillator, hard sync, PWM, wavefolding, fractional FM, an amp envelope and stereo effects.

[S4.2 Morph](docs/CL1_Synth_S42.md) adds independent note motion, touch gestures and a six-voice lower-zone MPE preview.

[S4.1 Motion Designer](docs/CL1_Synth_S41.md) adds drawable tempo-synced routes, a harmonic FM operator and resonance.

[S4 Morph](docs/CL1_Synth_S4.md) moves through virtual analog, wavetable and harmonic FM with a playable offline preview and native Zig voices.

[S3 instrument modeling](docs/CL1_Synth_S3.md) fits a small playback model from externally prepared mono WAV notes.

[S2 neural synth](docs/CL1_Synth_S2.md) adds a separately trained causal controller and a local playback API for 48 kHz hosts.

`tools/zig build music -- all data/music` trains and scores all five models of the plan: Pitch and Voice (audio to MIDI), Drums and Kick (stem separation) and a neural synth controller. On synthesized fixtures only; see [docs/CL1_Music_Prototype.md](docs/CL1_Music_Prototype.md) for commands, results and what is not built.

## Layout

| Path | Contents | Status |
|---|---|---|
| [src/core/](src/core/) | Signed strided layouts, alias classifier, storage, tensor handles, saved versions | Tested |
| [src/ops/](src/ops/) | Operator schema with stable IDs; scalar CPU kernels; packed FMA matmul; softmax cross-entropy; softmax, layer norm and scan over the last axis; 2-D convolution and pooling; batch norm; Clifford product | Tested |
| [src/autograd/](src/autograd/) | Eager tape, logical gradients, view adjoints; the derivative rules both paths share | Tested |
| [src/compile/](src/compile/) | Lowers a tape to an immutable program; allocation-free session | Tested against the eager tape |
| [src/nn/](src/nn/) | Linear and LayerNorm layers, attention, MSE, simple SGD and Adam / AdamW | Tested |
| [src/train/](src/train/) | Parameter groups, schedules, clipping, accumulation, checkpoints | Tested byte for byte against guide 07 |
| [src/data/](src/data/) | Checked IDX (MNIST) and CIFAR-10 readers, augmentation; seekable batch sampler | Tested |
| [src/audio/](src/audio/) | WAV files, sample clock, MIDI writer, resampler, correlation pitch tracker, note rules, STFT, stem manifest and oracle mask | Tested on synthesized audio |
| [src/music/](src/music/) | The five music models: training, decoding, metrics, synthesized fixtures, label loaders | Tested on synthesized audio |
| [src/quant/](src/quant/) | Round-half-even quantizer, fake-quant, per-channel scales, calibrator, fixed-point rescale, int8 product, Q-format fixed point, int8 blob exporter | Tested; quantizer and int8 product equal NumPy exactly |
| [src/runtime/](src/runtime/) | Integer-only MLP inference from a checked blob, C interface, bare-metal build | Tested on the host, with damaged blobs; cross-compiled, not run on hardware |
| [src/golden.zig](src/golden.zig) | Engine against NumPy reference outputs | Tested |
| [src/guides/](src/guides/) | Six guide modules, verbatim apart from 0.17 ports | Tested; kept as references |
| [src/memory/](src/memory/) | Fixed-workspace planner and independent verifier | Tested; places every program's buffers |
| [src/research/](src/research/) | Tensor train, latent refinement, checkpointed state-space scan, optical readout | Reference kernels, outside the tape |
| [bench/](bench/) | Baseline harness | Runs |
| [examples/](examples/) | XOR regression; three-class classifier with int8 export and runtime; MNIST; CIFAR-10; the audio tool | Run |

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
| 07 | [Zig_Optimizers_and_Training_State.md](docs/Zig_Optimizers_and_Training_State.md) | `g07_optim.zig` | Yes: `src/train/`, same checkpoint format |
| 08 | [Zig_MNIST_Training.md](docs/Zig_MNIST_Training.md) | — | Yes: `examples/train_mnist.zig` and `src/data/`, rebuilt on the unified engine; it reproduces the guide's reported losses and accuracies |
| 09 | [Zig_MNIST_CNN.md](docs/Zig_MNIST_CNN.md) | — | Yes: `src/ops/spatial.zig`, `conv2d` / `pool2d` in the tape and programs, `--cnn` in the MNIST application; same confusion matrix as the guide |
| 10 | [Zig_High_Performance_CNN_Kernels.md](docs/Zig_High_Performance_CNN_Kernels.md) | — | Partly: the 2x4 tiled, fused block with byte winners and one-image backward. Not the im2col variants or two-bit winners |

## Porting note

The guides validate their source on Zig 0.15.2; this tree targets 0.17.1. Guides 02, 03, 04 and 06 compile and pass unchanged. Guide 07 needed `save` and `load` moved to the `std.Io` file API. Guide 05 needed its worker team moved to `std.Io.Mutex` / `std.Io.Condition`, and the two benchmark `main` functions (guides 04 and 05) were dropped because they use the removed 0.15 timer and argument APIs. Guide 01's embedded source needs one change: `std.meta.fields(Op).len` becomes `@typeInfo(Op).@"enum".field_names.len`.
