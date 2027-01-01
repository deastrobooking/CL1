# Native temporal convolution in CL1

The first temporal layer supports offline Voice analysis and causal inference for future models. It keeps the existing Voice weights readable. The implementation is in [temporal.zig](../src/ops/temporal.zig), [Tape.conv1d](../src/autograd/tape.zig) and [Graph.conv1d](../src/music/net.zig). The [Symbiosis module](CL1_Symbiosis_Integration.md) exposes inference only. Training belongs to the [external development workflow](CL1_External_Dataset_Studio.md).

## One weight layout, two execution paths

Use contiguous f32 inputs `[batch,time,in]` and weights `[taps,in,out]`. The first weight is the oldest. The last is the current frame in a causal layer. The tape inserts singleton width dimensions through reshape views, runs the native spatial kernel and removes width. A separate broadcast add supplies the bias. The graph helper records both operations.

```zig
const y = try tape.conv1d(x, w, .{ .padding = .causal, .dilation = 4 });
const h = try tape.relu(try tape.add(y, bias));
```

Let the tap count be $K$, dilation $D$, stride $S$ and effective span $R=1+(K-1)D$. Let $P$ and $Q$ be the number of zeros before and after the sequence.

| Mode | Past $P$ | Future $Q$ | Use |
|---|---:|---:|---|
| `.valid` (default) | 0 | 0 | Complete windows only |
| `.same` | floor((R−1)/2) | R−1−P | Offline, centered for odd spans |
| `.causal` | R−1 | 0 | No future samples |

For length $T$, the output length is $1+\lfloor(T+P+Q-R)/S\rfloor$. The kernel rejects zero stride, dilation or taps and windows larger than the padded input. For `.same` and `.causal`, stride greater than one gives $\lceil T/S\rceil$ outputs.

With $j=tS+kD-P$, omit out-of-range indices. The forward and reverse rules at each valid index are

$$
y_{bto}=a_o+\sum_{k,i}x_{bji}w_{kio},\qquad
\bar x_{bji}\mathrel{+}=g_{bto}w_{kio},\qquad
\bar w_{kio}\mathrel{+}=g_{bto}x_{bji}.
$$

Bias gradients sum $g$ over batch and time. The existing [spatial kernels](../src/ops/spatial.zig) handle these sums. The bottom padding controls the number of output positions. The top padding alone determines the first input index. The symmetric fused pooling path is disabled for asymmetric padding.

## Voice compatibility

[Voice](../src/music/voice_model.zig) uses five centered three-tap residual layers with dilations 1, 2, 4, 8 and 16. At unit stride their span is $1+2(1+2+4+8+16)=63$ frames. Each tile needs 31 frame centers on each side. At a 10 ms hop that is 310 ms of future feature centers, plus feature extraction. Preserve the offline model's timing. A causal version requires its own training and evaluation.

Changing weights from `[K,1,I,O]` to `[K,I,O]` preserves their flat order, parameter count and checkpoint ID. Compare a known MIDI export before and after a graph migration. Also run a training step to catch changes in the backward path.

## Stateful inference

For a **causal, stride-one** layer, allocate once outside the callback. The stream processes one sequence in arbitrary blocks of whole frames. Pass separate input and output slices. Keep the same weights and memory alive until the stream is retired.

```zig
const Stream = cl1.temporal.Stream;
const count = try Stream.workspace(taps, inputs, dilation);
const ring = try alloc.alloc(f32, count);
defer alloc.free(ring);
var layer = try Stream.init(taps, inputs, outputs, dilation, weights, ring);
try layer.process(input_block, output_block);
```

A mirrored ring uses $2RI$ floats. Each new frame is written twice so the most recent $R$ frames are contiguous even at wraparound. A single valid-window SIMD convolution computes the next output. Bias, activation and residual addition remain explicit. Give every layer and independent voice its own ring. Call `reset` on a discontinuity, never between ordinary blocks. No allocator is used by `process` or `reset`.

A three-tap, 32-channel stack at dilations 1, 2 and 4 needs $2(3+5+9)32=1,088$ floats of ring storage per voice. It sees 14 previous frames and the current frame. History is distinct from lookahead. Measure the whole host callback, including feature extraction, scheduling and voice count, before claiming any live latency.

## Verification and remaining work

Run `tools/zig build test` and `tools/zig build test -Doptimize=ReleaseSafe`. The [compiled tests](../src/compile/tests.zig) exercise explicit input and weight adjoints, matching batch and stream output, and eager versus compiled execution with poisoned workspace. The [stream tests](../src/ops/temporal.zig) cover wraparound, reset, SIMD tails, rejected blocks and a direct independent sum.

This slice implements Conv1D, dilation, asymmetric padding, residual composition and causal state. Dedicated transposed convolution, GRU layers, a trained live model and callback benchmarks remain follow-up work. Prioritize them only where a release candidate needs them.
