# High-performance CNN kernels in native Zig

**An experimental follow-up to Zig_MNIST_CNN.md** · Zig 0.15.2 · single-threaded CPU · f32 · NHWC

Our previous CNN learns 15,898 parameters, yet its execution plan reserves 10,444,800 bytes of workspace. One reason is visible in a single pooling window. Eight channels times four candidate pixels give 32 f32 values. After max pooling, the classifier sees just eight values. For backward we need to know which candidates won. Keeping all 32 preactivations until backward is expensive.

This chapter changes the implementation while holding the network fixed. It compares four ways to compute **the same raw convolution**, then compares three ways to **train the complete CNN**. The distinction matters. A kernel that wins a standalone product benchmark can lose once its output has to be written, reread, transformed and saved for backward.

For this network, use a 2×4 spatial tile, eight output channels per vector, fused bias/ReLU/max pooling and a one-image backward tile. Byte winners gave the best median training time. Two-bit winners used the least workspace. The final Zig listing also includes the original CNN path and both im2col variants so the experiment can be repeated.

## Contents

1. [Build and run](#1-build-and-run)
2. [The baseline and the cost model](#2-the-baseline-and-the-cost-model)
3. [Direct convolution with spatial tiles](#3-direct-convolution-with-spatial-tiles)
4. [Full and panel im2col](#4-full-and-panel-im2col)
5. [Fuse convolution, bias, ReLU and pooling](#5-fuse-convolution-bias-relu-and-pooling)
6. [Compress pooling indices](#6-compress-pooling-indices)
7. [Compute the backward pass in bounded space](#7-compute-the-backward-pass-in-bounded-space)
8. [Bind the compiled classifier](#8-bind-the-compiled-classifier)
9. [Benchmarks and interpretation](#9-benchmarks-and-interpretation)
10. [Correctness tests and next experiments](#10-correctness-tests-and-next-experiments)
11. [Complete Zig program](#11-complete-zig-program)

## 1. Build and run

Save this Markdown file in a fresh directory. The single Zig block contains the original tensor runtime, compiler, GEMM, optimizer, IDX loader and CNN together with the new kernels and benchmarks. No other chapter or third-party numerical library is required. The commands below target Bash on Linux. The raised stack allowance accommodates the reference optimizer's fixed staging arrays and checkpoint codec.

```sh
set -eu
ulimit -s 65536
zig version
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_High_Performance_CNN_Kernels.md > main.zig
zig fmt --check main.zig
zig test main.zig
zig test main.zig -O ReleaseSafe
zig build-exe main.zig -O ReleaseFast -mcpu=native -femit-bin=convbench
```

The tests use synthetic fixtures. To run the benchmarks, put the uncompressed MNIST IDX files from the previous chapter in the working directory. Alternatively use the following commands in an empty data directory and invoke the binary by its path. The hashes correspond to the compressed archives used for this experiment.

```sh
base=https://storage.googleapis.com/cvdf-datasets/mnist
for name in train-images-idx3-ubyte train-labels-idx1-ubyte \
            t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
do
    curl -fSL --retry 3 "$base/$name.gz" -o "$name.gz"
done
sha256sum -c <<'SUMS'
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609  train-images-idx3-ubyte.gz
3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c  train-labels-idx1-ubyte.gz
8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6  t10k-images-idx3-ubyte.gz
f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6  t10k-labels-idx1-ubyte.gz
SUMS
for name in train-images-idx3-ubyte train-labels-idx1-ubyte \
            t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
do
    gzip -dc "$name.gz" > "$name"
done
```

### Four commands

| Argument | Work performed | Result |
|---|---|---|
| `bench` | Raw convolution of the first 128 training images, four algorithms | Median nanoseconds per batch and logical GFLOP/s |
| `baseline` | Earlier CNN with separate convolution, channel bias and pool | `hp-baseline.bin` |
| `byte` | Fused spatial layer with one u8 winner per pooled scalar | `hp-byte.bin` |
| `fast` | Same fused spatial layer with two bit planes | `hp-fast.bin` |

```sh
./convbench bench
./convbench baseline 2>baseline.log
./convbench byte 2>byte.log
./convbench fast 2>fast.log
grep -E 'plan floats|fit ns|selected=' baseline.log byte.log fast.log
cmp hp-baseline.bin hp-byte.bin
cmp hp-baseline.bin hp-fast.bin
```

The program writes diagnostics to stderr. Each training command starts from the same initialization and replaces its own best checkpoint. Preserve existing files if they matter. The `cmp` checks are intentionally strict for a fixed build and host. Reassociation, a new compiler, a different CPU target or parallel reductions may produce numerical differences even when a port is otherwise correct.

## 2. The baseline and the cost model

### Preserve the mathematical contract

The previous guide's source was extracted directly from the attached Markdown. Its CNN path is the baseline here. The network has one spatial block and one dense classifier. A batch has 128 physical rows, including zero-filled inactive rows in the final partial batch.

| Object | Layout | f32 scalars | Bytes |
|---|---|---:|---:|
| Input \(X\) | [128,28,28,1] | 100,352 | 401,408 |
| Filters \(W\) | [5,5,1,8] | 200 | 800 |
| Channel bias \(b\) | [8] | 8 | 32 |
| Raw convolution \(A\) | [128,28,28,8] | 802,816 | 3,211,264 |
| Biased map \(U\) | [128,28,28,8] | 802,816 | 3,211,264 |
| Pooled features \(P\) | [128,14,14,8] | 200,704 | 802,816 |
| Classifier \(F\) | [1568,10] | 15,680 | 62,720 |
| Classifier bias \(c\) | [10] | 10 | 40 |

For a zero-extended input \(\tilde X\), the operation is cross-correlation with two pixels of padding on every side.

\[
\begin{aligned}
A_{nijf}&=\sum_{r=0}^4\sum_{s=0}^4
  \tilde X_{n,i+r-2,j+s-2,0}\,W_{rs0f},\\
U_{nijf}&=A_{nijf}+b_f,\\
P_{nuvf}&=\max\left(0,\max_{a,b'\in\{0,1\}}U_{n,2u+a,2v+b',f}\right),\\
Z&=\operatorname{flatten}(P)F+\mathbf1c^\top .
\end{aligned}
\]

The pooled features flatten in spatial-major order with channel fastest. Location \((u,v,f)\) maps to column \((14u+v)8+f\). Changing that order would also require permuting the classifier and its optimizer state. The new kernels keep it unchanged.

### How much work is compulsory?

For output volume \(N H_o W_o C_o\) and reduction length \(K=K_hK_w C_i\), count a multiply-add as two operations. A forward product uses

\[
\mathcal F=2NH_oW_o C_oK
=2\cdot128\cdot28^2\cdot8\cdot25=40{,}140{,}800\ \mathrm{FLOP}.
\]

This includes taps that multiply padded zeros. For the raw kernel, an optimistic one-read, one-write byte count is \(401408+800+3211264=3613472\). It gives about 11.11 FLOP per byte. This is a model of payload traffic at a chosen memory boundary. Cache residency, write allocation, prefetch, padding copies and repeated loads change real traffic.

A useful performance bound at a particular cache or memory level is

\[
P_{\rm attainable}\le \min(P_{\rm compute},\,B_{\rm level}\,I_{\rm level}),
\qquad I_{\rm level}=\mathcal F/Q_{\rm level}.
\]

Use bandwidth and byte counts for the same level. The timings below do not include hardware counters, so they cannot establish which level limits execution. The byte model helps choose the next measurement.

### Separate the cost of the feature maps

The baseline writes \(A\), reads \(A\) in the bias instruction, writes \(U\), then reads \(U\) in the pooling instruction. These four full-map transfers amount to **12,845,056 logical bytes per batch** before counting the pooled output. The fused path carries these values in a tile and stores \(P\) plus the training switches. These logical transfers need not all have reached DRAM in the baseline. Nor should they be added directly to the peak workspace. Traffic counts repeated accesses and workspace counts simultaneously reserved addresses.

## 3. Direct convolution with spatial tiles

### Why eight positions?

The existing kernel already vectorizes over filters. At one spatial position, it broadcasts one f32 pixel, loads eight filter weights, and updates one eight-lane accumulator for each of 25 taps. All 25 FMAs form a dependency chain through that accumulator.

The new `block` function maintains eight independent vector accumulators. Each tap loads one vector of weights, then uses that vector at two rows by four columns. The compiler can interleave the eight accumulation chains. Each individual output still sees the 25 taps in the original row-major order.

Let \(T_h,T_w\) be tile dimensions, \(S_h,S_w\) strides, and \(D_h,D_w\) dilations. The input rectangle bounding the tile has dimensions

\[
I_h=(T_h-1)S_h+(K_h-1)D_h+1,\qquad
I_w=(T_w-1)S_w+(K_w-1)D_w+1.
\]

For \(2\times4\) outputs, a \(5\times5\) kernel and unit stride and dilation, that is \(6\times8=48\) input positions. The eight separate patches contain 200 scalar references. Their overlap gives a potential average reuse factor of \(200/48\approx4.17\). The code still issues broadcast expressions per tap and position. The smaller footprint improves opportunities for reuse without guaranteeing exactly 48 machine loads.

| Tile | Unique input rectangle | Vector accumulators | Whole 2×2 pools | Issue |
|---|---:|---:|---:|---|
| 1×1 | 5×5 | 1 | 0 | Single dependency chain |
| 2×2 | 6×6 | 4 | 1 | Simple fused unit |
| **2×4** | **6×8** | **8** | **2** | Divides both output axes |
| 4×4 | 8×8 | 16 | 4 | More register pressure |
| 2×8 | 6×12 | 16 | 4 | Width 28 needs a remainder |

These alternatives describe design choices. The benchmark implements the original 1×1 loop and the 2×4 specialization. It does not claim that every CPU prefers the same tile.

### Indexing the register block

The input tile is a 32×32 array with the 28×28 image copied into its interior starting at \((2,2)\). For block row \(i\) and block column \(j\), its padded base is \(64i+4j\). A linear tap \(t=5r+s\) and accumulator \(q=4a+b\) select

\[
\operatorname{index}=64i+4j+32\lfloor t/5\rfloor+(t\bmod5)
+32\lfloor q/4\rfloor+(q\bmod4).
\]

There are 14 block rows and seven block columns per image. The final block starts at \((26,24)\) in padded coordinates. Its farthest sampled point is \((31,31)\). This proof is the reason there is no fringe loop in the specialized code. A 27×27 map, different stride or another channel count needs a new specialization or a checked fallback.

For each block the arithmetic is \(25\cdot8\cdot8=1600\) scalar FMAs. A tile has eight 32-byte vector accumulators, one current weight vector, and transient broadcasts. The logical accumulator footprint is 256 bytes. Whether these remain entirely in registers depends on code generation. Inspect the optimized assembly before increasing the tile.

## 4. Full and panel im2col

### The equivalent matrix product

Define a patch row \(m=(28n+i)28+j\) and a reduction column \(k=5r+s\). Then

\[
A_{\rm col}[m,k]=\tilde X[n,i+r-2,j+s-2,0],\qquad
B[k,f]=W[r,s,0,f].
\]

The matrix shapes are \([100352,25]\,[25,8]\to[100352,8]\). The output rows already have the wanted NHWC order. `skinny` handles the unusually narrow right-hand side with eight spatial rows and eight channels at a time. It shares the same reduction order and f32 FMA primitive as direct convolution. No external BLAS library participates.

### Full im2col

The complete patch matrix has 2,508,800 f32 elements or **10,035,200 bytes**. Each expanded element is written by the extractor and consumed by the matrix product. That adds about 20.07 MB of logical store-plus-read traffic per physical batch. A simple payload model adds those transfers to the raw input, weight and output traffic, giving about 1.69 FLOP per byte. This estimate describes the materialized interface. The actual amount crossing a particular cache boundary depends on the machine.

The extraction loop copies five contiguous groups of five f32 values for each padded patch. The full path finishes constructing all rows before multiplying. The benchmark includes the extraction cost. Timing the matrix product alone would answer a different question.

### Panel im2col

The panel variant expands four output scanlines at a time. Four times 28 gives 112 matrix rows, an exact multiple of the eight-row microkernel. Seven panels cover one image.

| Live panel item | Bytes |
|---|---:|
| Expanded [112,25] input | 11,200 |
| Eight filters [25,8] | 800 |
| Output [112,8] | 3,584 |
| Padded image [32,32] | 4,096 |
| **Nominal total** | **19,680** |

The next panel overwrites the same 11,200-byte scratch area after its product completes. Peak patch storage is 896 times smaller than full im2col. The logical number of patches produced stays the same. A shorter producer-consumer distance can keep those accesses in a closer cache.

The common benchmark harness reserves the largest scratch buffer once for all variants. `panel` touches only its prefix. The 11,200-byte figure is the required panel span, not a measured process allocation. In a shipping dispatcher, reserve only the selected implementation's span.

### What would im2col backward require?

For \(Y=E(X)B\), where \(E\) extracts patches,

\[
\bar B=E(X)^\top\bar Y,\qquad
\bar X=E^*(\bar Y B^\top).
\]

The adjoint \(E^*\) adds every overlapping patch contribution into its source pixel. For weight training, a panel version can accumulate \(A_p^\top\bar Y_p\) across panels. Saving the entire unfolded batch would extend its lifetime into backward. Recomputing panels trades extra extraction for a smaller checkpoint of activations. This chapter benchmarks both im2col variants on the forward product only. The trained optimized models use direct spatial kernels for forward and backward.


## 5. Fuse convolution, bias, ReLU and pooling

### Which computations can share a tile?

In the recorded CNN, the raw convolution feeds only the channel bias. The biased map feeds only ReLU/max pooling and its reverse rule. We can replace those consumers with a fused operation if it supplies everything required for the remaining forward and reverse work. If another branch needed the preactivation, this substitution would require an additional output or recomputation.

Each 2×4 block contains two complete pooling windows. For local pool index \(u\in\{0,1\}\) and candidate \(t\in\{0,1,2,3\}\), the accumulator index is

\[
q=4\lfloor t/2\rfloor+2u+(t\bmod2).
\]

The left pool reads accumulators 0, 1, 4, 5. The right pool reads 2, 3, 6, 7. Each accumulator has eight independent channels. Begin each lane with best value 0 and winner ID 0. For every candidate in the order above, compute the rounded biased score and replace the best value and ID **only on a strict increase**.

| Four biased scores in scan order | Output | ID | Reverse behavior |
|---|---:|---:|---|
| [2, 5, 4, 3] | 5 | 1 | Send gradient to top right |
| [5, 5, 2, 1] | 5 | 0 | First tied maximum wins |
| [−3, −1, −2, −8] | 0 | 0 | ReLU blocks all gradients |
| [−1, 0, 0, −2] | 0 | 0 | Derivative at zero is defined as zero |
| [1, 4, 5, 9] | 9 | 3 | Send gradient to bottom right |

### Preserve rounding where it affects a branch

In real arithmetic \(\max_t(a_t+b)=\max_t a_t+b\) for a shared scalar bias. In floating point, two distinct raw values can become equal after rounding the biased sums. Suppose the first two f32 raw values are 0 and 1 and the bias is \(2^{24}\). Under round-to-nearest-even, both biased scores round to \(2^{24}\). Comparing before bias would pick the second. Comparing afterwards selects the first, matching the original rule.

The fused code finishes each convolution with identical tap order, then adds the bias to each candidate, then compares. Initializing the convolution accumulator with the bias would introduce a different rounding history. A tied forward value can conceal an incorrect reverse route, so the proof of parity must include gradients.

The optimized path assumes finite intermediates, dense single-channel inputs and the fixed nonoverlapping window geometry. It does not define a general NaN propagation policy. A production debug mode should check raw activations for finiteness before comparisons, because a NaN can fail a greater-than comparison and disappear from the pooled value.

### Training and evaluation specialize differently

`direct(true, mode, true, ...)` stores winners during training. `direct(true, mode, false, ...)` emits only pooled features during evaluation. The booleans are compile-time parameters. The winner-update and storage branches can disappear from inference. Both versions still use the same pooled feature array, classifier and sample mask. The benchmark allocates the training buffers once, so the evaluation timing measures skipped work, not a separate lower-memory inference deployment.

## 6. Compress pooling indices

### Why two bits suffice here

A 2×2 max-pool winner has four possible locations. Fusing ReLU adds the possibility of no active location. An independent code for five states would require \(\lceil\log_2 5\rceil=3\) bits. But we already retain the exact pooled feature \(P\) for the classifier's derivative \(\bar F=P^\top\bar Z\). Under this network's zero-derivative convention,

\[
\text{active}=(P>0),\qquad
\text{route}(t)=\text{active}\land(\text{ID}=t).
\]

When inactive, the stored ID is immaterial. When active, just two bits distinguish the four taps. The compressed format relies on a lifetime guarantee. **Keep the f32 pooled values unchanged through the spatial backward call.** If a later optimization overwrites them, discards them after forming \(\bar F\), or quantizes tiny positive values to zero, save an independent active mask or recompute the predicate.

There are \(128\cdot14\cdot14=25{,}088\) windows, each with eight channels. The total number of scalar decisions is 200,704.

| Representation | Bytes for the physical batch | Assumption |
|---|---:|---|
| Retain the f32 preactivation map | 3,211,264 | Recompute winners in reverse |
| One u8 per winner | 200,704 | Infer active lanes from \(P\) in this implementation |
| Three bits per lane | 75,264 | Can represent inactive independently |
| Two bits per lane | 50,176 | Read \(P>0\) during backward |

Two bits reduce winner storage 75% relative to bytes and by a factor of 64 relative to keeping four f32 candidates per lane. The latter is a comparison of route information only. Other values in the full training program still occupy space.

### Two vector masks instead of eight serial bit fields

Let \(d_c\) be the winner in channel \(c\). Form two eight-lane Boolean masks, one per bit position. On a host with lane 0 at the least significant bit, their byte values are

\[
L=\sum_{c=0}^{7}2^c(d_c\bmod2),\qquad
H=\sum_{c=0}^{7}2^c\lfloor d_c/2\rfloor.
\]

For IDs [0,1,2,3,3,2,1,0], \(L=\texttt{0x5A}\) and \(H=\texttt{0x3C}\). The four match masks follow from the truth table.

| Tap | Row, column | Mask |
|---:|---|---|
| 0 | 0,0 | \(\neg L\land\neg H\) |
| 1 | 0,1 | \(L\land\neg H\) |
| 2 | 1,0 | \(\neg L\land H\) |
| 3 | 1,1 | \(L\land H\) |

`record` uses `@bitCast` between the Boolean vector and a u8. `matches` expands masks using the inverse bitcast. This is an internal same-executable representation. The tags are temporary and never enter the model checkpoint. If a future implementation serializes them between architectures, explicitly define lane-to-bit order in the format.

The masks are pairwise disjoint and cover all eight lanes. Combining each with the active predicate yields exactly one destination per positive output and none otherwise. The codec test enumerates \(4^8=65{,}536\) possible ID vectors and checks all four masks lane by lane.

## 7. Compute the backward pass in bounded space

### Reconstruct one image at a time

Let \(R=\bar P\) be the incoming classifier derivative. The gradient of the biased map is

\[
G_{n,2u+a,2v+b,f}
=R_{nuvf}\,\mathbf1[P_{nuvf}>0]\,\mathbf1[d_{nuvf}=2a+b].
\]

Every position belongs to exactly one pooling window, and every window writes four vectors including zeros. The code therefore writes directly into an uninitialized array of 784 eight-lane vectors. The loops cover all 28×28 positions exactly once before any read. For overlapping pooling with stride smaller than the window, this assignment would be incorrect. Clear the destination and scatter-add in that case. If stride exceeds the window, untouched gaps need explicit zeros.

One image of \(G\) uses \(784\cdot8\cdot4=25{,}088\) bytes. The padded input tile adds 4,096 bytes. Together they occupy 29,184 logical bytes of local storage. This design avoids a full-batch \(G\) and a separate copy for the channel-bias pullback. It does not eliminate all memory traffic. The one-image tile is read multiple times and consumes stack space.

### Accumulate five adjacent filter taps together

The previous pullback completed a single gradient vector per tap by scanning all 784 spatial vectors. Its reduction chain was 784 FP32 vector FMAs per sample and tap. We can read each upstream vector once for five neighboring filter columns and maintain five independent accumulators.

\[
\begin{aligned}
\bar b_f&=\sum_{n,i,j}G_{nijf},\\
\bar W_{rs0f}&=\sum_{n,i,j}\tilde X_{n,i+r-2,j+s-2,0}\,G_{nijf}.
\end{aligned}
\]

For each sample and kernel row \(r\), load the current five weight-gradient vectors. For every output coordinate \((i,j)\), load \(G_{nij:}\) and update five accumulators using the adjacent input pixels. Store all five vectors before the next kernel row. The filter calculation now makes five spatial sweeps of \(G\) per image, down from 25 in the old tap-major implementation. The bias reduction uses a separate sweep.

Each coefficient still sums samples, rows and columns in that exact order. The optimization interleaves independent coefficients. It does not partition one sum into partial sums and combine them in a new order. This is why the implementation can retain exact f32 results on the measured host.

The code deliberately leaves the image input frozen. There is no need for a convolutional input pullback in this first layer. A deeper CNN would need \(\bar X\), whose overlapping adjoint scatter requires separate tiling and synchronization. The original generic `Conv.apply(.left, ...)` remains available as a correctness oracle.

### Why reconstruct a dense gradient at all?

In each positive pooled channel only one of four positions receives an upstream value. A sparse algorithm could visit only winners. The complication is that eight channels frequently choose different offsets. Gathering different input pixels per lane can cost more than broadcasting one scalar into a dense vector. The current method spends 25,088 bytes per image on a regular layout to preserve simple vector loads, a consistent reduction order and predictable access. A sparse alternative needs its own measurement.

## 8. Bind the compiled classifier

The earlier compiler accepts binary operations and unary activations. A fused training operation has additional effects, including writing a compact route buffer and producing two parameter derivatives. Here the simplest integration is a **manual split at the pooled tensor**. The original graph remains the baseline. The optimized program calls the spatial kernel, runs a compiled head, then calls the spatial pullback. There is no general automatic fusion pass in this version.

```mermaid
flowchart TD
    X["Batch and live filters"] --> F["Tiled convolution and pooled output"]
    F --> P["Pooled features"]
    F --> I["Training winner masks"]
    P --> H["Compiled classifier and loss"]
    H --> D["Classifier gradients"]
    H --> G["Pooled gradient"]
    P --> B["Spatial backward"]
    I --> B
    G --> B
    X --> B
    B --> W["Filter and bias gradients"]
    W --> U["One AdamW update"]
    D --> U
```

The compiled head treats the pooled features as an externally supplied tracked leaf. Requesting that leaf's gradient makes the head calculate \(\bar P\). Its other outputs are \(\bar F\) and \(\bar c\). The pooled tensor is an activation. It never enters the optimizer's parameter array.

| Quantity | Original graph | Split graph |
|---|---|---|
| Input image | Port 0, frozen | External gather buffer |
| Filter and channel bias | Ports 1 and 2 | Direct slices of optimizer weights |
| Pooled tensor | Internal planned value | Port 0, external feature buffer |
| Classifier matrix and bias | Ports 3 and 4 | Ports 1 and 2 |
| Four gradient groups | `collect` reads 1,2,3,4 | `add` receives local filter and bias gradients followed by head gradients 1,2 |

`runHP` consumes all borrowed gradients before any subsequent call to `replay`. It passes the same active count to the loss and optimizer. The last training batch has 88 active images, validation ends with eight and testing ends with sixteen. Masked rows still execute the physical kernels. Their logit derivatives are zero, so they contribute no training gradient. This reasoning depends on row-independent layers.

The optimizer clips the norm across all four gradient groups, then commits AdamW exactly once. Updating the classifier before collecting the spatial gradients would complicate snapshot consistency. The implementation retains the original group order, learning rates, bias exclusions, moment history, sample cursor and checkpoint schema.

### Account for the execution buffers honestly

| Component | Baseline | Fused byte | Fused two-bit |
|---|---:|---:|---:|
| Compiled plan workspace | 10,444,800 B | 1,691,968 B | 1,691,968 B |
| External pooled buffer | Included in plan | 802,816 B | 802,816 B |
| External winner buffer | None | 200,704 B | 50,176 B |
| **Comparable reserved buffers** | **10,444,800 B** | **2,695,488 B** | **2,544,960 B** |

The two-bit path reduces these reserved buffers by 7,899,840 bytes, about 75.63%. The difference between the two fused variants is precisely 150,528 bytes. Most of the saving comes from avoiding the large intermediate maps. Counting only the head's planned floats would overstate the benefit.

This table excludes stack-local image tiles, local spatial gradients, model parameters, optimizer staging, original dataset, session metadata and the 401,408-byte input slab common to all paths. It is a comparison of explicit reusable execution buffers. It is not a measurement of process peak resident memory.


## 9. Benchmarks and interpretation

### Raw forward convolution

The CPU reported Intel Xeon Platinum 8573C. The executable used Zig 0.15.2 with `-O ReleaseFast -mcpu=native`. All paths run on one application thread. The environment is shared and CPU affinity was not pinned. The comparison uses the original CNN kernel extracted from the preceding guide as the reference inside the same executable.

The microbenchmark gathers the first 128 MNIST training images once and initializes one fixed filter bank. It warms each implementation, checks every output against the original, and then times 20 rounds with the starting variant rotated every round. A sample comprises four consecutive convolutions. The code divides the median sample duration by four. It makes output memory observable and compares results again outside the timed section.

Every algorithm includes its own padding, window access or explicit patch construction and full raw output store. Batch gathering, bias, pooling, model updates and allocation are outside this particular timer. Repeated inputs and filters make it a warm working-set measurement.

| Raw path | Median per batch | Logical GFLOP/s | Speed relative to original | Required patch matrix |
|---|---:|---:|---:|---:|
| Original direct SIMD | 1.277883 ms | 31.412 | 1.00× | None |
| **2×4 tiled direct SIMD** | **0.616703 ms** | **65.089** | **2.07×** | None |
| Full im2col plus skinny GEMM | 1.702360 ms | 23.580 | 0.75× | 10,035,200 B |
| Panel im2col plus skinny GEMM | 1.088654 ms | 36.872 | 1.17× | 11,200 B |

For this batch, dividing 40,140,800 by nanoseconds gives logical GFLOP/s directly. The numerator counts the same convolution for all four paths. Extra copying in im2col costs time without receiving extra FLOP credit. A full im2col result of 0.75× means it processed about three quarters as many batches per second as the reference.

The 2×4 direct path won at this particular shape. With one input channel, a small 25-element reduction and only eight filters, there is limited work to amortize patch writes. The panel variant recovers much of the cost by consuming patches sooner. Testing deeper layers requires different shapes and a general blocked GEMM. This result does not establish a universal ranking against BLAS, a vendor convolution library or an implicit-GEMM implementation.

### Full training protocol

All three training paths keep the previous experiment's hyperparameters fixed.

| Setting | Value |
|---|---|
| Training set | 55,000 fit IDs and 5,000 validation IDs from the same seeded permutation of 60,000 |
| Official test set | 10,000 images, opened after checkpoint selection |
| Seeds | 2026 split, 313 Xavier initialization, 777 plus zero-based epoch for shuffle |
| Model | 5×5×1×8 filters, bias, ReLU, 2×2 max pooling, 1568×10 classifier and bias |
| Training | Eight epochs, 430 updates per epoch, 3,440 total |
| Optimizer | AdamW, global clip 5, weight decay 0.01 for matrices, zero bias decay |
| Learning rate | 100-step warmup to 0.003 and cosine decay to 0.0002 |
| Selection | Lowest validation mean cross-entropy, followed by checkpoint reload and validation verification |

The fit timer covers normalization, data gathering, the spatial block, classifier, loss, reverse kernels, gradient collection and optimizer commit. Validation covers gathering and the forward evaluation path. Both timers exclude data-file reads, initial recording, epoch shuffling, checkpoint writes, final restore verification and official testing. Fit throughput uses 440,000 active sample presentations. The timers count computation spent on padded rows, while the throughput numerator counts real examples.

For repetitions, use the same executable and rotate execution order. The following Bash loop reproduces the measured order and keeps individual logs. The regular expression strips the repetition digit from the command name.

```sh
for tag in baseline1 fast1 byte1 byte2 fast2 baseline2 fast3 baseline3 byte3
do
    mode=$(printf '%s' "$tag" | sed 's/[0-9]$//')
    ./convbench "$mode" 2>"$tag.log"
    grep '^fit ns' "$tag.log"
    cmp hp-baseline.bin "hp-$mode.bin"
done
```


### End-to-end timings

These are measured seconds summed across all eight epochs of each independent process. The order above was used for the three repetitions of each path.

| Training mode | Fit 1 | Fit 2 | Fit 3 | Median fit | Speedup | Images/s |
|---|---:|---:|---:|---:|---:|---:|
| Original CNN | 32.142 | 31.602 | 32.361 | 32.142 | 1.00× | 13,689 |
| Fused u8 winners | 13.568 | 14.774 | 13.719 | **13.719** | **2.34×** | **32,072** |
| Fused two-bit winners | 15.384 | 15.911 | 13.170 | 15.384 | 2.09× | 28,601 |

| Evaluation mode | Validation 1 | Validation 2 | Validation 3 | Median validation | Speedup |
|---|---:|---:|---:|---:|---:|
| Original CNN | 0.792 | 0.714 | 0.721 | 0.721 | 1.00× |
| Fused u8 build | 0.398 | 0.381 | 0.357 | 0.381 | 1.89× |
| Fused two-bit build | 0.428 | 0.405 | 0.351 | 0.405 | 1.78× |

The two-bit path delivered the fastest single training run but the byte path delivered the fastest median. Their ranges overlap. These are three repetitions on a shared CPU, so treat the small difference between the fused paths as provisional. Both validation paths skip winner storage. Their timing difference cannot reasonably be attributed to compression work that was compiled out.

The original chapter reported 32.509 seconds median fit time. The speedup calculations here use the newly measured 32.142-second baseline from this executable. That keeps the comparison tied to the current environment. The raw microbenchmark isolates spatial tiling. The full training result combines tiling, fusion, a new backward loop, shorter activation lifetimes and a split execution plan. It does not establish that one of those changes accounts for the entire gain.

### Did training change?

All nine processes reproduced the original chapter's printed training and validation metrics at every epoch, the official test confusion matrix, and the selected checkpoint bytes. The comparison used the retained `cnn-best.bin` from the original experiment as the independent checkpoint reference.

| Measurement | Original | Fused u8 | Fused two-bit |
|---|---:|---:|---:|
| Selected epoch | 8 | 8 | 8 |
| Final validation CE | 0.064514 | 0.064514 | 0.064514 |
| Validation accuracy | 98.12% | 98.12% | 98.12% |
| Restored test CE | 0.047451 | 0.047451 | 0.047451 |
| Correct test images | 9,842 | 9,842 | 9,842 |
| Official test accuracy | **98.42%** | **98.42%** | **98.42%** |
| Checkpoint size | 445,444 B | 445,444 B | 445,444 B |

The SHA-256 of the original and all three final checkpoint files was `f0f2c800573ab8a476f467652076248fd92cd3060037f17f509a415d1159a9ac`. The byte comparison includes weights, both Adam moments, counters, configuration and serialized accumulator state. It is stronger evidence of the final training trajectory than matching accuracy alone. It does not assert that every intermediate bit at every training step was inspected.

### Which implementation should ship first?

- **Throughput-oriented CPU training.** Start with `byte`. It had the lowest median fit time and a straightforward winner representation. Keep the direct 2×4 path for this fixed geometry.
- **Tighter workspace.** Use `fast`, the two-bit path. It saves another 150,528 bytes and still more than doubles baseline fit throughput in this experiment. The command name is a label for the optimized packed path, not a speed guarantee.
- **Inference only.** Use the no-save specialization. A dedicated inference plan could remove the unused tag and training allocations as well. The current validation path skips those computations but reuses the training buffers.
- **Different convolution shape.** Start with a validated fallback. Measure direct tiles and panel lowering at the actual dimensions before selecting a kernel.

## 10. Correctness tests and next experiments

### Six executable tests

All six tests passed in Debug and ReleaseSafe on the test host. The first four tests come from the previous CNN. They protect the mathematical reference while testing the new optimizations against it.

| Test | Failure it exposes |
|---|---|
| Independent scalar geometry and all adjoint coordinates | Padding, stride, dilation, input-channel order and filter-gradient errors |
| Asymmetric filter and input scatter | Flipped weights or lost overlap contributions |
| Overlapping pool, ties, zeros and average | Wrong winner convention or missing scatter-add |
| Full-model impulse through the original plan | Incorrect classifier flattening or parameter ordering |
| Direct, im2col and fused equivalence | Changed tap order, window indexing, bias placement, gradients or inference results |
| Exhaustive two-bit codec | Lost lanes, reversed bit planes or mistaken winner masks |

The new parity fixture uses three images. One is exactly zero, producing deliberate tied cells with positive, zero and negative channel biases. The other inputs, filters and upstream derivatives are seeded pseudorandom f32 data. It compares all spatial outputs against the original, checks both winner formats, and compares all 200 filter derivatives and eight bias derivatives. The inference specialization is called with an empty tag slice, so a checked build catches a stray write.

The full-batch microbenchmark separately compares all 802,816 raw outputs for each algorithm after warmup and after every timed group. That check is excluded from the timer. A full training run then exercises classifier gradients, short batches, weight changes, optimizer persistence and reconstruction of the selected model.

### Validation rules for extending the kernel

1. **Dispatch by shape and layout.** The fast path assumes 28×28×1 dense images, 5×5×1×8 contiguous filters, two pixels of zero padding, unit stride and dilation, eight f32 output channels and nonoverlapping 2×2 pooling. The loops derive the number of images by integer division. Their private slice arguments must have exact validated lengths and disjoint writable regions. Do not expose these private kernels as unchecked general tensor operations.
2. **Preserve graph dependencies.** An additional consumer of the raw or biased maps can make fusion illegal. Teach the compiler to test consumer counts, aliasing and the required saves before removing storage. Recompute the workspace after graph rewrites.
3. **Track the winner buffer as a real value.** The manual split stores it externally. A production compiler should declare it as an auxiliary output with a byte alignment, element representation, owner and lifetime through the spatial pullback. The active predicate also extends the pooled tensor lifetime.
4. **Check gradients at smooth points.** Finite differences near positive ties or a zero crossing can select different subgradients. Test boundary conventions with exact examples and use inputs with clear winner margins for numerical derivatives.
5. **Include data motion.** For im2col, report patch construction, kernel time and combined time. For training, include packing, backward and commits. Record timing distributions across additional runs before setting regression thresholds.

### Three worthwhile follow-up experiments

**Measure fusion in isolation.** Add a fifth spatial path using the new 2×4 direct kernel but retaining the previous channel, pool and backward instructions. Then replace only the epilogue, then only the reduction loop. These intermediate builds would separate the changes currently grouped together.

**Give each worker private filter gradients.** Split the batch into contiguous image ranges. Each worker needs its own padded image, \(G\) tile, 200 filter partials and eight bias partials. Workers can share read-only filters. Combine partials in a fixed tree after joining. That changes summation order relative to this serial path, so replace the byte-identical requirement with a documented gradient tolerance plus a full training comparison. The program below does not launch worker threads.

**Build a general shape dispatcher.** Use a key containing data type, input and weight layout, channel counts, kernel, spatial size, padding, stride, dilation, batch size, target features and required backward saves. Benchmark shape-specific variants during tuning and freeze the winner into an immutable plan. For 1×1 convolutions, try a plain matrix product without patch expansion. For wide channel layers, compare blocked direct convolution and panel GEMM. Keep the original path available for verification.

## 11. Complete Zig program

Read `main` for command selection, `experiment` for the full training loop, `measure` for the microbenchmark and `runHP` for the handoff to the compiled classifier. The relevant new low-level functions are `block`, `direct`, `skinny`, `columns`, `record`, `matches` and `backwardHP`. The original `Conv`, `Pool` and `pass` functions remain the baseline. Leave `use_cnn` set to true in this program. The earlier MLP switch is outside the optimized kernel contract.

```zig
const std = @import("std");
const A = std.mem.Allocator;
const R = 8;
const E = error{ Rank, Overflow, Bounds, Shape, Shared, Modified, UnknownOp };
fn plus(x: isize, y: isize) E!isize {
    return std.math.add(isize, x, y) catch error.Overflow;
}
fn times(x: isize, y: isize) E!isize {
    return std.math.mul(isize, x, y) catch error.Overflow;
}
fn signed(x: usize) E!isize {
    return std.math.cast(isize, x) orelse error.Overflow;
}

pub const Layout = struct {
    rank: usize = 0,
    d: [R]usize = @splat(1),
    s: [R]isize = @splat(0),
    origin: isize = 0,

    pub fn dense(dims: []const usize) E!Layout {
        if (dims.len > R) return error.Rank;
        var l = Layout{ .rank = dims.len };
        var pitch: isize = 1;
        var i = dims.len;
        while (i > 0) {
            i -= 1;
            l.d[i] = dims[i];
            l.s[i] = pitch;
            pitch = try times(pitch, try signed(dims[i]));
        }
        return l;
    }
    pub fn count(l: Layout) E!usize {
        if (l.rank > R) return error.Rank;
        var n: isize = 1;
        for (l.d[0..l.rank]) |dim| n = try times(n, try signed(dim));
        return @intCast(n);
    }
    pub fn check(l: Layout, cap: usize) E!void {
        const n = try l.count();
        const limit = try signed(cap);
        if (n == 0) {
            if (l.origin < 0 or l.origin > limit) return error.Bounds;
            return;
        }
        var lo = l.origin;
        var hi = lo;
        for (0..l.rank) |i| {
            const span = try times(try signed(l.d[i] - 1), l.s[i]);
            if (span < 0) lo = try plus(lo, span) else hi = try plus(hi, span);
        }
        if (lo < 0 or hi >= limit) return error.Bounds;
    }
    pub fn contiguous(l: Layout) E!bool {
        if (try l.count() == 0) return true;
        var pitch: isize = 1;
        var i = l.rank;
        while (i > 0) {
            i -= 1;
            if (l.d[i] > 1 and l.s[i] != pitch) return false;
            pitch = try times(pitch, try signed(l.d[i]));
        }
        return true;
    }
    // Only for validated layouts and j < count.
    fn pos(l: Layout, j: usize) usize {
        var q = j;
        var p = l.origin;
        var i = l.rank;
        while (i > 0) {
            i -= 1;
            p += @as(isize, @intCast(q % l.d[i])) * l.s[i];
            q /= l.d[i];
        }
        return @intCast(p);
    }
    fn extent(l: Layout, r: usize, i: usize) usize {
        return if (i < r - l.rank) 1 else l.d[i - (r - l.rank)];
    }
    pub fn join(a: Layout, b: Layout) E!Layout {
        const r = @max(a.rank, b.rank);
        if (r > R) return error.Rank;
        var dims: [R]usize = undefined;
        for (0..r) |i| {
            const x = a.extent(r, i);
            const y = b.extent(r, i);
            dims[i] = if (x == 1) y else if (y == 1 or x == y) x else return error.Shape;
        }
        return dense(dims[0..r]);
    }
    // out supplies only the target shape.
    fn expand(l: Layout, out: Layout) E!Layout {
        if (l.rank > out.rank or out.rank > R) return error.Shape;
        var v = out;
        v.origin = l.origin;
        const pad = out.rank - l.rank;
        for (0..out.rank) |i| {
            const x = l.extent(out.rank, i);
            if (x != 1 and x != out.d[i]) return error.Shape;
            v.s[i] = if (i < pad or x == 1) 0 else l.s[i - pad];
        }
        return v;
    }
};

const Storage = struct {
    allocator: A,
    data: []f32,
    refs: usize = 1,
    version: u64 = 0,
};

// An owning token. Copy by retain(), transfer by convention.
pub const Tensor = struct {
    st: *Storage,
    l: Layout,

    pub fn zeros(a: A, dims: []const usize) !Tensor {
        const l = try Layout.dense(dims);
        const n = try l.count();
        _ = try std.math.mul(usize, n, @sizeOf(f32));
        const st = try a.create(Storage);
        errdefer a.destroy(st);
        const data = try a.alloc(f32, n);
        @memset(data, 0);
        st.* = .{ .allocator = a, .data = data };
        return .{ .st = st, .l = l };
    }
    pub fn from(a: A, dims: []const usize, x: []const f32) !Tensor {
        var t = try zeros(a, dims);
        errdefer t.deinit();
        if (x.len != t.st.data.len) return error.Shape;
        @memcpy(t.st.data, x);
        return t;
    }
    pub fn deinit(t: *Tensor) void {
        const st = t.st;
        t.* = undefined;
        st.refs -= 1;
        if (st.refs == 0) {
            const a = st.allocator;
            a.free(st.data);
            a.destroy(st);
        }
    }
    fn view(t: Tensor, l: Layout) E!Tensor {
        try l.check(t.st.data.len);
        t.st.refs = try std.math.add(usize, t.st.refs, 1);
        return .{ .st = t.st, .l = l };
    }
    pub fn retain(t: Tensor) E!Tensor {
        return t.view(t.l);
    }
    pub fn permute2(t: Tensor, i: usize, j: usize) E!Tensor {
        var l = t.l;
        if (i >= l.rank or j >= l.rank) return error.Bounds;
        std.mem.swap(usize, &l.d[i], &l.d[j]);
        std.mem.swap(isize, &l.s[i], &l.s[j]);
        return t.view(l);
    }
    pub fn slice(t: Tensor, axis: usize, start: usize, len: usize, step: isize) E!Tensor {
        var l = t.l;
        if (axis >= l.rank or step == 0) return error.Bounds;
        const dim = l.d[axis];
        if (len == 0) {
            if (start > dim) return error.Bounds;
            l.origin = 0;
        } else {
            const last = try plus(try signed(start), try times(try signed(len - 1), step));
            if (start >= dim or last < 0 or last >= try signed(dim)) return error.Bounds;
            if (try l.count() != 0) l.origin = try plus(l.origin, try times(try signed(start), l.s[axis]));
        }
        l.s[axis] = try times(l.s[axis], step);
        l.d[axis] = len;
        return t.view(l);
    }
    pub fn reshape(t: Tensor, dims: []const usize) E!Tensor {
        var l = try Layout.dense(dims);
        if (try l.count() != try t.l.count() or !try t.l.contiguous()) return error.Shape;
        l.origin = t.l.origin;
        return t.view(l);
    }
    pub fn broadcast(t: Tensor, dims: []const usize) E!Tensor {
        return t.view(try t.l.expand(try Layout.dense(dims)));
    }
    pub fn get(t: Tensor, j: usize) E!f32 {
        if (j >= try t.l.count()) return error.Bounds;
        return t.st.data[t.l.pos(j)];
    }
    pub fn copy(t: Tensor, a: A) !Tensor {
        const y = try zeros(a, t.l.d[0..t.l.rank]);
        for (y.st.data, 0..) |*v, j| v.* = t.st.data[t.l.pos(j)];
        return y;
    }
    // Only a unique, contiguous owner may mutate.
    pub fn set(t: Tensor, j: usize, x: f32) E!void {
        if (t.st.refs != 1 or !try t.l.contiguous()) return error.Shared;
        if (j >= try t.l.count()) return error.Bounds;
        t.st.version = try std.math.add(u64, t.st.version, 1);
        t.st.data[t.l.pos(j)] = x;
    }
};

pub const Saved = struct {
    t: Tensor,
    version: u64,
    pub fn save(t: Tensor) !Saved {
        return .{ .t = try t.retain(), .version = t.st.version };
    }
    pub fn verify(s: Saved) !void {
        if (s.t.st.version != s.version) return error.Modified;
    }
    pub fn deinit(s: *Saved) void {
        s.t.deinit();
    }
};

const T = std.testing;
const alloc = T.allocator;
const Shape = struct {
    d: [R]usize,
    r: usize,
    fn of(l: Layout) Shape {
        return .{ .d = l.d, .r = l.rank };
    }
    fn slice(s: *const Shape) []const usize {
        return s.d[0..s.r];
    }
    fn dense(s: *const Shape) !Layout {
        return Layout.dense(s.slice());
    }
    fn matches(s: *const Shape, l: Layout) bool {
        return std.mem.eql(usize, s.slice(), l.d[0..l.rank]);
    }
};

pub const Id = struct { tape: *const Tape, epoch: u64, i: u32 };
pub const Mode = enum { replace, accumulate };
pub const Bin = enum { add, mul };
const Op = enum { leaf, add, mul, sum, view, mm, tanh_act, conv, channel, pool };
const Node = struct {
    op: Op,
    a: u32 = 0,
    b: u32 = 0,
    map: u32 = 0,
    // bit zero requests input a, bit one requests b.
    fn needs(n: Node, edges: u2) u2 {
        return switch (n.op) {
            .mul, .mm => ((edges & 1) << 1) | ((edges & 2) >> 1),
            else => 0,
        };
    }
    fn arity(n: Node) u2 {
        return switch (n.op) {
            .leaf => 0,
            .add, .mul, .mm, .conv, .channel => 2,
            else => 1,
        };
    }
};
const Value = struct {
    shape: Shape,
    tracked: bool,
    keep: bool = false,
    primal: ?Saved,
    grad: ?Tensor = null,
    fn dropPrimal(v: *Value) void {
        if (v.primal) |*p| p.deinit();
        v.primal = null;
    }
    fn clear(v: *Value) void {
        if (v.grad) |*g| g.deinit();
        v.grad = null;
    }
};
const SliceSpec = struct { axis: usize, start: usize, len: usize, step: isize };
pub const View = union(enum) {
    slice: SliceSpec,
    swap: [2]usize,
    expand: []const usize,
    reshape: []const usize,
    fn apply(v: View, t: Tensor) !Tensor {
        return switch (v) {
            .slice => |s| t.slice(s.axis, s.start, s.len, s.step),
            .swap => |p| t.permute2(p[0], p[1]),
            .expand => |d| t.broadcast(d),
            .reshape => |d| t.reshape(d),
        };
    }
    // Index into a dense logical parent, independent of its backing address.
    fn logical(v: View, parent: Layout, out: Layout) !Layout {
        var m = parent;
        switch (v) {
            .slice => |s| {
                m.d[s.axis] = s.len;
                if (try m.count() != 0) m.origin = try times(try signed(s.start), parent.s[s.axis]);
                m.s[s.axis] = try times(parent.s[s.axis], s.step);
            },
            .swap => |p| {
                std.mem.swap(usize, &m.d[p[0]], &m.d[p[1]]);
                std.mem.swap(isize, &m.s[p[0]], &m.s[p[1]]);
            },
            .expand => m = try parent.expand(out),
            .reshape => m = out,
        }
        try m.check(try parent.count());
        return m;
    }
};
const Slot = struct {
    selected: bool = false,
    path: bool = false,
    active: bool = false,
    g: ?Tensor = null,
    fn free(s: *Slot) void {
        if (s.g) |*g| g.deinit();
        s.g = null;
    }
};

pub const Tape = struct {
    a: A,
    epoch: u64 = 1,
    sealed: bool = false,
    nodes: std.ArrayList(Node) = .empty,
    values: std.ArrayList(Value) = .empty,
    maps: std.ArrayList(Layout) = .empty,

    pub fn init(a: A) Tape {
        return .{ .a = a };
    }
    fn release(t: *Tape) void {
        for (t.values.items) |*v| {
            v.dropPrimal();
            v.clear();
        }
        t.values.clearRetainingCapacity();
        t.nodes.clearRetainingCapacity();
        t.maps.clearRetainingCapacity();
    }
    pub fn reset(t: *Tape) !void {
        t.epoch = try std.math.add(u64, t.epoch, 1);
        t.release();
        t.sealed = false;
    }
    pub fn deinit(t: *Tape) void {
        t.release();
        t.nodes.deinit(t.a);
        t.values.deinit(t.a);
        t.maps.deinit(t.a);
        t.* = undefined;
    }
    fn index(t: *const Tape, id: Id) !u32 {
        if (id.tape != t or id.epoch != t.epoch or id.i >= t.values.items.len) return error.InvalidId;
        return id.i;
    }
    fn read(t: *const Tape, id: Id) !Tensor {
        if (t.sealed) return error.Sealed;
        const s = t.values.items[try t.index(id)].primal.?;
        try s.verify();
        return s.t;
    }
    pub fn exportValue(t: *const Tape, id: Id) !Tensor {
        return (try t.read(id)).retain();
    }
    pub fn gradient(t: *const Tape, id: Id) !Tensor {
        const g = t.values.items[try t.index(id)].grad orelse return error.NoGradient;
        return g.retain();
    }
    pub fn zeroGrad(t: *Tape) void {
        for (t.values.items) |*v| v.clear();
    }
    fn publish(t: *Tape, n: Node, x: Tensor, track: bool, map: ?Layout) !Id {
        if (t.sealed) return error.Sealed;
        const i = std.math.cast(u32, t.nodes.items.len) orelse return error.Overflow;
        try t.nodes.ensureUnusedCapacity(t.a, 1);
        try t.values.ensureUnusedCapacity(t.a, 1);
        if (map != null) try t.maps.ensureUnusedCapacity(t.a, 1);
        var node = n;
        node.map = std.math.cast(u32, t.maps.items.len) orelse return error.Overflow;
        const pin = try Saved.save(x);
        if (map) |m| t.maps.appendAssumeCapacity(m);
        t.nodes.appendAssumeCapacity(node);
        t.values.appendAssumeCapacity(.{ .shape = Shape.of(x.l), .tracked = track, .primal = pin, .keep = track and n.op == .tanh_act });
        const need = n.needs(t.edgeFlags(n));
        if (need & 1 != 0) t.values.items[n.a].keep = true;
        if (need & 2 != 0) t.values.items[n.b].keep = true;
        return .{ .i = i, .tape = t, .epoch = t.epoch };
    }
    fn edgeFlags(t: *const Tape, n: Node) u2 {
        var bits: u2 = 0;
        if (n.arity() >= 1 and t.values.items[n.a].tracked) bits |= 1;
        if (n.arity() == 2 and t.values.items[n.b].tracked) bits |= 2;
        return bits;
    }
    pub fn leaf(t: *Tape, x: Tensor, track: bool) !Id {
        return t.publish(.{ .op = .leaf }, x, track, null);
    }
    pub fn view(t: *Tape, id: Id, v: View) !Id {
        const x = try t.read(id);
        var z = try v.apply(x);
        defer z.deinit();
        const shape = Shape.of(z.l);
        const m = try v.logical(try t.values.items[id.i].shape.dense(), try shape.dense());
        return t.publish(.{ .op = .view, .a = id.i }, z, t.values.items[id.i].tracked, m);
    }
    pub fn binary(t: *Tape, op: Bin, a: Id, b: Id) !Id {
        const x = try t.read(a);
        const y = try t.read(b);
        const o = try Layout.join(x.l, y.l);
        const u = try x.l.expand(o);
        const v = try y.l.expand(o);
        var z = try Tensor.zeros(t.a, o.d[0..o.rank]);
        defer z.deinit();
        for (z.st.data, 0..) |*dst, j| {
            const l = x.st.data[u.pos(j)];
            const r = y.st.data[v.pos(j)];
            dst.* = switch (op) {
                .add => l + r,
                .mul => l * r,
            };
        }
        const n = Node{ .op = if (op == .add) .add else .mul, .a = a.i, .b = b.i };
        return t.publish(n, z, t.edgeFlags(n) != 0, null);
    }
    pub fn sum(t: *Tape, id: Id) !Id {
        const x = try t.read(id);
        var z = try Tensor.zeros(t.a, &.{});
        defer z.deinit();
        for (0..try x.l.count()) |j| z.st.data[0] += x.st.data[x.l.pos(j)];
        return t.publish(.{ .op = .sum, .a = id.i }, z, t.values.items[id.i].tracked, null);
    }
    pub fn tanhAct(t: *Tape, id: Id) !Id {
        const x = try t.read(id);
        var z = try Tensor.zeros(t.a, x.l.d[0..x.l.rank]);
        defer z.deinit();
        for (z.st.data, 0..) |*dst, j| dst.* = std.math.tanh(x.st.data[x.l.pos(j)]);
        return t.publish(.{ .op = .tanh_act, .a = id.i }, z, t.values.items[id.i].tracked, null);
    }
    pub fn mm(t: *Tape, a: Id, b: Id) !Id {
        const x = try t.read(a);
        const y = try t.read(b);
        if (x.l.rank != 2 or y.l.rank != 2 or x.l.d[1] != y.l.d[0]) return error.Shape;
        const m = x.l.d[0];
        const k = x.l.d[1];
        const n = y.l.d[1];
        var z = try Tensor.zeros(t.a, &.{ m, n });
        defer z.deinit();
        if (z.st.data.len != 0) for (0..m) |i| for (0..n) |j| for (0..k) |h| {
            z.st.data[i * n + j] += x.st.data[x.l.pos(i * k + h)] * y.st.data[y.l.pos(h * n + j)];
        };
        const node = Node{ .op = .mm, .a = a.i, .b = b.i };
        return t.publish(node, z, t.edgeFlags(node) != 0, null);
    }
};
fn input(t: *Tape, d: []const usize, x: []const f32, track: bool) !Id {
    var v = try Tensor.from(t.a, d, x);
    defer v.deinit();
    return t.leaf(v, track);
}
const groups = 64;
const quantum = 16; // elements, 64 bytes
fn addSize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b);
}
fn aligned(n: usize) !usize {
    return (try addSize(n, quantum - 1)) & ~@as(usize, quantum - 1);
}
pub const Req = struct {
    count: usize,
    birth: u32,
    end: u32,
    pub fn through(r: *Req, step: u32) !void {
        if (step < r.birth) return error.BeforeBirth;
        r.end = @max(r.end, try std.math.add(u32, step, 1));
    }
    fn valid(r: Req) !void {
        if (r.birth >= r.end) return error.BadInterval;
        _ = try signed(r.count);
        _ = try std.math.mul(usize, r.count, @sizeOf(f32));
    }
    fn live(r: Req, b: Req) bool {
        return r.birth < b.end and b.birth < r.end;
    }
};
pub const Placement = struct {
    n: usize = 0,
    req: [groups]Req = @splat(.{ .count = 0, .birth = 0, .end = 0 }),
    offset: [groups]usize = @splat(0),
    peak: usize = 0,
    pub fn build(rs: []const Req) !Placement {
        if (rs.len > groups) return error.TooManyGroups;
        var p = Placement{ .n = rs.len };
        @memcpy(p.req[0..rs.len], rs);
        var order: [groups]usize = undefined;
        for (rs, 0..) |r, i| {
            try r.valid();
            var j = i;
            while (j > 0 and rs[order[j - 1]].birth > r.birth) : (j -= 1)
                order[j] = order[j - 1];
            order[j] = i;
        }
        for (order[0..rs.len], 0..) |i, k| {
            const r = rs[i];
            if (r.count == 0) continue;
            var at: usize = 0;
            while (true) {
                const stop = try addSize(at, r.count);
                var next = at;
                for (order[0..k]) |j| {
                    if (rs[j].count == 0 or !r.live(rs[j])) continue;
                    const hi = try addSize(p.offset[j], rs[j].count);
                    if (at < hi and p.offset[j] < stop) next = @max(next, try aligned(hi));
                }
                if (next == at) break;
                at = next;
            }
            p.offset[i] = at;
            p.peak = @max(p.peak, try addSize(at, r.count));
        }
        try p.verify(rs, p.peak);
        return p;
    }
    // Reference requirements must be derived independently of cached offsets.
    pub fn verify(p: *const Placement, rs: []const Req, capacity: usize) !void {
        if (p.n > groups or p.n != rs.len) return error.PlanMismatch;
        if (p.peak > capacity) return error.WorkspaceTooSmall;
        _ = try std.math.mul(usize, p.peak, @sizeOf(f32));
        var high: usize = 0;
        for (rs, 0..) |r, i| {
            try r.valid();
            if (!std.meta.eql(r, p.req[i])) return error.PlanMismatch;
            const lo = p.offset[i];
            if (lo % quantum != 0) return error.Alignment;
            if (r.count == 0) {
                if (lo != 0) return error.PlanMismatch;
                continue;
            }
            const hi = try addSize(lo, r.count);
            if (hi > p.peak) return error.PlanMismatch;
            high = @max(high, hi);
            for (rs[0..i], 0..) |q, j| {
                if (q.count == 0 or !q.live(r)) continue;
                if (p.offset[j] < hi and lo < try addSize(p.offset[j], q.count)) return error.Collision;
            }
        }
        if (high != p.peak) return error.PlanMismatch;
    }
    pub fn lowerBound(p: *const Placement) !usize {
        if (p.n > groups) return error.PlanMismatch;
        var best: usize = 0;
        for (p.req[0..p.n]) |r| {
            var total: usize = 0;
            for (p.req[0..p.n]) |q| if (q.birth <= r.birth and r.birth < q.end) {
                total = try addSize(total, q.count);
            };
            best = @max(best, total);
        }
        return best;
    }
};
const cpu = struct {
    pub const GemmShape = struct { m: usize, k: usize, n: usize };
    pub const Options = struct {
        accumulate: bool = false,
        bias: ?[]const f32 = null,
        relu: bool = false,
    };
    fn count(x: usize, y: usize) !usize {
        const n = try std.math.mul(usize, x, y);
        _ = try std.math.mul(usize, n, @sizeOf(f32));
        return n;
    }
    fn overlap(a: []const f32, b: []const f32) bool {
        if (a.len == 0 or b.len == 0) return false;
        const x = @intFromPtr(a.ptr);
        const y = @intFromPtr(b.ptr);
        return if (x <= y) y - x < a.len * 4 else x - y < b.len * 4;
    }
    fn ceiling(n: usize, d: usize) usize {
        return n / d + @as(usize, @intFromBool(n % d != 0));
    }
    pub const Job = struct {
        s: GemmShape,
        a: []const f32,
        p: []const f32,
        c: []f32,
        opts: Options,
        runRange: *const fn (*const Job, usize, usize) void,
        pub fn run(j: *const Job) void {
            j.runRange(j, 0, j.s.m);
        }
    };
    pub fn Engine(comptime lanes: usize, comptime mr: usize, comptime mc: usize, comptime kc: usize, comptime nc: usize) type {
        const nr = 2 * lanes;
        if ((lanes != 4 and lanes != 8 and lanes != 16) or mr == 0 or mc == 0 or kc == 0 or nc == 0 or mc % mr != 0 or nc % nr != 0)
            @compileError("invalid tiling");
        return struct {
            const V = @Vector(lanes, f32);
            pub const Packed = struct { data: []f32, k: usize, n: usize, revision: u64 };
            pub fn packedLen(k: usize, n: usize) !usize {
                return count(try count(ceiling(n, nr), k), nr);
            }
            pub fn pack(dst: []f32, b: []const f32, k: usize, n: usize, revision: u64) !Packed {
                if (b.len != try count(k, n) or dst.len != try packedLen(k, n)) return error.Size;
                if (overlap(dst, b)) return error.Alias;
                if (dst.len != 0) for (0..ceiling(n, nr)) |panel| {
                    const col = panel * nr;
                    const width = @min(nr, n - col);
                    for (0..k) |h| {
                        const off = (panel * k + h) * nr;
                        @memcpy(dst[off..][0..width], b[h * n + col ..][0..width]);
                        @memset(dst[off + width .. off + nr], 0);
                    }
                };
                return .{ .data = dst, .k = k, .n = n, .revision = revision };
            }
            pub fn bind(s: GemmShape, a: []const f32, w: Packed, revision: u64, c: []f32, o: Options) !Job {
                if (w.revision != revision) return error.Stale;
                if (w.k != s.k or w.n != s.n or w.data.len != try packedLen(s.k, s.n) or a.len != try count(s.m, s.k) or c.len != try count(s.m, s.n)) return error.Size;
                if (overlap(c, a) or overlap(c, w.data)) return error.Alias;
                if (o.bias) |b| {
                    if (b.len != s.n) return error.Size;
                    if (overlap(c, b)) return error.Alias;
                }
                return .{ .s = s, .a = a, .p = w.data, .c = c, .opts = o, .runRange = blocked };
            }
            fn load(ptr: [*]const f32) V {
                return ptr[0..lanes].*;
            }
            fn partial(x: []const f32, width: usize) V {
                var buf: [lanes]f32 = @splat(0);
                @memcpy(buf[0..width], x[0..width]);
                return buf;
            }
            fn tile(comptime rows: usize, comptime full: bool, j: *const Job, i: usize, col: usize, start: usize, stop: usize) void {
                const n = j.s.n;
                const k = j.s.k;
                const read_old = start != 0 or j.opts.accumulate;
                const last = stop == k;
                var acc: [rows][2]V = undefined;
                inline for (0..rows) |r| inline for (0..2) |q| {
                    const off = col + q * lanes;
                    acc[r][q] = @splat(0);
                    if (read_old and (full or off < n)) {
                        const src = j.c[(i + r) * n + off ..];
                        acc[r][q] = if (full) load(src.ptr) else partial(src, @min(lanes, n - off));
                    }
                };
                const base = (col / nr * k + start) * nr;
                var h = start;
                while (h < stop) : (h += 1) {
                    const w = j.p.ptr + base + (h - start) * nr;
                    const b0 = load(w);
                    const b1 = load(w + lanes);
                    inline for (0..rows) |r| {
                        const x: V = @splat(j.a[(i + r) * k + h]);
                        acc[r][0] = @mulAdd(V, x, b0, acc[r][0]);
                        acc[r][1] = @mulAdd(V, x, b1, acc[r][1]);
                    }
                }
                inline for (0..rows) |r| inline for (0..2) |q| {
                    const off = col + q * lanes;
                    if (full or off < n) {
                        const width = if (full) lanes else @min(lanes, n - off);
                        var v = acc[r][q];
                        if (last) {
                            if (j.opts.bias) |b| v += if (full) load(b.ptr + off) else partial(b[off..], width);
                            if (j.opts.relu) {
                                const z: V = @splat(0);
                                v = @select(f32, v > z, v, z);
                            }
                        }
                        const dst = j.c[(i + r) * n + off ..];
                        if (full) dst[0..lanes].* = v else {
                            const buf: [lanes]f32 = v;
                            @memcpy(dst[0..width], buf[0..width]);
                        }
                    }
                };
            }
            fn blocked(j: *const Job, lo: usize, hi: usize) void {
                if (j.c.len == 0 or lo == hi) return;
                const n = j.s.n;
                const k = j.s.k;
                var jc: usize = 0;
                while (jc < n) {
                    const je = jc + @min(nc, n - jc);
                    var pc: usize = 0;
                    while (true) {
                        const pe = pc + @min(kc, k - pc);
                        var ic = lo;
                        while (ic < hi) {
                            const ie = ic + @min(mc, hi - ic);
                            var col = jc;
                            while (col < je) : (col += nr) {
                                var i = ic;
                                if (je - col >= nr) {
                                    while (ie - i >= mr) : (i += mr) tile(mr, true, j, i, col, pc, pe);
                                    while (i < ie) : (i += 1) tile(1, true, j, i, col, pc, pe);
                                } else {
                                    while (i < ie) : (i += 1) tile(1, false, j, i, col, pc, pe);
                                }
                            }
                            ic = ie;
                        }
                        if (pe == k) break;
                        pc = pe;
                    }
                    jc = je;
                }
            }
        };
    }
    pub const Narrow = Engine(4, 4, 64, 128, 128);
    pub const Mid = Engine(8, 6, 60, 128, 128);
};

// Compiler. V+i is the adjoint of primal i.
const Vmax = 32;
const Slots = 2 * Vmax;
const Kernel = cpu.Mid;
const Phase = enum { eval, seed, left, right };
const Inst = struct {
    phase: Phase,
    id: usize,
    dst: usize,
    src: [2]usize = .{ 0, 0 },
    argc: usize = 0,
    accum: bool = false,
    gemm: cpu.GemmShape = .{ .m = 0, .k = 0, .n = 0 },
    trans: usize = 0,
    pack_len: usize = 0,
};
const Meta = struct {
    n: Node,
    l: Layout,
    size: usize,
    x: Layout = .{},
    y: Layout = .{},
};
const Buffers = [Slots][]f32;
pub const Plan = struct {
    len: usize,
    root: usize,
    live: [Vmax]bool = @splat(false),
    trainable: [Vmax]bool = @splat(false),
    meta: [Vmax]Meta = undefined,
    code: [3 * Vmax + 1]Inst = undefined,
    pc: u32 = 0,
    group: [Slots]?usize = @splat(null),
    mem: Placement = .{},
    scratch: usize = 0,
    base: usize = 0,
    floats: usize = 0,

    fn readAt(p: *Plan, slot: usize) !void {
        if (p.group[slot]) |g| return p.mem.req[g].through(p.pc);
        if (slot >= Vmax or !p.live[slot] or p.meta[slot].n.op != .leaf) return error.Uninitialized;
    }
    fn emit(p: *Plan, ins: Inst) !void {
        var u = ins;
        for (u.src[0..u.argc]) |s| try p.readAt(s);
        if (p.group[u.dst]) |g| {
            if (u.dst < Vmax) return error.DoubleDefinition;
            u.accum = true;
            try p.mem.req[g].through(p.pc);
        } else {
            const g = p.mem.n;
            p.group[u.dst] = g;
            p.mem.req[g] = .{ .count = p.meta[u.dst % Vmax].size, .birth = p.pc, .end = p.pc + 1 };
            p.mem.n += 1;
        }
        const n = p.meta[u.id].n;
        if (n.op == .mm and u.phase != .seed) {
            const m = p.meta[n.a].l.d[0];
            const k = p.meta[n.a].l.d[1];
            const cols = p.meta[n.b].l.d[1];
            u.gemm = switch (u.phase) {
                .eval => .{ .m = m, .k = k, .n = cols },
                .left => .{ .m = m, .k = cols, .n = k },
                .right => .{ .m = k, .k = m, .n = cols },
                .seed => unreachable,
            };
            if (u.gemm.m != 0 and u.gemm.n != 0) {
                if (u.phase != .eval) u.trans = try aligned(p.meta[u.src[1]].size);
                u.pack_len = try Kernel.packedLen(u.gemm.k, u.gemm.n);
                p.scratch = @max(p.scratch, try addSize(u.trans, u.pack_len));
            }
        }
        p.code[p.pc] = u;
        p.pc += 1;
    }
    pub fn lower(t: *const Tape, loss: Id, params: []const Id) !Plan {
        const len = t.nodes.items.len;
        if (len > Vmax) return error.GraphTooLarge;
        const root = try t.index(loss);
        if (t.values.items[root].shape.r != 2 or t.values.items[root].shape.d[1] != Classes or t.values.items[root].shape.d[0] != Batch) return error.Shape;
        if (params.len == 0) return error.NoTargets;
        var p = Plan{ .len = len, .root = root };
        p.live[root] = true;
        var i = len;
        while (i > 0) {
            i -= 1;
            if (!p.live[i]) continue;
            const n = t.nodes.items[i];
            for (([_]usize{ n.a, n.b })[0..n.arity()]) |s| {
                if (s >= i) return error.BadOrder;
                p.live[s] = true;
            }
        }
        for (params) |id| {
            const k = try t.index(id);
            if (!p.live[k] or !t.values.items[k].tracked or t.nodes.items[k].op != .leaf) return error.BadTarget;
            if (p.trainable[k]) return error.Duplicate;
            p.trainable[k] = true;
        }
        var path = p.trainable;
        for (t.nodes.items, 0..) |n, j| {
            if (!p.live[j]) continue;
            const l = try t.values.items[j].shape.dense();
            const h = &p.meta[j];
            h.* = .{ .n = n, .l = l, .size = try l.count() };
            if (n.op == .leaf) continue;
            if (n.op == .view) {
                h.x = t.maps.items[n.map];
                try h.x.check(p.meta[n.a].size);
            }
            if (n.op == .add or n.op == .mul) {
                h.x = try p.meta[n.a].l.expand(l);
                h.y = try p.meta[n.b].l.expand(l);
            }
            path[j] = path[n.a] or (n.arity() == 2 and path[n.b]);
            try p.emit(.{ .phase = .eval, .id = j, .dst = j, .src = .{ n.a, n.b }, .argc = n.arity() });
        }
        try p.emit(.{ .phase = .seed, .id = root, .dst = Vmax + root });
        i = len;
        while (i > 0) {
            i -= 1;
            if (!p.live[i] or !path[i]) continue;
            const n = p.meta[i].n;
            for (([_]usize{ n.a, n.b })[0..n.arity()], 0..) |s, e| {
                if (!path[s]) continue;
                var u = Inst{ .phase = if (e == 0) .left else .right, .id = i, .dst = Vmax + s, .src = .{ Vmax + i, 0 }, .argc = 1 };
                switch (n.op) {
                    .pool => {
                        u.src[1] = n.a;
                        u.argc = 2;
                    },
                    .mul, .mm, .conv => {
                        u.src[1] = if (e == 0) n.b else n.a;
                        u.argc = 2;
                    },
                    .tanh_act => {
                        u.src[1] = i;
                        u.argc = 2;
                    },
                    else => {},
                }
                try p.emit(u);
            }
        }
        try p.readAt(root);
        for (params) |id| try p.readAt(Vmax + id.i);
        p.mem = try Placement.build(p.mem.req[0..p.mem.n]);
        p.base = try aligned(p.mem.peak);
        p.floats = try addSize(p.base, p.scratch);
        _ = try std.math.mul(usize, p.floats, 4);
        return p;
    }
};

fn transpose(d: []f32, x: []const f32, rows: usize, cols: usize) void {
    if (x.len == 0) return;
    for (0..rows) |i| for (0..cols) |j| {
        d[j * rows + i] = x[i * cols + j];
    };
}
fn execute(p: *const Plan, u: Inst, b: *const Buffers, temp: []f32) !void {
    const d = b[u.dst];
    if (u.phase == .seed) {
        unreachable;
    }
    const h = &p.meta[u.id];
    const a = b[u.src[0]];
    const other: []const f32 = if (u.argc == 2) b[u.src[1]] else &.{};
    switch (h.n.op) {
        .conv => return switch (u.phase) {
            .eval => C.apply(.eval, d, a, other, false),
            .left => C.apply(.left, d, a, other, u.accum),
            .right => C.apply(.right, d, a, other, u.accum),
            .seed => unreachable,
        },
        .pool => return if (u.phase == .eval) P.apply(false, d, a, &.{}, false) else P.apply(true, d, a, other, u.accum),
        .channel => {
            if (u.phase != .eval and !u.accum) @memset(d, 0);
            switch (u.phase) {
                .eval => for (d, 0..) |*v, i| {
                    v.* = a[i] + other[i % 8];
                },
                .left => for (d, a) |*v, g| {
                    v.* += g;
                },
                .right => for (a, 0..) |g, i| {
                    d[i % 8] += g;
                },
                .seed => unreachable,
            }
            return;
        },
        else => {},
    }
    if (h.n.op == .mm) {
        if (d.len == 0) return;
        const s = u.gemm;
        var lhs: []const f32 = a;
        var rhs = other;
        if (u.phase != .eval) {
            const tr = temp[0..other.len];
            if (u.phase == .left) {
                transpose(tr, other, s.n, s.k);
                rhs = tr;
            } else {
                transpose(tr, other, s.k, s.m);
                lhs = tr;
                rhs = a;
            }
        }
        const w = try Kernel.pack(temp[u.trans..][0..u.pack_len], rhs, s.k, s.n, 0);
        const job = try Kernel.bind(s, lhs, w, 0, d, .{ .accumulate = u.accum });
        job.run();
        return;
    }
    if (u.phase == .eval) {
        switch (h.n.op) {
            .add, .mul => for (d, 0..) |*v, j| {
                const x = a[h.x.pos(j)];
                const y = other[h.y.pos(j)];
                v.* = if (h.n.op == .add) x + y else x * y;
            },
            .tanh_act => for (d, a) |*v, x| {
                v.* = std.math.tanh(x);
            },
            .sum => {
                d[0] = 0;
                for (a) |x| d[0] += x;
            },
            .view => for (d, 0..) |*v, j| {
                v.* = a[h.x.pos(j)];
            },
            else => unreachable,
        }
        return;
    }
    if (!u.accum) @memset(d, 0);
    switch (h.n.op) {
        .add, .mul => {
            const to = if (u.phase == .left) h.x else h.y;
            const from = if (u.phase == .left) h.y else h.x;
            for (a, 0..) |v, j| d[to.pos(j)] += if (h.n.op == .add) v else v * other[from.pos(j)];
        },
        .view => for (a, 0..) |v, j| {
            d[h.x.pos(j)] += v;
        },
        .sum => for (d) |*v| {
            v.* += a[0];
        },
        .tanh_act => for (d, a, other) |*v, g, y| {
            v.* += g * (1 - y * y);
        },
        else => unreachable,
    }
}

pub const Port = struct { slot: usize, dims: []const usize, data: []f32 };
pub const Result = struct {
    owner: *const Session,
    epoch: u64,
    loss: f32,
    pub fn grad(r: Result, slot: usize) ![]const f32 {
        const s = r.owner;
        if (s.epoch != r.epoch) return error.Expired;
        if (slot >= s.p.len or !s.p.trainable[slot]) return error.BadTarget;
        return s.b[Vmax + slot];
    }
};
pub const Session = struct {
    p: *const Plan,
    b: Buffers = undefined,
    temp: []f32,
    epoch: u64 = 0,
    pub fn bind(p: *const Plan, ports: []const Port, work: []f32) !Session {
        if (work.len < p.floats) return error.WorkspaceTooSmall;
        if (@intFromPtr(work.ptr) % 64 != 0) return error.Alignment;
        var s = Session{ .p = p, .temp = work[p.base..p.floats] };
        var seen: [Vmax]bool = @splat(false);
        for (ports, 0..) |port, j| {
            const i = port.slot;
            if (i >= p.len or !p.live[i] or p.meta[i].n.op != .leaf) return error.BadPort;
            if (seen[i]) return error.Duplicate;
            const h = &p.meta[i];
            if (port.data.len != h.size or !std.mem.eql(usize, port.dims, h.l.d[0..h.l.rank])) return error.Shape;
            if (cpu.overlap(work, port.data)) return error.Alias;
            for (ports[0..j]) |q| if ((p.trainable[i] or p.trainable[q.slot]) and cpu.overlap(q.data, port.data)) return error.Alias;
            s.b[i] = port.data;
            seen[i] = true;
        }
        for (0..p.len) |i| if (p.live[i] and p.meta[i].n.op == .leaf and !seen[i]) return error.Missing;
        for (p.group, 0..) |g, i| if (g) |k| {
            s.b[i] = work[p.mem.offset[k]..][0..p.mem.req[k].count];
        };
        return s;
    }
};
const opt = struct {
    const finite = std.math.isFinite;
    const exact: u64 = 1 << 53;
    fn real(n: u64) f64 {
        return @floatFromInt(n);
    }

    pub const Algorithm = enum(u64) { sgd = 1, adam = 2, adamw = 3 };
    pub const Curve = enum(u64) { constant = 1, linear = 2, cosine = 3, staircase = 4 };
    pub const Schedule = struct {
        curve: Curve = .constant,
        peak: f64 = 0.001,
        floor: f64 = 0,
        warm: u64 = 0,
        span: u64 = 1000,
        gamma: f64 = 0.5,
        fn check(s: Schedule) !void {
            if (!finite(s.peak) or s.peak <= 0 or !finite(s.floor) or s.floor < 0 or s.floor > s.peak or
                s.span == 0 or s.span > exact or s.warm > exact or !finite(s.gamma) or s.gamma <= 0 or s.gamma > 1)
                return error.BadSchedule;
        }
        // k is the number of updates already committed.
        pub fn rate(s: Schedule, k: u64) f64 {
            if (k < s.warm) return s.peak * (real(k + 1) / real(s.warm));
            const j = k - s.warm;
            if (s.curve == .constant) return s.peak;
            if (s.curve == .staircase) return @max(s.floor, s.peak * std.math.pow(f64, s.gamma, real(j / s.span)));
            if (j >= s.span) return s.floor;
            if (j == 0) return s.peak;
            const f = real(j) / real(s.span);
            const blend = if (s.curve == .linear) 1 - f else 0.5 * (1 + @cos(std.math.pi * f));
            return s.floor + (s.peak - s.floor) * blend;
        }
    };
    pub const Group = struct {
        key: u64, // stable semantic tensor ID
        end: usize, // exclusive, cumulative
        lr_mul: f64 = 1,
        decay: f64 = 0,
    };
    pub const Report = struct { step: u64, samples: u64, lr: f64, norm: f64, scale: f64 };

    fn correction(beta: f64, t: u64) f64 {
        return if (beta == 0) 1 else -std.math.expm1(real(t) * @log(beta));
    }
    const Writer = struct {
        b: []u8,
        i: usize = 0,
        fn word(w: *Writer, n: u64) void {
            std.mem.writeInt(u64, w.b[w.i..][0..8], n, .little);
            w.i += 8;
        }
        fn number(w: *Writer, x: f64) void {
            w.word(@bitCast(x));
        }
    };
    const Reader = struct {
        b: []const u8,
        i: usize,
        fn word(r: *Reader) u64 {
            const n = std.mem.readInt(u64, r.b[r.i..][0..8], .little);
            r.i += 8;
            return n;
        }
        fn number(r: *Reader) f64 {
            return @bitCast(r.word());
        }
    };
    fn checksum(data: []const u8) u32 {
        return std.hash.Crc32.hash(data);
    }

    pub fn Optimizer(comptime N: usize, comptime G: usize) type {
        if (N == 0 or G == 0 or G > N) @compileError("invalid optimizer dimensions");
        return struct {
            const Self = @This();
            pub const Config = struct {
                schema: u64,
                algorithm: Algorithm,
                schedule: Schedule,
                groups: [G]Group,
                momentum: f64 = 0,
                beta1: f64 = 0.9,
                beta2: f64 = 0.999,
                eps: f64 = 1e-8,
                clip: f64 = 0, // zero disables clipping
                fn check(c: *const Config) !void {
                    try c.schedule.check();
                    for ([_]f64{ c.momentum, c.beta1, c.beta2 }) |b| if (!finite(b) or b < 0 or b >= 1) return error.BadConfig;
                    if (!finite(c.eps) or c.eps <= 0 or !finite(c.clip) or c.clip < 0 or c.schema == 0) return error.BadConfig;
                    var lo: usize = 0;
                    for (c.groups, 0..) |g, j| {
                        if (g.key == 0 or g.end <= lo or g.end > N or !finite(g.lr_mul) or g.lr_mul <= 0 or
                            !finite(g.decay) or g.decay < 0 or !finite(c.schedule.peak * g.lr_mul)) return error.BadGroup;
                        for (c.groups[0..j]) |prev| if (prev.key == g.key) return error.BadGroup;
                        lo = g.end;
                    }
                    if (lo != N) return error.BadGroup;
                }
            };
            cfg: Config,
            theta: [N]f32,
            m: [N]f64 = @splat(0),
            v: [N]f64 = @splat(0),
            sum: [N]f64 = @splat(0),
            steps: u64 = 0,
            pending: u64 = 0,
            cursor: u64 = 0,
            rng: u64,

            pub fn init(cfg: Config, theta: [N]f32, seed: u64) !Self {
                const o = Self{ .cfg = cfg, .theta = theta, .rng = seed };
                try o.validate();
                return o;
            }
            fn validate(o: *const Self) !void {
                try o.cfg.check();
                if (o.pending > exact or o.pending > o.cursor or o.steps > o.cursor - o.pending or
                    (o.steps == 0 and o.cursor != o.pending)) return error.BadState;
                for (o.theta, o.m, o.v, o.sum) |x, m, v, a| {
                    if (!finite(x) or !finite(m) or !finite(v) or v < 0 or !finite(a) or
                        @abs(a) > real(o.pending) * @as(f64, std.math.floatMax(f32)) * (1 + 1e-6) or
                        (o.steps == 0 and (m != 0 or v != 0)) or (o.cfg.algorithm == .sgd and v != 0))
                        return error.BadState;
                }
            }
            // One slice per group, each containing a mean gradient.
            pub fn add(o: *Self, grads: [G][]const f32, count: u64, next_rng: u64) !void {
                if (count == 0 or count > exact - o.pending) return error.BadCount;
                const cursor = try std.math.add(u64, o.cursor, count);
                var lo: usize = 0;
                for (o.cfg.groups, grads) |g, values| {
                    if (values.len != g.end - lo) return error.Shape;
                    for (values) |x| if (!finite(x)) return error.NonFinite;
                    lo = g.end;
                }
                lo = 0;
                for (o.cfg.groups, grads) |g, values| {
                    for (o.sum[lo..g.end], values) |*a, x| a.* += real(count) * @as(f64, x);
                    lo = g.end;
                }
                o.pending += count;
                o.cursor = cursor;
                o.rng = next_rng;
            }
            pub fn collect(o: *Self, result: anytype, slots: [G]usize, count: u64, next_rng: u64) !void {
                var grads: [G][]const f32 = undefined;
                for (slots, 0..) |slot, j| {
                    for (slots[0..j]) |prev| if (prev == slot) return error.Duplicate;
                    grads[j] = try result.grad(slot);
                }
                try o.add(grads, count, next_rng);
            }
            pub fn step(o: *Self) !Report {
                if (o.pending == 0) return error.Empty;
                const t = try std.math.add(u64, o.steps, 1);
                const n = real(o.pending);
                const c = &o.cfg;
                const lr = c.schedule.rate(o.steps);
                var sq: f64 = 0;
                for (o.sum) |a| {
                    const d = a / n;
                    sq += d * d;
                }
                const norm = @sqrt(sq);
                if (!finite(norm) or !finite(lr)) return error.NonFinite;
                const scale = if (c.clip > 0 and norm > c.clip) c.clip / norm else 1;
                const bc1 = correction(c.beta1, t);
                const bc2 = correction(c.beta2, t);
                // Stage all three arrays. No writes to persistent state until every
                // group passes, including the final f32 representability check.
                var weights: [N]f32 = undefined;
                var first: [N]f64 = undefined;
                var second: [N]f64 = undefined;
                var lo: usize = 0;
                for (c.groups) |g| {
                    const eta = lr * g.lr_mul;
                    for (lo..g.end) |i| {
                        const x: f64 = o.theta[i];
                        const clipped = (o.sum[i] / n) * scale;
                        const d = if (c.algorithm == .adamw) clipped else clipped + g.decay * x;
                        var direction: f64 = undefined;
                        if (c.algorithm == .sgd) {
                            first[i] = c.momentum * o.m[i] + d;
                            second[i] = 0;
                            direction = first[i];
                        } else {
                            first[i] = c.beta1 * o.m[i] + (1 - c.beta1) * d;
                            second[i] = c.beta2 * o.v[i] + (1 - c.beta2) * d * d;
                            direction = (first[i] / bc1) / (@sqrt(second[i] / bc2) + c.eps);
                            if (c.algorithm == .adamw) direction += g.decay * x;
                        }
                        const y = x - eta * direction;
                        if (!finite(first[i]) or !finite(second[i]) or !finite(direction) or !finite(y) or @abs(y) > std.math.floatMax(f32))
                            return error.NonFinite;
                        weights[i] = @floatCast(y);
                    }
                    lo = g.end;
                }
                const rep = Report{ .step = t, .samples = o.pending, .lr = lr, .norm = norm, .scale = scale };
                o.theta = weights;
                o.m = first;
                o.v = second;
                o.steps = t;
                o.pending = 0;
                @memset(&o.sum, 0);
                return rep;
            }

            const prefix = (17 + 4 * G) * 8;
            pub const bytes = prefix + 32 + 28 * N + 4;
            fn header(c: *const Config) [prefix]u8 {
                var data: [prefix]u8 = undefined;
                var w = Writer{ .b = &data };
                w.word(0x3154504f47495a); // ZIGOPT1 followed by zero
                w.word(1);
                w.word(N);
                w.word(G);
                w.word(c.schema);
                w.word(@intFromEnum(c.algorithm));
                const s = c.schedule;
                w.word(@intFromEnum(s.curve));
                w.number(s.peak);
                w.number(s.floor);
                w.word(s.warm);
                w.word(s.span);
                w.number(s.gamma);
                for ([_]f64{ c.momentum, c.beta1, c.beta2, c.eps, c.clip }) |x| w.number(x);
                for (c.groups) |g| {
                    w.word(g.key);
                    w.word(g.end);
                    w.number(g.lr_mul);
                    w.number(g.decay);
                }
                std.debug.assert(w.i == prefix);
                return data;
            }
            pub fn encode(o: *const Self, out: *[bytes]u8) !void {
                try o.validate();
                out[0..prefix].* = header(&o.cfg);
                var w = Writer{ .b = out, .i = prefix };
                w.word(o.steps);
                w.word(o.pending);
                w.word(o.cursor);
                w.word(o.rng);
                for (o.theta) |x| {
                    std.mem.writeInt(u32, out[w.i..][0..4], @bitCast(x), .little);
                    w.i += 4;
                }
                for (o.m) |x| w.number(x);
                for (o.v) |x| w.number(x);
                for (o.sum) |x| w.number(x);
                std.debug.assert(w.i == bytes - 4);
                std.mem.writeInt(u32, out[bytes - 4 ..], checksum(out[0 .. bytes - 4]), .little);
            }
            pub fn restore(o: *Self, data: []const u8) !void {
                if (data.len != bytes) return error.Length;
                if (checksum(data[0 .. bytes - 4]) != std.mem.readInt(u32, data[bytes - 4 ..][0..4], .little)) return error.Checksum;
                if (!std.mem.eql(u8, data[0..prefix], &header(&o.cfg))) return error.Incompatible;
                var r = Reader{ .b = data, .i = prefix };
                var tmp = Self{ .cfg = o.cfg, .theta = undefined, .rng = 0 };
                tmp.steps = r.word();
                tmp.pending = r.word();
                tmp.cursor = r.word();
                tmp.rng = r.word();
                for (&tmp.theta) |*x| {
                    x.* = @bitCast(std.mem.readInt(u32, data[r.i..][0..4], .little));
                    r.i += 4;
                }
                for (&tmp.m) |*x| x.* = r.number();
                for (&tmp.v) |*x| x.* = r.number();
                for (&tmp.sum) |*x| x.* = r.number();
                try tmp.validate();
                o.* = tmp;
            }
            pub fn save(o: *const Self, dir: std.fs.Dir, path: []const u8) !void {
                var data: [bytes]u8 = undefined;
                try o.encode(&data);
                var buf: [4096]u8 = undefined;
                var af = try dir.atomicFile(path, .{ .write_buffer = &buf });
                defer af.deinit();
                try af.file_writer.interface.writeAll(&data);
                try af.flush();
                try af.file_writer.file.sync();
                try af.finish();
            }
            pub fn load(o: *Self, dir: std.fs.Dir, path: []const u8) !void {
                var data: [bytes + 1]u8 = undefined;
                const file = try dir.openFile(path, .{});
                defer file.close();
                const n = try file.readAll(&data);
                try o.restore(data[0..n]);
            }
        };
    }
};

// NHWC images, HWIO filters. Square geometry for the prototype.
fn Conv(comptime side: usize, comptime ci: usize, comptime co: usize, comptime k: usize, comptime stride: usize, comptime padding: usize, comptime dilation: usize) type {
    if (side == 0 or ci == 0 or co == 0 or k == 0 or stride == 0 or dilation == 0) @compileError("empty convolution geometry");
    const wide = side + 2 * padding;
    const span = 1 + (k - 1) * dilation;
    if (span > wide) @compileError("kernel exceeds padded input");
    const V = @Vector(co, f32);
    return struct {
        const out = 1 + (wide - span) / stride;
        const inputs = side * side * ci;
        const outputs = out * out * co;
        const weights = k * k * ci * co;
        fn apply(comptime mode: Phase, d: []f32, a: []const f32, b: []const f32, accum: bool) void {
            // eval: d=Y, a=X, b=W. left: d=dX, a=dY, b=W. right: d=dW, a=dY, b=X.
            const n = if (mode == .eval) a.len / inputs else a.len / outputs;
            std.debug.assert(a.len == n * (if (mode == .eval) inputs else outputs));
            std.debug.assert(b.len == if (mode == .right) n * inputs else weights);
            std.debug.assert(d.len == switch (mode) {
                .eval => n * outputs,
                .left => n * inputs,
                .right => weights,
                else => unreachable,
            });
            if (mode != .eval and !accum) @memset(d, 0);
            const x = if (mode == .eval) a else b;
            for (0..n) |sample| {
                var tile: [wide * wide * ci]f32 = @splat(0);
                if (mode != .left) for (0..side) |r| {
                    const start = ((r + padding) * wide + padding) * ci;
                    @memcpy(tile[start..][0 .. side * ci], x[sample * inputs + r * side * ci ..][0 .. side * ci]);
                };
                if (mode == .right) {
                    // Keep one vector of filter derivatives in registers for each tap.
                    for (0..k * k * ci) |t| {
                        const base = (t / (k * ci) * wide + t / ci % k) * dilation * ci + t % ci;
                        var g: V = d[t * co ..][0..co].*;
                        for (0..out) |i| for (0..out) |j| {
                            const v: V = @splat(tile[base + (i * wide + j) * stride * ci]);
                            const dy: V = a[sample * outputs + (i * out + j) * co ..][0..co].*;
                            g = @mulAdd(V, v, dy, g);
                        };
                        d[t * co ..][0..co].* = g;
                    }
                } else {
                    for (0..out) |i| for (0..out) |j| {
                        const off = sample * outputs + (i * out + j) * co;
                        var y: V = @splat(0);
                        inline for (0..k * k * ci) |t| {
                            const idx = (i * wide + j) * stride * ci + (t / (k * ci) * wide + t / ci % k) * dilation * ci + t % ci;
                            const w: V = b[t * co ..][0..co].*;
                            if (mode == .eval) y = @mulAdd(V, @as(V, @splat(tile[idx])), w, y) else tile[idx] += @reduce(.Add, w * @as(V, a[off..][0..co].*));
                        }
                        if (mode == .eval) d[off..][0..co].* = y;
                    };
                    if (mode == .left) for (0..side) |r| for (0..side * ci) |j| {
                        d[sample * inputs + r * side * ci + j] += tile[((r + padding) * wide + padding) * ci + j];
                    };
                }
            }
        }
    };
}
const PoolKind = enum { max_relu, average };
fn Pool(comptime side: usize, comptime channels: usize, comptime k: usize, comptime stride: usize, comptime kind: PoolKind) type {
    if (k == 0 or stride == 0 or k > side or channels == 0) @compileError("invalid pool");
    const V = @Vector(channels, f32);
    return struct {
        const out = (side - k) / stride + 1;
        const inputs = side * side * channels;
        const outputs = out * out * channels;
        fn apply(comptime back: bool, d: []f32, a: []const f32, saved: []const f32, accum: bool) void {
            const x = if (back) saved else a;
            const n = x.len / inputs;
            std.debug.assert(x.len == n * inputs and d.len == n * (if (back) inputs else outputs));
            if (back) std.debug.assert(a.len == n * outputs);
            if (back and !accum) @memset(d, 0);
            const zero: V = @splat(0);
            for (0..n) |s| for (0..out) |i| for (0..out) |j| {
                const off = s * outputs + (i * out + j) * channels;
                const base = s * inputs + (i * side + j) * stride * channels;
                var y = zero;
                inline for (0..k * k) |t| {
                    const at = base + (t / k * side + t % k) * channels;
                    const v: V = x[at..][0..channels].*;
                    y = if (kind == .max_relu) @max(y, v) else y + v;
                }
                const div: V = @splat(@floatFromInt(k * k));
                if (!back) {
                    d[off..][0..channels].* = if (kind == .max_relu) y else y / div;
                } else {
                    const dy: V = a[off..][0..channels].*;
                    var remaining = @select(f32, y > zero, dy, zero);
                    inline for (0..k * k) |t| {
                        const at = base + (t / k * side + t % k) * channels;
                        const hit = @as(V, x[at..][0..channels].*) == y;
                        const give = if (kind == .max_relu) @select(f32, hit, remaining, zero) else dy / div;
                        d[at..][0..channels].* = @as(V, d[at..][0..channels].*) + give;
                        remaining = @select(f32, hit, zero, remaining);
                    }
                }
            };
        }
    };
}
const C = Conv(28, 1, 8, 5, 1, 2, 1);
const P = Pool(C.out, 8, 2, 2, .max_relu);
fn spatial(t: *Tape, x: Id, w: Id, bias: Id) !Id {
    const image = try t.read(x);
    const kernel = try t.read(w);
    const shift = try t.read(bias);
    if (image.st.data.len != Batch * C.inputs or kernel.st.data.len != C.weights or shift.st.data.len != 8) return error.Shape;
    var raw = try Tensor.zeros(t.a, &.{ Batch, C.out, C.out, 8 });
    defer raw.deinit();
    C.apply(.eval, raw.st.data, image.st.data, kernel.st.data, false);
    const z = try t.publish(.{ .op = .conv, .a = x.i, .b = w.i }, raw, true, null);
    var biased = try Tensor.zeros(t.a, &.{ Batch, C.out, C.out, 8 });
    defer biased.deinit();
    for (biased.st.data, 0..) |*v, i| v.* = raw.st.data[i] + shift.st.data[i % 8];
    const u = try t.publish(.{ .op = .channel, .a = z.i, .b = bias.i }, biased, true, null);
    var pooled = try Tensor.zeros(t.a, &.{ Batch, P.outputs });
    defer pooled.deinit();
    P.apply(false, pooled.st.data, biased.st.data, &.{}, false);
    return t.publish(.{ .op = .pool, .a = u.i }, pooled, true, null);
}

const use_cnn = true;

const D = 784;
const H = if (use_cnn) 8 else 64;
const Features = if (use_cnn) P.outputs else H;
const Classes = 10;
const Batch = 128;
const Fit = 55000;
const Dev = 5000;
const Epochs = 8;
const Steps = (Fit + Batch - 1) / Batch;
const W = if (use_cnn) C.weights else D * H;
const B1 = W + H;
const W2 = B1 + Features * Classes;
const Params = W2 + Classes;
const Adam = opt.Optimizer(Params, 4);
fn asReal(n: usize) f64 {
    return @floatFromInt(n);
}
fn be(b: []const u8, i: usize) usize {
    return std.mem.readInt(u32, b[i..][0..4], .big);
}
const Data = struct {
    pixels: []const u8,
    labels: []const u8,
    fn parse(images: []const u8, labels: []const u8, expected: usize) !Data {
        if (images.len < 16 or labels.len < 8) return error.ShortHeader;
        if (be(images, 0) != 2051 or be(labels, 0) != 2049) return error.BadMagic;
        if (be(images, 8) != 28 or be(images, 12) != 28) return error.Geometry;
        const n = be(images, 4);
        if (n == 0 or n != expected or n != be(labels, 4)) return error.RecordCount;
        if (images.len - 16 != try std.math.mul(usize, n, D) or labels.len - 8 != n) return error.Payload;
        for (labels[8..]) |y| if (y >= Classes) return error.Label;
        return .{ .pixels = images[16..], .labels = labels[8..] };
    }
    fn gather(data: Data, ids: []const usize, x: []f32, y: []u8) !void {
        if (ids.len == 0 or ids.len > Batch or x.len != Batch * D or y.len != Batch) return error.BatchSize;
        for (ids, 0..) |id, i| {
            if (id >= data.labels.len) return error.Sample;
            y[i] = data.labels[id];
            for (data.pixels[id * D ..][0..D], x[i * D ..][0..D]) |u, *v| v.* = @as(f32, @floatFromInt(u)) * (1.0 / 255.0);
        }
        @memset(x[ids.len * D ..], 0);
        @memset(y[ids.len..], 0);
    }
};
const Files = struct {
    images: []u8,
    labels: []u8,
    data: Data,
    fn open(a: A, dir: std.fs.Dir, comptime name: []const u8, n: usize) !Files {
        const images = try dir.readFileAlloc(a, name ++ "-images-idx3-ubyte", 16 + n * D);
        errdefer a.free(images);
        const labels = try dir.readFileAlloc(a, name ++ "-labels-idx1-ubyte", 8 + n);
        errdefer a.free(labels);
        return .{ .images = images, .labels = labels, .data = try Data.parse(images, labels, n) };
    }
    fn close(f: Files, a: A) void {
        a.free(f.images);
        a.free(f.labels);
    }
};
const Stats = struct {
    total: f64 = 0,
    n: usize = 0,
    correct: usize = 0,
    cm: [Classes][Classes]usize = @splat(@splat(0)),
    fn mean(s: *const Stats) f64 {
        return s.total / asReal(s.n);
    }
    fn print(s: *const Stats, name: []const u8) void {
        std.debug.print("{s} CE={d:.6} acc={d:.3}% {d}/{d} ", .{ name, s.mean(), 100 * asReal(s.correct) / asReal(s.n), s.correct, s.n });
    }
};
// z contains raw scores. Only y.len rows are active.
fn crossEntropy(z: []const f32, y: []const u8, grad: ?[]f32, stats: *Stats) !f64 {
    if (y.len == 0 or z.len % Classes != 0 or y.len > z.len / Classes) return error.BatchSize;
    if (grad) |g| {
        if (g.len != z.len) return error.Shape;
        @memset(g, 0);
    }
    var loss: f64 = 0;
    for (y, 0..) |label, i| {
        if (label >= Classes) return error.Label;
        const row = z[i * Classes ..][0..Classes];
        var best: usize = 0;
        for (row, 0..) |v, j| {
            if (!std.math.isFinite(v)) return error.NonFinite;
            if (v > row[best]) best = j;
        }
        const mx: f64 = row[best];
        var ex: [Classes]f64 = undefined;
        var den: f64 = 0;
        for (row, 0..) |v, j| {
            ex[j] = @exp(@as(f64, v) - mx);
            den += ex[j];
        }
        loss += (mx - @as(f64, row[label])) + @log(den);
        if (grad) |g| for (ex, 0..) |e, j| {
            const target: f64 = if (j == label) 1 else 0;
            g[i * Classes + j] = @floatCast((e / den - target) / asReal(y.len));
        };
        stats.cm[label][best] += 1;
        stats.correct += @intFromBool(label == best);
    }
    stats.total += loss;
    stats.n += y.len;
    return loss / asReal(y.len);
}
fn replay(s: *Session, y: []const u8, training: bool, stats: *Stats) !?Result {
    s.epoch = try std.math.add(u64, s.epoch, 1);
    const p = s.p;
    var loss: f64 = 0;
    for (p.code[0..p.pc]) |u| {
        if (u.phase == .seed) {
            loss = try crossEntropy(s.b[p.root], y, if (training) s.b[u.dst] else null, stats);
            if (!training) return null;
        } else try execute(p, u, &s.b, s.temp);
    }
    return Result{ .owner = s, .epoch = s.epoch, .loss = @floatCast(loss) };
}
fn xavier(dst: []f32, fan: usize, random: std.Random) void {
    const bound: f32 = @sqrt(6.0 / @as(f32, @floatFromInt(fan)));
    for (dst) |*x| x.* = (2 * random.float(f32) - 1) * bound;
}
fn setup(o: *Adam) !void {
    o.* = try Adam.init(.{
        .schema = if (use_cnn) 28582108 else 784641008,
        .algorithm = .adamw,
        .clip = 5,
        .schedule = .{ .curve = .cosine, .peak = 0.003, .floor = 0.0002, .warm = 100, .span = Epochs * Steps - 101 },
        .groups = .{ .{ .key = 101, .end = W, .decay = 0.01 }, .{ .key = 102, .end = B1 }, .{ .key = 201, .end = W2, .decay = 0.01 }, .{ .key = 202, .end = Params } },
    }, @splat(0), 777);
    var gen = std.Random.DefaultPrng.init(313);
    xavier(o.theta[0..W], if (use_cnn) 25 * 9 else D + H, gen.random());
    xavier(o.theta[B1..W2], Features + Classes, gen.random());
}
fn portsFor(o: *Adam, x: []f32) [5]Port {
    return .{
        .{ .slot = 0, .dims = if (use_cnn) &.{ Batch, 28, 28, 1 } else &.{ Batch, D }, .data = x },
        .{ .slot = 1, .dims = if (use_cnn) &.{ 5, 5, 1, 8 } else &.{ D, H }, .data = o.theta[0..W] },
        .{ .slot = 2, .dims = &.{H}, .data = o.theta[W..B1] },
        .{ .slot = 3, .dims = &.{ Features, Classes }, .data = o.theta[B1..W2] },
        .{ .slot = 4, .dims = &.{Classes}, .data = o.theta[W2..] },
    };
}
fn compileModel(a: A, ports: *const [5]Port) !Plan {
    var tape = Tape.init(a);
    defer tape.deinit();
    var ids: [5]Id = undefined;
    for (ports, 0..) |port, i| ids[i] = try input(&tape, port.dims, port.data, i != 0);
    const hidden = if (use_cnn) try spatial(&tape, ids[0], ids[1], ids[2]) else try tape.tanhAct(try tape.binary(.add, try tape.mm(ids[0], ids[1]), ids[2]));
    const logits = try tape.binary(.add, try tape.mm(hidden, ids[3]), ids[4]);
    return Plan.lower(&tape, logits, ids[1..]);
}
fn pass(data: Data, ids: []const usize, s: *Session, o: ?*Adam) !Stats {
    var metrics = Stats{};
    var y: [Batch]u8 = undefined;
    var start: usize = 0;
    while (start < ids.len) : (start += Batch) {
        const rows = ids[start..@min(start + Batch, ids.len)];
        try data.gather(rows, s.b[0], &y);
        const result = try replay(s, y[0..rows.len], o != null, &metrics);
        if (o) |model| {
            try model.collect(result.?, .{ 1, 2, 3, 4 }, rows.len, model.rng);
            _ = try model.step();
        }
    }
    if (metrics.n == 0) return error.Empty;
    return metrics;
}
fn identity(ids: []usize) void {
    for (ids, 0..) |*id, i| id.* = i;
}
fn experiment(comptime mode: ModeHP) !void {
    const checkpoint = "hp-" ++ @tagName(mode) ++ ".bin";
    const a = std.heap.page_allocator;
    const dir = std.fs.cwd();
    const files = try Files.open(a, dir, "train", Fit + Dev);
    defer files.close(a);
    const ids = try a.alloc(usize, Fit + Dev);
    defer a.free(ids);
    identity(ids);
    var split = std.Random.DefaultPrng.init(2026);
    split.random().shuffle(usize, ids);
    const order = try a.alloc(usize, Fit);
    defer a.free(order);
    const o = try a.create(Adam);
    defer a.destroy(o);
    try setup(o);
    const x = try a.alloc(f32, Batch * D);
    defer a.free(x);
    @memset(x, 0);
    const pool = try a.alloc(f32, if (mode == .baseline) 0 else windows * 8);
    defer a.free(pool);
    @memset(pool, 0);
    const tags = try a.alloc(u8, switch (mode) {
        .baseline => 0,
        .byte => windows * 8,
        .fast => windows * 2,
    });
    defer a.free(tags);
    const ports = if (mode == .baseline) portsFor(o, x) else [3]Port{
        .{ .slot = 0, .dims = &.{ Batch, Features }, .data = pool },
        .{ .slot = 1, .dims = &.{ Features, Classes }, .data = o.theta[B1..W2] },
        .{ .slot = 2, .dims = &.{Classes}, .data = o.theta[W2..] },
    };
    const plan = if (mode == .baseline) try compileModel(a, &ports) else try headPlan(a, &ports);
    const work = try a.alignedAlloc(f32, .@"64", plan.floats);
    defer a.free(work);
    var s = try Session.bind(&plan, &ports, work);
    std.debug.print("{s} plan floats={d} pool bytes={d} tag bytes={d} total bytes={d}\n", .{ @tagName(mode), plan.floats, pool.len * 4, tags.len, 4 * (plan.floats + pool.len) + tags.len });
    var best = std.math.inf(f64);
    var chosen: usize = 0;
    var timer = try std.time.Timer.start();
    var ns_fit: u64 = 0;
    var ns_dev: u64 = 0;
    for (0..Epochs) |epoch| {
        @memcpy(order, ids[0..Fit]);
        var sampler = std.Random.DefaultPrng.init(o.rng + epoch);
        sampler.random().shuffle(usize, order);
        timer.reset();
        const fit = try runHP(mode, files.data, order, &s, o, x, pool, tags, true);
        ns_fit += timer.lap();
        const dev = try runHP(mode, files.data, ids[Fit..], &s, o, x, pool, tags, false);
        ns_dev += timer.read();
        std.debug.print("epoch {d} ", .{epoch + 1});
        fit.print("fit");
        dev.print("val");
        std.debug.print("\n", .{});
        if (dev.mean() < best) {
            try o.save(dir, checkpoint);
            best = dev.mean();
            chosen = epoch + 1;
        }
    }
    std.debug.print("fit ns={d} val ns={d}\n", .{ ns_fit, ns_dev });
    try o.load(dir, checkpoint);
    const check = try runHP(mode, files.data, ids[Fit..], &s, o, x, pool, tags, false);
    if (check.mean() != best or o.steps != chosen * Steps or o.cursor != chosen * Fit) return error.Restore;
    const held = try Files.open(a, dir, "t10k", 10000);
    defer held.close(a);
    const test_ids = ids[0..10000];
    identity(test_ids);
    const result = try runHP(mode, held.data, test_ids, &s, o, x, pool, tags, false);
    std.debug.print("selected={d} ", .{chosen});
    result.print("test");
    std.debug.print("\n", .{});
    for (result.cm) |row| std.debug.print("{any}\n", .{row});
}

fn dot64(x: []const f32, y: []const f32) f64 {
    var sum: f64 = 0;
    for (x, y) |a, b| sum += @as(f64, a) * b;
    return sum;
}
test "independent scalar geometry and every adjoint coordinate" {
    const K = Conv(5, 2, 3, 2, 2, 1, 2);
    try T.expect(K.out == 3);
    var x: [2 * K.inputs]f32 = undefined;
    var w: [K.weights]f32 = undefined;
    var dy: [2 * K.outputs]f32 = undefined;
    var y: [dy.len]f32 = undefined;
    var dx: [x.len]f32 = undefined;
    var dw: [w.len]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 16 - 0.375;
    for (&w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) / 8 - 0.625;
    for (&dy, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) / 8 - 0.375;
    K.apply(.eval, &y, &x, &w, false);
    K.apply(.left, &dx, &dy, &w, false);
    K.apply(.right, &dw, &dy, &x, false);
    for (0..2) |n| for (0..3) |i| for (0..3) |j| for (0..3) |c| {
        var expected: f64 = 0;
        for (0..2) |r| for (0..2) |s| for (0..2) |q| {
            const rr = 2 * i + 2 * r;
            const cc = 2 * j + 2 * s;
            if (rr == 0 or cc == 0 or rr > 5 or cc > 5) continue;
            expected += @as(f64, x[((n * 5 + rr - 1) * 5 + cc - 1) * 2 + q]) * w[((r * 2 + s) * 2 + q) * 3 + c];
        };
        try T.expectEqual(expected, @as(f64, y[((n * 3 + i) * 3 + j) * 3 + c]));
    };
    try T.expectEqual(dot64(&y, &dy), dot64(&x, &dx));
    try T.expectEqual(dot64(&y, &dy), dot64(&w, &dw));
    const h = 1.0 / 128.0;
    for ([_]struct { v: []f32, g: []const f32 }{ .{ .v = &x, .g = &dx }, .{ .v = &w, .g = &dw } }) |pair| {
        for (pair.v, pair.g) |*v, g| {
            const old = v.*;
            v.* = old + h;
            K.apply(.eval, &y, &x, &w, false);
            const hi = dot64(&y, &dy);
            v.* = old - h;
            K.apply(.eval, &y, &x, &w, false);
            const lo = dot64(&y, &dy);
            v.* = old;
            try T.expectEqual(@as(f64, g), (hi - lo) / (2 * h));
        }
    }
    const first = dw;
    K.apply(.right, &dw, &dy, &x, true);
    for (first, dw) |a, b| try T.expectEqual(2 * a, b);
}
test "asymmetric filter orientation and overlapping input scatter" {
    const K = Conv(3, 1, 1, 2, 1, 0, 1);
    var y: [4]f32 = undefined;
    const w = [_]f32{ 1, 2, 3, 4 };
    K.apply(.eval, &y, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, &w, false);
    try T.expectEqualSlices(f32, &.{ 37, 47, 67, 77 }, &y);
    var dx: [9]f32 = undefined;
    K.apply(.left, &dx, &.{ 1, 1, 1, 1 }, &w, false);
    try T.expectEqualSlices(f32, &.{ 1, 3, 2, 4, 10, 6, 3, 7, 4 }, &dx);
}
test "overlapping pool, first tie, ReLU at zero and average" {
    const K = Pool(3, 1, 2, 1, .max_relu);
    const x = [_]f32{ 1, 2, 3, 4, 9, 5, 6, 7, 8 };
    var y: [4]f32 = undefined;
    var dx: [9]f32 = undefined;
    K.apply(false, &y, &x, &.{}, false);
    try T.expectEqualSlices(f32, &.{ 9, 9, 9, 9 }, &y);
    K.apply(true, &dx, &.{ 1, 2, 3, 4 }, &x, false);
    try T.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 10, 0, 0, 0, 0 }, &dx);
    const U = Pool(2, 1, 2, 2, .max_relu);
    U.apply(true, &y, &.{7}, &.{ 3, 3, 1, 2 }, false);
    try T.expectEqualSlices(f32, &.{ 7, 0, 0, 0 }, &y);
    U.apply(true, &y, &.{7}, &.{ -1, 0, -3, 0 }, false);
    try T.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &y);
    const Avg = Pool(3, 1, 2, 1, .average);
    Avg.apply(false, &y, &x, &.{}, false);
    try T.expectEqualSlices(f32, &.{ 4, 4.75, 6.5, 7.25 }, &y);
    Avg.apply(true, &dx, &.{ 1, 1, 1, 1 }, &x, false);
    try T.expectEqualSlices(f32, &.{ 0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25 }, &dx);
}
test "one impulse through the full CNN and four gradients" {
    if (!use_cnn) return error.SkipZigTest;
    const a = T.allocator;
    const o = try a.create(Adam);
    defer a.destroy(o);
    try setup(o);
    @memset(&o.theta, 0);
    const feature = (1 * 14 + 1) * 8;
    o.theta[0] = 1;
    o.theta[B1 + feature * Classes] = 1;
    const x = try a.alloc(f32, Batch * D);
    defer a.free(x);
    @memset(x, 0);
    x[0] = 1;
    const ports = portsFor(o, x);
    const p = try compileModel(a, &ports);
    const work = try a.alignedAlloc(f32, .@"64", p.floats);
    defer a.free(work);
    var s = try Session.bind(&p, &ports, work);
    var stats = Stats{};
    const r = (try replay(&s, &.{0}, true, &stats)).?;
    const target: f32 = -9.0 / (std.math.e + 9.0);
    try T.expectApproxEqAbs(@log(1 + 9 / @as(f64, std.math.e)), stats.mean(), 1e-6);
    for ([_]usize{ 0, 0, feature * Classes, 0 }, 1..) |idx, slot|
        try T.expectApproxEqAbs(target, (try r.grad(slot))[idx], 1e-6);
    try T.expectEqual(@as(f32, 0), (try r.grad(1))[8]);
    try T.expectEqual(@as(f32, 0), (try r.grad(3))[0]);
    try o.collect(r, .{ 1, 2, 3, 4 }, 1, o.rng);
    _ = try o.step();
    var val = Stats{};
    try T.expect(try replay(&s, &.{0}, false, &val) == null);
    try T.expect(val.mean() < stats.mean());
    try T.expect(o.steps == 1);
}

const Vec = @Vector(8, f32);
const Mask = @Vector(8, bool);
const Ind = @Vector(8, u8);
const rowsN = Batch * 784;
const windows = Batch * 196;
const zeros8: Vec = @splat(0);
const ModeHP = enum { baseline, fast, byte };
fn ld(x: []const f32, i: usize) Vec {
    return x[i..][0..8].*;
}
fn putVec(x: []f32, i: usize, v: Vec) void {
    x[i..][0..8].* = v;
}
fn padded(q: *[1024]f32, x: []const f32) void {
    @memset(q, 0);
    for (0..28) |i| @memcpy(q[(i + 2) * 32 + 2 ..][0..28], x[i * 28 ..][0..28]);
}
// Eight independent vector accumulators in a 2 by 4 rectangle.
inline fn block(q: *const [1024]f32, at: usize, w: []const f32) [8]Vec {
    @setEvalBranchQuota(5000);
    var sums: [8]Vec = @splat(zeros8);
    inline for (0..25) |t| {
        const weight = ld(w, t * 8);
        inline for (0..8) |j| {
            const scalar = q[at + t / 5 * 32 + t % 5 + j / 4 * 32 + j % 4];
            sums[j] = @mulAdd(Vec, @as(Vec, @splat(scalar)), weight, sums[j]);
        }
    }
    return sums;
}
fn record(comptime mode: ModeHP, tags: []u8, i: usize, id: Ind) void {
    if (mode == .byte) {
        tags[8 * i ..][0..8].* = id;
    } else {
        const one: Ind = @splat(1);
        const two: Ind = @splat(2);
        tags[2 * i] = @bitCast((id & one) == one);
        tags[2 * i + 1] = @bitCast((id & two) == two);
    }
}
fn matches(comptime mode: ModeHP, tags: []const u8, i: usize, comptime tap: usize) Mask {
    if (mode == .byte) return @as(Ind, tags[8 * i ..][0..8].*) == @as(Ind, @splat(tap));
    const l = tags[2 * i];
    const h = tags[2 * i + 1];
    return @bitCast((if (tap & 1 == 0) ~l else l) & (if (tap & 2 == 0) ~h else h));
}
fn direct(comptime fused: bool, comptime mode: ModeHP, comptime save: bool, x: []const f32, w: []const f32, bias: []const f32, d: []f32, tags: []u8) void {
    for (0..x.len / 784) |n| {
        var q: [1024]f32 = undefined;
        padded(&q, x[n * 784 ..]);
        for (0..14) |i| for (0..7) |j| {
            const acc = block(&q, 2 * i * 32 + 4 * j, w);
            if (fused) {
                inline for (0..2) |u| {
                    var best = zeros8;
                    var id: Ind = @splat(0);
                    inline for (0..4) |t| {
                        const z = acc[t / 2 * 4 + u * 2 + t % 2] + ld(bias, 0);
                        const win = z > best;
                        best = @select(f32, win, z, best);
                        if (save) id = @select(u8, win, @as(Ind, @splat(t)), id);
                    }
                    const idx = n * 196 + i * 14 + j * 2 + u;
                    putVec(d, idx * 8, best);
                    if (save) record(mode, tags, idx, id);
                }
            } else {
                inline for (0..8) |u| putVec(d, 8 * (n * 784 + (2 * i + u / 4) * 28 + 4 * j + u % 4), acc[u]);
            }
        };
    }
}
// A is row-major [m,25]. W is [25,8]. m is a multiple of 8.
fn skinny(a: []const f32, w: []const f32, d: []f32) void {
    for (0..a.len / (25 * 8)) |i| {
        var y: [8]Vec = @splat(zeros8);
        for (0..25) |k| {
            const b = ld(w, k * 8);
            inline for (0..8) |r| y[r] = @mulAdd(Vec, @as(Vec, @splat(a[(i * 8 + r) * 25 + k])), b, y[r]);
        }
        inline for (0..8) |r| putVec(d, (i * 8 + r) * 8, y[r]);
    }
}
// One image is divisible into seven panels of 112 rows each.
fn columns(comptime full: bool, x: []const f32, w: []const f32, d: []f32, col: []f32) void {
    for (0..x.len / 784) |n| {
        var q: [1024]f32 = undefined;
        padded(&q, x[n * 784 ..]);
        for (0..7) |panel| {
            const first = n * 784 + panel * 112;
            const a = if (full) col[first * 25 ..][0 .. 112 * 25] else col[0 .. 112 * 25];
            for (0..112) |r| {
                const base = (panel * 4 + r / 28) * 32 + r % 28;
                inline for (0..5) |h| @memcpy(a[r * 25 + h * 5 ..][0..5], q[base + h * 32 ..][0..5]);
            }
            if (!full) skinny(a, w, d[first * 8 ..][0 .. 112 * 8]);
        }
    }
    if (full) skinny(col[0 .. x.len * 25], w, d);
}
// Reconstruct one image of dU at a time, then reduce in original order.
fn backwardHP(comptime mode: ModeHP, x: []const f32, pool: []const f32, tags: []const u8, dp: []const f32, dw: []f32, db: []f32) void {
    @memset(dw, 0);
    var bias = zeros8;
    for (0..x.len / 784) |n| {
        var q: [1024]f32 = undefined;
        padded(&q, x[n * 784 ..]);
        var du: [784]Vec = undefined;
        for (0..196) |u| {
            const idx = n * 196 + u;
            const g = @select(f32, ld(pool, idx * 8) > zeros8, ld(dp, idx * 8), zeros8);
            inline for (0..4) |t| {
                const pos = (u / 14 * 2 + t / 2) * 28 + u % 14 * 2 + t % 2;
                du[pos] = @select(f32, matches(mode, tags, idx, t), g, zeros8);
            }
        }
        for (&du) |v| bias += v;
        for (0..5) |r| {
            var sums: [5]Vec = undefined;
            inline for (0..5) |c| sums[c] = ld(dw, (r * 5 + c) * 8);
            for (0..28) |i| for (0..28) |j| {
                const g = du[i * 28 + j];
                inline for (0..5) |c| {
                    const xv: Vec = @splat(q[(i + r) * 32 + j + c]);
                    sums[c] = @mulAdd(Vec, xv, g, sums[c]);
                }
            };
            inline for (0..5) |c| putVec(dw, (r * 5 + c) * 8, sums[c]);
        }
    }
    putVec(db, 0, bias);
}

fn runHP(comptime mode: ModeHP, data: Data, ids: []const usize, s: *Session, o: *Adam, x: []f32, pool: []f32, tags: []u8, train: bool) !Stats {
    if (mode == .baseline) return pass(data, ids, s, if (train) o else null);
    var metrics = Stats{};
    var y: [Batch]u8 = undefined;
    var start: usize = 0;
    while (start < ids.len) : (start += Batch) {
        const rows = ids[start..@min(start + Batch, ids.len)];
        try data.gather(rows, x, &y);
        if (train) direct(true, mode, true, x, o.theta[0..W], o.theta[W..B1], pool, tags) else direct(true, mode, false, x, o.theta[0..W], o.theta[W..B1], pool, tags);
        const result = try replay(s, y[0..rows.len], train, &metrics);
        if (train) {
            const r = result.?;
            var dw: [200]f32 = undefined;
            var db: [8]f32 = undefined;
            backwardHP(mode, x, pool, tags, try r.grad(0), &dw, &db);
            try o.add(.{ &dw, &db, try r.grad(1), try r.grad(2) }, rows.len, o.rng);
            _ = try o.step();
        }
    }
    if (metrics.n == 0) return error.Empty;
    return metrics;
}
fn headPlan(a: A, ports: *const [3]Port) !Plan {
    var tape = Tape.init(a);
    defer tape.deinit();
    var ids: [3]Id = undefined;
    for (ports, 0..) |p, i| ids[i] = try input(&tape, p.dims, p.data, true);
    const logits = try tape.binary(.add, try tape.mm(ids[0], ids[1]), ids[2]);
    return Plan.lower(&tape, logits, &ids);
}

pub fn main() !void {
    const a = std.heap.page_allocator;
    const args = try std.process.argsAlloc(a);
    defer std.process.argsFree(a, args);
    if (args.len != 2) return error.ChooseMode;
    if (std.mem.eql(u8, args[1], "bench")) return measure();
    inline for ([_]ModeHP{ .baseline, .fast, .byte }) |m| if (std.mem.eql(u8, args[1], @tagName(m))) return experiment(m);
    return error.ChooseMode;
}

const Variant = enum { original, tiled, full, panel };
fn rawConv(kind: Variant, x: []const f32, w: []const f32, y: []f32, col: []f32) void {
    switch (kind) {
        .original => C.apply(.eval, y, x, w, false),
        .tiled => direct(false, .fast, false, x, w, &.{}, y, &.{}),
        .full => columns(true, x, w, y, col),
        .panel => columns(false, x, w, y, col),
    }
}
fn measure() !void {
    const a = std.heap.page_allocator;
    const data = try Files.open(a, std.fs.cwd(), "train", Fit + Dev);
    defer data.close(a);
    const x = try a.alloc(f32, rowsN);
    defer a.free(x);
    const y = try a.alloc(f32, rowsN * 8);
    defer a.free(y);
    const ref = try a.alloc(f32, y.len);
    defer a.free(ref);
    const col = try a.alloc(f32, rowsN * 25);
    defer a.free(col);
    const o = try a.create(Adam);
    defer a.destroy(o);
    try setup(o);
    const w = o.theta[0..W];
    var ids: [Batch]usize = undefined;
    identity(&ids);
    var labels: [Batch]u8 = undefined;
    try data.data.gather(&ids, x, &labels);
    const kinds = [_]Variant{ .original, .tiled, .full, .panel };
    rawConv(.original, x, w, ref, col);
    for (kinds) |kind| {
        rawConv(kind, x, w, y, col);
        if (!std.mem.eql(f32, ref, y)) return error.Mismatch;
    }
    var ns: [4][20]u64 = undefined;
    var timer = try std.time.Timer.start();
    for (0..20) |r| for (0..4) |j| {
        const i = (j + r) % 4;
        timer.reset();
        for (0..4) |_| {
            rawConv(kinds[i], x, w, y, col);
            std.mem.doNotOptimizeAway(y.ptr);
        }
        ns[i][r] = timer.read();
        if (!std.mem.eql(f32, ref, y)) return error.Mismatch;
    };
    for (kinds, &ns) |kind, *times_ns| {
        std.mem.sort(u64, times_ns, {}, std.sort.asc(u64));
        const med = @as(f64, @floatFromInt(times_ns[9] + times_ns[10])) / 8.0;
        std.debug.print("{s} ns/batch={d:.1} logical GFLOP/s={d:.3}\n", .{ @tagName(kind), med, 2.0 * rowsN * 25 * 8 / med });
    }
}
test "raw exact and fused pooling parity for every lane, bias and weight" {
    const a = T.allocator;
    const count = 3;
    const x = try a.alloc(f32, count * 784);
    defer a.free(x);
    const ref = try a.alloc(f32, x.len * 8);
    defer a.free(ref);
    const out = try a.alloc(f32, ref.len);
    defer a.free(out);
    const col = try a.alloc(f32, x.len * 25);
    defer a.free(col);
    const p = try a.alloc(f32, count * 1568);
    defer a.free(p);
    const got = try a.alloc(f32, p.len);
    defer a.free(got);
    const dp = try a.alloc(f32, p.len);
    defer a.free(dp);
    var w: [200]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(71);
    const rng = prng.random();
    for (x) |*v| v.* = rng.float(f32);
    for (&w) |*v| v.* = rng.float(f32) - 0.5;
    for (dp) |*v| v.* = rng.float(f32) - 0.5;
    @memset(x[0..784], 0);
    const b = [_]f32{ 1, 0, -1, 0.2, 0.1, -0.5, 1, 0 };
    rawConv(.original, x, &w, ref, col);
    for ([_]Variant{ .tiled, .full, .panel }) |kind| {
        rawConv(kind, x, &w, out, col);
        try T.expectEqualSlices(f32, ref, out);
    }
    for (ref, 0..) |*v, i| v.* += b[i % 8];
    P.apply(false, p, ref, &.{}, false);
    P.apply(true, out, dp, ref, false);
    var expected: [200]f32 = undefined;
    C.apply(.right, &expected, out, x, false);
    var biases: [8]f32 = @splat(0);
    for (out, 0..) |v, i| biases[i % 8] += v;
    inline for ([_]ModeHP{ .byte, .fast }) |m| {
        var tags: [count * 1568]u8 = undefined;
        const dst = tags[0..if (m == .byte) p.len else p.len / 4];
        direct(true, m, true, x, &w, &b, got, dst);
        try T.expectEqualSlices(f32, p, got);
        var dw: [200]f32 = undefined;
        var db: [8]f32 = undefined;
        backwardHP(m, x, got, dst, dp, &dw, &db);
        try T.expectEqualSlices(f32, &expected, &dw);
        try T.expectEqualSlices(f32, &biases, &db);
        direct(true, m, false, x, &w, &b, got, &.{});
        try T.expectEqualSlices(f32, p, got);
    }
}
test "two bit winner codes exhaust all eight-lane patterns" {
    for (0..65536) |bits| {
        var ids: [8]u8 = undefined;
        for (&ids, 0..) |*v, i| v.* = @intCast((bits >> @intCast(i * 2)) & 3);
        var tags: [2]u8 = undefined;
        record(.fast, &tags, 0, ids);
        inline for (0..4) |t| {
            const mask = matches(.fast, &tags, 0, t);
            for (ids, 0..) |id, j| try T.expect(mask[j] == (id == t));
        }
    }
}
```
