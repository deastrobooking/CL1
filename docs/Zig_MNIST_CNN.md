# A native Zig convolutional network for MNIST

**A controlled comparison with our compiled MLP** · Zig 0.15.2 · CPU · handwritten digits

The convolutional network made **158 errors** on the 10,000-image MNIST test set. The original MLP made **283** under the same training protocol. That is 125 fewer errors, a gain of 1.25 percentage points in accuracy and a 44.2% relative reduction in errors. The CNN also used 68.8% fewer trainable parameters. Its cost shows up elsewhere. The training plan needs 15.29 times the temporary workspace, and its convolution applies the same small kernel hundreds of times per image.

This chapter builds both models from one source file. The first half develops the mathematics and the measurements. The final section contains the complete program, including the runtime, tape recorder, compiler, packed matrix kernel, spatial kernels, optimizer, IDX loader, tests and checkpoint reader. No earlier source file is required.

## Reading map

1. [Reproduce both runs](#1-reproduce-both-runs)
2. [What changed in the network](#2-what-changed-in-the-network)
3. [Conv2D geometry and indexing](#3-conv2d-geometry-and-indexing)
4. [Backpropagation through convolution](#4-backpropagation-through-convolution)
5. [Pooling and its derivatives](#5-pooling-and-its-derivatives)
6. [Compile the training graph](#6-compile-the-training-graph)
7. [Train and validate fairly](#7-train-and-validate-fairly)
8. [Compare the measured results](#8-compare-the-measured-results)
9. [Verify and optimize the implementation](#9-verify-and-optimize-the-implementation)
10. [Complete Zig source](#10-complete-zig-source)

## 1. Reproduce both runs

Use a fresh directory containing `Zig_MNIST_CNN.md`. The commands below target Bash on Linux. Set the stack limit before running, because the optimizer inherited fixed-size staging and checkpoint buffers from our earlier prototype. On a host with a lower hard limit, move those buffers to heap storage. The training program expects raw IDX files in its current working directory.

```sh
set -eu
ulimit -s 65536
zig version
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_MNIST_CNN.md > cnn.zig
zig fmt --check cnn.zig
zig test cnn.zig
zig test cnn.zig -O ReleaseSafe

# The only source change for the baseline is this compile-time switch.
sed 's/^const use_cnn = true;/const use_cnn = false;/' cnn.zig > mlp.zig
zig build-exe cnn.zig -O ReleaseFast -mcpu=native
zig build-exe mlp.zig -O ReleaseFast -mcpu=native
```

If you kept the four uncompressed files from the previous chapter, run the binaries in that directory. Otherwise the following commands obtain the same archives used here. The hashes are for the exact compressed files used in our runs.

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

Run the programs sequentially so they do not compete for the same CPU resources. The application prints to standard error. Keep the logs if you want to compare measurements.

```sh
./cnn 2>cnn.log
./mlp 2>mlp.log
cat cnn.log mlp.log
```

The two binaries write `cnn-best.bin` and `mlp-best.bin`. Repeating an experiment replaces its respective file. Each binary starts fresh. It restores the selected checkpoint inside the run before opening the official test data. The native CPU flag specializes the binary for the build machine. If performance comparisons matter, keep compiler version, target, host load and timing boundaries fixed.

## 2. What changed in the network

The baseline treats a digit as a 784-element vector. Its first hidden neuron owns 784 unrelated spatial coefficients. A stroke translated by one pixel reaches a different coefficient. The CNN learns a bank of eight local filters and applies the same bank at every location. Each filter can therefore receive evidence from many positions in one image.

| Stage | MLP | CNN |
|---|---|---|
| Input | [128,784] | [128,28,28,1] |
| Feature computation | Dense 784 → 64 | 5×5, stride 1, padding 2, 1 → 8 channels |
| Nonlinearity | Tanh | ReLU |
| Downsampling | None | 2×2 max pool, stride 2 |
| Classifier input | [128,64] | [128,14,14,8] interpreted as [128,1568] |
| Classifier | Dense 64 → 10 | Dense 1568 → 10 |
| Loss | Mean softmax cross-entropy | Same |

The hidden layers differ in locality, sharing, activation and downsampling. This experiment compares two complete architectures. A gain cannot be attributed uniquely to any single change. An ablation would replace one element at a time.

### Parameter arithmetic

For a convolution with \(C_i\) input channels, \(C_o\) output channels and a \(K_h\times K_w\) filter, the weight count is \(K_h K_w C_i C_o\). There is one bias per output channel. Increasing image dimensions changes how many times each filter is used without adding filter weights.

| Parameter group | MLP | CNN |
|---|---:|---:|
| Feature weights | 784 × 64 = 50,176 | 5 × 5 × 1 × 8 = 200 |
| Feature bias | 64 | 8 |
| Classifier weights | 64 × 10 = 640 | 14 × 14 × 8 × 10 = 15,680 |
| Classifier bias | 10 | 10 |
| **Total** | **50,890** | **15,898** |

The classifier owns 15,690 of the CNN's 15,898 parameters, about 98.7%. That is a useful clue for the next design. A second spatial block that increases channel count while reducing the grid can make the head smaller. A global average over just these eight shallow feature maps would remove almost all spatial arrangement before classification. That is a substantial representational change and needs its own experiment.

### Receptive field and translation

Let \(R_l\) be the side length of the receptive field at layer \(l\) and \(J_l\) the spacing between neighboring outputs in input coordinates. Starting with \(R_0=J_0=1\),

\[
R_l=R_{l-1}+(K_l-1)D_l J_{l-1},\qquad
J_l=S_l J_{l-1}.
\]

The convolution produces \((R,J)=(5,1)\). Pooling produces \((6,2)\). A pooled cell can depend on a 6×6 region of the original image. At an edge, part of that footprint contains padding. Adjacent pooling windows are disjoint in the feature map but their underlying input receptive fields overlap.

Away from boundaries a stride-one convolution translates its response with a translated input. A stride-two pool changes its sampling grid under a one-pixel shift. The dense head also assigns different weights to different spatial locations. This network can learn some tolerance to local motion, but it does not guarantee translation invariance.

## 3. Conv2D geometry and indexing

### Layout contract

The kernels use dense, contiguous **NHWC** images and **HWIO** weights. Indices start at zero. The final coordinate is contiguous in each array.

\[
\begin{aligned}
\operatorname{addr}_X(n,h,w,c)&=((nH+h)W+w)C_i+c,\\
\operatorname{addr}_K(r,s,c,f)&=((rK_w+s)C_i+c)C_o+f,\\
\operatorname{addr}_Y(n,i,j,f)&=((nH_o+i)W_o+j)C_o+f.
\end{aligned}
\]

For one pixel and one filter tap, the input value is a scalar. All eight weights for that input channel sit next to each other. A vector load and a scalar broadcast therefore update eight output channels at once. The output is already ordered for pooling. Flattening a contiguous pooled array uses feature index \((i\cdot14+j)8+f\). The pool writes directly into a two-dimensional allocation with this order.

Here **convolution stride** is the distance between window origins measured in pixels. A **tensor stride** is the memory displacement between adjacent logical coordinates. For a 28×28×8 contiguous feature map, moving one column advances eight scalar elements. A pool with horizontal stride two advances sixteen elements between window origins.

### Effective kernel, padding and output length

In one dimension let \(I\) denote input length, \(K\) kernel length, \(D\) dilation, \(S\) stride and \(P_-,P_+\) padding at either end. The sampled coordinates for origin \(i\) are \(iS-P_-+rD\) for \(0\le r<K\). The final tap is \(D(K-1)\) positions beyond the first.

\[
K_{\rm eff}=1+D(K-1),\qquad
O=1+\left\lfloor\frac{I+P_-+P_+-K_{\rm eff}}{S}\right\rfloor.
\]

This follows by requiring the last padded coordinate \((O-1)S+K_{\rm eff}-1\) to be less than the padded extent. Apply the formula independently to height and width. The source specializes square inputs and filters, identical axis settings and symmetric padding. It rejects zero dimensions, zero stride or dilation, and kernels larger than the padded input.

| Input | Kernel | Stride | Padding per side | Dilation | Effective kernel | Output |
|---:|---:|---:|---:|---:|---:|---:|
| 28 | 5 | 1 | 2 | 1 | 5 | 28 |
| 28 | 5 | 1 | 0 | 1 | 5 | 24 |
| 28 | 5 | 2 | 2 | 1 | 5 | 14 |
| 28 | 3 | 1 | 2 | 2 | 5 | 28 |
| 5 | 2 | 2 | 1 | 2 | 3 | 3 |

To target \(O=\lceil I/S\rceil\) with the minimum total padding, compute \(P=\max(0,(O-1)S+K_{\rm eff}-I)\). A common choice is \(P_-=\lfloor P/2\rfloor\), \(P_+=P-P_-\). For input 28, kernel 5 and stride 2, this gives a total of 3. Padding 1 before and 2 after gives the same output length as symmetric padding 2, but the window origins differ by one pixel. Shape parity alone cannot detect a shifted operator.

Zero padding makes values outside the image constant. Reflect, circular and replicate padding map outside positions back to input coordinates. Their backward passes must add those repeated references into their source pixels. The implementation below only implements zero padding.

### Forward equation

Define \(\tilde X\) to return zero outside the valid input coordinates. With \(h=iS_h-P_t+rD_h\) and \(w=jS_w-P_l+sD_w\),

\[
U_{nijf}=b_f+
\sum_{r=0}^{K_h-1}\sum_{s=0}^{K_w-1}\sum_{c=0}^{C_i-1}
\tilde X_{nhwc}K_{rscf}.
\]

This is the cross-correlation convention used by the code. There is no spatial reversal of the learned filter in the forward pass. The plan records the filter product and the channel bias as two instructions.

A small asymmetric example immediately exposes a flipped filter.

\[
X=\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix},
\qquad K=\begin{bmatrix}1&2\\3&4\end{bmatrix},
\qquad U=\begin{bmatrix}37&47\\67&77\end{bmatrix}.
\]

With unit stride and no padding the first output is \(1+4+12+20=37\). A symmetric test kernel would hide reversal mistakes.

### The direct SIMD kernel

`Conv(28,1,8,5,1,2,1)` fixes side length, input channels, output channels, kernel, stride, padding and dilation at compile time. Each image is copied into the interior of a zeroed 32×32 f32 tile. That is 4,096 bytes for the single-channel training case. The hot loop uses nonnegative padded indices and needs no per-tap bounds branch.

The linear tap index \(t=(rK+s)C_i+c\) gives

\[
r=\lfloor t/(KC_i)\rfloor,\qquad
s=\lfloor t/C_i\rfloor\bmod K,\qquad c=t\bmod C_i.
\]

The forward kernel unrolls the taps, broadcasts each padded pixel and calls `@mulAdd` with a vector of filter weights and an accumulator. One 5×5 footprint uses 25 vector multiply-adds for eight filters. Zig vector width describes the computation. The target backend determines instruction selection. Unrolling every tap works for this small kernel. It can cause excessive compile time and instruction-cache pressure for many input channels.

## 4. Backpropagation through convolution

Let \(G_{nijf}=\partial L/\partial U_{nijf}\) be the derivative arriving after reversing the pool and ReLU. It already contains the normalization from mean cross-entropy. Differentiate the forward equation, use \(dL=\sum_{nijf}G_{nijf}\,dU_{nijf}\), and collect coefficients of each differential.

### Shared bias and filter gradients

\[
\boxed{\bar b_f=\sum_{n,i,j}G_{nijf}},\qquad
\boxed{\bar K_{rscf}=\sum_{n,i,j}\tilde X_{n,h,w,c}G_{nijf}}.
\]

The filter gradient sums every placement where that tap was used. Dividing again by the number of output positions would change the objective. In the example network each filter coefficient can receive 128 × 28 × 28 contributions per physical batch. Positions sampling zero padding contribute zero.

`Conv.apply(.right, ...)` orders its loops by sample, tap and spatial position. It loads the current eight-component gradient for the tap, accumulates across all output positions and stores it once per sample. On the first contribution the destination is cleared. On a later contribution from a shared graph edge, the existing values remain.

### Input gradient as the adjoint

A forward multiplication touches an input coordinate \((h,w)\), a tap \((r,s,c,f)\) and a result \((i,j,f)\). Reverse the same mapping and add

\[
\bar{\tilde X}_{n,h,w,c}\mathrel{+}=\sum_f G_{nijf}K_{rscf}.
\]

The source uses one padded gradient tile per image, performs these scatter additions, then copies the unpadded interior additively into \(\bar X\). Padding cells are discarded because those values were constants. Scatter-add is essential. In the 3×3 example above, setting all four upstream values to 1 yields

\[
\bar X=\begin{bmatrix}
1&3&2\\
4&10&6\\
3&7&4
\end{bmatrix}.
\]

The center pixel participated in four windows. Its derivative \(1+2+3+4=10\) would be lost by overwriting instead of accumulating.

An equivalent gather derivation fixes input coordinate \(h\) and tap \(r\) and solves \(i=(h+P_t-rD_h)/S_h\). Include a term only when the numerator is divisible by \(S_h\) and the resulting \(i\) is in range. Apply the same test to width. This explains why strided backward passes leave some input positions untouched.

For input vector \(x\), write the bias-free operator as \(y=A_Kx\). Then \(\bar x=A_K^\top \bar y\). The transpose is defined by the inner-product identity \(\langle A_Kx,g\rangle=\langle x,A_K^\top g\rangle\). It does not in general undo the convolution. If reconstructing a target input length from a strided output, the corresponding transposed length is

\[
I=(O-1)S-P_--P_++K_{\rm eff}+q,\quad 0\le q<S,
\]

where \(q\) is the remainder discarded by the forward floor. The saved input shape specifies it exactly. There is no need to guess an output padding in the backward kernel.

### Unfolding as an independent mental model

Let \(E(X)\) gather patches into a matrix \(A\) of shape \([NH_oW_o,K_hK_wC_i]\). Flatten the filters to \(F\) of shape \([K_hK_wC_i,C_o]\). Ignoring bias,

\[
Y=AF,\qquad \bar F=A^\top G,\qquad
\bar X=E^*(GF^\top).
\]

The adjoint \(E^*\) sums overlapping patch contributions. This is the operation commonly called col2im. The direct implementation avoids a full expanded patch matrix. Here it would occupy \(128\cdot28^2\cdot25\cdot4=10{,}035{,}200\) bytes before any GEMM packing. Tiled unfolding is a reasonable future competitor to benchmark against the direct kernel.

The first image tensor is frozen during ordinary training. The compiler therefore emits only the weight pullback for this convolution. The input pullback is still implemented and tested. It becomes necessary when an earlier trainable layer produces the input or when differentiating with respect to an image.


## 5. Pooling and its derivatives

### Max pooling with a fused ReLU

Let \(\mathcal W_{ij}\) denote a spatial window within one sample and channel. The trained network computes

\[
P_{nijf}=\max\left(0,\max_{(h,w)\in\mathcal W_{ij}} U_{nhwf}\right).
\]

For a finite, nonempty window, ReLU is monotone, so applying ReLU to each value and then taking the maximum gives the same forward value. The fused kernel initializes a vector to zero and takes the componentwise maximum against every spatial tap. A window selects its winning pixel independently for each channel.

For backward, choose the first positive maximum in row-major order and call its coordinate \(a_{nijf}\). With upstream derivative \(R=\bar P\),

\[
\bar U_{nhwf}=\sum_{i,j} R_{nijf}\,\mathbf1[P_{nijf}>0]\,
\mathbf1[(h,w)=a_{nijf}].
\]

Use zero contribution for a nonpositive window. At a positive tie the maximum is nondifferentiable and this first-winner convention selects one valid subgradient. At zero the ReLU subgradient is set to zero. A test with \([3,3,1,2]\) and incoming derivative 7 expects \([7,0,0,0]\). Giving 7 to both maxima would double the contribution.

`Pool.apply(true, ...)` recomputes the maximum from saved preactivations. The vector `remaining` initially holds the upstream derivatives in positive lanes. A tap matching the maximum receives whatever remains in each matching lane, then those lanes are cleared. Other channels continue until their winner appears. Using the same input values in both passes avoids comparing a recomputed floating-point convolution against a separately rounded saved maximum.

### Why overlapping windows require addition

Consider a single channel,

\[
U=\begin{bmatrix}1&2&3\\4&9&5\\6&7&8\end{bmatrix}.
\]

With a 2×2 window and stride 1 the center wins all four outputs. For upstream gradients \(\begin{bmatrix}1&2\\3&4\end{bmatrix}\), its derivative is 10. All other entries receive zero. A parallel implementation that assigns different windows to different threads can race on that center. The serial scatter in this chapter handles overlapping windows correctly. Partition by sample and channel or use private partial gradients before parallelizing a shared spatial region.

### Average pooling

For a valid window of area \(A=K_hK_w\),

\[
P_{nijf}=\frac{1}{A}\sum_{(h,w)\in\mathcal W_{ij}}U_{nhwf},\qquad
\bar U_{nhwf}\mathrel{+}=R_{nijf}/A.
\]

With all four upstream derivatives equal to one in the preceding example, average pooling assigns

\[
\bar U=\frac14\begin{bmatrix}1&2&1\\2&4&2\\1&2&1\end{bmatrix}.
\]

The central value belongs to four windows. The sum of the gradient entries is four, matching the sum of the incoming derivatives. Average pooling distributes evidence over the window. Max pooling routes it through one location. The standalone `.average` variant implements an ordinary average over valid windows and has a tested backward path. The reported network uses `.max_relu`. To compare just pool types, explicitly apply ReLU before the average and its derivative afterwards. Switching the enum alone also removes the nonlinearity.

The pool implementation does not pad its input. If you add padding later, define whether a mean includes zero-padded cells in its denominator. For unfused max pooling, padding with zero can incorrectly win a negative window. Excluding invalid cells or using negative infinity gives different semantics from a fused zero lower bound.

## 6. Compile the training graph

### How the new operations enter the engine

The program uses the earlier tensor recorder and lowers the graph to an immutable plan. It adds `.conv`, `.channel` and `.pool`. The specialized `spatial` recorder expects dense model leaves with the layout established by `portsFor`. It runs a sample forward pass to record shapes, then the plan borrows live parameter slices. The tape is destroyed before training. The spatial derivatives run through the compiled executor. This listing omits the old generic eager backward implementation.

| Operation | Inputs | Reverse reads beyond the incoming gradient |
|---|---|---|
| `.conv` | Image, filter | Filter for input derivative, image for filter derivative |
| `.channel` | Raw output, bias | None. Identity and channel reduction |
| `.pool` | Biased spatial activations | Same input, for recomputing winners |
| `.mm` | Flattened pooled features, classifier weights | Opposite matrix for each derivative |
| `.add` | Classifier product, class bias | Broadcast mapping from metadata |

The channel bias operation uses the contiguous NHWC position modulo eight to identify the channel. Its reverse bias loop reduces over batch and both spatial axes. This specialized path avoids general multidimensional index calculations on the large feature map. Its constant eight and the recorder's fixed dimensions must be updated together when changing the channel count. The standalone `Conv` and `Pool` templates support other compile-time geometries.

```mermaid
flowchart TD
    X["Images"] --> C["Conv2D"]
    K["Shared filters"] --> C
    C --> U["Channel bias"]
    U --> P["Max pool and ReLU"]
    P --> Z["Linear classifier"]
    Z --> L["Cross-entropy"]
    L --> G["Logit gradient"]
    G --> F["Classifier pullbacks"]
    P --> F
    F --> R["Pool pullback"]
    U --> R
    R --> B["Channel bias gradient"]
    R --> W["Filter gradient"]
    X --> W
    B --> A["AdamW commit"]
    W --> A
    F --> A
```

### Complete 14-instruction CNN plan

Use \(A\) for the raw convolution, \(U\) for the biased tensor, \(P\) for pooled features, \(V\) for the classifier product and \(Z\) for logits.

| PC | Computation | Why it matters |
|---:|---|---|
| 0 | \(A=\operatorname{Conv}(X,K)\) | Direct SIMD spatial product |
| 1 | \(U=A+b\) | Add shared channel bias |
| 2 | \(P=\operatorname{MaxPool}(\operatorname{ReLU}(U))\) | Write flattened features |
| 3 | \(V=PF\) | Packed GEMM |
| 4 | \(Z=V+c\) | Class bias |
| 5 | Compute loss and seed \(\bar Z\) | Evaluation returns at this boundary |
| 6 | \(\bar V=\bar Z\) | Classifier product derivative |
| 7 | \(\bar c=\sum_n\bar Z_n\) | Class bias reduction |
| 8 | \(\bar P=\bar V F^\top\) | Gradient for pooled features |
| 9 | \(\bar F=P^\top\bar V\) | Classifier weight gradient |
| 10 | \(\bar U=\operatorname{PoolPull}(U,\bar P)\) | Route winners and gate ReLU |
| 11 | \(\bar A=\bar U\) | Raw product derivative |
| 12 | \(\bar b=\sum_{n,i,j}\bar U_{nij:}\) | Shared bias reduction |
| 13 | \(\bar K=\operatorname{ConvWeightPull}(X,\bar A)\) | Aggregate all windows |

The crucial saved tensor is \(U\). It must survive until PC 10. The pooled activation \(P\) must survive until PC 9. The compiler extends their lifetimes when it emits those source operands. The gradient of \(X\) is absent because it was recorded as a frozen input. No weights change until all four parameter gradients have been collected.

The source labels instructions `.left` and `.right` by operand position, independently of which physical matrix is packed. For the convolution, `.left` calculates \(\bar X\) and `.right` calculates \(\bar K\). For the dense head, the two derivatives use the same tiled GEMM with transposed operands.

### Why the smaller model has the larger workspace

One full feature map consumes \(128\cdot28\cdot28\cdot8\cdot4=3{,}211{,}264\) bytes. The pooled features occupy 802,816 bytes. The tensor planner shares offsets only when lifetimes do not overlap. In particular, a saved activation and the gradient that reads it cannot occupy the same range without an explicit in-place proof.

| Quantity | MLP | CNN |
|---|---:|---:|
| Trainable f32 weight bytes including biases | 203,560 | 63,592 |
| Plan workspace in f32 elements | 170,768 | 2,611,200 |
| Plan workspace in bytes | 683,072 | 10,444,800 |
| Full optimizer checkpoint in bytes | 1,425,220 | 445,444 |

Workspace includes planned values, gradients, packing and transpose scratch. It excludes dataset bytes, input storage, tape construction, optimizer state, stack-local convolution tiles and the checkpoint writer. These are measured plan sizes, not total process memory. Smaller checkpoints follow from fewer weights. Larger workspaces follow from wider spatial activations.

## 7. Train and validate fairly

The IDX reader validates the magic numbers 2051 and 2049, count agreement, 28×28 geometry, payload length and digit range. It keeps the image payload in u8 storage. The loader uses one shuffled sample ID for both pixels and label and divides each intensity by 255 while gathering a batch. The CNN consumes the same bytes as the MLP with a different shape descriptor.

| Setting | Both models |
|---|---|
| Split | Shuffle 60,000 training IDs using seed 2026, reserve the last 5,000 |
| Epoch order | Copy the 55,000 original fit IDs and shuffle with seed 777 plus zero-based epoch |
| Initialization | Xavier uniform, generator seed 313, zero biases |
| Training | Eight epochs, batch capacity 128, 430 updates per epoch |
| Optimizer | AdamW, \(\beta_1=0.9,\ \beta_2=0.999,\ \epsilon=10^{-8}\) |
| Clipping and decay | Global gradient norm cap 5, decay 0.01 on weights only |
| Rate | 100-update warmup to 0.003, cosine decay to 0.0002 |
| Selection | Lowest validation mean cross-entropy, retain earlier epoch for ties |
| Test | Restore selected checkpoint, verify validation loss, then evaluate the official 10,000 examples |

The Xavier half-width is \(\sqrt{6/(\text{fan-in}+\text{fan-out})}\). The first CNN layer uses fan-in 25 and fan-out 200, giving \(\sqrt{6/225}\). Its second layer uses 1,568 and 10. The MLP uses 784 and 64, then 64 and 10. The same seed establishes a reproducible initialization policy. Different layer sizes consume different sequences of draws.

For active row count \(b\), logits \(z_{ic}\), targets \(y_i\) and row maxima \(m_i\), define

\[
s_i=\sum_c e^{z_{ic}-m_i},\qquad
L=\frac1b\sum_{i<b}\left[(m_i-z_{i,y_i})+\log s_i\right].
\]

The gradient for an active row is

\[
\bar Z_{ic}=\frac1b\left(\frac{e^{z_{ic}-m_i}}{s_i}-\mathbf1[c=y_i]\right).
\]

Inactive rows receive a zero gradient. The final fit batch contains 88 active images, validation ends with 8 and testing ends with 16. Zero-filling pixels alone would still allow the biases to influence padded rows. The explicit loss mask excludes those rows from derivatives and metrics. The network has no cross-sample normalization, so the padded rows cannot affect the active forward scores.

The optimizer collects each group's mean derivative, weights it by \(b\) and immediately commits the current window. The pending count division therefore cancels that weighting in a one-batch update. It clips the resulting data gradient once, updates both moments in f64 and applies decoupled decay to the old weights. All candidates must be finite and representable before the parameter arrays change.

Validation executes the shared forward prefix and computes losses without writing seed gradients or updating parameters. The program sums individual losses and divides by the active sample count. Averaging batch means instead would give excess influence to the small remainder. `Session` epochs expire the previous gradient result on the next replay, so `collect` must run immediately after training replay.

## 8. Compare the measured results

### Learning curves

Each row describes one pass through the 55,000 fit examples. The fit accuracy uses moving, pre-update predictions. The validation metrics use one frozen model at epoch end. Cross-entropy is measured in nats per image.

| Epoch | MLP fit accuracy | CNN fit accuracy | MLP validation CE | CNN validation CE | MLP validation accuracy | CNN validation accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 86.840% | 87.320% | 0.225704 | 0.145896 | 93.58% | 95.90% |
| 2 | 95.147% | 97.009% | 0.170623 | 0.106398 | 95.06% | 96.78% |
| 3 | 96.620% | 97.824% | 0.142461 | 0.082376 | 96.00% | 97.60% |
| 4 | 97.367% | 98.202% | 0.132369 | 0.073420 | 96.02% | 97.94% |
| 5 | 97.887% | 98.511% | 0.123406 | 0.072150 | 96.48% | 97.94% |
| 6 | 98.298% | 98.698% | 0.120731 | 0.066396 | 96.44% | 98.14% |
| 7 | 98.569% | 98.895% | 0.117783 | 0.064877 | 96.56% | 98.06% |
| 8 | 98.740% | 98.969% | 0.116644 | 0.064514 | 96.64% | 98.12% |

The CNN passed the MLP's final validation accuracy by epoch 2. Its highest validation accuracy came at epoch 6, one additional correct image compared with epoch 8. The declared selection rule used cross-entropy. Both models reached their minimum validation loss at epoch 8. We retained that rule even though another criterion would have chosen a different CNN.

### Official test results

| Metric | MLP | CNN |
|---|---:|---:|
| Correct | 9,717 | 9,842 |
| Incorrect | 283 | 158 |
| Accuracy | 97.17% | 98.42% |
| Mean cross-entropy | 0.093580 | 0.047451 |

The accuracy difference is \(98.42-97.17=1.25\) percentage points. The relative error reduction is \((283-158)/283=44.17\%\). The relative reduction in mean cross-entropy is 49.29%. These describe the selected models on this test set. The programs were replayed with identical seeds for timing. Those repeats do not estimate variation across different random initializations.

### Which digits improved?

The rows below aggregate each model's confusion matrix by true class. Net improvement means MLP errors minus CNN errors. The counts do not show whether the two models failed on the exact same individual samples.

| Digit | Test images | MLP errors | CNN errors | Net improvement | CNN recall |
|---:|---:|---:|---:|---:|---:|
| 0 | 980 | 9 | 6 | 3 | 99.39% |
| 1 | 1,135 | 12 | 5 | 7 | 99.56% |
| 2 | 1,032 | 33 | 21 | 12 | 97.97% |
| 3 | 1,010 | 21 | 12 | 9 | 98.81% |
| 4 | 982 | 32 | 8 | 24 | 99.19% |
| 5 | 892 | 30 | 14 | 16 | 98.43% |
| 6 | 958 | 26 | 14 | 12 | 98.54% |
| 7 | 1,028 | 31 | 24 | 7 | 97.67% |
| 8 | 974 | 38 | 27 | 11 | 97.23% |
| 9 | 1,009 | 51 | 27 | 24 | 97.32% |

Digits 4 and 9 accounted for 48 of the 125 net error reduction. Confusion specifically between these two classes dropped from 31 to 12. That is a narrower statistic than the reduction in all errors on those two classes. The remaining class-4 and class-9 improvements involve other predictions as well.

### CNN confusion matrix

Rows are actual classes and columns are predicted classes. The diagonal sums to 9,842.

| True / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **974** | 0 | 2 | 0 | 0 | 0 | 2 | 1 | 1 | 0 |
| 1 | 0 | **1130** | 1 | 2 | 0 | 0 | 0 | 1 | 1 | 0 |
| 2 | 3 | 3 | **1011** | 2 | 2 | 0 | 0 | 6 | 3 | 2 |
| 3 | 0 | 0 | 2 | **998** | 0 | 4 | 0 | 2 | 3 | 1 |
| 4 | 0 | 0 | 1 | 0 | **974** | 0 | 0 | 2 | 1 | 4 |
| 5 | 2 | 0 | 1 | 6 | 0 | **878** | 2 | 1 | 2 | 0 |
| 6 | 6 | 2 | 0 | 0 | 2 | 2 | **944** | 0 | 2 | 0 |
| 7 | 1 | 3 | 10 | 1 | 1 | 0 | 0 | **1004** | 3 | 5 |
| 8 | 7 | 0 | 3 | 3 | 4 | 1 | 1 | 2 | **947** | 6 |
| 9 | 2 | 3 | 0 | 1 | 8 | 4 | 0 | 5 | 4 | **982** |

The largest individual off-diagonal cell is 7 predicted as 2, ten times. Counts alone cannot identify a visual cause. To investigate, save validation sample IDs with the two largest logits and inspect the images. Avoid making repeated architecture decisions from official test errors.

### CPU timings

The machine reported Intel Xeon Platinum 8573C. Both programs ran sequentially using single-threaded kernels, Zig 0.15.2, ReleaseFast and the native CPU target. The timer wraps each fit pass and each validation pass. It includes batch gathering, normalization, arithmetic and metrics, plus backward and AdamW in the fit path. It excludes compilation, initial recording, dataset reads, epoch shuffling, checkpoint writes, post-restore verification and final testing.

| Timed work across eight epochs | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| MLP fit | 6.837 s | 6.900 s | 7.088 s | 6.900 s |
| CNN fit | 30.865 s | 34.478 s | 32.509 s | 32.509 s |
| MLP validation | 0.276 s | 0.187 s | 0.208 s | 0.208 s |
| CNN validation | 0.741 s | 0.807 s | 0.823 s | 0.807 s |

For 440,000 fit presentations the median throughputs were about **63,765 images/s for the MLP** and **13,535 images/s for the CNN**. The CNN took 4.71 times as long to fit and 3.87 times as long to validate. These timings describe this implementation on a shared host without core pinning. They are neither isolated kernel benchmarks nor latency measurements for a single image.

The broad difference is understandable from arithmetic. One MLP forward uses \(784\cdot64+64\cdot10=50{,}816\) multiply-accumulates per physical row. The CNN uses \(28^2\cdot25\cdot8+1568\cdot10=172{,}480\), about 3.39 times as many. With the first input frozen, training includes two uses of the first layer's product geometry and three of the second. That gives 102,272 versus 360,640 multiply-accumulates, about 3.53 times as many. These counts exclude bias, nonlinearities, pooling, packing and memory traffic. They cannot by themselves explain the exact runtime ratio.

**Decision for this engine.** Keep the CNN as the higher-accuracy reference and the MLP as the fast regression target. For a device with a small persistent weight budget the CNN is attractive. For a tight temporary memory budget at batch 128 the MLP is easier to fit. Reducing batch size changes both memory usage and update count, so retune the schedule if comparing at a different batch size.

## 9. Verify and optimize the implementation

### Four tests that exercise different failure modes

All four CNN tests passed in both Debug and ReleaseSafe. They use synthetic fixtures and need no external files.

1. **Independent scalar geometry and every adjoint coordinate.** Two 5×5 images, two input channels, three output channels, a 2×2 kernel, stride 2, padding 1 and dilation 2. A separately indexed scalar expression checks all forward values. Both adjoint inner products are checked. Central differences check every one of 100 input and 24 filter coordinates. Accumulating the filter derivative twice must double it.
2. **Asymmetric filter.** The 3×3 hand example checks filter orientation and overlapping contributions to the input gradient.
3. **Pooling.** An overlapping winner receives four contributions. A positive tie goes to the first tap. A zero maximum receives zero. An average-pool example checks both its outputs and the exact gradient stencil.
4. **Compiled impulse.** One active example and 127 masked rows traverse the complete plan. A single upper-left filter tap maps a pixel at (0,0) to convolution output (2,2), which becomes pooled cell (1,1). The classifier assigns that feature only to class 0. Its logits are \((1,0,\ldots,0)\) with label 0. The loss must be \(\log(1+9/e)\) and the selected derivative in each of the four parameter groups must be \(-9/(e+9)\). One AdamW step must reduce the loss, and validation must leave the step count at one.

The finite-difference objective is \(f(X,K)=\langle\operatorname{Conv}(X,K),G\rangle\). For one coordinate \(v\), evaluate \((f(v+h)-f(v-h))/(2h)\) with \(h=1/128\). The fixture uses small dyadic numbers and the objective is linear in either argument with the other fixed. That permits exact equality for these particular tests. General random f32 inputs require absolute and relative tolerances. A centered derivative at a ReLU kink or an exact max tie cannot validate a chosen subgradient. Test those branches with explicit expected values.

### Next changes in order of evidence

**Save winner codes.** The current backward pass retains all 802,816 biased activation scalars per batch and recomputes maxima. There are 200,704 pooled scalars. A byte per winner can encode four positions and one inactive state in 200,704 bytes. A packed three-bit representation would use 75,264 bytes. That comparison describes saved data only. Recompute placement before predicting the change in peak workspace.

**Fuse the bias and pooling boundary.** A channel bias is constant across all four positions, so in real arithmetic \(\max_t(a_t+b)=\max_t(a_t)+b\). Moving the addition after selection can change f32 tie behavior. To preserve the present contract, add bias to each candidate before comparing, then emit the winner and activation together. Verify the full backward pass and exact border cases before using the fused kernel.

**Benchmark the filter pullback.** The direct implementation keeps a single tap's gradient in registers while revisiting the upstream grid for each tap. Compare it with a small block of taps accumulated together and a tiled patch-matrix GEMM. Record per-kernel time and hardware counters before assigning a cause to the measured runtime gap.

**Add a second convolution deliberately.** A 3×3, 8 → 16 block at 14×14 with one-cell padding and a second 2×2 pool yields 7×7×16 features. The parameter count would be \(208+(3\cdot3\cdot8\cdot16+16)+(784\cdot10+10)=9{,}226\). This proposal needs layer-specific geometry in plan metadata, support for multiple parameter groups, and the convolution input pullback that the current first layer prunes. Its accuracy and runtime have not been measured here.

## 10. Complete Zig source

Start with `main` and `compileModel` to see how the experiment is assembled. Search for `fn Conv(`, `fn Pool(` and `fn spatial(` for the new spatial code. `Plan.lower` and `execute` show how the derivative operands are selected and dispatched. The source retains the general tensor and dense operator machinery so that the MLP switch is executable. The recorder's spatial entry point is specialized to these contiguous MNIST tensors. It is not a general strided Conv2D API.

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
const checkpoint = if (use_cnn) "cnn-best.bin" else "mlp-best.bin";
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
pub fn main() !void {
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
    const ports = portsFor(o, x);
    const plan = try compileModel(a, &ports);
    const work = try a.alignedAlloc(f32, .@"64", plan.floats);
    defer a.free(work);
    var s = try Session.bind(&plan, &ports, work);
    std.debug.print("params={d} instructions={d} floats={d} bytes/checkpoint={d}\n", .{ Params, plan.pc, plan.floats, Adam.bytes });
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
        const fit = try pass(files.data, order, &s, o);
        ns_fit += timer.lap();
        const dev = try pass(files.data, ids[Fit..], &s, null);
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
    const check = try pass(files.data, ids[Fit..], &s, null);
    if (check.mean() != best or o.steps != chosen * Steps or o.cursor != chosen * Fit) return error.Restore;
    const held = try Files.open(a, dir, "t10k", 10000);
    defer held.close(a);
    const test_ids = ids[0..10000];
    identity(test_ids);
    const result = try pass(held.data, test_ids, &s, null);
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
```
