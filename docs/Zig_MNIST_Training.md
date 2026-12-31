# Training MNIST end to end in native Zig

**IDX files → minibatches → compiled MLP → softmax cross-entropy → AdamW → validation → restored test model**

The program in this chapter trained on the real handwritten digits. It classified **9,717 of 10,000 held-out test images correctly** after eight epochs. The selected checkpoint achieved 96.64% on the 5,000-image validation split and 97.17% on the official test split. Those are measurements from one seeded CPU run. The complete epoch log and confusion matrix appear below.

The most useful engineering result is that the same compiled plan handles three different workloads. During training it computes logits, writes the cross-entropy gradient into a planned buffer, and walks the reverse instructions. During validation it stops at the logits and calculates metrics. During final testing it reads parameters restored into the same addresses. A short final batch needs no new graph.

## Chapter map

1. [Reproduce the experiment](#1-reproduce-the-experiment)
2. [Load and verify IDX records](#2-load-and-verify-idx-records)
3. [Split, shuffle and batch](#3-split-shuffle-and-batch)
4. [Build the MLP](#4-build-the-mlp)
5. [Derive stable softmax cross-entropy](#5-derive-stable-softmax-cross-entropy)
6. [Compile the backward pass](#6-compile-the-backward-pass)
7. [Train and select a checkpoint](#7-train-and-select-a-checkpoint)
8. [Read the measured results](#8-read-the-measured-results)
9. [Test and diagnose the engine](#9-test-and-diagnose-the-engine)
10. [Complete Zig source](#10-complete-zig-source)

## 1. Reproduce the experiment

The single Zig block includes the tensor layouts, eager recording tape, memory planner, CPU matrix kernels, compiled executor, optimizer, checkpoint codec, IDX loader, model, training loop and tests. It can be built without any of the previous chapters. The experiment used Zig **0.15.2** on a CPU. The only dependencies outside the standard library are the four data files. The shell below uses curl and gzip for acquisition and decompression. All IDX parsing, computation and training are native Zig.

Use a fresh directory containing `Zig_MNIST_Training.md`. The program expects uncompressed files in its working directory. Each run replaces `mnist-best.bin` when validation improves. Copy an existing checkpoint elsewhere before starting a new experiment.

```sh
set -eu
zig version
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_MNIST_Training.md > mnist.zig
zig fmt --check mnist.zig

# Linux Bash. Allow room for the fixed-size optimizer staging arrays.
ulimit -s 65536
zig test mnist.zig
zig test mnist.zig -O ReleaseSafe
zig build-exe mnist.zig -O ReleaseFast -mcpu=native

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
./mnist 2>run.log
cat run.log
```

The hashes above were measured on the compressed archives used for this run. A repackaged gzip can differ despite containing identical IDX bytes. The [TensorFlow Datasets MNIST catalog](https://www.tensorflow.org/datasets/catalog/mnist) describes the official split and image shape. The download loop uses the [CVDF-hosted MNIST files](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) directly.

The stack setting applies to this shell and its children. The fixed-size optimizer stages full candidate weights and moments and the checkpoint code uses temporary buffers. If a restricted host cannot raise its stack limit, move those buffers to heap-backed storage before running the full model. The example uses a native CPU build. When sharing binaries across different CPUs, build for an appropriate common target.

### Architecture at a glance

```mermaid
flowchart TD
    A["Read 60,000 training pairs"] --> B["Shuffle IDs once"]
    B --> C["55,000 fit IDs"]
    B --> D["5,000 validation IDs"]
    C --> E["Shuffle fit IDs each epoch"]
    E --> F["Gather and normalize"]
    F --> G["Run MLP forward"]
    G --> H["Loss and logit gradient"]
    H --> I["Run reverse plan"]
    I --> J["AdamW commit"]
    J -->|More batches| F
    J -->|Epoch complete| K["Forward-only validation"]
    D --> K
    K --> L["Save if mean loss improved"]
    L -->|More epochs| E
    L -->|Finished| M["Restore best and verify"]
    M --> N["Open 10,000 official test pairs"]
    N --> O["Test metrics and confusion matrix"]
```

## 2. Load and verify IDX records

### Read the format explicitly

IDX begins with big-endian fields. The image file's first four bytes are `00 00 08 03`. The final two bytes encode unsigned bytes and three axes. The remaining header dimensions describe sample count, rows and columns. The labels have a single axis. Reading the first field as a native integer would give the wrong result on a little-endian CPU.

| Byte offset | Image IDX | Label IDX |
|---:|---|---|
| 0–3 | Magic 2051 | Magic 2049 |
| 4–7 | Record count \(N\) | Record count \(N\) |
| 8–11 | Rows, 28 | Label bytes begin at 8 |
| 12–15 | Columns, 28 | Label payload continues |
| 16 onward | Consecutive grayscale pixels | Label payload continues |

For a sample \(i\), row \(r\), column \(c\), the raw file address is \(16+784i+28r+c\). The corresponding label is at \(8+i\). After the reader strips the headers, `Data.pixels` and `Data.labels` begin at their respective payloads. The gather loop then uses offsets \(784i\) and \(i\).

| Uncompressed file | Count | Required bytes |
|---|---:|---:|
| `train-images-idx3-ubyte` | 60,000 | 47,040,016 |
| `train-labels-idx1-ubyte` | 60,000 | 60,008 |
| `t10k-images-idx3-ubyte` | 10,000 | 7,840,016 |
| `t10k-labels-idx1-ubyte` | 10,000 | 10,008 |

`Files.open` bounds each read using the expected dataset size. `Data.parse` checks minimum header lengths before indexing, both magic numbers, dimensions, matching counts, exact payload lengths and every label's range. A count supplied by the file never determines an unbounded allocation. A gzip stream passed to the raw parser will fail the format checks.

A matching count cannot prove that the labels are paired with the correct images. The archive hashes protect this particular experiment against accidentally substituting different source files. Inside the program, one sample ID always drives both lookups. Never shuffle the image array and label array independently.

### Keep storage compact

`Files` owns two byte arrays. `Data` borrows their payloads. The backing files may be closed after reading, but the arrays must remain allocated until the last gather. `defer` handles normal cleanup and `errdefer` releases an earlier successful allocation when the next read or validation fails.

Converting all 60,000 images to f32 up front takes 188,160,000 pixel bytes. Retaining raw u8 pixels takes 47,040,000 bytes plus the header. A reusable 128-row f32 input slab adds 401,408 bytes. This design trades conversion work on every pass for a smaller resident dataset. An alternative for repeated experiments is an immutable normalized cache if memory allows.

The conversion is \(x_{ij}=u_{ij}/255\), producing values in \([0,1]\). No dataset-level statistics are fitted. If you introduce standardization, estimate the mean and variance using only the fit partition, then reuse those values unchanged for validation, testing and inference. Include the transform's version and fitted values in the model artifact.

## 3. Split, shuffle and batch

### Keep the experiment reproducible

The program builds IDs 0 through 59,999, shuffles once with seed 2026 and assigns the first 55,000 to fitting. The final 5,000 remain fixed for validation. This is a random holdout, without stratification. The official test files are opened only after model selection and restoration.

Each epoch starts with a copy of the original fit IDs. A fresh generator with seed \(777+e\), where \(e\) starts at zero, shuffles that copy. Weight initialization uses its own seed, 313. Changing the number of random draws needed for initialization cannot accidentally change the validation split.

A permutation starts with each source index exactly once. Each shuffle swap preserves this invariant. Splitting the permutation into nonoverlapping slices gives disjoint partitions whose union is the original set. The included test checks the full permutation using a Boolean visitation array. Reproducibility across versions requires preserving the generator algorithm and shuffle implementation as well as the seeds. Pin the compiler or store the actual ID manifests.

### Handle the remainder without a second graph

For partition size \(N\), physical batch capacity \(B=128\), and zero-based batch \(j\), the active row count is

\[
b_j=\min(B,N-jB),\qquad j=0,\ldots,\lceil N/B\rceil-1.
\]

| Partition | Rows | Full batches | Last partial batch | Total passes |
|---|---:|---:|---:|---:|
| Fit per epoch | 55,000 | 429 | 88 | 430 |
| Validation per epoch | 5,000 | 39 | 8 | 40 |
| Official test | 10,000 | 78 | 16 | 79 |

`Data.gather` overwrites active rows and clears unused rows. It writes zero labels to the padding for hygiene, then the caller passes only `y[0..rows.len]` to the loss. **Zero pixels alone do not mask a row.** The first bias can produce a nonzero hidden state even for a blank input. A padded label of zero would silently teach the network to classify blank padding as digit zero.

The loss visits only active rows. During training it clears the entire physical logit-gradient slab and writes gradients for rows \(0\ldots b_j-1\). Every padded row has zero derivative. Because this MLP has independent rows, zero output gradients remove all padded contributions to every parameter. A batch-normalization layer that uses statistics across rows would require a masked forward reduction or a separate small-batch plan.

A partial batch is one optimizer update with its own mean. It therefore receives the same update opportunity as a full batch under the current schedule, even though fewer examples determine the direction. This is a common practical choice. For exact fixed-size accumulation windows, carry pending weighted gradients across loader batches and advance the schedule only when an update commits.

### Weight loss statistics by samples

Suppose \(L_j\) is the mean loss of batch \(j\). The epoch mean is

\[
L_{\mathrm{epoch}}=\frac{\sum_j b_jL_j}{\sum_j b_j}.
\]

A mean of batch means overweights the eight-sample validation remainder by a factor of 16 relative to a full batch on a per-example basis. The code accumulates the sum of individual losses in f64 and divides once by the number of active samples. Accuracy similarly counts correct rows before division.

## 4. Build the MLP

### Choose a model that exercises the engine

The network has one tanh hidden layer. Its purpose is to exercise a nonlinear chain of differentiable matrix products, broadcast biases and a multiclass objective with a small enough parameter footprint for a CPU prototype. Flattening preserves pixel order but does not encode translation symmetry. This is a baseline for later convolution experiments.

| Value | Shape | Trainable elements | Slot |
|---|---|---:|---:|
| \(X\) | [128,784] | 0 | 0 |
| \(W_1\) | [784,64] | 50,176 | 1 |
| \(b_1\) | [64] | 64 | 2 |
| \(W_2\) | [64,10] | 640 | 3 |
| \(b_2\) | [10] | 10 | 4 |
| **Total** | | **50,890** | |

For a column of ones \(\mathbf1_B\), the forward equations are

\[
U=XW_1+\mathbf1_B b_1^\top,\qquad
H=\tanh U,\qquad
Z=HW_2+\mathbf1_B b_2^\top.
\]

The code uses `H` for the integer hidden width. In the equations \(H\) denotes the hidden activation matrix. Row \(i\) of \(Z\) contains ten unconstrained scores. Return those scores directly. Softmax belongs inside the loss calculation. Inference needs only the largest score to choose a class.

### Xavier initialization

Consider a preactivation \(u=\sum_{i=1}^{d_{\rm in}}x_iw_i\) under independent zero-mean assumptions. Approximately,

\[
\operatorname{Var}(u)=d_{\rm in}\operatorname{Var}(x)\operatorname{Var}(w).
\]

The reverse product involves \(d_{\rm out}\) terms. Balancing forward and backward scales suggests the compromise \(\operatorname{Var}(w)=2/(d_{\rm in}+d_{\rm out})\). A uniform draw from \([-a,a]\) has variance \(a^2/3\), giving

\[
a=\sqrt{\frac{6}{d_{\rm in}+d_{\rm out}}}.
\]

The first layer uses \(a\approx0.0841\), the second \(a\approx0.2847\). Biases begin at zero. The assumptions are approximate for nonnegative pixel inputs and saturated tanh. Monitor hidden saturation if changing the preprocessing or initialization. Very large \(|U|\) makes \(1-\tanh^2 U\) close to zero and weakens the gradient arriving at the first layer.

### Bind persistent parameters

The optimizer owns a contiguous f32 array with boundaries \(0,50176,50240,50880,50890\). Each parameter port is a slice into one segment. The eager tape records sample shapes and computes temporary values. `compileModel` returns a pointer-free plan and destroys the tape. The bound session then reads the optimizer's current weights directly.

Keep the optimizer and plan at stable addresses while the session is bound. The example allocates the optimizer once and replaces its contents in place on restore. The CPU backend repacks right-hand operands on each matrix job, so the next run sees restored weights. A persistent packed-weight cache must invalidate all affected entries after a commit or restore.


## 5. Derive stable softmax cross-entropy

### From scores to probabilities

For one row \(z\in\mathbb R^{10}\) and target class \(y\), define

\[
p_c=\frac{\exp z_c}{\sum_{k=0}^{9}\exp z_k},\qquad
\ell(z,y)=-\log p_y=\log\sum_k e^{z_k}-z_y.
\]

Adding a scalar \(a\) to every logit multiplies the numerator and denominator by the same \(e^a\), so the probabilities do not change. Choose \(m=\max_k z_k\). Every shifted exponential is in \((0,1]\) in real arithmetic and at least one equals 1. With finite logits the shifted denominator \(S=\sum_k e^{z_k-m}\) satisfies \(1\le S\le10\).

\[
\boxed{\ell(z,y)=(m-z_y)+\log S}
\]

The order of evaluation matters. If \(m\) and \(z_y\) are extremely large and nearly equal, adding \(\log S\) to \(m\) first can round away the small correction. Subtract the target from the maximum before adding \(\log S\). Use f64 for the subtraction, exponential, denominator and log, then narrow the final seed to f32.

For logits \((10000,-10000,0,\ldots,0)\) and target 1, the target probability underflows to zero on this machine. Computing `-log(p_target)` would produce infinity. The shifted formula returns 20,000. The gradient still pushes down class 0 and pushes up class 1. The program rejects nonfinite active logits before taking exponentials.

### Differentiate without building the Jacobian

Differentiating the quotient gives

\[
\frac{\partial p_c}{\partial z_j}=p_c(\delta_{cj}-p_j).
\]

A direct Jacobian would have 100 entries per example. The negative log-likelihood reduces the required computation to ten outputs.

\[
\frac{\partial\ell}{\partial z_j}
=-\frac{1}{p_y}\frac{\partial p_y}{\partial z_j}
=p_j-\mathbf1[j=y].
\]

This derivation is in real arithmetic. The implementation uses the final expression directly and never divides by a rounded target probability. For \(b\) active rows out of capacity \(B\),

\[
L=\frac1b\sum_{i=0}^{b-1}\ell(z_i,y_i),\qquad
G_{ij}=\frac{\partial L}{\partial Z_{ij}}=
\begin{cases}
(p_{ij}-\mathbf1[j=y_i])/b & i<b,\\
0 & i\ge b.
\end{cases}
\]

An integer class label is enough. A dense one-hot target tensor would contain mostly zeros. The kernel keeps ten exponentials for the current row, writes the gradient directly into the plan's seed destination, and accumulates loss and prediction counts in the same pass.

Three checks are useful before testing on any digits.

- **Uniform scores.** \(p_j=0.1\), per-example loss \(\log 10\approx2.302585\), target derivative −0.9 and other derivatives 0.1 before averaging.
- **Row sums.** \(\sum_j G_{ij}=0\) up to rounding. The loss has no derivative along a common shift of the logits.
- **Prediction.** Softmax preserves ordering. The code uses a strict greater-than comparison, so the smallest class index wins exact ties.

The Hessian for one sample is \(\operatorname{diag}(p)-pp^\top\). For any vector \(v\), its quadratic form is \(\sum_j p_j v_j^2-(\sum_j p_jv_j)^2\), the variance of \(v_j\) under the class distribution. It is nonnegative and vanishes for constant \(v\). This establishes convexity in the logits. The complete two-layer network remains nonlinear in its weights.

## 6. Compile the backward pass

### Replace the scalar seed with a matrix seed

The previous engine expected a scalar root and seeded its cotangent with 1. Here `Plan.lower` accepts a root of shape [128,10]. The tape ends at the logits. `replay` intercepts the `seed` instruction, reads the logits and labels, and computes \(G\). This is a specialized loss boundary. Cross-entropy is implemented outside the tape's generic operation enum. Calling the low-level `execute` directly on `seed` is invalid in this version.

The generic tape still contains eager derivative routines used by the earlier engine. The MNIST path records only the forward MLP and uses the compiled reverse program. The loss specialization keeps integer labels and the active count off the differentiable tape. A more general compiler could represent the loss as an operation with explicit label and mask inputs and the same derivative rule.

### Matrix calculus for all four groups

Use the Frobenius pairing \(\langle A,B\rangle_F=\operatorname{tr}(A^\top B)\). For \(Z=HW_2+\mathbf1 b_2^\top\),

\[
dZ=dH\,W_2+H\,dW_2+\mathbf1\,db_2^\top.
\]

Substitute into \(dL=\langle G,dZ\rangle_F\), then move factors across the inner product.

\[
\begin{aligned}
\nabla_{W_2}L&=H^\top G & [64,10]\\
\nabla_{b_2}L&=G^\top\mathbf1_B & [10]\\
\nabla_H L&=GW_2^\top & [128,64]\\
Q=\nabla_U L&=(GW_2^\top)\odot(1-H\odot H)& [128,64]\\
\nabla_{W_1}L&=X^\top Q & [784,64]\\
\nabla_{b_1}L&=Q^\top\mathbf1_B & [64].
\end{aligned}
\]

The input is frozen. Computing \(\nabla_X L=QW_1^\top\) would add an unnecessary matrix product. The compiler removes that edge while retaining the input itself for \(X^\top Q\). The two bias gradients reduce over rows because the forward operation broadcasts each bias value to every example.

### What actually executes

The measured plan contains 14 instructions. The first five form the shared inference path. One seed instruction supplies the new matrix gradient. Eight reverse instructions complete the requested leaf gradients.

| PC | Destination | Computation |
|---:|---|---|
| 0 | \(A\) | \(XW_1\) |
| 1 | \(U\) | \(A+b_1\) |
| 2 | \(H\) | \(\tanh U\) |
| 3 | \(V\) | \(HW_2\) |
| 4 | \(Z\) | \(V+b_2\) |
| 5 | \(G\) or metrics only | Stable softmax cross-entropy |
| 6 | \(\bar V\) | Propagate \(G\) |
| 7 | \(\bar b_2\) | Reduce \(G\) across rows |
| 8 | \(\bar H\) | \(\bar V W_2^\top\) |
| 9 | \(\bar W_2\) | \(H^\top\bar V\) |
| 10 | \(Q\) | \(\bar H\odot(1-H^2)\) |
| 11 | \(\bar A\) | Propagate \(Q\) |
| 12 | \(\bar b_1\) | Reduce \(Q\) across rows |
| 13 | \(\bar W_1\) | \(X^\top\bar A\) |

\(H\) stays live through both PC 9 and PC 10. \(W_2\) must retain the forward value through PC 8. All parameter updates happen after PC 13. This keeps the gradient tied to one parameter snapshot. The planner conservatively pins root logits to the terminal read even though the loss consumes them at PC 5. A later optimization can shorten that interval after explicitly declaring the seed's logit read.

A full training batch executes five matrix products. Counting a multiply-add as two floating-point operations gives approximately

\[
2B(2\cdot784\cdot64+3\cdot64\cdot10)=26{,}181{,}632
\]

matrix arithmetic operations. This excludes packing, transpose copies, bias operations, tanh, loss and optimizer work. The CPU kernel uses a six-row, sixteen-column full tile. Ten output classes exercise its column fringe. The validation path executes only the two forward products. The fixed shape also means the last eight-row validation batch still pays for 128 rows of matrix computation.

### Memory accounting

| Allocation | Observed or computed size |
|---|---:|
| Input slab, \(128\times784\) f32 | 401,408 bytes |
| Logit gradient, \(128\times10\) f32, inside workspace | 5,120 bytes |
| Entire planned workspace including transpose and packing | 170,768 floats = 683,072 bytes |
| Trainable weights, 50,890 f32 | 203,560 bytes |
| Two f64 moment arrays and f64 accumulation array | 1,221,360 bytes |
| Temporary optimizer candidates, 20 bytes per parameter | 1,017,800 bytes |
| Full versioned checkpoint | 1,425,220 bytes |

These quantities overlap in lifetime and some are nested. The workspace total already includes the logit gradient. The checkpoint contains copies of the parameters and optimizer arrays. The table excludes raw dataset storage, permutations, plan metadata, the initial recording and stack overhead. Training uses no allocator calls inside the batch replay and update path. File loading, initial graph recording, initial binding buffers and checkpoint I/O are separate phases.

## 7. Train and select a checkpoint

### AdamW and the update clock

For each successful fit batch, `collect` multiplies its mean gradient by the active count and adds it to the pending sum. `step` divides by the pending count. Since this example commits immediately, those operations cancel up to rounding. The interface also supports a future accumulation window of multiple unequal batches. Never average by the batch size again inside a matrix derivative.

Let \(g\) concatenate all parameter gradients. Compute \(\tilde g=g\min(1,5/\|g\|_2)\) for nonzero norm and keep zero unchanged. With \(t=k+1\), where \(k\) is the number of completed updates,

\[
\begin{aligned}
m_t&=0.9m_{t-1}+0.1\tilde g,\\
v_t&=0.999v_{t-1}+0.001\tilde g^2,\\
a_t&=\frac{m_t/(1-0.9^t)}
{\sqrt{v_t/(1-0.999^t)}+10^{-8}},\\
\theta_t&=\theta_{t-1}-\eta(k)(a_t+\lambda\theta_{t-1}).
\end{aligned}
\]

The two weight matrices use \(\lambda=0.01\). Both biases use zero decay. Decay bypasses moment estimation. The code computes candidates in f64 and checks that every new weight is representable in f32 before replacing any group. Optimizer state changes once per successful batch. Validation calls never touch the optimizer.

Eight epochs at 430 updates each give 3,440 updates and 440,000 training presentations. With \(P=0.003\), \(F=0.0002\) and 100 warmup updates,

\[
\eta(k)=
\begin{cases}
P(k+1)/100 & 0\le k<100,\\
F+\tfrac12(P-F)\left[1+\cos\left(\pi\min\left(1,\frac{k-100}{3339}\right)\right)\right] & k\ge100.
\end{cases}
\]

The first rate is 0.00003. The peak occurs at both \(k=99\) and \(k=100\). The last rate is exactly the floor at \(k=3439\). Changing epoch count, fit size or batch capacity requires recomputing the horizon. This particular schedule assumes more than 101 total updates.

### Validation and recovery

`pass` receives an optimizer pointer for fitting or null for evaluation. Both paths use exactly the same normalization and forward functions. Evaluation returns from `replay` at the seed boundary, with no gradient emission or state update. Every replay advances the session epoch. Borrowed gradients must therefore be collected before a validation call.

At the end of each epoch the program compares validation mean cross-entropy against the best previous value. A strictly lower value replaces the checkpoint. A tie retains the earlier model. This criterion uses the probability assigned to the true class, so it can improve even when the top prediction stays unchanged. There is no early stopping in the eight-epoch experiment.

The checkpoint stores a versioned configuration, model schema, group identities, step and sample counts, sampler seed, weights, moments, pending sums and a CRC32. The writer flushes and synchronizes a temporary file before replacement. The reader checks length, checksum, expected configuration and decoded state before modifying the live optimizer. After restoration, the program reruns validation and checks for identical mean loss, expected update count and expected sample count. The exact equality check is intended for the same deterministic executable and hardware.

This is **best-model recovery within one experiment**. Starting the executable again starts a fresh experiment. To add interrupted-run continuation, save a separate latest checkpoint at every epoch boundary along with the best metric, chosen epoch, split fingerprint and schedule version. Restore the completed epoch from `steps / 430` after checking divisibility and zero pending samples. Generate its successor's order from the original fit IDs and the next epoch seed. For a mid-epoch restart, also store the next unconsumed batch offset and any partial metrics needed for logging.

## 8. Read the measured results

The fit columns describe online predictions immediately before each batch's update. Validation uses a single frozen parameter snapshot at epoch end. The first epoch's fit loss includes the initially untrained model. That explains why the first validation score is considerably better than the corresponding moving fit score.

| Epoch | Fit CE | Fit accuracy | Validation CE | Validation accuracy | Correct validation |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.456035 | 86.840% | 0.225704 | 93.580% | 4,679 |
| 2 | 0.168849 | 95.147% | 0.170623 | 95.060% | 4,753 |
| 3 | 0.120068 | 96.620% | 0.142461 | 96.000% | 4,800 |
| 4 | 0.093213 | 97.367% | 0.132369 | 96.020% | 4,801 |
| 5 | 0.075591 | 97.887% | 0.123406 | 96.480% | 4,824 |
| 6 | 0.063691 | 98.298% | 0.120731 | 96.440% | 4,822 |
| 7 | 0.056390 | 98.569% | 0.117783 | 96.560% | 4,828 |
| **8** | **0.052144** | **98.740%** | **0.116644** | **96.640%** | **4,832** |

Epoch 6 illustrates why the criterion matters. Two fewer validation examples were classified correctly, yet the average negative log-probability decreased. The model still qualified for a new checkpoint. At epoch 8 the online fit and validation accuracies differed by 2.10 percentage points. For a precise final generalization gap, evaluate the fit partition again with the selected weights frozen.

The restored model achieved **test cross-entropy 0.093580 and accuracy 97.170%**, with 283 errors. The test set was evaluated after the validation decision. This single run does not estimate sensitivity to seeds or alternative splits.

### Confusion matrix

Rows are true digits. Columns are predicted digits. The diagonal sums to 9,717.

| True / predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **971** | 0 | 1 | 0 | 0 | 1 | 3 | 2 | 1 | 1 |
| 1 | 0 | **1123** | 4 | 0 | 0 | 1 | 3 | 1 | 3 | 0 |
| 2 | 4 | 2 | **999** | 6 | 1 | 1 | 2 | 6 | 10 | 1 |
| 3 | 0 | 0 | 4 | **989** | 0 | 4 | 0 | 7 | 5 | 1 |
| 4 | 0 | 0 | 7 | 0 | **950** | 1 | 5 | 2 | 1 | 16 |
| 5 | 2 | 1 | 0 | 10 | 2 | **862** | 9 | 1 | 3 | 2 |
| 6 | 7 | 3 | 1 | 2 | 1 | 6 | **932** | 2 | 4 | 0 |
| 7 | 2 | 3 | 12 | 3 | 1 | 0 | 0 | **997** | 1 | 9 |
| 8 | 5 | 1 | 5 | 7 | 4 | 7 | 2 | 5 | **936** | 2 |
| 9 | 5 | 5 | 1 | 11 | 15 | 4 | 0 | 7 | 3 | **958** |

For confusion matrix \(M\), recall for digit \(d\) is \(M_{dd}/\sum_jM_{dj}\). Precision is \(M_{dd}/\sum_iM_{id}\). The unweighted average of class recalls was 97.144%. Digit 9 had the lowest recall, \(958/1009\approx94.95\%\). Digit 0 had the highest, \(971/980\approx99.08\%\).

The largest two-way confusion was 4 and 9, with 16 fours predicted as nines and 15 nines predicted as fours. Together those 31 mistakes accounted for about 11% of all errors. The counts alone cannot identify why those digits were confused. For a follow-up experiment, inspect high-confidence mistakes in the validation set and test candidate changes there. Repeatedly choosing changes based on the official test matrix would compromise its value as an independent benchmark.

## 9. Test and diagnose the engine

All five tests passed in Debug and ReleaseSafe on Zig 0.15.2. They generate their own fixtures and run without downloading MNIST. The full eight-epoch run used ReleaseFast with the native CPU target.

| Test | What it checks |
|---|---|
| IDX and reordered partial batch | Big-endian metadata, malformed files, matched labels, normalization, row clearing and bounds |
| Stable cross-entropy | Uniform logits, first-index tie handling, inactive rows, ±10,000 logits and nonfinite rejection |
| Logit derivatives | Central differences for all 20 entries of a two-row sample and invariance under a 4,096-point row shift |
| Compiled parameter derivatives | One entry from each trainable tensor, two active rows, evaluation mode, result expiration and unchanged optimizer clocks |
| Split integrity | Exactly one visit per source ID and expected remainder sizes |

The numerical derivative oracle for selected parameter \(i\) is

\[
\widehat g_i=\frac{L(\theta+h e_i)-L(\theta-h e_i)}{2h}.
\]

The logit test uses \(h=1/1024\). The compiled network uses \(h=1/256\) to limit f32 cancellation. The maximum absolute difference across its four sampled coordinates was \(5.215\times10^{-7}\), below the \(10^{-4}\) test threshold. The test copies the analytic values before perturbing weights because a new replay invalidates every prior result.

### Failure diagnosis

| Symptom | First check |
|---|---|
| Loss stays near \(\log 10\) | Verify labels use the same permutation as pixels. Check that the session points into the optimizer's live weights. |
| Accuracy collapses on the last batch | Print the active count, label slice length and maximum absolute padded gradient. |
| Loss becomes nonfinite | Inspect the earliest nonfinite logits, the shifted denominator, normalization and the proposed step norm. |
| Strong training score and poor validation | Check split independence and identical preprocessing, then compare frozen fit and validation scores. |
| Evaluation changes the next update | Check whether validation consumed an uncollected gradient, changed sampler state or passed a non-null optimizer. |
| Restored validation differs | Check the checkpoint path, group schema, parameter addresses, cached weights and validation order. |
| Apparent speedup changes accuracy | Compare pre-update logits and gradient norms on a fixed batch before timing the modified kernel. |

The first extension I would make is a validation-only error gallery that records sample ID, true class, prediction, top-two score margin and loss. That lets you distinguish uncertain decisions from confidently wrong decisions. A second useful extension is a tiny convolutional baseline evaluated on the same split with the same loader and loss. Keep the original MLP as a numerical and performance reference.

## 10. Complete Zig source

The listing is self-contained. To follow the application first, search for `pub fn main`, then read `pass`, `replay`, `crossEntropy`, `compileModel` and `setup`. The supporting runtime appears earlier in dependency order. The last five blocks are tests.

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
const Op = enum { leaf, add, mul, sum, view, mm, tanh_act };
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
            .add, .mul, .mm => 2,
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
    pub fn seal(t: *Tape) void {
        for (t.values.items) |*v| if (!v.keep) {
            v.dropPrimal();
        };
        t.sealed = true;
    }
    fn saved(t: *const Tape, i: usize) !Tensor {
        const s = t.values.items[i].primal orelse return error.MissingSave;
        try s.verify();
        return s.t;
    }
    fn flags(n: Node, w: []Slot) u2 {
        var e: u2 = 0;
        if (n.arity() >= 1 and w[n.a].path) e |= 1;
        if (n.arity() == 2 and w[n.b].path) e |= 2;
        return e;
    }
    fn prepare(t: *const Tape, w: []Slot, root: usize, targets: []const Id) !void {
        if (targets.len == 0) return error.NoTargets;
        for (targets) |id| {
            const i = try t.index(id);
            if (!t.values.items[i].tracked) return error.Frozen;
            if (w[i].selected) return error.Duplicate;
            w[i].selected = true;
        }
        for (t.nodes.items, 0..) |n, i| w[i].path = w[i].selected or flags(n, w) != 0;
        w[root].active = w[root].path;
        var j = root + 1;
        while (j > 0) {
            j -= 1;
            if (!w[j].active) continue;
            const n = t.nodes.items[j];
            const e = flags(n, w);
            if (e & 1 != 0) w[n.a].active = true;
            if (e & 2 != 0) w[n.b].active = true;
            const need = n.needs(e);
            if (need & 1 != 0) _ = try t.saved(n.a);
            if (need & 2 != 0) _ = try t.saved(n.b);
            if (n.op == .tanh_act and e != 0) _ = try t.saved(j);
        }
        for (w) |s| if (s.selected and !s.active) return error.Disconnected;
    }
    fn dest(t: *const Tape, w: []Slot, i: usize) !Tensor {
        if (w[i].g == null) w[i].g = try Tensor.zeros(t.a, t.values.items[i].shape.slice());
        return w[i].g.?;
    }
    fn pull(t: *const Tape, w: []Slot, i: usize) !void {
        const n = t.nodes.items[i];
        const e = flags(n, w);
        if (e == 0) return;
        const g = w[i].g.?;
        const a = if (e & 1 != 0) try t.dest(w, n.a) else null;
        const b = if (e & 2 != 0) try t.dest(w, n.b) else null;
        switch (n.op) {
            .leaf => unreachable,
            .sum => for (a.?.st.data) |*d| {
                d.* += g.st.data[0];
            },
            .view => {
                const m = t.maps.items[n.map];
                for (g.st.data, 0..) |v, j| a.?.st.data[m.pos(j)] += v;
            },
            .tanh_act => {
                const z = try t.saved(i);
                for (g.st.data, 0..) |v, j| {
                    const y = z.st.data[j];
                    a.?.st.data[j] += v * (1 - y * y);
                }
            },
            .add, .mul => {
                const x = if (n.op == .mul and b != null) try t.saved(n.a) else null;
                const y = if (n.op == .mul and a != null) try t.saved(n.b) else null;
                const u = if (x) |s| try s.l.expand(g.l) else null;
                const v = if (y) |s| try s.l.expand(g.l) else null;
                const dx = if (a) |s| try s.l.expand(g.l) else null;
                const dy = if (b) |s| try s.l.expand(g.l) else null;
                for (g.st.data, 0..) |q, j| {
                    if (a) |s| s.st.data[dx.?.pos(j)] += if (y) |p| q * p.st.data[v.?.pos(j)] else q;
                    if (b) |s| s.st.data[dy.?.pos(j)] += if (x) |p| q * p.st.data[u.?.pos(j)] else q;
                }
            },
            .mm => {
                const x = if (b != null) try t.saved(n.a) else null;
                const y = if (a != null) try t.saved(n.b) else null;
                const k = t.values.items[n.a].shape.d[1];
                const cols = g.l.d[1];
                for (g.st.data, 0..) |q, j| {
                    const r = j / cols;
                    const c = j % cols;
                    for (0..k) |h| {
                        if (a) |s| s.st.data[r * k + h] += q * y.?.st.data[y.?.l.pos(h * cols + c)];
                        if (b) |s| s.st.data[h * cols + c] += q * x.?.st.data[x.?.l.pos(r * k + h)];
                    }
                }
            },
        }
    }
    pub fn backward(t: *Tape, root: Id, seed: ?Tensor, targets: []const Id, mode: Mode) !void {
        if (!t.sealed) return error.NotSealed;
        const ri: usize = try t.index(root);
        const shape = &t.values.items[ri].shape;
        if (seed) |s| {
            if (!shape.matches(s.l)) return error.Shape;
        } else if (shape.r != 0) return error.SeedRequired;
        const w = try t.a.alloc(Slot, t.nodes.items.len);
        defer t.a.free(w);
        @memset(w, Slot{});
        defer for (w) |*s| s.free();
        try t.prepare(w, ri, targets);
        const init_g = try t.dest(w, ri);
        if (seed) |s| {
            for (init_g.st.data, 0..) |*d, j| d.* = s.st.data[s.l.pos(j)];
        } else init_g.st.data[0] = 1;
        var i = ri + 1;
        while (i > 0) {
            i -= 1;
            if (!w[i].active) continue;
            try t.pull(w, i);
            if (!w[i].selected) w[i].free();
        }
        // No failing calls after this point. Commit only selected destinations.
        for (w, t.values.items) |*s, *v| {
            if (!s.selected) continue;
            if (mode == .accumulate) if (v.grad) |old| {
                for (s.g.?.st.data, old.st.data) |*d, q| d.* += q;
            };
            v.clear();
            v.grad = s.g;
            s.g = null;
        }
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
                    .mul, .mm => {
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

const D = 784;
const H = 64;
const Classes = 10;
const Batch = 128;
const Fit = 55000;
const Dev = 5000;
const Epochs = 8;
const Steps = (Fit + Batch - 1) / Batch;
const W = D * H;
const B1 = W + H;
const W2 = B1 + H * Classes;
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
        .schema = 784641008,
        .algorithm = .adamw,
        .clip = 5,
        .schedule = .{ .curve = .cosine, .peak = 0.003, .floor = 0.0002, .warm = 100, .span = Epochs * Steps - 101 },
        .groups = .{ .{ .key = 101, .end = W, .decay = 0.01 }, .{ .key = 102, .end = B1 }, .{ .key = 201, .end = W2, .decay = 0.01 }, .{ .key = 202, .end = Params } },
    }, @splat(0), 777);
    var gen = std.Random.DefaultPrng.init(313);
    xavier(o.theta[0..W], D + H, gen.random());
    xavier(o.theta[B1..W2], H + Classes, gen.random());
}
fn portsFor(o: *Adam, x: []f32) [5]Port {
    return .{
        .{ .slot = 0, .dims = &.{ Batch, D }, .data = x },
        .{ .slot = 1, .dims = &.{ D, H }, .data = o.theta[0..W] },
        .{ .slot = 2, .dims = &.{H}, .data = o.theta[W..B1] },
        .{ .slot = 3, .dims = &.{ H, Classes }, .data = o.theta[B1..W2] },
        .{ .slot = 4, .dims = &.{Classes}, .data = o.theta[W2..] },
    };
}
fn compileModel(a: A, ports: *const [5]Port) !Plan {
    var tape = Tape.init(a);
    defer tape.deinit();
    var ids: [5]Id = undefined;
    for (ports, 0..) |port, i| ids[i] = try input(&tape, port.dims, port.data, i != 0);
    const hidden = try tape.tanhAct(try tape.binary(.add, try tape.mm(ids[0], ids[1]), ids[2]));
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
    for (0..Epochs) |epoch| {
        @memcpy(order, ids[0..Fit]);
        var sampler = std.Random.DefaultPrng.init(o.rng + epoch);
        sampler.random().shuffle(usize, order);
        const fit = try pass(files.data, order, &s, o);
        const dev = try pass(files.data, ids[Fit..], &s, null);
        std.debug.print("epoch {d} ", .{epoch + 1});
        fit.print("fit");
        dev.print("val");
        std.debug.print("\n", .{});
        if (dev.mean() < best) {
            try o.save(dir, "mnist-best.bin");
            best = dev.mean();
            chosen = epoch + 1;
        }
    }
    try o.load(dir, "mnist-best.bin");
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

test "IDX checks and reordered partial batch" {
    var img = [_]u8{0} ** (16 + 2 * D);
    var lab = [_]u8{ 0, 0, 8, 1, 0, 0, 0, 2, 3, 9 };
    img[2] = 8;
    img[3] = 3;
    img[7] = 2;
    img[11] = 28;
    img[15] = 28;
    img[16] = 255;
    img[16 + D] = 51;
    const data = try Data.parse(&img, &lab, 2);
    const x = try T.allocator.alloc(f32, Batch * D);
    defer T.allocator.free(x);
    var y: [Batch]u8 = undefined;
    try data.gather(&.{ 1, 0 }, x, &y);
    try T.expectApproxEqAbs(@as(f32, 0.2), x[0], 1e-6);
    try T.expect(y[0] == 9 and y[1] == 3 and x[D] == 1);
    try data.gather(&.{1}, x, &y);
    try T.expect(x[D] == 0 and y[1] == 0);
    try T.expectError(error.Sample, data.gather(&.{2}, x, &y));
    try T.expectError(error.Payload, Data.parse(img[0 .. img.len - 1], &lab, 2));
    try T.expectError(error.ShortHeader, Data.parse(img[0..3], &lab, 2));
    try T.expectError(error.RecordCount, Data.parse(&img, &lab, 1));
    img[2] = 0;
    try T.expectError(error.BadMagic, Data.parse(&img, &lab, 2));
    img[2] = 8;
    img[11] = 27;
    try T.expectError(error.Geometry, Data.parse(&img, &lab, 2));
    img[11] = 28;
    lab[9] = 10;
    try T.expectError(error.Label, Data.parse(&img, &lab, 2));
}
test "stable loss, ties, mask and saturated logits" {
    var z = [_]f32{0} ** 20;
    var g: [20]f32 = undefined;
    var m = Stats{};
    const loss = try crossEntropy(&z, &.{2}, &g, &m);
    try T.expectApproxEqAbs(@log(@as(f64, 10)), loss, 1e-12);
    try T.expect(m.cm[2][0] == 1 and m.n == 1 and m.correct == 0);
    try T.expectApproxEqAbs(@as(f32, -0.9), g[2], 1e-6);
    for (g[10..]) |v| try T.expect(v == 0);
    z[0] = 10000;
    z[1] = -10000;
    try T.expectEqual(@as(f64, 20000), try crossEntropy(&z, &.{1}, &g, &m));
    try T.expect(g[0] == 1 and g[1] == -1);
    z[0] = std.math.nan(f32);
    try T.expectError(error.NonFinite, crossEntropy(&z, &.{1}, null, &m));
}
test "all logit derivatives, row shift, scaling" {
    var z = [_]f32{ 1, 2, -1, 0, 2, 3, 2, 1, 2, 0, 0, 1, 0, -3, 1, 0, -1, 0, 1, 0 };
    const y = [_]u8{ 4, 7 };
    var g: [20]f32 = undefined;
    var m = Stats{};
    const loss = try crossEntropy(&z, &y, &g, &m);
    const h = 1.0 / 1024.0;
    for (&z, 0..) |*v, i| {
        const old = v.*;
        v.* = old + h;
        const hi = try crossEntropy(&z, &y, null, &m);
        v.* = old - h;
        const lo = try crossEntropy(&z, &y, null, &m);
        v.* = old;
        try T.expectApproxEqAbs((hi - lo) / (2 * h), @as(f64, g[i]), 1e-7);
    }
    for (z[0..10]) |*v| v.* += 4096;
    try T.expectEqual(loss, try crossEntropy(&z, &y, null, &m));
}
test "compiled gradients on partial batch and forward-only replay" {
    const a = T.allocator;
    const o = try a.create(Adam);
    defer a.destroy(o);
    try setup(o);
    const x = try a.alloc(f32, Batch * D);
    defer a.free(x);
    @memset(x, 0);
    x[0] = 1;
    x[D + 1] = 0.5;
    const ports = portsFor(o, x);
    const p = try compileModel(a, &ports);
    const work = try a.alignedAlloc(f32, .@"64", p.floats);
    defer a.free(work);
    var s = try Session.bind(&p, &ports, work);
    const y = [_]u8{ 2, 5 };
    var m = Stats{};
    const result = (try replay(&s, &y, true, &m)).?;
    var grads: [4]f64 = undefined;
    for (0..4) |i| grads[i] = (try result.grad(i + 1))[0];
    const h = 1.0 / 256.0;
    var worst: f64 = 0;
    for (ports[1..], grads) |port, g| {
        const v = &port.data[0];
        const old = v.*;
        var hi = Stats{};
        var lo = Stats{};
        v.* = old + h;
        try T.expect(try replay(&s, &y, false, &hi) == null);
        v.* = old - h;
        _ = try replay(&s, &y, false, &lo);
        v.* = old;
        worst = @max(worst, @abs((hi.mean() - lo.mean()) / (2 * h) - g));
    }
    std.debug.print("max parameter FD error={e}\n", .{worst});
    try T.expect(worst < 1e-4);
    try T.expectError(error.Expired, result.grad(1));
    try T.expect(o.steps == 0 and o.cursor == 0);
}
test "split covers all source IDs once" {
    const ids = try T.allocator.alloc(usize, Fit + Dev);
    defer T.allocator.free(ids);
    identity(ids);
    var gen = std.Random.DefaultPrng.init(2026);
    gen.random().shuffle(usize, ids);
    var seen: [Fit + Dev]bool = @splat(false);
    for (ids) |j| {
        try T.expect(j < ids.len and !seen[j]);
        seen[j] = true;
    }
    try T.expect(Fit % Batch == 88 and Dev % Batch == 8 and 10000 % Batch == 16);
}
```
