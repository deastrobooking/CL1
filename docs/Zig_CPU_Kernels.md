# High-performance CPU kernels in native Zig

**Engineering guide 05** · Cache-blocked GEMM, register microkernels, SIMD specialization, packed weights, persistent workers and a measured OpenBLAS comparison  
Zig 0.15.2 · Dense row-major FP32 · Standalone module, tests and benchmark in Section 12

The execution-plan runner in guide 04 removed graph scheduling from the hot path. The next question is what happens **inside** the selected kernel. For a linear layer, the answer depends on how often we load a weight, how many output values remain in registers, how many partial results cross cache boundaries, and whether there is enough work to pay for synchronization.

This guide builds a replacement candidate for that runner's matrix kernel. It includes a direct SIMD baseline, three packed specializations, a bias and ReLU epilogue, a persistent CPU team, an independent FP64 checker, and a benchmark that calls an actual OpenBLAS shared library. Section 10 contains measured results. Section 13 describes how to choose among them in the existing engine.

## 1. Build, test and reproduce

Extract the single Zig listing from this Markdown file. It needs no previous guide or additional source file. The native kernel tests run without a BLAS installation. The benchmark uses the platform runtime loader through libc.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_CPU_Kernels.md > gemm.zig
zig version
zig fmt --check gemm.zig
zig test gemm.zig -lc
zig test gemm.zig -lc -O ReleaseSafe
zig test gemm.zig -lc -O ReleaseFast
zig build-exe gemm.zig -lc -O ReleaseFast -mcpu=native -femit-bin=gemm
```

Use Zig 0.15.2. The verified benchmark target is Linux x86-64. Pass an absolute path to a trusted **LP64 OpenBLAS** shared library. On a Linux system with a standard OpenBLAS installation, locate the candidate and inspect the exported symbols before running.

```sh
ldconfig -p | grep -i openblas
# Substitute a real LP64 library path from this machine.
BLAS=/absolute/path/to/libopenblas.so
nm -D "$BLAS" | grep -E 'cblas_sgemm$|openblas_(get_config|get_corename|get_num_threads|set_num_threads)$'
OPENBLAS_NUM_THREADS=1 ./gemm "$BLAS" 2> result.log
```

The measured host had a SciPy-provided LP64 library. The following optional discovery command locates that style of Linux wheel without using Python to perform any matrix arithmetic. If the wheel uses a different layout, supply the path directly.

```sh
BLAS=$(python3 - <<'PY'
from pathlib import Path
import scipy
folder = Path(scipy.__file__).resolve().parent.parent / "scipy.libs"
print(next(folder.glob("libscipy_openblas-*.so")))
PY
)
for trial in 1 2 3 4 5; do
  OPENBLAS_NUM_THREADS=1 ./gemm "$BLAS" 2> "trial$trial"
done
```

The first line of each log identifies the provider and selected core. The second line contains CSV headings. Each of five shapes produces nine measurements. The program exits on a failed numeric check or unexpected OpenBLAS thread setting. The benchmark's dynamic loader recognizes ordinary and `scipy_`-prefixed symbols. It rejects a reported `USE64BITINT` configuration. An unknown ABI still requires manual verification. Do not supply a generic BLAS library lacking the OpenBLAS status and thread functions, a NumPy ILP64 build, or an arbitrary binary.

### Implementation boundary

| Capability | Delivered behavior |
|---|---|
| Matrix operation | $C\leftarrow AB$ or $C\leftarrow AB+C$, followed by optional row bias and ReLU |
| Layout | Contiguous, non-transposed $A[M,K]$, $B[K,N]$, $C[M,N]$ stored in row-major order |
| Packing | B only, into caller-provided panel storage with zero-padded final columns |
| CPU paths | Direct eight-lane baseline, packed four-, eight- and sixteen-lane specializations |
| Threading | One submitting thread plus up to seven persistent workers, disjoint output row bands |
| Robustness | Checked lengths, overflow, output alias rejection, revision check during binding and guarded fringe stores |
| Outside scope | Full transpose/leading-dimension BLAS API, arbitrary alpha and beta, dynamic ISA dispatch, automatic graph lowering, GPU kernels and hard real-time guarantees |

## 2. The mathematical contract

### 2.1 General GEMM and the implemented subset

The general operation is

$$
C\leftarrow\alpha\,\operatorname{op}(A)\operatorname{op}(B)+\beta C.
$$

Our fast path fixes $\operatorname{op}(A)=A$, $\operatorname{op}(B)=B$, $\alpha=1$ and $\beta\in\{0,1\}$. The public `accumulate` flag selects $\beta=1$. The optional epilogue computes

$$
Y_{ij}=\phi\left(\beta C_{ij}^{\mathrm{old}}+\sum_{h=0}^{K-1}A_{ih}B_{hj}+b_j\right).
$$

An absent bias contributes zero. The optional activation returns its argument when it is strictly positive and positive zero otherwise. That conditional maps NaN to zero. The benchmark disables both bias and activation and selects overwrite mode for every implementation so OpenBLAS and Zig perform the same mathematical operation.

For overwrite mode, the old destination must never be loaded into the calculation. Multiplying an uninitialized or NaN destination by zero is not equivalent to starting at zero. The tests deliberately poison C with NaNs. Accumulation requires a fully initialized destination.

### 2.2 Operation counts and effective throughput

A dense product carries out $MNK$ scalar products and nearly as many additions. The standard GEMM reporting convention is

$$
F=2MNK,\qquad
R_{\mathrm{GFLOP/s}}=\frac{2MNK}{10^9 t_{\mathrm{s}}}=\frac{2MNK}{t_{\mathrm{ns}}}.
$$

A fused multiply-add counts as two floating-point operations per scalar lane. The conventional count excludes packing, stores, thread synchronization, bias and activation. Including their time in the denominator gives the effective throughput of the path being measured. It does not mean those activities are free.

A $512^3$ product represents 268,435,456 conventional FLOPs. A 2 ms execution would therefore correspond to 134.22 GFLOP/s. For $M=1,K=N=256$ the operation count is only 131,072. A fixed wake-up cost of 20 µs alone imposes a ceiling of about 6.55 GFLOP/s for that small call, even with instantaneous arithmetic.

### 2.3 Numerical order

Each lane performs an explicit fused multiply-add,

$$
s_{h+1}=\operatorname{RN}(A_{ih}B_{hj}+s_h).
$$

The product and sum share one rounding. This differs from the separate-rounding contract in guide 04. For $x=1+2^{-13}$, $y=1-2^{-13}$, $z=-1$, a separately rounded FP32 multiply then add yields zero. An FMA retains $-2^{-26}$. The execution planner must treat explicit FMA as a distinct numeric policy when bitwise replay of a separately rounded model is required.

The implementation walks $h$ in increasing order. Splitting K into panels stores an already rounded FP32 partial sum and reloads it for the next panel. Row parallelism does not change the dot-product order. Other implementations may use multiple accumulators along K, different reduction trees or different treatment of subnormals. Compare them to a numeric reference rather than assuming bitwise agreement.

## 3. Where memory traffic comes from

### 3.1 A useful lower bound

For element size $w=4$ bytes, assume every entry of A and B enters a selected memory level once and every entry of C leaves once. With $\beta=0$ the payload estimate is

$$
Q_{\min}=w(MK+KN+MN),\qquad
I_{\mathrm{ideal}}=\frac{2MNK}{w(MK+KN+MN)}.
$$

For $\beta=1$ add $wMN$ for the previous destination. This counts logical payload, excluding write-allocate traffic, padding, cache-line overfetch, storage of partial sums and packing. Repeated warm runs can also begin with data already resident above the level being modeled.

For square $M=N=K=D$ and overwrite mode, $I_{\mathrm{ideal}}=D/6$ FLOP per byte. A $512^3$ product therefore has an ideal intensity near 85.33. A single input row with $K=N=256$ has about 0.496 FLOP per byte under the same model. In the latter case the weight matrix dominates the bytes and there are no additional rows to reuse it.

A roofline-style upper estimate at a chosen memory level is

$$
P\le\min(P_{\mathrm{arithmetic}},I\,W_{\mathrm{bandwidth}}).
$$

Use measured sustained throughput and bandwidth appropriate to the data path. Substituting theoretical DRAM bandwidth into a model of register-to-L1 traffic mixes levels and produces a meaningless prediction.

### 3.2 Why the direct kernel loses reuse

The direct kernel computes eight neighboring columns of one output row. Each step broadcasts one A element, loads eight consecutive B elements and updates one vector accumulator. It fixes the innermost gather problem of a naive column-by-column dot product, but its successive B vector starts remain $4N$ bytes apart. At $N=512$, that is 2,048 bytes. It also updates a single dependent vector sum per logical tile.

The packed kernel changes two variables at once. It places successive weight vectors for a column panel next to each other, and it uses the same weights across multiple rows before fetching the next vectors. Differences against the direct path cannot be attributed to packing alone. An ablation should hold the microkernel fixed while changing only the B address calculation.

### 3.3 Loop structure and working sets

The packed path nests loops in this order.

| Loop | Quantity varied | Reuse objective |
|---|---|---|
| `jc` | Output column block of at most $N_C$ | Work on a bounded band of weight panels |
| `pc` | Reduction block of at most $K_C$ | Bound the active depth of A and B |
| `ic` | Row block of at most $M_C$ | Reuse B across rows and A across column panels |
| `col` | Micro-panel of $N_R$ columns | Feed two vectors of weights per K step |
| `i` | $M_R$ rows | Keep a rectangle of C in registers |
| `h` | Shared inner index | Broadcast one A scalar per row and issue vector FMAs |

The warm B representation is packed once for all K. A given `pc` selects a contiguous depth slice **within** each column micro-panel. Different micro-panels are spaced by their full packed K extent. The entire macro-panel need not occupy one contiguous byte interval. A remains in its original row-major array.

A first-order active payload model is

$$
Q_{\mathrm{block}}=w(M_CK_C+K_CN_C+M_CN_C).
$$

For the wide case $(M_C,K_C,N_C)=(64,128,128)$, the three terms are 32 KiB of A, 64 KiB of B, and 32 KiB of C. The sum is 128 KiB. This is a design estimate for a cache level, not a claim that a particular cache has that much free space.

A smaller working set for one $8\times32$ microtile at reduction depth 128 is $4(8\cdot128+128\cdot32+8\cdot32)=21{,}504$ bytes, or 21 KiB. The output tile remains in registers during each reduction panel. Actual cache demand depends on line size, strides, conflicts, prefetching, simultaneous workers, and spills.

### 3.4 Reduction blocking has a price

Let $P_K=\lceil K/K_C\rceil$ for positive K. With overwrite mode, each element of C is written $P_K$ times and read $P_K-1$ times by the algorithm. Before accounting for caching,

$$
Q_C=wMN(2P_K-1).
$$

For accumulation add one more read. At $K=512$ and $K_C=128$, there are four stores and three loads of each output element. Keeping all K inside one register tile would reduce C traffic but can reduce A or B reuse elsewhere. Tune $K_C$ against both effects. An arithmetic improvement that spills more partial C data can lose overall.

In the code `start != 0 or accumulate` determines whether to load the prior destination. `stop == K` determines whether to apply the epilogue. Biasing every reduction panel would add the bias repeatedly. Applying ReLU early is worse because negative partial sums can be essential to the final result. For contributions −5 and +3, applying ReLU after each panel gives 3; applying it only after the final sum gives 0.

## 4. Register microkernels

### 4.1 Outer products in registers

At a fixed reduction position $h$, the output update is a rank-one outer product,

$$
C_{I,J}\leftarrow C_{I,J}+A_{I,h}B_{h,J}.
$$

Let $V$ denote the number of FP32 lanes and $N_R=2V$. For each of $M_R$ output rows maintain two vector accumulators $c_{r,0}$ and $c_{r,1}$. Load two weight vectors $b_0,b_1$ once per reduction index. For every row $r$,

$$
x_r=\operatorname{splat}(A_{i+r,h}),\quad
c_{r,0}\gets\operatorname{fma}(x_r,b_0,c_{r,0}),\quad
c_{r,1}\gets\operatorname{fma}(x_r,b_1,c_{r,1}).
$$

The reference uses compile-time row loops. The compiler sees distinct accumulators and can keep them live in registers across the K loop. Different lanes produce different columns. No horizontal sum is needed.

| Specialization | Lanes | $M_R$ | $N_R$ | Accumulator vectors | $M_C$ | $K_C$ | $N_C$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Narrow | 4 | 4 | 8 | 8 | 64 | 128 | 128 |
| Mid | 8 | 6 | 16 | 12 | 60 | 128 | 128 |
| Wide | 16 | 8 | 32 | 16 | 64 | 128 | 128 |

The Mid row block is 60 to hold exactly ten full six-row tiles. Column block 128 is divisible by all three micro-panel widths. The constructor rejects tile parameters that would break these boundaries.

### 4.2 Registers, throughput and recurrence latency

The accumulator count is $M_R\lceil N_R/V\rceil$. With two live B vectors and a broadcast temporary, a rough minimum for this loop is $2M_R+3$ vector registers. Address calculations use additional general-purpose registers. Loop unrolling, prefetched data, epilogue masks and compiler choices can raise the actual demand.

If a processor can start $p$ vector FMAs per cycle with latency $\lambda$ cycles, a rough condition for hiding recurrence latency is at least $p\lambda$ independent accumulator chains. For a hypothetical two-start, four-cycle core, aim for at least eight chains. This model omits loads, addressing, cache misses, dependencies and clock changes. Selecting even more rows eventually forces spills or degrades code generation.

The idealized inner-loop payload intensity for one K step, ignoring amortized C traffic, is

$$
I_{\mathrm{micro}}=\frac{2M_RN_R}{4(M_R+N_R)}.
$$

For an $8\times32$ tile this is 512 floating-point operations over 160 input bytes, or 3.2 FLOP per byte at the scalar/vector load boundary. Of those bytes, 128 belong to two weight vectors and 32 to eight broadcast scalars.

### 4.3 What the compiler emitted

On the measured native x86-64 ReleaseFast build, disassembly of `Engine(16,8,64,128,128).blocked` showed two `vmovups` loads into ZMM16 and ZMM17, scalar broadcasts into ZMM18 and paired `vfmadd231ps` updates across ZMM15 through ZMM0 in the full tile loop. That is direct evidence that this build produced the intended vector arithmetic and sixteen accumulator registers. It does not establish the same code generation for another CPU target or every edge path.

```sh
nm gemm | grep blocked
objdump -d -Mintel gemm | grep -E 'vfmadd.*ps.*zmm' | head -20
objdump -d -Mintel gemm | less
```

Check the loop body itself. Repeated stack stores and reloads of accumulators inside the reduction loop suggest spilling. Loads from stack outside the loop may be harmless setup. Inspect vector widths and control flow as well as instruction names. A 16-lane Zig vector can be lowered to narrower machine operations on another processor.

### 4.4 Fringes and memory safety

A full column tile reads two complete vectors from packed B and writes two complete vectors per row. Row remainders execute the single-row specialization. A partial final column tile uses a single-row fringe kernel even for a tall problem. It loads and stores only valid C and bias elements via short temporary arrays. B is already padded with zeros. There is no permission to read past an A row or write padding into the customer's output.

For $N=129$ with $N_R=32$, four panels are complete and the fifth has one real column. The last panel still performs vector arithmetic on zero-padded lanes. Its weight padding is 31 columns for every reduction position. A smaller final microkernel or masked variant may be worthwhile for this shape.

## 5. Packed weights as a versioned runtime asset

### 5.1 Address mapping

The source B index is $hN+j$. Define $q=\lfloor j/N_R\rfloor$ and $r=j\bmod N_R$. The packed index is

$$
p(q,h,r)=(qK+h)N_R+r,\qquad
P[p(q,h,r)]=\begin{cases}B_{h,qN_R+r}&qN_R+r<N,\\0&\text{otherwise}.\end{cases}
$$

Packing allocates no internal buffer. Ask the specialization for `packedLen(K,N)`, reserve that many floats and pass the slice to `pack`. The caller owns the returned descriptor's backing data. For $K=2,N=3,N_R=8$ and source rows $(1,2,3)$ and $(4,5,6)$, the single panel contains each row's three entries followed by five zeros.

$$
N_p=N_R\left\lceil N/N_R\right\rceil,\qquad
S_p=4KN_p,\qquad
\mathrm{overhead}=\frac{N_p-N}{N}\quad(N>0).
$$

At $K=131,N=129,N_R=32$, the packed matrix has 20,960 floats or 83,840 bytes. The original has 16,899 floats or 67,596 bytes. Padding adds 16,244 bytes, approximately 24.0%. When the original weights are retained for training, budget for **both** representations, plus any replacement built during publication.

### 5.2 Packing break-even

Let $T_p$ be a pack cost, $T_d$ direct compute time, $T_c$ prepacked compute time and $q$ the number of uses before weights change. Packing is faster when

$$
T_p+qT_c<qT_d.
$$

If $T_d>T_c$, the first integer count strictly faster under the model is

$$
q_{\min}=\left\lfloor\frac{T_p}{T_d-T_c}\right\rfloor+1.
$$

If $T_d\le T_c$, repeated use alone cannot make this particular packed candidate win. Change the comparator to OpenBLAS to evaluate the case against a library. The medians of separately timed operations need not add up to the median of a combined operation. Use `repack16` to check the actual one-shot path. The model leaves out setup, memory pressure, cache interference and invalidation work.

### 5.3 Cache identity and lifetime

In the listing each specialization has its own `Packed` type. The descriptor carries K, N, a borrowed slice and an application-supplied revision. `bind` verifies dimensions, capacity and the expected revision, then stores the slice in a prepared `Job`. It does not read the source matrix or poll the revision during replay.

For the existing runtime, key a packed cache by stable weight identity, storage generation, content version, logical shape, layout or transpose state, dtype, kernel format version, $N_R$, target features and quantization metadata. This pack format spans all of K. Changing only $K_C$ need not change that format. Altering $N_R$ changes the mapping immediately.

```mermaid
flowchart TD
    W["Weight version published"] --> P["Pack into an unused buffer"]
    P --> B["Validate and bind a new job"]
    B --> S["Publish at a safe boundary"]
    S --> R["Readers use one generation"]
    R --> A["Acknowledge last use"]
    A --> F["Retire the previous buffer"]
```

Never overwrite the packed data underneath a bound job. A stale-version check during binding cannot discover later raw mutation. On an optimizer update, build a replacement, publish the new job, and keep the old allocation alive until every prior reader completes. If one-shot training updates weights every batch, include the repack cost when comparing dispatch candidates.

## 6. SIMD specialization and kernel selection

### 6.1 Compile-time families

`Engine(lanes,mr,mc,kc,nc)` returns a specialized type. Each type owns a packing rule and a blocked function. `bind` records the selected function in a single job descriptor, so a runner does not branch on vector width per output element. The full-tile path and the fringe path are separate compile-time instantiations. Their branches can be optimized independently.

The exposed widths are starting points. Four FP32 lanes represent 128 bits, eight represent 256 bits and sixteen represent 512 bits. A logical width says nothing by itself about native instruction width or sustained clock frequency. A narrow target may split a large vector, and a wide target may prefer a smaller tile when memory or register pressure dominates.

For a native build, the benchmark above uses `-mcpu=native`. That binary may require features unavailable on another computer. For deployment, compile a conservative baseline and separately targeted variants behind a compatible ABI. Check the host and operating system's enabled vector state before selecting a specialized object. The listing builds a single host-targeted executable and does not implement portable runtime CPU probing.

### 6.2 Selection as a constrained optimization

Construct the legal candidates first. Require the requested numeric policy, dtype, layout, alias contract, cache format, alignment, memory budget and scheduling constraints. For candidate $i$ and expected reuse count $q$, a useful cost model is

$$
T_i(q)=T_{\mathrm{compute},i}+T_{\mathrm{dispatch},i}
+T_{\mathrm{sync},i}+\frac{T_{\mathrm{pack},i}+T_{\mathrm{bind},i}}{q}.
$$

Estimate terms from measurements that do not already include each other. For example, the four-worker benchmark already includes dispatch and completion waits. Do not add a second wake-up estimate. For a latency-sensitive model, add a tail-latency constraint before selecting the fastest remaining candidate. Store the winning policy by shape class and target configuration. Revalidate on a different CPU or major compiler change.

A useful first candidate table for this engine is:

| Workload | First candidates to compare | Reason |
|---|---|---|
| One or a few rows | Single-thread packed, direct, library GEMM or a specialized GEMV | Few row bands and low inter-row reuse |
| Small fixed inference | Single-thread packed with fused bias and activation | Stable weights and low launch overhead |
| Narrow or irregular columns | Mid-width or narrow fringe kernels, library fallback | Lower padding and lane waste |
| Large square matrices | Packed single-thread, persistent team, OpenBLAS | Sufficient work may amortize synchronization |
| Weights changing each step | Direct, repack plus compute, library | Warm compute alone understates cost |
| Strict separate rounding | Existing guide 04 path or another verified candidate | Explicit fused multiply-add changes some results |

These are candidates, not universal winners. Notice that one input row and a short, wide batch can have the same FLOP count yet very different blocking behavior.

### 6.3 A packing option for A

A is deliberately read directly in this implementation. For fixed $K$ and adjacent output rows, the full tile reads $A_{i+r,h}$ with distance $K$ floats between rows. An optional A pack arranges a micro-panel as $A_p[hM_R+r]$. It can reduce address-generation work and improve locality for poorly strided inputs. It also adds $O(MK)$ copying and requires per-worker scratch.

If B is shared and stable while A changes every callback, packing A must pay for itself within the current invocation. For a small M or already contiguous inputs, leave A direct until an A/B experiment with the same arithmetic kernel establishes a benefit. The current measurements do not isolate A packing.

## 7. Multithreading without splitting the dot product

### 7.1 Partition C into exclusive row bands

The team includes the caller as member zero. Starting a team of four spawns three workers. Each worker writes a disjoint range of C rows, reads corresponding A rows and shares packed B and optional bias read-only. No worker accumulates into another worker's output. There are no atomics inside the arithmetic loops.

Choose a scheduling grain $g=8$ rows. With $P$ participating threads define

$$
H=\lceil M/g\rceil,\qquad q=\lfloor H/P\rfloor,\qquad r=H\bmod P.
$$

Worker $t$ receives tile indices

$$
u_t=tq+\min(t,r),\qquad v_t=u_t+q+[t<r].
$$

Its row interval is $[\min(M,gu_t),\min(M,gv_t))$. Adjacent endpoints match, the first start is zero, and the last end is M. Equal-sized bands differ by at most one scheduling tile before clipping the final band. The code avoids computing a potentially overflowing padded final row by using M directly at the terminal tile.

For $M=71$ and four members, $H=9$. The row ranges are $[0,24)$, $[24,40)$, $[40,56)$ and $[56,71)$. For $M=1$, only member zero does useful work. The reference deliberately still signals all workers so the benchmark reveals the dispatch cost.

### 7.2 A synchronization protocol that survives early and late wake-ups

```mermaid
flowchart TD
    A["Publish job under mutex"] --> B["Advance generation and signal workers"]
    B --> C["Caller computes band zero"]
    B --> D["Workers compute their assigned bands"]
    D --> E["Decrement pending count while locked"]
    E --> F["Final worker signals completion"]
    C --> G["Caller checks pending count"]
    F --> G
    G --> H["Clear borrowed job and return"]
```

A condition signal is not persistent state. The generation and pending count are the state. A newly started worker can miss a broadcast and still observe an unseen generation when it first acquires the mutex. A spurious wake-up cannot cause repeated execution because each worker rechecks the predicate. The submitter waits in a loop until all background workers finish. If they finish before the caller returns from its own band, the predicate is already satisfied.

Keep a `Team` at a stable address from `start` until `deinit`. Its threads retain a pointer to it. Initialize once, submit from one thread, and shut down only when there is no outstanding call. The setup error path stops and joins workers already created if a later thread cannot start. The job pointer is borrowed only until the synchronous call completes. Concurrent submissions or destruction are unsupported.

### 7.3 Parallel crossover and false sharing

If $T_1$ is serial compute time, $P$ the member count, $\eta$ a useful-work efficiency and $H_s$ fixed synchronization time, a simple estimate is

$$
T_P\approx\frac{T_1}{P\eta}+H_s,\qquad
S_P=\frac{T_1}{T_P},\qquad E_P=\frac{S_P}{P}.
$$

When $P\eta>1$, a gain requires $T_1>H_s/(1-1/(P\eta))$. Use this as a screening rule before benchmarking. The number of row tiles also caps useful concurrency. If there are too few rows, partition columns on aligned panel boundaries or keep the job serial.

Disjoint rows remove data races. They can still share a cache line at a partition boundary. With byte line width $L$, base address $B_C$ and row stride $4N$, a band beginning at row $i$ starts on a line boundary when $(B_C+4Ni)\bmod L=0$. Pad row pitch or choose aligned split points when a measured bottleneck justifies it. The current API accepts dense natural-alignment slices and does not guarantee cache-line-aligned splits.

An alternative split along K computes partial matrices $C^{(p)}=A_{:,K_p}B_{K_p,:}$ and reduces $\sum_p C^{(p)}$. A simple scheme requires up to $P$ output-sized temporary arrays, an additional reduction and a specified merge order. Applying bias or ReLU to each partial would be incorrect. Reserve split-K for shapes where row or column partitioning leaves large amounts of hardware idle.

### 7.4 Threading policy for the DAW

The persistent team uses mutexes, condition variables and blocking waits. It is suited to offline processing, normal inference and training experiments. It is not a hard real-time callback primitive. For Relay, choose the serial prepared job on the callback only after measuring its worst observed time under load. For asynchronous work, use a bounded block queue and a defined latency and underrun policy. Never call a multithreaded BLAS routine independently from every engine worker without controlling nested parallelism.

At $f_s=48{,}000$ Hz, $F=64$ frames give the entire audio callback $F/f_s\approx1.333$ ms. The model receives only part of that budget. A single median GEMM number cannot establish readiness for the audio thread. Include input staging, state transitions, nonlinearities, buffer transfers and concurrent host workloads in a separate end-to-end test.

## 8. Correctness before speed

### 8.1 Independent FP64 reference

The checker reads the original unpacked B and computes each result with ordinary FP64 products and sums in row-major coordinates. It adds old C only when requested, then applies the optional bias and activation. This is independent of the packed offset formula and worker partitioning.

Let $u=2^{-24}$ be the FP32 unit roundoff near one under round-to-nearest and $\gamma_k=ku/(1-ku)$ for $ku<1$. In a standard finite, non-overflowing dot product model, a useful scale is $\sum_h|A_{ih}B_{hj}|$. Relative error against only the final result can be misleading when positive and negative products nearly cancel. The test uses a conservative fixture-specific acceptance threshold

$$
|c_{ij}-c^{64}_{ij}|\le 10^{-6}+(K+3)2^{-23}
\left(|\beta c_{ij}^{old}|+\sum_h|A_{ih}B_{hj}|+|b_j|\right).
$$

Absent terms are zero. Nonfinite observed results in these finite fixtures fail. The threshold is an engineering check, not a universal error certificate. It can be generous for large K. Add maximum observed absolute, scaled and ULP errors for a production numerical qualification. Test overflow, signed zeros, subnormals and deliberate NaNs separately according to the model contract.

### 8.2 Test matrix

| Test | What it exercises |
|---|---|
| Width and fringe sweep | Three kernel families × thirteen N values, M=11 and K=23, FP64 reference plus output canaries |
| Multi-block accumulation | $67\times257\times131$ for each family, initialized C, bias and ReLU, traversing MC, KC and NC boundaries |
| Empty dimensions | Zero K with bias and activation, zero M, zero N |
| Invalid contracts | Overlapping pack source and destination, C overlap with inputs, stale revision, size mismatch and overflow |
| Packed identity | Exact padding positions and independence from later changes to the original unpacked source |
| Persistent workers | Four participants, five row counts, 32 submissions each, equality with the direct FMA baseline |
| Fixed storage | A 128-byte allocator exhausted before packing, binding and 1,024 serial replays |

The 128-byte test places the packed payload in the fixed allocator. Inputs, output and descriptors remain separate. The serial kernel has no allocator argument or allocation calls. The test does not intercept every possible process allocation, and it does not cover thread creation, dynamic loading, a vendor library's internal buffers or page faults.

### 8.3 Ownership obligations

A job borrows A, packed B, output C and optional bias. C must not overlap any of its read operands. Read-only operands may alias if the resulting logical interpretation is correct. Ordinary contiguous host slices are assumed. Address comparison cannot detect a second virtual mapping of the same physical page. The kernel trusts the host to keep all slices alive and unmoved.

The packing destination must be distinct from its source. It must also be private while being written. Never repack a buffer currently read by another job. `bind` validates only the arguments it receives. It cannot undo damage done by an earlier pack over an unrelated live input. Use the lifetime manager from guide 03 to reserve separate storage before the pack begins.

## 9. BLAS benchmarking methodology

### 9.1 Call the same operation

The benchmark calls the C ABI directly from Zig. The matrix order is row-major with both transpose flags set to no transpose. For the positive, contiguous benchmark fixtures use `lda=K`, `ldb=N` and `ldc=N`. The argument order is M, N, K in CBLAS, while the tables in this guide use **M × K × N**, matching the two source shapes. The row-major and no-transpose enum values in the tested ABI are 101 and 111.

Use a compatible LP64 build whose size arguments are 32-bit C integers. All benchmark inputs fit. A generalized adapter should validate every dimension and leading dimension before converting to `c_int`, handle zero sizes explicitly and verify the provider's integer ABI. The native Zig implementation performs its own checked `usize` size arithmetic.

The loader requests the actual OpenBLAS configuration, processor name and thread-count controls. The benchmark sets the OpenBLAS count to one for the serial comparison and four for the team comparison, checking the getter each time. The configured limit is not evidence that four threads participated in each particular call. A library may choose a serial kernel for a small shape.

### 9.2 What is inside each timed region

| Log label | Timed work |
|---|---|
| `direct8` | Direct row-major eight-lane FMA baseline, no packing |
| `packed4`, `packed8`, `packed16` | Already bound and packed serial job |
| `pack16` | Copy and pad wide weights into existing storage, no multiplication |
| `repack16` | Pack into existing storage, bind the wide job and compute |
| `team16` | Publish prebound wide job, wake the persistent team, compute and join at the barrier |
| `openblas` | One CBLAS SGEMM call, including any internal work performed during that call |

No variant times allocation of the input arrays, random data generation, thread creation, loader initialization or the FP64 check. The prepacked paths amortize weight transformation. OpenBLAS receives ordinary unpacked arrays on every call. The prepacked result is a deployment comparison for static weights. The `repack16` result is a closer end-to-end comparison for changing weights. Neither measures the cost of creating a new packed allocation on every call.

For a more controlled experiment comparing packing algorithms, instrument the library's packing path or use a provider-specific prepacked API. The benchmark here makes no claim about how the library internally packs or caches weights.

### 9.3 Timing protocol

The test host reported Intel Xeon Platinum 8573C in a Linux x86-64 virtualized environment with logical CPUs 0–8 allowed. The benchmark was built with Zig 0.15.2 ReleaseFast and `-mcpu=native`. The loaded LP64 library came from SciPy 1.17.0 and reported OpenBLAS 0.3.30, dynamic architecture, no affinity, core SkylakeX and maximum 64 configured threads. The application did not pin threads or reserve dedicated cores.

For each shape, the harness initializes a deterministic data set using seed 313. Each variant gets four warm-up calls. For each compute variant, all warmed output elements are checked against the FP64 oracle before timing. Then each method produces 15 batch averages. The compute repetition count is the integer part of $8{,}000{,}000/(2MKN)$ clamped to 1–256. The packing-only repetition count uses $1{,}048{,}576/(KN)$ with the same clamp. A compiler optimization barrier preserves observable stores. The reported middle sample is the eighth sorted batch average.

I executed the complete harness in five fresh processes. For each configuration the table gives the median of those five process medians and their minimum-to-maximum range. Time is microseconds per call. GFLOP/s is recomputed from the aggregate median. The pure packing row has no GEMM rate. The program prints a numeric zero in its rate field for that case.

The run order was fixed. Warm caches, dynamic frequency, competing tasks, thread placement, timer overhead and interactions with the library's own worker pool can affect results. Five medians are descriptive, not confidence intervals or worst-case deadlines. A production study should interleave candidate order, include cold-start and repeated hot calls separately, pin CPUs where appropriate and use hardware counters to attribute the differences.

## 10. Measured results

### 10.1 All 45 configurations

| M × K × N | Path | Threads | Median µs | Range of process medians µs | GFLOP/s |
|---|---|---:|---:|---:|---:|
| 1 × 256 × 256 | direct8 | 1 | 10.193 | 10.005–11.799 | 12.86 |
| 1 × 256 × 256 | packed4 | 1 | 8.475 | 8.279–9.103 | 15.47 |
| 1 × 256 × 256 | packed8 | 1 | 4.136 | 4.061–4.885 | 31.69 |
| 1 × 256 × 256 | packed16 | 1 | 2.276 | 2.266–2.278 | 57.59 |
| 1 × 256 × 256 | pack16 | 1 | 12.222 | 11.230–12.826 | — |
| 1 × 256 × 256 | repack16 | 1 | 15.284 | 14.405–17.336 | 8.58 |
| 1 × 256 × 256 | openblas | 1 | 2.025 | 2.022–2.082 | 64.73 |
| 1 × 256 × 256 | team16 | 4 | 76.279 | 72.157–86.228 | 1.72 |
| 1 × 256 × 256 | openblas | 4 | 2.027 | 2.024–2.268 | 64.66 |
| 64 × 32 × 64 | direct8 | 1 | 7.516 | 7.403–8.506 | 34.88 |
| 64 × 32 × 64 | packed4 | 1 | 7.104 | 6.964–7.737 | 36.90 |
| 64 × 32 × 64 | packed8 | 1 | 3.698 | 3.601–4.662 | 70.89 |
| 64 × 32 × 64 | packed16 | 1 | 1.706 | 1.620–1.988 | 153.66 |
| 64 × 32 × 64 | pack16 | 1 | 0.497 | 0.411–0.558 | — |
| 64 × 32 × 64 | repack16 | 1 | 2.415 | 2.176–2.688 | 108.55 |
| 64 × 32 × 64 | openblas | 1 | 1.566 | 1.553–1.573 | 167.40 |
| 64 × 32 × 64 | team16 | 4 | 82.669 | 72.263–89.675 | 3.17 |
| 64 × 32 × 64 | openblas | 4 | 1.568 | 1.556–1.663 | 167.18 |
| 127 × 131 × 129 | direct8 | 1 | 244.845 | 237.520–261.989 | 17.53 |
| 127 × 131 × 129 | packed4 | 1 | 136.121 | 135.736–160.066 | 31.53 |
| 127 × 131 × 129 | packed8 | 1 | 72.434 | 72.137–73.753 | 59.26 |
| 127 × 131 × 129 | packed16 | 1 | 53.872 | 48.525–54.011 | 79.68 |
| 127 × 131 × 129 | pack16 | 1 | 4.127 | 3.874–4.634 | — |
| 127 × 131 × 129 | repack16 | 1 | 60.787 | 60.097–61.041 | 70.61 |
| 127 × 131 × 129 | openblas | 1 | 40.929 | 38.346–44.859 | 104.87 |
| 127 × 131 × 129 | team16 | 4 | 88.552 | 81.765–197.487 | 48.47 |
| 127 × 131 × 129 | openblas | 4 | 49.954 | 33.781–51.790 | 85.93 |
| 256 × 256 × 256 | direct8 | 1 | 2790.118 | 2615.170–3041.613 | 12.03 |
| 256 × 256 × 256 | packed4 | 1 | 900.941 | 887.880–1113.018 | 37.24 |
| 256 × 256 × 256 | packed8 | 1 | 481.117 | 441.780–534.290 | 69.74 |
| 256 × 256 × 256 | packed16 | 1 | 228.899 | 197.726–257.356 | 146.59 |
| 256 × 256 × 256 | pack16 | 1 | 11.292 | 11.209–11.296 | — |
| 256 × 256 × 256 | repack16 | 1 | 236.390 | 211.897–363.010 | 141.95 |
| 256 × 256 × 256 | openblas | 1 | 255.656 | 230.726–261.316 | 131.25 |
| 256 × 256 × 256 | team16 | 4 | 163.856 | 136.678–219.381 | 204.78 |
| 256 × 256 × 256 | openblas | 4 | 189.705 | 93.490–210.062 | 176.88 |
| 512 × 512 × 512 | direct8 | 1 | 23290.121 | 22508.946–26622.660 | 11.53 |
| 512 × 512 × 512 | packed4 | 1 | 8553.696 | 7704.470–8615.402 | 31.38 |
| 512 × 512 × 512 | packed8 | 1 | 4088.675 | 3695.963–4662.627 | 65.65 |
| 512 × 512 × 512 | packed16 | 1 | 2061.214 | 1862.612–2651.804 | 130.23 |
| 512 × 512 × 512 | pack16 | 1 | 65.834 | 56.716–94.894 | — |
| 512 × 512 × 512 | repack16 | 1 | 2195.898 | 1975.492–2442.090 | 122.24 |
| 512 × 512 × 512 | openblas | 1 | 2330.582 | 2007.928–2636.182 | 115.18 |
| 512 × 512 × 512 | team16 | 4 | 1202.435 | 1085.996–1325.793 | 223.24 |
| 512 × 512 × 512 | openblas | 4 | 1013.339 | 644.716–1254.642 | 264.90 |

### 10.2 What changes the decision

**One input row.** With $1\times256\times256$, the direct path took 10.193 µs, warmed wide Zig took 2.276 µs, standalone packing took 12.222 µs, and repacking plus compute took 15.284 µs. Against the direct path, the simplified break-even estimate is $\lfloor12.222/(10.193-2.276)\rfloor+1=2$ uses. Against the measured single-thread OpenBLAS median of 2.025 µs, there is no positive reuse count that makes this warmed Zig candidate faster under the simple model. A specialized single-row kernel is a worthwhile next experiment.

**The linear-layer shape from guide 04.** At $64\times32\times64$, single-thread OpenBLAS took 1.566 µs, wide prepacked Zig took 1.706 µs and the direct path took 7.516 µs. The team took 82.669 µs. Keep this shape serial on the measured setup. For an actual layer, benchmark the fused Zig bias and ReLU against OpenBLAS plus equivalent postprocessing. These numbers cover GEMM alone. They cannot be compared directly with the previous guide's fused layer timing.

**Irregular edges.** At $127\times131\times129$, OpenBLAS took 40.929 µs on one configured thread and wide Zig took 53.872 µs. Padding, a one-column fringe and the short final reduction block are plausible contributors. The timings do not isolate the cause. Compare $N=128,129,144,160$ holding M and K constant, then vary K separately.

**Square matrices.** At $256^3$ and $512^3$ the wide prepacked serial Zig path had lower aggregate medians than single-thread OpenBLAS. The five-process ranges overlap in both cases. The evidence supports keeping the native candidate in the selector. It does not establish general superiority over BLAS. Changing microkernel shape, lane width, packing format and cache blocking together also prevents attributing the improvement to one optimization.

**Parallel crossover.** For $256^3$ the four-member team improved on packed serial Zig by about $228.899/163.856=1.40\times$. For $512^3$ the factor was about $2061.214/1202.435=1.71\times$, or roughly 43% parallel efficiency. On the largest matrix the four-thread OpenBLAS median was 1,013.339 µs versus 1,202.435 µs for the Zig team. A four-thread Zig route was slower than serial Zig on every smaller non-square fixture. Establish a measured crossover for each target and shape family before enabling workers automatically.

### 10.3 Recompute the aggregate without another dependency

The following optional script reads the five terminal logs using only the Python standard library. All computation kernels and the timing harness are native Zig. This script reproduces the aggregation convention rather than executing the matrices.

```python
import csv
from collections import defaultdict
from statistics import median

groups = defaultdict(list)
for trial in range(1, 6):
    with open(f"trial{trial}", encoding="utf-8") as f:
        print(next(f).strip())
        rows = list(csv.DictReader(f))
        assert len(rows) == 45
        for r in rows:
            key = (int(r["M"]), int(r["K"]), int(r["N"]),
                   r["method"], int(r["threads"]))
            groups[key].append(int(r["median_ns"]))
assert len(groups) == 45
for (m, k, n, name, threads), values in groups.items():
    assert len(values) == 5
    ns = median(values)
    rate = None if name == "pack16" else round(2*m*n*k/ns, 2)
    print(m, k, n, name, threads, ns/1000, min(values)/1000,
          max(values)/1000, rate)
```

## 11. How to read and adapt the source

| Extracted lines | Responsibility |
|---|---|
| 1–34 | Shape, options, checked sizes, overlap predicate and bound job |
| 35–76 | Compile-time parameters, packed weight layout, bind contract and tail loads |
| 77–155 | Register tile and five surrounding blocked loops |
| 156–239 | Three specializations, worker startup, partition, barrier and teardown |
| 240–290 | Direct comparator, dynamic CBLAS loading and deterministic input generation |
| 291–417 | FP64 checker, fixtures and seven tests |
| 418–511 | Timing protocol, shape selection and executable entry point |

The native call sequence is to choose a specialization, reserve the exact number of packed floats with `packedLen`, pack once, bind the input and output arrays, and call `job.run()` repeatedly. The test named “packing layout, tail padding and source independence” shows a minimal example. The worker test demonstrates a stable team scoped by `defer team.deinit()`.

Use `accumulate=false` for an ordinary layer. Use `accumulate=true` to add a product into a previously initialized destination. If the application splits a larger operation into multiple **separate** jobs, supply bias and ReLU only to the final job. Each job treats its own source K dimension as the full reduction. Internal cache panels already handle this automatically.

## 12. Complete native Zig source

```zig
const std = @import("std");
const T = std.testing;
const A = std.mem.Allocator;
pub const Shape = struct { m: usize, k: usize, n: usize };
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
    s: Shape,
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
        pub fn bind(s: Shape, a: []const f32, w: Packed, revision: u64, c: []f32, o: Options) !Job {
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
pub const Wide = Engine(16, 8, 64, 128, 128);
pub const Team = struct {
    const max_workers = 8;
    members: usize = 1,
    threads: [max_workers - 1]std.Thread = undefined,
    mu: std.Thread.Mutex = .{},
    ready: std.Thread.Condition = .{},
    done: std.Thread.Condition = .{},
    generation: u64 = 0,
    stop: bool = false,
    left: usize = 0,
    job: ?*const Job = null,
    // Initialize once at its final address. The caller is lane 0.
    pub fn start(t: *Team, n: usize) !void {
        if (n == 0 or n > max_workers) return error.ThreadCount;
        t.* = .{ .members = n };
        var created: usize = 0;
        errdefer t.shutdown(created);
        for (1..n) |i| {
            t.threads[i - 1] = try std.Thread.spawn(.{}, worker, .{ t, i });
            created += 1;
        }
    }
    fn shutdown(t: *Team, n: usize) void {
        t.mu.lock();
        t.stop = true;
        t.ready.broadcast();
        t.mu.unlock();
        for (t.threads[0..n]) |th| th.join();
    }
    pub fn deinit(t: *Team) void {
        t.shutdown(t.members - 1);
    }
    fn part(j: *const Job, id: usize, total: usize) void {
        const tiles = ceiling(j.s.m, 8);
        const a = tiles / total;
        const b = tiles % total;
        const first = id * a + @min(id, b);
        const last = first + a + @as(usize, @intFromBool(id < b));
        const lo = if (first == tiles) j.s.m else first * 8;
        const hi = if (last == tiles) j.s.m else last * 8;
        j.runRange(j, lo, hi);
    }
    fn worker(t: *Team, id: usize) void {
        var seen: u64 = 0;
        t.mu.lock();
        while (true) {
            while (!t.stop and t.generation == seen) t.ready.wait(&t.mu);
            if (t.stop) {
                t.mu.unlock();
                return;
            }
            seen = t.generation;
            const j = t.job.?;
            t.mu.unlock();
            part(j, id, t.members);
            t.mu.lock();
            t.left -= 1;
            if (t.left == 0) t.done.signal();
        }
    }
    // Single submitting thread. No concurrent destruction.
    pub fn run(t: *Team, j: *const Job) void {
        if (t.members == 1) {
            j.run();
            return;
        }
        t.mu.lock();
        t.left = t.members - 1;
        t.job = j;
        t.generation +%= 1;
        t.ready.broadcast();
        t.mu.unlock();
        part(j, 0, t.members);
        t.mu.lock();
        while (t.left != 0) t.done.wait(&t.mu);
        t.job = null;
        t.mu.unlock();
    }
};

// Direct row-major comparator. No packing, alpha=1, beta=0.
fn direct(s: Shape, a: []const f32, b: []const f32, c: []f32) void {
    const V = @Vector(8, f32);
    for (0..s.m) |i| {
        var col: usize = 0;
        while (s.n - col >= 8) : (col += 8) {
            var sum: V = @splat(0);
            for (0..s.k) |h| {
                const x: V = @splat(a[i * s.k + h]);
                const y: V = b[h * s.n + col ..][0..8].*;
                sum = @mulAdd(V, x, y, sum);
            }
            c[i * s.n + col ..][0..8].* = sum;
        }
        while (col < s.n) : (col += 1) {
            var sum: f32 = 0;
            for (0..s.k) |h| sum = @mulAdd(f32, a[i * s.k + h], b[h * s.n + col], sum);
            c[i * s.n + col] = sum;
        }
    }
}
const Blas = struct {
    const Fn = *const fn (c_int, c_int, c_int, c_int, c_int, c_int, f32, [*]const f32, c_int, [*]const f32, c_int, f32, [*]f32, c_int) callconv(.c) void;
    const Info = *const fn () callconv(.c) [*:0]const u8;
    lib: std.DynLib,
    sgemm: Fn,
    set: *const fn (c_int) callconv(.c) void,
    get: *const fn () callconv(.c) c_int,
    fn symbol(lib: *std.DynLib, comptime F: type, comptime name: [:0]const u8) !F {
        return lib.lookup(F, name) orelse lib.lookup(F, "scipy_" ++ name) orelse error.MissingSymbol;
    }
    fn open(path: []const u8) !Blas {
        var lib = try std.DynLib.open(path);
        errdefer lib.close();
        const config = try symbol(&lib, Info, "openblas_get_config");
        const core = try symbol(&lib, Info, "openblas_get_corename");
        const text = std.mem.span(config());
        if (std.mem.indexOf(u8, text, "USE64BITINT") != null) return error.NeedLP64;
        std.debug.print("{s} core={s}\n", .{ text, core() });
        return .{ .lib = lib, .sgemm = try symbol(&lib, Fn, "cblas_sgemm"), .set = try symbol(&lib, *const fn (c_int) callconv(.c) void, "openblas_set_num_threads"), .get = try symbol(&lib, *const fn () callconv(.c) c_int, "openblas_get_num_threads") };
    }
    fn run(b: *const Blas, s: Shape, x: []const f32, y: []const f32, z: []f32) void {
        // Benchmark fixtures have positive dimensions fitting signed C int.
        const m: c_int = @intCast(s.m);
        const n: c_int = @intCast(s.n);
        const k: c_int = @intCast(s.k);
        b.sgemm(101, 111, 111, m, n, k, 1, x.ptr, k, y.ptr, n, 0, z.ptr, n);
    }
};
fn fill(r: std.Random, x: []f32) void {
    for (x) |*v| v.* = r.float(f32) - 0.5;
}
fn check(s: Shape, x: []const f32, y: []const f32, z: []const f32, old: []const f32, o: Options) !void {
    for (0..s.m) |i| for (0..s.n) |j| {
        var v: f64 = if (o.accumulate) old[i * s.n + j] else 0;
        var scale = @abs(v);
        for (0..s.k) |h| {
            const prod = @as(f64, x[i * s.k + h]) * y[h * s.n + j];
            v += prod;
            scale += @abs(prod);
        }
        if (o.bias) |b| {
            v += b[j];
            scale += @abs(b[j]);
        }
        if (o.relu and !(v > 0)) v = 0;
        const actual = z[i * s.n + j];
        const tol = 1e-6 + (@as(f64, @floatFromInt(s.k)) + 3) * 0x1p-23 * scale;
        if (!std.math.isFinite(actual) or @abs(actual - v) > tol) return error.NumericMismatch;
    };
}
fn fixture(comptime E: type, s: Shape, o0: Options) !void {
    const a = T.allocator;
    const x = try a.alloc(f32, s.m * s.k);
    defer a.free(x);
    const y = try a.alloc(f32, s.k * s.n);
    defer a.free(y);
    const old = try a.alloc(f32, s.m * s.n);
    defer a.free(old);
    const out = try a.alloc(f32, old.len + 2);
    defer a.free(out);
    const c = out[1 .. out.len - 1];
    const b = try a.alloc(f32, s.n);
    defer a.free(b);
    const buf = try a.alloc(f32, try E.packedLen(s.k, s.n));
    defer a.free(buf);
    var rng = std.Random.DefaultPrng.init(444);
    const r = rng.random();
    fill(r, x);
    fill(r, y);
    fill(r, old);
    fill(r, b);
    var o = o0;
    if (o.relu) o.bias = b;
    @memset(out, 113);
    if (o.accumulate) @memcpy(c, old) else @memset(c, std.math.nan(f32));
    const p = try E.pack(buf, y, s.k, s.n, 9);
    const job = try E.bind(s, x, p, 9, c, o);
    job.run();
    try T.expect(out[0] == 113 and out[out.len - 1] == 113);
    try check(s, x, y, c, old, o);
}
test "SIMD widths and row/column tails against f64" {
    inline for (.{ Narrow, Mid, Wide }) |E| {
        for ([_]usize{ 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65 }) |n| {
            try fixture(E, .{ .m = 11, .k = 23, .n = n }, .{});
        }
    }
}
test "multiple MC NC KC blocks with bias relu and beta one" {
    inline for (.{ Narrow, Mid, Wide }) |E| try fixture(E, .{ .m = 67, .k = 257, .n = 131 }, .{ .accumulate = true, .relu = true });
}
test "empty reduction, columns and rows" {
    try fixture(Mid, .{ .m = 3, .k = 0, .n = 17 }, .{ .relu = true });
    try fixture(Wide, .{ .m = 2, .k = 4, .n = 0 }, .{});
    try fixture(Narrow, .{ .m = 0, .k = 3, .n = 5 }, .{});
}
test "alias, version, shape and overflow checks" {
    var buf: [16]f32 = undefined;
    var c = [_]f32{4};
    try T.expectError(error.Alias, Mid.pack(&buf, buf[0..1], 1, 1, 0));
    const p = try Mid.pack(&buf, &.{2}, 1, 1, 3);
    const s = Shape{ .m = 1, .k = 1, .n = 1 };
    try T.expectError(error.Alias, Mid.bind(s, &c, p, 3, &c, .{}));
    try T.expectError(error.Alias, Mid.bind(s, &.{3}, p, 3, buf[0..1], .{}));
    try T.expectError(error.Alias, Mid.bind(s, &.{3}, p, 3, &c, .{ .bias = &c }));
    try T.expectError(error.Stale, Mid.bind(s, &.{3}, p, 4, &c, .{}));
    try T.expectError(error.Size, Mid.bind(s, &.{}, p, 3, &c, .{}));
    try T.expectError(error.Overflow, Mid.packedLen(std.math.maxInt(usize), 32));
    try T.expect(c[0] == 4);
}
test "packing layout, tail padding and source independence" {
    var y = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var buf: [16]f32 = undefined;
    const p = try Narrow.pack(&buf, &y, 2, 3, 1);
    @memset(&y, 0);
    try T.expectEqualSlices(f32, &.{ 1, 2, 3, 0, 0, 0, 0, 0, 4, 5, 6, 0, 0, 0, 0, 0 }, &buf);
    var c: [3]f32 = undefined;
    const j = try Narrow.bind(.{ .m = 1, .k = 2, .n = 3 }, &.{ 1, 2 }, p, 1, &c, .{});
    j.run();
    try T.expectEqualSlices(f32, &.{ 9, 12, 15 }, &c);
}
test "persistent workers repeat odd shapes and idle workers" {
    var team: Team = undefined;
    try T.expectError(error.ThreadCount, team.start(0));
    try team.start(4);
    defer team.deinit();
    var x: [71 * 17]f32 = undefined;
    var y: [17 * 39]f32 = undefined;
    var buf: [17 * 64]f32 = undefined;
    var c: [71 * 39]f32 = undefined;
    var ref: [71 * 39]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    fill(rng.random(), &x);
    fill(rng.random(), &y);
    const p = try Wide.pack(&buf, &y, 17, 39, 0);
    for ([_]usize{ 1, 8, 9, 31, 71 }) |m| {
        const s = Shape{ .m = m, .k = 17, .n = 39 };
        direct(s, x[0 .. 17 * m], &y, &ref);
        const j = try Wide.bind(s, x[0 .. 17 * m], p, 0, c[0 .. 39 * m], .{});
        for (0..32) |_| {
            @memset(&c, std.math.nan(f32));
            team.run(&j);
            try T.expectEqualSlices(f32, ref[0 .. 39 * m], c[0 .. 39 * m]);
        }
    }
}
test "one full replay with allocator exhausted" {
    var data: [128]u8 align(64) = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&data);
    const buf = try fixed.allocator().alloc(f32, 32);
    try T.expectError(error.OutOfMemory, fixed.allocator().alloc(u8, 1));
    const p = try Mid.pack(buf, &.{ 1, 2, 3, 4 }, 2, 2, 1);
    var c: [2]f32 = undefined;
    const j = try Mid.bind(.{ .m = 1, .k = 2, .n = 2 }, &.{ 1, 2 }, p, 1, &c, .{});
    for (0..1024) |_| j.run();
    try T.expectEqualSlices(f32, &.{ 7, 10 }, &c);
}

const Case = struct {
    s: Shape,
    x: []f32,
    y: []f32,
    z: []f32,
    buf: []f32,
    job: Job,
    team: *Team,
    blas: *Blas,
};
const Method = enum { direct8, packed4, packed8, packed16, pack16, repack16, team16, openblas };
fn invoke(comptime method: Method, c: *Case) !void {
    switch (method) {
        .direct8 => direct(c.s, c.x, c.y, c.z),
        .packed4, .packed8, .packed16 => c.job.run(),
        .pack16 => {
            _ = try Wide.pack(c.buf, c.y, c.s.k, c.s.n, 1);
            std.mem.doNotOptimizeAway(c.buf.ptr);
        },
        .repack16 => {
            const p = try Wide.pack(c.buf, c.y, c.s.k, c.s.n, 1);
            const j = try Wide.bind(c.s, c.x, p, 1, c.z, .{});
            j.run();
        },
        .team16 => c.team.run(&c.job),
        .openblas => c.blas.run(c.s, c.x, c.y, c.z),
    }
    std.mem.doNotOptimizeAway(c.z.ptr);
}
fn measure(comptime method: Method, c: *Case, threads: usize) !void {
    const s = c.s;
    const E = switch (method) {
        .packed4 => Narrow,
        .packed8 => Mid,
        else => Wide,
    };
    const p = try E.pack(c.buf[0..try E.packedLen(s.k, s.n)], c.y, s.k, s.n, 1);
    c.job = try E.bind(s, c.x, p, 1, c.z, .{});
    @memset(c.z, std.math.nan(f32));
    for (0..4) |_| try invoke(method, c);
    if (method != .pack16) try check(s, c.x, c.y, c.z, &.{}, .{});
    const flops = 2 * s.m * s.n * s.k;
    const reps = if (method == .pack16) @max(1, @min(256, 1048576 / (s.n * s.k))) else @max(1, @min(256, 8000000 / flops));
    var times: [15]u64 = undefined;
    var timer = try std.time.Timer.start();
    for (&times) |*v| {
        timer.reset();
        for (0..reps) |_| try invoke(method, c);
        v.* = timer.read() / reps;
    }
    std.mem.sort(u64, &times, {}, std.sort.asc(u64));
    const rate = if (method == .pack16) 0 else @as(f64, @floatFromInt(flops)) / @as(f64, @floatFromInt(times[7]));
    std.debug.print("{d},{d},{d},{s},{d},{d},{d},{d},{d},{d:.3}\n", .{ s.m, s.k, s.n, @tagName(method), threads, reps, times[0], times[7], times[14], rate });
}
fn bench(a: A, s: Shape, team: *Team, b: *Blas) !void {
    const x = try a.alloc(f32, try count(s.m, s.k));
    defer a.free(x);
    const y = try a.alloc(f32, try count(s.k, s.n));
    defer a.free(y);
    const z = try a.alloc(f32, try count(s.m, s.n));
    defer a.free(z);
    const buf = try a.alloc(f32, try Wide.packedLen(s.k, s.n));
    defer a.free(buf);
    var rng = std.Random.DefaultPrng.init(313);
    fill(rng.random(), x);
    fill(rng.random(), y);
    var c = Case{ .x = x, .y = y, .z = z, .buf = buf, .s = s, .team = team, .blas = b, .job = undefined };
    b.set(1);
    if (b.get() != 1) return error.BlasThreads;
    inline for (.{ Method.direct8, .packed4, .packed8, .packed16, .pack16, .repack16, .openblas }) |method| try measure(method, &c, 1);
    try measure(.team16, &c, team.members);
    b.set(@intCast(team.members));
    if (b.get() != team.members) return error.BlasThreads;
    try measure(.openblas, &c, team.members);
}
pub fn main() !void {
    const a = std.heap.page_allocator;
    const argv = try std.process.argsAlloc(a);
    defer std.process.argsFree(a, argv);
    if (argv.len != 2) return error.PassOpenBlasLibraryPath;
    var b = try Blas.open(argv[1]);
    defer b.lib.close();
    var team: Team = undefined;
    try team.start(4);
    defer team.deinit();
    std.debug.print("M,K,N,method,threads,reps,min_ns,median_ns,max_ns,gflops\n", .{});
    for ([_]Shape{
        .{ .m = 1, .k = 256, .n = 256 },
        .{ .m = 64, .k = 32, .n = 64 },
        .{ .m = 127, .k = 131, .n = 129 },
        .{ .m = 256, .k = 256, .n = 256 },
        .{ .m = 512, .k = 512, .n = 512 },
    }) |s| try bench(a, s, &team, &b);
}
```

## 13. Integration with the immutable execution plan

### 13.1 New physical kernel choices

Keep the semantic operator `mm` independent from the implementation. At model preparation, decide whether the actual operation is plain multiplication, accumulation into a gradient, a bias epilogue or a bias-plus-ReLU epilogue. The plan must establish that any intermediate removed by fusion is unobserved and not saved for backward.

| Guide 04 semantic region | Candidate call | Guard |
|---|---|---|
| Matrix product | Prepared job with default options | FMA policy allowed, dense row-major arrays |
| Matrix product plus row bias | Bind `bias` and leave activation disabled | Bias length N, product intermediate unobserved |
| Matrix product, bias and ReLU | Bind `bias` and enable `relu` | Both intermediates removable, identical NaN policy |
| Sum of matrix products | First overwrite then later accumulate | Every partial is complete before the next reader |
| Input or weight gradient | A dedicated transpose-aware route or an explicit copy | Validate transpose, numeric policy and gradient lifetime |

The current matrix kernel reads non-transposed source arrays. For $Y=XW$, the reverse products are $\bar X=G W^T$ and $\bar W=X^TG$. Reinterpreting a contiguous rectangle as its transpose is incorrect. A future packer can read the logical transpose of W directly into the required B panel format. A transpose-aware A micro-panel packer can serve the weight gradient. Keep their cache identities distinct.

### 13.2 Memory ownership and publication

The existing engine should own the physical arrays, not the job descriptor. Prepare the packed storage under a persistent generation, bind jobs to valid buffer leases and publish a complete runner. When weights change, produce a new generation and retire the old one only after the final job using it has returned. The serial run and current team submission are synchronous. Backends that submit work and return early need separate completion tracking.

Keep the packed-weight budget outside the temporary-workspace budget. At $512^3$ the source B is 1 MiB, the exact-width wide pack is another 1 MiB, and a second pack during generation replacement adds 1 MiB more. The output is another 1 MiB. The temporary count in an execution plan must not be mistaken for total process or model memory.

### 13.3 Experiments in priority order

1. **Isolate packing.** Add a direct B reader to the same register tile, then compare against packed B with the same width, row count and reduction order. Measure the reduction in misses and the pack cost.
2. **Improve fringes.** Add intermediate row counts and a narrower final column kernel. Verify all $N_R-1$, $N_R$ and $N_R+1$ boundaries, including multiblock reduction with bias.
3. **Tune blocking.** Sweep legal $M_C,K_C,N_C$ values under an explicit memory budget. Include long skinny products, tall products, batch-one inference and multi-layer sequences that evict earlier weights.
4. **Test parallel policies.** Compare one, two, four and other supported thread counts on the deployment target. Vary band grain, affinity and whether workers share cache. Keep raw times and tail distributions.
5. **Measure the complete layer.** Compare native fused execution with a library product plus the same epilogue. Include activation staging and any transpose or weight refresh. Verify correctness before recording the winner.
6. **Deploy a bounded selector.** Store the selected kernel and format in an immutable plan. Invalidate them on relevant model, CPU or compiler changes. Keep a tested fallback for unsupported shapes or precision requirements.

## 14. Technical references

- [Goto and van de Geijn, Anatomy of High-Performance Matrix Multiplication](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_final.pdf) develops the memory-hierarchy and inner-kernel perspective behind blocked matrix multiplication.
- [Netlib reference SGEMM](https://www.netlib.org/blas/sgemm.f) documents the general product, transpose, alpha, beta and dimension contract. The row-major benchmark here calls the C interface.
- [OpenBLAS runtime variables](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/) describes runtime thread controls. This benchmark also calls the provider's setter and verifies the configured count with its getter.

The code in this document is an independent Zig prototype. The measurements describe the listed fixtures, compiler and host. For the current engine, the strongest immediate choice is to retain a fast serial packed path for stable weights, keep OpenBLAS as an optional measured candidate, and use a persistent worker team only where the measured benefit justifies the synchronization cost.
