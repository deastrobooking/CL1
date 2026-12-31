# Automatic lowering from autograd to a native Zig training engine

**One trace, one joint forward and backward schedule, many updates**  
Zig 0.15.2 · CPU · f32 · first-order reverse mode · fixed shapes

A useful test for this engine is whether you can **destroy the eager tape before the first optimizer step**. The regression and XOR examples below do exactly that. The compiler copies the operation structure, shapes and index maps into a plan. Each invocation reads the current inputs and weights, computes fresh activations and gradients, then optionally commits SGD. No graph traversal, allocator, tape object or stale saved tensor is required by the replay loop.

The most important design choice is to **turn every saved tensor requirement into an explicit instruction operand before assigning storage**. For example, the gradient of a layer's weights reads its input activation. Adding that operand extends the activation's lifetime into reverse execution. Removing an unrequested weight gradient can free the same activation much earlier. This is how the differentiation rules drive memory planning.

## Reading and running this chapter

- [Compiler boundary](#1-compiler-boundary) connects the earlier components.
- [Reverse mathematics](#2-reverse-mathematics) defines the local derivative rules.
- [Automatic scheduling](#3-automatic-scheduling) explains pruning, accumulation and instruction order.
- [A complete lowering trace](#4-a-complete-lowering-trace) follows one regression step through every instruction.
- [Storage and binding](#5-storage-and-binding) shows the measured placement and ownership rules.
- [Kernel lowering](#6-kernel-lowering) derives all three GEMMs and their scratch requirements.
- [Training semantics](#7-training-semantics) covers SGD, failure behavior and multilayer training.
- [Verification](#8-verification) records results, test oracles and reproduction steps.
- [Complete Zig source](#9-complete-zig-source) contains one extractable file including the tests.
- [Production extensions](#10-production-extensions) covers checkpointing, fusion, optimizers and parallelism.

Save the Markdown under its given filename and run these commands in the same directory. The extraction writes a new source file named `train.zig`. Use an empty directory if you already have one.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_Training_Engine.md > train.zig
zig version
zig fmt --check train.zig
zig test train.zig
zig test train.zig -O ReleaseSafe
zig test train.zig --test-filter XOR
```

The tests double as executable applications. There is no separate build script, third-party package, BLAS installation or data download. The implementation uses the standard library and native Zig vector operations. The measured numbers below concern correctness and workspace size. They make no throughput claim.

## 1. Compiler boundary

The earlier tensor and tape implementations already know how to validate shapes, record operations and calculate gradients. The storage manager knows how to assign reusable ranges to live intervals. The CPU backend knows how to execute a packed matrix product. One missing piece is a translator that gives all three systems the same account of what each training step reads and writes.

| Earlier component | Reused here | Change for joint training |
|---|---|---|
| Tensor runtime | Signed element strides, checked layouts, reference-counted f32 storage, explicit views | Live external leaves are rebound as dense logical arrays. Internal view results are materialized. |
| Autograd tape | Append-order IDs, logical view maps, eager pullbacks, epoch checks | Compile the primal graph directly. Eager backward is an optional comparison oracle. |
| Storage ownership | Checked half-open requests and aligned deterministic placement | Track primal and adjoint lifetimes together. Session epochs guard gradient lookups. |
| Immutable execution plans | Separate compilation, binding and execution | Add seed instructions, per-edge adjoint writes and terminal optimizer reads. |
| CPU kernels | Packed right operand, tiled vector FMA, fringe handling, accumulation flag | Specialize matrix geometry for forward and each pullback. Reuse a serial scratch area. |

This chapter includes the relevant code in one file. It uses a smaller ownership protocol for a synchronous session. The earlier general-purpose storage handle table, asynchronous leases, full inference optimizer and threaded worker pool are outside this implementation.

```mermaid
flowchart TD
    A["Record sample tensors"] --> B["Tape nodes and logical maps"]
    B --> C["Mark loss ancestors"]
    B --> D["Mark paths from parameters"]
    C --> E["Emit forward instructions"]
    C --> F["Select backward edges"]
    D --> F
    E --> G["Joint instruction stream"]
    F --> G
    G --> H["Place values and gradients"]
    G --> I["Size transpose and pack scratch"]
    H --> J["Freeze the plan"]
    I --> J
    J --> K["Bind current leaves and workspace"]
    K --> L["Run forward and reverse"]
    L --> M["Validate and commit SGD"]
    M --> L
```

### What the compiler specializes

A tape ID is a tuple of tape address, recording epoch and ordinal. Lowering validates each supplied ID while the tape is alive. Only the ordinal survives as a plan-local slot. Store port numbers alongside your compiled model. A port number from another plan can accidentally be valid here. In a service, add a model signature to the port table.

The specialization includes the sequence of operations, input positions, dimensions, logical view transforms, selected trainable leaves and CPU kernel configuration. It excludes parameter contents, batch contents and learning rate. Scalar constants such as the reciprocal batch size are ordinary leaf ports. A host conditional evaluated while recording captures only its executed branch. Changing a condition that alters graph structure requires a different plan.

`Tape.leaf` records sample tensors. In the examples `input` copies the supplied data into eager storage. `Session.bind` later borrows the arrays passed through `Port`. Updating the arrays changes what the next replay sees. Replacing a slice in the old port descriptor after binding has no effect on the stored slice. Rebind when allocations move.

The prototype accepts rank 0 through 8, at most 32 recorded values including dead nodes, at least one tracked trainable leaf and a scalar loss. There are 64 possible primal and gradient slots. Each active operation contributes at most one forward and two reverse instructions. One extra instruction seeds the loss. These limits make plan storage explicit and keep replay independent of an allocator. For large models allocate compact tables at compilation.

## 2. Reverse mathematics

Let the recording contain values \(v_i=f_i(v_{a_i},v_{b_i})\), omitting unused operands. An operand always has a smaller ordinal than its consumer. Let \(L=v_r\) be a scalar and define the cotangent \(\bar v_i\) by

\[
dL=\langle\bar v_i,dv_i\rangle_F
\]

when treating \(v_i\) as the varying intermediate and holding the other independent boundary values fixed. The Frobenius inner product sums corresponding entries. For an edge from input \(s\) into operand position \(e\) of \(i\),

\[
\bar v_s \mathrel{+}= (D_e f_i)^* \bar v_i,\qquad \bar v_r=1.
\]

The star means the adjoint of a linear map. The implementation computes its action on the upstream gradient without constructing a Jacobian. For \(q=x\odot x\), differentiation gives \(dq=dx\odot x+x\odot dx\). The two edges share an ID and each contributes \(x\odot\bar q\). Deduplicating operand IDs would halve the answer.

### Broadcast and views as index maps

A dense logical value of shape \(d_0,\ldots,d_{r-1}\) has \(N=\prod_i d_i\) elements. The empty product gives one scalar. Any zero dimension gives zero elements. For a valid coordinate \(c\), an affine view has element address

\[
\pi(c)=o+\sum_{k=0}^{r-1}c_k s_k.
\]

For each nonempty axis, its extreme offset is \(a_k=(d_k-1)s_k\). A nonempty view fits a parent of length \(P\) when

\[
0\le o+\sum_k\min(0,a_k),\qquad
o+\sum_k\max(0,a_k)<P.
\]

The layout code checks products and sums. Empty views skip the address expression and have no reads. The tape distinguishes the physical storage mapping from the map into the **logical immediate parent**. For a chain of views, this prevents a backward operation from applying a grandparent's strides twice.

Represent a gather by the sparse matrix \(P_{ji}=[i=\pi(j)]\). Then

\[
y=Px,\qquad \bar x=P^\top\bar y,\qquad
\bar x_i=\sum_{j:\pi(j)=i}\bar y_j.
\]

This identity covers a reversal, subsampling, transpose, reshape and repeated addresses. A slice may omit parent entries entirely. Those gradients are zero on first contribution. An expansion may map many child entries to one parent position, so a scatter assignment loses contributions. The executor uses serial scatter-add.

Broadcasting right-aligns axes. A missing or singleton input axis receives stride zero in the output domain. For dimensions 1 and 0 the broadcast result is 0. Taking a numerical maximum would incorrectly produce 1. With expansion maps \(P,Q\),

\[
\begin{aligned}
z &= Px+Qy &
\bar x &\mathrel{+}=P^\top\bar z &
\bar y &\mathrel{+}=Q^\top\bar z,\\
z &= (Px)\odot(Qy) &
\bar x &\mathrel{+}=P^\top(\bar z\odot Qy) &
\bar y &\mathrel{+}=Q^\top(\bar z\odot Px).
\end{aligned}
\]

For a batch bias \(Z_{ij}=U_{ij}+b_j\), this becomes \(\bar b_j=\sum_i\bar Z_{ij}\). The same loop handles a scalar multiplier and higher-rank broadcast.

### Reduction, nonlinearity and saved values

For \(s=\sum_i x_i\), \(ds=\sum_i dx_i\) and \(\bar x_i\mathrel{+}=\bar s\). Even an empty input gives a defined zero sum. A mean requires a separate rule for zero count. The examples use an explicit nonzero divisor.

For \(h=\tanh(z)\), use \(dh=(1-h^2)\odot dz\). The reverse instruction needs the output \(h\). That choice avoids evaluating tanh a second time and makes the lifetime of \(z\) shorter when it has no other use. With f32 saturation, a rounded \(h=\pm1\) produces zero derivative. The eager and compiled definitions use the same convention.

| Operation | Reads in addition to upstream gradient for left pull | Reads for right pull | Destination pattern |
|---|---|---|---|
| Add | No primal | No primal | Reduce using the target map |
| Multiply | Right primal | Left primal | Multiply then reduce |
| Sum | No primal | — | Fill or add scalar |
| View | Logical map in metadata | — | Scatter into dense parent |
| Tanh | Output primal | — | Elementwise |
| Matrix product | Right matrix | Left matrix | GEMM into dense target |
| Leaf | No instruction | — | Selected gradient survives to commit |

A frozen operand may still be read during backward. For \(Y=XW\), selecting only \(W\) removes the gradient for \(X\), while the computation of \(\bar W\) still requires \(X\). Likewise, a frozen weight matrix can participate in the calculation of an earlier layer's gradient.

## 3. Automatic scheduling

### Two graph traversals with different purposes

Define \(A_i\) to mean that the loss depends structurally on value \(i\). Initialize \(A_r=1\), then walk backward marking parents of marked nodes. Define \(D_i\) to mean that varying a selected leaf could reach \(i\). Initialize the selected leaves and walk forward taking the logical OR of operand flags. These are structural facts. Multiplying by a runtime zero does not remove a dependency.

Emit a forward computation for every live nonleaf. Reverse node \(i\) participates when \(A_i\land D_i\) holds. Its edge into parent \(s\) participates when \(D_s\) also holds. A disconnected selected leaf is a compile error, which catches a surprisingly easy model wiring bug. A disconnected unselected branch disappears, including its external port requirements.

For a concrete example, in \(L=\sum((XW+b)^2)\) with only \(b\) selected, the matrix product is needed to calculate the residual. Neither matrix derivative is needed. With only \(W\) selected, the bias is still needed for the residual, and its reduction vanishes. These are two different plans.

### Why a static reverse order works

Consider the moment just before processing node \(i\) in descending tape order. Every active consumer has a greater ordinal and has emitted all of its contributions to \(\bar v_i\). No unprocessed lower ordinal can use \(v_i\) as a forward input. Therefore the gradient is complete. The seed proves the base case. Applying all active edge rules proves the next step by induction. A scalar selected leaf can itself be the root, in which case seed and commit suffice.

This proof depends on pure append-order operations. An in-place write to an operand still needed by a pullback would invalidate the proof's assumption that each ordinal names a stable mathematical value. The compiled schedule keeps all internal primals single-assignment. The parameter commit occurs after the reverse sweep.

### An instruction has concrete reads and one destination

`Inst.id` selects metadata for the original operation. `phase` determines how its derivative is interpreted. Slots from 0 through 31 hold primals. Slot \(32+i\) holds \(\bar v_i\). A missing second operand is ignored through `argc`. The compiler records each actual read even when the original operation has more inputs.

| Phase | Source 0 | Optional source 1 | Destination |
|---|---|---|---|
| `eval` | First input | Second input | Primal result |
| `seed` | — | — | Scalar loss gradient |
| `left` | Result gradient | Opposite primal or tanh result | First input gradient |
| `right` | Result gradient | Opposite primal | Second input gradient |

The first definition of a gradient creates its interval. Subsequent contributions extend that same interval and set `accum`. A fresh scatter target is cleared before use. A subsequent contribution keeps the existing contents. A fresh GEMM receives an overwrite flag and can skip the clear. The distinction belongs to the **logical destination**. A recycled address may contain any bits at first use.

The code uses mutable gradient slots after scheduling. In a purely functional compiler the same operation can be written as a list of contributions followed by an explicit addition tree. Serializing those additions into one owned destination saves temporaries. It also fixes a summation order. Parallelizing that part later requires preserving dependencies or deliberately selecting a different reduction order.


## 4. A complete lowering trace

Fit \(y=2x+1\) using \(x=(-1,0,1)^\top\), \(y=(-1,1,3)^\top\), initial \(w=b=0\), and

\[
L=\frac13\sum_{i=1}^3 (x_iw+b-y_i)^2.
\]

The operator set already supports a negative target as an input and a scalar reciprocal as a multiplier. Supply five leaf ports in this order.

| Slot | Shape | Contents | Update |
|---|---|---|---|
| 0 | [3,1] | \(X\) | Frozen |
| 1 | [1,1] | \(W\) | SGD |
| 2 | [1] | \(b\) | SGD |
| 3 | [3,1] | \(-Y\) | Frozen |
| 4 | [] | \(1/3\) | Frozen |

Here is the complete 15-instruction program. Write \(g_i=\bar v_i\). The two instructions for the square have the same source values. Their destination modes differ.

| PC | Phase | Operation | Result |
|---:|---|---|---|
| 0 | eval | Matrix product | \(v_5=XW\) |
| 1 | eval | Add bias | \(v_6=v_5+b\) |
| 2 | eval | Add negative labels | \(v_7=v_6+v_3\) |
| 3 | eval | Square | \(v_8=v_7\odot v_7\) |
| 4 | eval | Sum | \(v_9=\sum v_8\) |
| 5 | eval | Scale | \(v_{10}=v_9v_4\) |
| 6 | seed | Start reverse | \(g_{10}=1\) |
| 7 | left | Scale pullback | \(g_9=g_{10}v_4\) |
| 8 | left | Sum pullback | \(g_8=\mathbf 1 g_9\) |
| 9 | left | First square edge | \(g_7=g_8\odot v_7\) |
| 10 | right | Second square edge | \(g_7\mathrel{+}=g_8\odot v_7\) |
| 11 | left | Skip frozen labels | \(g_6=g_7\) |
| 12 | left | Activation gradient | \(g_5=g_6\) |
| 13 | right | Bias reduction | \(g_2=\sum_i g_{6,i}\) |
| 14 | right | Weight gradient | \(g_1=X^\top g_5\) |

Time 15 is the terminal read of the loss and the selected gradients. It appears in the lifetime analysis. The optimizer is executed by the session after the instruction loop.

At the initial point, \(v_7=(1,-1,-3)^\top\), \(L=11/3\) and

\[
g_7=(2/3,-2/3,-2)^\top,\quad
g_1=-8/3,\quad g_2=-2.
\]

The first update at \(\eta=0.2\) yields \(w=8/15\) and \(b=2/5\). The mean of the inputs is zero. Consequently the mixed term vanishes and the entire problem has a simple closed-form oracle.

\[
\begin{aligned}
L(w,b)&=\tfrac23(w-2)^2+(b-1)^2,\\
w_{t+1}-2&=(1-4\eta/3)(w_t-2),\\
b_{t+1}-1&=(1-2\eta)(b_t-1),\\
L_t&=\tfrac83(11/15)^{2t}+(3/5)^{2t}\quad(\eta=1/5).
\end{aligned}
\]

Both error modes contract for \(0<\eta<1\). The f32 trajectory eventually rounds differently from real arithmetic. This analytic example catches signs, loss scaling, missing bias reductions and updates computed from mismatched weight snapshots.

## 5. Storage and binding

### Compute lifetimes after differentiation

For internal slot \(s\), let \(W_s\) and \(R_s\) be the sets of write and read times. Use a half-open interval

\[
I_s=[\min W_s,\;1+\max(W_s\cup R_s)).
\]

A read and a write at the same PC overlap in time. Even if the input dies during a kernel, overwriting it early could destroy data the kernel still needs. This conservative rule lets the storage planner operate without assumptions about traversal inside a kernel. A destructive in-place optimization would need an additional proof.

With element offset \(o_s\), element count \(n_s\) and memory range \(B_s=[o_s,o_s+n_s)\), the safety property is

\[
I_i\cap I_j\ne\varnothing\;\Longrightarrow\;B_i\cap B_j=\varnothing\quad(i\ne j).
\]

`Placement.build` orders requests by birth, starts each nonempty request at zero and advances past collisions, rounding up to multiples of 16 f32 elements. `verify` checks interval validity, count, alignment, peak and pairwise collisions against the supplied requirements. It checks the placement of declared reads. An omitted operand in the compiler would still be a bug. Eager comparisons and workspace poisoning provide separate checks on that failure mode.

### Actual workspace for the trace

The regression test prints the following intervals and offsets in f32 elements. External leaves are excluded. The interval for \(v_7\) ends after the second square edge. Removing its backward reads would incorrectly allow it to be overwritten immediately after PC 3.

| Value | Physical slot ID | Time interval | Offset | Count |
|---|---:|---|---:|---:|
| \(v_5\) | 5 | [0,2) | 0 | 3 |
| \(v_6\) | 6 | [1,3) | 16 | 3 |
| \(v_7\) | 7 | [2,11) | 0 | 3 |
| \(v_8\) | 8 | [3,5) | 16 | 3 |
| \(v_9\) | 9 | [4,6) | 32 | 1 |
| \(v_{10}\) | 10 | [5,16) | 16 | 1 |
| \(g_{10}\) | 42 | [6,8) | 32 | 1 |
| \(g_9\) | 41 | [7,9) | 48 | 1 |
| \(g_8\) | 40 | [8,11) | 32 | 3 |
| \(g_7\) | 39 | [9,12) | 48 | 3 |
| \(g_6\) | 38 | [11,14) | 0 | 3 |
| \(g_5\) | 37 | [12,15) | 32 | 3 |
| \(g_2\) | 34 | [13,16) | 48 | 1 |
| \(g_1\) | 33 | [14,16) | 0 | 1 |

The unaligned lower bound on value storage is \(H_{\min}=\max_t\sum_{s:t\in I_s}n_s=10\). At PC 9 the residual, loss, upstream square gradient and residual gradient occupy \(3+1+3+3\) elements. The assigned high-water mark is 51. Round it to 64 before appending the largest scratch requirement of 64. The total is **128 floats or 512 bytes**. This excludes the plan object, session descriptors, input arrays, call stack, eager sample and test machinery. Small examples exaggerate the cost of aligning every scalar. A scalar slab or a separate alignment class would be a sensible next experiment.

A simple way to check a placement by eye is to follow offset zero. It holds \(v_5\), then \(v_7\), then \(g_6\), then \(g_1\). At every handoff, the preceding interval has ended. At PC 11, \(g_7\) still lives at offset 48 while the new \(g_6\) takes over offset zero. Reusing offset 48 for that destination would violate the conservative same-instruction rule.

### Who owns what

| Object | Owner | End of valid use |
|---|---|---|
| Eager Tensor | Each owning token holds one reference | Release with `deinit`. Use `retain` before making another owner. |
| Eager Saved | Tape | Seal can discard unneeded samples. Reset or deinit releases the rest. |
| Plan | Model or caller | Must remain immutable and at a stable address while bound |
| External leaf data | Caller | Allocation remains live and unmoved through all uses of its session |
| Workspace | Caller | One exclusive active session at a time per overlapping region |
| Session | Caller | Keep at a stable address while using results |
| Result loss | Copied f32 | Independent of later steps |
| Result gradient | Borrowed workspace | Copy before the next run, workspace reuse or session destruction |

`Session.bind` validates every required port, ordered dimension list, element count, workspace capacity and 64-byte alignment. It rejects any overlap between workspace and external leaves. Two read-only leaves can overlap. A selected writable leaf may not overlap any other port. Tied weights use one leaf ID multiple times. Representing one mutable tensor as two different leaves would risk a double update.

`Result.grad` checks a session epoch. Every attempted run increments the epoch before ordinary validation. A failed run can invalidate the previous result because scratch may be partially overwritten. An epoch-counter overflow returns an error before beginning work. A raw slice already returned by `grad` has no further runtime checks. Another session sharing the buffer cannot be detected by the original session. Stop using old results before rebinding the workspace. Do not copy a live session or move it while results exist. The prototype trusts in-process plans created by `lower`. It has no untrusted plan loader.

The first recording may allocate freely. Binding fills a fixed array of slices. During a step, the only mutable storage is caller-owned data, the workspace, session state and bounded local variables. `run` has no allocator argument or allocation path. Ordinary eager `Tape.backward` still allocates. It is useful during validation and unnecessary during repeated compiled training.

## 6. Kernel lowering

For \(A\in\mathbb R^{m\times k}\), \(B\in\mathbb R^{k\times n}\), \(C=AB\), let \(G=\bar C\). Using \(dC=dA\,B+A\,dB\) and cyclic permutation under the trace,

\[
\begin{aligned}
dL&=\operatorname{tr}(G^\top dA\,B)+\operatorname{tr}(G^\top A\,dB)\\
&=\langle GB^\top,dA\rangle_F+\langle A^\top G,dB\rangle_F.
\end{aligned}
\]

All three operations map onto the same kernel. The compiler stores dimensions in the order output rows, reduction length, output columns.

| Instruction | Dense left | Packed right | Kernel tuple | Transpose buffer elements before alignment |
|---|---|---|---|---:|
| Forward | \(A\) | \(B\) | \((m,k,n)\) | 0 |
| Left pull | \(G\) | \(B^\top\) | \((m,n,k)\) | \(kn\) |
| Right pull | \(A^\top\) | \(G\) | \((k,m,n)\) | \(mk\) |

For the right pull, source 0 is \(G\), but it becomes the right matrix. Source 1 becomes the transposed left matrix. This swap is easy to overlook in a generic dispatcher. A test with \(m=2,k=3,n=2\) and distinct values checks the actual result, including orientation.

### Packing and scratch

The selected `Mid` specialization uses eight f32 lanes and two vectors per microkernel row. Its full tile is six rows by sixteen columns. Blocking uses \(M_C=60,K_C=128,N_C=128\). For a right matrix \(R\) with logical dimensions \(K,N\), panel width \(N_R=16\), and panel index \(q\),

\[
R_p[(qK+h)N_R+j]=
\begin{cases}
R[h,qN_R+j] & qN_R+j<N,\\
0 & \text{otherwise}.
\end{cases}
\]

Each reduction step loads two right vectors, splats one scalar for each active row, and performs vector multiply-adds. A full step has \(6\times16=96\) multiply-adds, conventionally counted as 192 floating-point operations. Twelve vector accumulators hold the tile. The target compiler decides how that vector width maps to instructions and registers.

For a nonempty output, let \(T_u\) be the transpose size from the table. Then

\[
S_u=16\left\lceil T_u/16\right\rceil+
16K_u\left\lceil N_u/16\right\rceil,\qquad
S=\max_u S_u.
\]

The prefix is a dense transpose and the suffix holds the packed right operand. A serial schedule needs the largest single job's combined size. In the regression weight gradient \(X^\top G\), the three-element transpose rounds to 16, and packing the \(3\times1\) gradient takes 48. This accounts for the complete 64-float scratch region.

There are two distinct reasons to read a previous output tile. The gradient may already have a contribution from a different edge, or this kernel may be processing a later reduction block. The condition is `start != 0 or j.opts.accumulate`. A zero reduction length and nonempty output still require writing zero for overwrite or retaining the current result for accumulation. Empty outputs skip the matrix job.

For the tied case \(L=\sum_{ij}(XX)_{ij}\), the two matrix derivatives write the same slot. With \(J\) the all-ones matrix,

\[
\bar X=JX^\top+X^\top J,\qquad
\bar X_{ij}=\sum_h X_{jh}+\sum_h X_{hi}.
\]

This provides an independent row-sum and column-sum test. At dimension 129 it also exercises full tiles, row and column tails, a second column block and a second reduction block. Dyadic inputs keep the checked sums exact.

The serial implementation packs every time it executes. Revision zero is valid for a pack consumed immediately by the same instruction. Reusing that packed object across SGD steps would be incorrect. A persistent pack cache needs a stable storage identity, mutation revision, logical transform, matrix shape, dtype and kernel format. Commit an update before publishing the next revision. Cache a frozen matrix when reuse pays for packing. Measure a direct scalar or narrow path for tiny matrices, especially the one-column regression.


## 7. Training semantics

### Separate the snapshot from the update

For parameters \(\theta_t\), minibatch \(B_t\) and learning rate \(\eta\), a successful step returns the loss and derivatives evaluated at the same parameter snapshot.

\[
\ell_t=L(\theta_t;B_t),\qquad
g_t=\nabla_\theta L(\theta_t;B_t),\qquad
\theta_{t+1}=\theta_t-\eta g_t.
\]

`run(null)` evaluates the loss and all selected gradients without updating parameters. `run(eta)` performs the same work and then commits. A returned loss is always the **pre-update** loss. To inspect the final trained model, run a final evaluation. Both examples do this.

The session rejects negative or nonfinite learning rates. After reverse execution it checks the loss, every current selected parameter, each requested gradient and every prospective SGD result for finiteness. Only then does a second loop recompute the candidates and assign them. Under the exclusive single-threaded contract a recoverable validation error leaves all parameter arrays unchanged. Workspace contents are disposable on error. This protocol does not protect against external writers, a process crash or a hardware fault. It checks published numerical results and candidates, without scanning all intermediates.

A regression failure test supplies negative labels \((-2,-2,-1.5)\) with zero initial weights. This yields \(g_w=1/3\) and \(g_b=-11/3\). At the maximum finite f32 learning rate the first candidate is finite and nonzero. The second overflows. The assertion checks that both parameters are still zero. A loop that validated and committed one leaf at a time would fail.

### The two-layer example

The final test uses all four sign pairs as inputs. The desired output is \(+1\) when signs differ and \(-1\) otherwise. The model has 17 trainable scalars across four leaves.

\[
\begin{aligned}
X&\in\mathbb R^{4\times2},&
W_1&\in\mathbb R^{2\times4},&
b_1&\in\mathbb R^4,\\
H&=\tanh(XW_1+\mathbf1 b_1^\top),&
W_2&\in\mathbb R^{4\times1},&
b_2&\in\mathbb R,\\
\hat Y&=HW_2+\mathbf1 b_2,&
E&=\hat Y-Y,&
L&=\tfrac14\|E\|_F^2.
\end{aligned}
\]

The recorded second bias uses shape [1] to demonstrate broadcast. Write \(D_2=E/2\). The expected reverse pass is

\[
\begin{aligned}
\bar W_2&=H^\top D_2,& \bar b_2&=\mathbf1^\top D_2,\\
D_1&=(D_2W_2^\top)\odot(1-H^2),\\
\bar W_1&=X^\top D_1,& \bar b_1&=D_1^\top\mathbf1.
\end{aligned}
\]

These equations are a review oracle. The application code contains only the forward expression and a list of selected parameter IDs. Lowering generates the entire reverse computation. \(H\) participates in both the second weight gradient and the tanh derivative. \(W_2\) must keep its old contents through the calculation of \(D_1\). Updating \(W_2\) immediately after computing its own gradient can change \(\bar W_1\). One final commit avoids that hazard.

### Feeding a new batch

Keep the plan and bound storage addresses stable. Fill the input and negative-target arrays between completed runs. Supply the correct loss scale. Copy any gradient needed for logging before the next invocation. On a short final batch, compile a second plan or apply an explicit mask and divide by the number of valid examples. Padding with zero rows alone gives incorrect bias and normalization gradients.

Repeated replay starts fresh gradients every time. Within-step accumulation handles fan-out. Cross-minibatch accumulation requires separate persistent buffers. If batch \(j\) contributes \(n_j\) examples and returns a mean gradient \(g_j\), the gradient of their combined mean is

\[
g=\frac{\sum_j n_j g_j}{\sum_j n_j}.
\]

Call `run(null)` for each batch with weights held fixed, immediately copy or add weighted gradients into separate buffers, then apply one update. The average of equally weighted batch means works only for equal sizes or a deliberately different objective.

## 8. Verification

The following results came from running the included source with Zig 0.15.2 in Debug and ReleaseSafe. Both runs passed all six tests and produced the same printed figures on the test host. Different floating-point targets may vary in low bits.

| Test | What it exercises | Observed result |
|---|---|---|
| Reversal and broadcast | Negative strides, shared producer, gradient selection, stale IDs and expired result | Loss 760, input gradient [60,40,20] per row, broadcast gradient [18,14,10] |
| Nonlinear parity | Forward and both matrix derivatives, bias, tanh, square, seed | All 14 coordinates matched eager within absolute tolerance \(2\times10^{-6}\). Maximum absolute central-difference error 0.00000507. |
| Regression | Tape destruction, bad ports, aliasing, update rollback, poisoned workspace | 40 steps at 0.2, MSE 3.6666667 to \(4.4456293\times10^{-11}\), weight 1.99999180 and bias 1.00000000 |
| Tied matrix | Repeated matrix input, multi-panel accumulation, fringes | All 16,641 gradient entries matched the exact dyadic sum oracle |
| Nested views | Expand, swap, empty slice and scalar loss leaf | Loss 40 and gradient [4,4]. Scalar leaf 3 updated to 2.5. |
| XOR | Two affine layers, shared hidden activation, simultaneous update | 300 steps at 0.1, MSE 1.2156819 to \(3.2196468\times10^{-12}\) |

| Compiled case | Instructions including seed | Workspace floats | Workspace bytes |
|---|---:|---:|---:|
| Matrix, bias, tanh and square | 14 | 128 | 512 |
| Regression | 15 | 128 | 512 |
| XOR | 23 | 176 | 704 |

The central difference uses \(h=1/512\) and perturbs each of six input elements, six weight elements and two bias elements separately.

\[
\widehat g_i=\frac{L(\theta+h e_i)-L(\theta-h e_i)}{2h}.
\]

The truncation error for smooth functions scales as \(O(h^2)\). Subtraction and rounding create an error term approximately proportional to \(\epsilon |L|/h\). Making \(h\) arbitrarily small can make the check worse. The test copies each analytical scalar before perturbation because the next replay overwrites its gradient storage. Eager parity uses a separate scalar matrix loop. The numerical check uses the compiled forward, so a forward bug shared with the derivative could evade it. The closed-form regression and tied-matrix checks provide additional independent coverage.

If a new operation fails, compare the first divergent forward value, then compare complete gradient slots at their final write. A slot may have been reused after that point. Temporarily add a terminal read for a diagnostic slot and rebuild placement, or copy it into a diagnostic buffer during execution. Reading an arbitrary intermediate after the step can show the value of a completely different tensor.

## 9. Complete Zig source

The source is ordered by dependency. Search for `Layout` and `Tensor` for the runtime, `Tape` for eager recording and reference differentiation, `Placement` for storage, `cpu` for packed GEMM, `Plan.lower` for the compiler, `execute` for instruction dispatch, and `Session.run` for the training transaction. The six tests follow the implementation.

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
        if (t.values.items[root].shape.r != 0) return error.ScalarRequired;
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
        d[0] = 1;
        return;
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
    pub fn run(s: *Session, rate: ?f32) !Result {
        s.epoch = try std.math.add(u64, s.epoch, 1);
        if (rate) |eta| if (!std.math.isFinite(eta) or eta < 0) return error.BadRate;
        const p = s.p;
        for (p.code[0..p.pc]) |u| try execute(p, u, &s.b, s.temp);
        const loss = s.b[p.root][0];
        if (!std.math.isFinite(loss)) return error.NonFinite;
        for (0..p.len) |i| if (p.trainable[i]) {
            for (s.b[i], s.b[Vmax + i]) |x, g| {
                if (!std.math.isFinite(x) or !std.math.isFinite(g)) return error.NonFinite;
                if (rate) |eta| if (!std.math.isFinite(x - eta * g)) return error.NonFinite;
            }
        };
        if (rate) |eta| {
            for (0..p.len) |i| if (p.trainable[i]) {
                for (s.b[i], s.b[Vmax + i]) |*x, g| x.* -= eta * g;
            };
        }
        return .{ .owner = s, .epoch = s.epoch, .loss = loss };
    }
};

test "negative stride, repeated edge, broadcast reduction, detached replay" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var b = [_]f32{ 10, 20, 30 };
    const a = try input(&t, &.{ 2, 3 }, &x, true);
    const bias = try input(&t, &.{3}, &b, true);
    const rev = try t.view(a, .{ .slice = .{ .axis = 1, .start = 2, .len = 3, .step = -1 } });
    const v = try t.binary(.mul, rev, bias);
    const loss = try t.sum(try t.binary(.add, v, v));
    const dead = try input(&t, &.{}, &.{1}, true);
    try T.expectError(error.BadTarget, Plan.lower(&t, loss, &.{dead}));
    try T.expectError(error.Duplicate, Plan.lower(&t, loss, &.{ a, a }));
    try T.expectError(error.ScalarRequired, Plan.lower(&t, v, &.{a}));
    const p = try Plan.lower(&t, loss, &.{ a, bias });
    const partial = try Plan.lower(&t, loss, &.{a});
    try T.expect(partial.group[Vmax + bias.i] == null and partial.pc + 1 == p.pc);
    try t.reset();
    try T.expectError(error.InvalidId, Plan.lower(&t, loss, &.{a}));
    var buf: [512]f32 align(64) = undefined;
    const ports = [_]Port{ .{ .slot = a.i, .dims = &.{ 2, 3 }, .data = &x }, .{ .slot = bias.i, .dims = &.{3}, .data = &b } };
    var s = try Session.bind(&p, &ports, buf[0..p.floats]);
    @memset(&buf, std.math.nan(f32));
    const r = try s.run(null);
    try T.expectEqual(@as(f32, 760), r.loss);
    try T.expectEqualSlices(f32, &.{ 60, 40, 20, 60, 40, 20 }, try r.grad(a.i));
    try T.expectEqualSlices(f32, &.{ 18, 14, 10 }, try r.grad(bias.i));
    _ = try s.run(null);
    try T.expectError(error.Expired, r.grad(a.i));
    var q = try Session.bind(&partial, &ports, &buf);
    const only = try q.run(null);
    try T.expectEqualSlices(f32, &.{ 60, 40, 20, 60, 40, 20 }, try only.grad(a.i));
    try T.expectError(error.BadTarget, only.grad(bias.i));
}

test "both GEMM pullbacks, eager parity and numerical derivatives" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = [_]f32{ 0.25, -0.5, 1, 0.125, 0.75, -0.25 };
    var w = [_]f32{ 0.5, -0.25, 0.125, 0.25, -0.25, 0.5 };
    var b = [_]f32{ 0.125, -0.125 };
    const a = try input(&t, &.{ 2, 3 }, &x, true);
    const weight = try input(&t, &.{ 3, 2 }, &w, true);
    const bias = try input(&t, &.{2}, &b, true);
    const y = try t.tanhAct(try t.binary(.add, try t.mm(a, weight), bias));
    const loss = try t.sum(try t.binary(.mul, y, y));
    const expected = try (try t.read(loss)).get(0);
    const targets = [_]Id{ a, weight, bias };
    t.seal();
    try t.backward(loss, null, &targets, .replace);
    const p = try Plan.lower(&t, loss, &targets);
    const ports = [_]Port{ .{ .slot = a.i, .dims = &.{ 2, 3 }, .data = &x }, .{ .slot = weight.i, .dims = &.{ 3, 2 }, .data = &w }, .{ .slot = bias.i, .dims = &.{2}, .data = &b } };
    const work = try alloc.alignedAlloc(f32, .@"64", p.floats);
    defer alloc.free(work);
    var s = try Session.bind(&p, &ports, work);
    var worst: f32 = 0;
    for (targets, ports) |id, port| {
        var ref = try t.gradient(id);
        defer ref.deinit();
        for (port.data, 0..) |*v, j| {
            @memset(work, std.math.nan(f32));
            const r = try s.run(null);
            try T.expectApproxEqAbs(expected, r.loss, 1e-6);
            const g = (try r.grad(id.i))[j];
            try T.expectApproxEqAbs(ref.st.data[j], g, 2e-6);
            const old = v.*;
            const h: f32 = 1.0 / 512.0;
            v.* = old + h;
            const hi = (try s.run(null)).loss;
            v.* = old - h;
            const lo = (try s.run(null)).loss;
            v.* = old;
            const diff = @abs(g - (hi - lo) / (2 * h));
            worst = @max(worst, diff);
            try T.expect(diff < 0.0002);
        }
    }
    std.debug.print("\nparity: max FD error {d:.8}, ops {d}, live {d}, peak {d}, scratch {d}, total {d}\n", .{ worst, p.pc, try p.mem.lowerBound(), p.mem.peak, p.scratch, p.floats });
}

test "one trace trains a regression after tape destruction" {
    var x = [_]f32{ -1, 0, 1 };
    var w = [_]f32{0};
    var b = [_]f32{0};
    var neg_y = [_]f32{ 1, -1, -3 };
    var scale = [_]f32{1.0 / 3.0};
    var ports = [_]Port{
        .{ .slot = 0, .dims = &.{ 3, 1 }, .data = &x },
        .{ .slot = 1, .dims = &.{ 1, 1 }, .data = &w },
        .{ .slot = 2, .dims = &.{1}, .data = &b },
        .{ .slot = 3, .dims = &.{ 3, 1 }, .data = &neg_y },
        .{ .slot = 4, .dims = &.{}, .data = &scale },
    };
    const p = build: {
        var t = Tape.init(alloc);
        defer t.deinit();
        var ids: [5]Id = undefined;
        for (ports, 0..) |port, i| ids[i] = try input(&t, port.dims, port.data, i == 1 or i == 2);
        const pred = try t.binary(.add, try t.mm(ids[0], ids[1]), ids[2]);
        const err = try t.binary(.add, pred, ids[3]);
        const loss = try t.binary(.mul, try t.sum(try t.binary(.mul, err, err)), ids[4]);
        try T.expectError(error.BadTarget, Plan.lower(&t, loss, &.{ids[0]}));
        break :build try Plan.lower(&t, loss, &.{ ids[1], ids[2] });
    };
    var work: [512]f32 align(64) = undefined;
    try T.expectError(error.WorkspaceTooSmall, Session.bind(&p, &ports, work[0 .. p.floats - 1]));
    try T.expectError(error.Alignment, Session.bind(&p, &ports, work[1..]));
    try T.expectError(error.Missing, Session.bind(&p, ports[0..4], &work));
    ports[2].data = &w;
    try T.expectError(error.Alias, Session.bind(&p, &ports, &work));
    ports[2].data = work[0..1];
    try T.expectError(error.Alias, Session.bind(&p, &ports, &work));
    ports[2].data = &b;
    ports[0].dims = &.{ 1, 3 };
    try T.expectError(error.Shape, Session.bind(&p, &ports, &work));
    ports[0].dims = &.{ 3, 1 };
    var s = try Session.bind(&p, &ports, work[0..p.floats]);
    const initial = try s.run(null);
    try T.expectApproxEqAbs(@as(f32, -8.0 / 3.0), (try initial.grad(1))[0], 1e-6);
    try T.expectApproxEqAbs(@as(f32, -2), (try initial.grad(2))[0], 1e-6);
    try T.expectError(error.BadRate, s.run(-1));
    try T.expectError(error.Expired, initial.grad(1));
    neg_y = .{ -2, -2, -1.5 }; // first update is finite, second would overflow
    try T.expectError(error.NonFinite, s.run(std.math.floatMax(f32)));
    try T.expect(w[0] == 0 and b[0] == 0);
    neg_y = .{ 1, -1, -3 };
    for (0..40) |_| {
        @memset(&work, std.math.nan(f32));
        _ = try s.run(0.2);
    }
    const final = try s.run(null);
    try T.expect(final.loss < 1e-9);
    try T.expectApproxEqAbs(@as(f32, 2), w[0], 1e-5);
    try T.expectApproxEqAbs(@as(f32, 1), b[0], 1e-5);
    std.debug.print("\nregression: {d:.7} -> {e}, w={d:.8} b={d:.8}, pc={d}, live={d} peak={d} scratch={d} floats={d}\n", .{ initial.loss, final.loss, w[0], b[0], p.pc, try p.mem.lowerBound(), p.mem.peak, p.scratch, p.floats });
    for (p.group, 0..) |opt, i| if (opt) |g| {
        const req = p.mem.req[g];
        std.debug.print("slot {d} [{d},{d}) at {d} size {d}\n", .{ i, req.birth, req.end, p.mem.offset[g], req.count });
    };
}
test "tied matrix, full SIMD tiles, column fringe and multiple K panels" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const n = 129;
    const x = try alloc.alloc(f32, n * n);
    defer alloc.free(x);
    for (x, 0..) |*v, j| v.* = @as(f32, @floatFromInt(j % 7)) / 16;
    const id = try input(&t, &.{ n, n }, x, true);
    const loss = try t.sum(try t.mm(id, id));
    const p = try Plan.lower(&t, loss, &.{id});
    const work = try alloc.alignedAlloc(f32, .@"64", p.floats);
    defer alloc.free(work);
    @memset(work, std.math.nan(f32));
    var s = try Session.bind(&p, &.{.{ .slot = 0, .dims = &.{ n, n }, .data = x }}, work);
    const r = try s.run(null);
    const g = try r.grad(0);
    var rows: [n]f32 = @splat(0);
    var cols: [n]f32 = @splat(0);
    for (x, 0..) |v, j| {
        rows[j / n] += v;
        cols[j % n] += v;
    }
    for (g, 0..) |v, j| try T.expectEqual(rows[j % n] + cols[j / n], v);
}
test "nested expand and swap, empty view, and scalar root" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var work: [512]f32 align(64) = undefined;
    var x = [_]f32{ 3, 7 };
    const a = try input(&t, &.{ 2, 1 }, &x, true);
    const v = try t.view(a, .{ .expand = &.{ 2, 4 } });
    const z = try t.view(v, .{ .swap = .{ 0, 1 } });
    const empty = try t.view(z, .{ .slice = .{ .axis = 0, .start = 0, .len = 0, .step = 1 } });
    const loss = try t.binary(.add, try t.sum(z), try t.sum(empty));
    const p = try Plan.lower(&t, loss, &.{a});
    var s = try Session.bind(&p, &.{.{ .slot = 0, .dims = &.{ 2, 1 }, .data = &x }}, &work);
    const r = try s.run(null);
    try T.expectEqual(@as(f32, 40), r.loss);
    try T.expectEqualSlices(f32, &.{ 4, 4 }, try r.grad(0));
    try t.reset();
    const leaf = try input(&t, &.{}, x[0..1], true);
    const q = try Plan.lower(&t, leaf, &.{leaf});
    var single = try Session.bind(&q, &.{.{ .slot = 0, .dims = &.{}, .data = x[0..1] }}, &work);
    const res = try single.run(0.5);
    try T.expect(res.loss == 3 and x[0] == 2.5 and (try res.grad(0))[0] == 1);
}

test "four trainable leaves in a two-layer XOR network" {
    var x = [_]f32{ -1, -1, -1, 1, 1, -1, 1, 1 };
    var w1 = [_]f32{ 0.5, -0.7, 0.1, 0.8, 0.4, 0.2, -0.6, 0.3 };
    var b1 = [_]f32{ 0.3, -0.1, 0.4, -0.2 };
    var w2 = [_]f32{ 0.3, -0.2, 0.6, 0.1 };
    var b2 = [_]f32{0};
    var neg_y = [_]f32{ 1, -1, -1, 1 };
    var scale = [_]f32{0.25};
    const ports = [_]Port{
        .{ .slot = 0, .dims = &.{ 4, 2 }, .data = &x },
        .{ .slot = 1, .dims = &.{ 2, 4 }, .data = &w1 },
        .{ .slot = 2, .dims = &.{4}, .data = &b1 },
        .{ .slot = 3, .dims = &.{ 4, 1 }, .data = &w2 },
        .{ .slot = 4, .dims = &.{1}, .data = &b2 },
        .{ .slot = 5, .dims = &.{ 4, 1 }, .data = &neg_y },
        .{ .slot = 6, .dims = &.{}, .data = &scale },
    };
    const p = build: {
        var t = Tape.init(alloc);
        defer t.deinit();
        var ids: [ports.len]Id = undefined;
        for (ports, 0..) |port, i| ids[i] = try input(&t, port.dims, port.data, i >= 1 and i <= 4);
        const h = try t.tanhAct(try t.binary(.add, try t.mm(ids[0], ids[1]), ids[2]));
        const y = try t.binary(.add, try t.mm(h, ids[3]), ids[4]);
        const e = try t.binary(.add, y, ids[5]);
        const loss = try t.binary(.mul, try t.sum(try t.binary(.mul, e, e)), ids[6]);
        break :build try Plan.lower(&t, loss, ids[1..5]);
    };
    const buf = try alloc.alignedAlloc(f32, .@"64", p.floats);
    defer alloc.free(buf);
    var s = try Session.bind(&p, &ports, buf);
    const first = (try s.run(null)).loss;
    for (0..300) |_| _ = try s.run(0.1);
    const last = (try s.run(null)).loss;
    std.debug.print("\nXOR: {d:.7} -> {e}, pc={d}, floats={d}\n", .{ first, last, p.pc, p.floats });
    try T.expect(last < 0.0001);
}
```

## 10. Production extensions

The working baseline is deliberately serial and first-order. The next engineering work should preserve the ability to replay a recorded graph against both a reference and a compiled executor. The following changes are designs to implement separately.

### 10.1 Centralize derivative metadata

The tape's `needs` logic, eager pullbacks, compiled operand selection and execution switch each encode parts of the same contract. For six operations they can be audited together. As the operator set grows, define a versioned operator schema with shape inference, a forward kernel family, a list of differentiable operands and a pullback builder. Give the builder a way to ask for an input primal, an output primal, a logical index transform or auxiliary data. Every request should create an explicit read in the joint program.

For example, adding a rowwise softmax \(p_i=\exp(x_i-m)/\sum_j\exp(x_j-m)\) with \(m=\max_j x_j\) needs the output probabilities. Differentiating yields

\[
\frac{\partial p_i}{\partial x_j}=p_i(\delta_{ij}-p_j),\qquad
\bar x_j=p_j\left(\bar p_j-\sum_i p_i\bar p_i\right).
\]

Emit a row dot product and a scaled subtraction, or one kernel with a row-local temporary. Preserve \(p\) until that kernel executes. A useful check is that the gradient sums to zero along the normalized axis, up to rounding. Define behavior for fully masked rows before enabling masking. Retain an independently written reference rule in tests to catch mistakes in shared metadata.

### 10.2 Fuse after identifying saves

For \(H=\tanh(XW+b)\), the reverse formulas require \(H\), \(X\) and possibly \(W\). If there is no other consumer of \(XW\) or \(XW+b\), a fused forward epilogue can write \(H\) directly. The current GEMM offers bias and ReLU options. It has no tanh epilogue. Add that specialization and apply it only after the last reduction block. Applying a nonlinearity to a partial product changes the function.

Before accepting a fusion, verify that all required saved values remain available, numerical behavior is acceptable, no consumer loses a value, and scratch lifetimes are still accurate. Recompute the schedule and placement after changing instructions. In the regression trace, a simpler fusion combines square and sum. It can remove slot 8 while retaining the residual in slot 7. The two reverse edges can become a single \(2g_9v_7\) kernel if the numerical policy permits the change in evaluation order.

### 10.3 Make checkpointing a scheduling decision

Consider \(L_c\) similar layers with activation size \(S\). Keeping all activations costs approximately \(L_c S\). Save every \(q\)-th boundary, then recompute one segment at a time during reverse. The rough live activation cost becomes

\[
S\left(\left\lceil L_c/q\right\rceil+q\right).
\]

The continuous minimum lies near \(q=\sqrt{L_c}\). For 100 layers and 1 MiB per activation, \(q=10\) gives roughly 20 MiB of activation storage, ignoring gradients, boundary details, parameters and scratch. Real graphs have uneven tensor sizes and skip connections. Estimate benefit by inserting recompute instructions and measuring the new peak. A large saved tensor outside the peak interval may yield no savings.

Recomputation requires the same parameter snapshot, deterministic control flow and reproducible randomness. A dropout implementation should save the mask or preserve the exact RNG counter range. Stateful statistics must not be updated twice. Model those effects explicitly before checkpointing an operation.

### 10.4 Extend the update transaction

For momentum, persistent velocity \(u_t\) lives beside the parameter. For Adam, keep two persistent moments and a step counter.

\[
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\hat m_t&=m_t/(1-\beta_1^t),\qquad
\hat v_t=v_t/(1-\beta_2^t),\\
\theta_t&=\theta_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\end{aligned}
\]

Here the step index starts at one and \(g_t\) is evaluated at \(\theta_{t-1}\). Initialize both moments to zero. Validate moment candidates, updated parameters and counter advancement together. A failed update must leave all of them at the old step. Two passes can recompute candidates, or a shadow buffer can hold candidates for commit. Add the chosen cost to the memory model. Parameters, moments, packed caches and checkpoint files have different lifetimes from activations.

For global norm clipping, calculate \(r=\sqrt{\sum_i\|g_i\|_2^2}\) before any update. For threshold \(c>0\), use scale 1 if \(r\le c\), otherwise \(c/r\). Use a wider or scaled norm accumulator and reject nonfinite inputs explicitly. Clipping is a cross-parameter dependency and therefore belongs before the commit barrier.

### 10.5 Parallel execution changes the storage proof

Start by parallelizing a single matrix job over disjoint output rows. Workers share immutable packed panels and read-only inputs. Join before returning to the instruction dispatcher. This preserves the serial instruction lifetime model. For a broadcast gradient, partition by destination or produce private partial sums and combine them in a fixed order. Sharing a scatter target across workers without synchronization is a data race.

For concurrent independent graph instructions, issue order no longer proves that a read has completed. Treat reuse as a dependency from every last reader of the old region to the first writer of its next occupant. Alternatively prevent concurrent jobs from sharing the region. The same applies to transpose and packed scratch. A serial maximum cannot size simultaneous matrix jobs. Give each active worker group a leased scratch region or serialize those jobs. Reintroduce the storage manager's generation and lease protocol when resources can outlive the submitting call.

### 10.6 Measure the next optimization against a fixed baseline

Keep four separate measurements for recording and compilation, binding, gradient-only replay and complete SGD replay. Warm the CPU kernels before steady-state timing. Use identical shapes and initial parameters when comparing engines. Report median and tail latency, thread count, compiler mode, CPU target and whether packing or data copies are included. Verify losses and gradients again after each optimization.

For a dense \(m\times k\) by \(k\times n\) product, count approximately \(2mkn\) floating-point operations. Forward plus two matrix pullbacks costs about \(6mkn\). A frozen first-layer input cuts the matrix work to about \(4mkn\) when only the weight derivative is needed. This excludes bias, activation, packing, transpose and gradient clears. Use the actual emitted edges for the numerator. Counting both derivatives when one was pruned inflates reported throughput.

A useful implementation sequence is to add a compact instruction dump, generate randomized small-graph parity tests, specialize direct tiny GEMMs, fuse trusted epilogues, then add persistent worker teams. Keep the scalar reference and the six executable cases available throughout. The central invariant survives all of these changes. **Every value a kernel can read must remain valid until that read completes, including reads introduced by differentiation and optimizer logic.**

