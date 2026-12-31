# Logical gradients and the reverse-mode autograd tape

**Native Zig engineering guide 02** · Zig 0.15.2 · CPU FP32 · First-order differentiation

A reversed tensor exposes the central design choice in an autograd engine. Suppose a row of weights is $(10,20,30)$ and the forward operation multiplies those weights by a reversed row of inputs. For the sum of the products, the derivative with respect to the **reversed row** is $(10,20,30)$. The derivative with respect to the **original row** is $(30,20,10)$. They share an allocation and have different derivatives.

This guide implements that distinction. Every operation produces a logical value ID. Each value can receive its own cotangent, the sensitivity propagated from the selected output. Only the operation that created a view maps its gradient back to the parent. Saved tensor owners keep the required forward values alive. Temporary gradients remain private until a reverse pass succeeds.

## 1. Run the engine

The complete module and tests are in Section 12. The listing includes the necessary tensor runtime. It replaces the earlier two-operand prototype for this exercise. Do not concatenate it with either previous guide.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_Autograd_Tape.md > tape.zig
zig version
zig fmt --check tape.zig
zig test tape.zig
zig test tape.zig -O ReleaseSafe
```

Use Zig 0.15.2. The module imports only `std`. The test runner is the entry point. Import `tape.zig` into an application to use the public API. The first test demonstrates the complete recording and reverse sequence. The SGD test shows a parameter surviving multiple tape resets.

| Question | Where to look |
|---|---|
| How does a vector-valued output define a derivative? | Sections 2–3 |
| Why does a repeated argument count twice? | Section 4 |
| How do negative and zero strides affect backward? | Section 5 |
| How does the tape select targets and saved operands? | Sections 6–7 |
| What happens under allocation failure or mutation? | Section 8 |
| How do repeated backward calls, training and recurrent state interact? | Sections 9–10 |
| How was correctness checked? | Section 11 |
| How do I change the implementation? | Sections 12–13 |

### Scope and deliberate choices

The prototype supports scalar and tensor roots, explicit upstream seeds, several targets in the same reverse sweep, frozen leaves, retained gradient snapshots, repeated reverse passes, addition, multiplication, full sum, rank-two matrix multiplication, tanh, axis swap, stepped slice, dense reshape and explicit expansion. Binary elementwise operations support implicit broadcasting. Rank is bounded at eight. Real FP32 arithmetic and one thread keep the reference behavior inspectable.

The engine records eager forward operations in append order. Each operation has exactly one output. Input IDs precede output IDs, so the node index doubles as a value index. The implementation uses typed operation tags and switches. It keeps the earlier layout and reference-counted storage conventions, while replacing the earlier physical-gradient API. A compiler, GPU backend, parallel reverse scheduler, higher derivatives and allocation-free training are outside this listing.

## 2. Reverse differentiation from the chain rule

### 2.1 Derive the vector–Jacobian product

Take $f:\mathbb R^n\to\mathbb R^m$, $y=f(x)$ and a scalar objective $L=\ell(y)$. Treat vectors and cotangents as columns in real Euclidean space. Let $J_{ij}=\partial y_i/\partial x_j$. For a perturbation $dx$,

$$
dy=J_f(x)\,dx,\qquad
dL=\bar y^Tdy=\bar y^TJ_f(x)\,dx.
$$

Matching coefficients of arbitrary $dx$ gives

$$
\boxed{\bar x=J_f(x)^T\bar y},\qquad
\bar x_j=\sum_{i=1}^m\bar y_i\frac{\partial y_i}{\partial x_j}.
$$

This is the pullback or vector–Jacobian product (VJP). A kernel needs the ability to apply $J^T$ to a vector. It can do that directly without allocating $mn$ derivatives. For $y=x\odot x$, the Jacobian is diagonal and the answer is $2x\odot\bar y$. The direct loop touches only $n$ entries.

For a chain $x\to u\to v\to L$, the ordinary forward differential composes as $J_LJ_vJ_u$. Transposition reverses the order of application. Starting at the scalar output, feed $1$ through each local pullback in reverse execution order.

A forward-mode Jacobian–vector product instead maps a chosen input perturbation $p$ to $Jp$. Computing all columns explicitly requires up to $n$ such directions. Computing all rows requires up to $m$ reverse seeds. For a scalar loss and many parameters, one reverse sweep gives all requested first derivatives. Its additional cost comes from saved forward information and accumulation.

### 2.2 A non-scalar output needs a seed

For $y=(x_0 x_1,x_0+x_1)$ and $s=(2,-3)$, backward computes the derivative of $s^Ty$. Therefore

$$
J=\begin{bmatrix}x_1&x_0\\1&1\end{bmatrix},\qquad
J^Ts=\begin{bmatrix}2x_1-3\\2x_0-3\end{bmatrix}.
$$

At $(4,5)$ the result is $(7,5)$. An all-ones seed differentiates the sum of output elements. A basis seed selects one output component. A seed is treated as fixed data during this call. To differentiate through how the seed was computed, build that dependence into the forward objective.

In the implementation only rank zero accepts an omitted seed. A vector of shape `[1]` needs a matching seed. The seed can itself be a reversed view, and its logical contents are copied into a fresh dense gradient. It is never silently broadcast. Multiple scalar losses can be combined into a weighted sum on the tape, or differentiated with separate sweeps and explicit accumulation.

## 3. The local derivative contract

A recorded node has input slots $x_0,\ldots,x_{k-1}$ and output $y$. With $g=\bar y$, each requested slot contributes

$$
\bar x_i\mathrel{+}=\left(\frac{\partial f}{\partial x_i}\right)^T g.
$$

The incoming derivative for one slot may require a different slot's forward value. The save policy must follow this dependency.

| Forward | Contribution to first input | Contribution to second | Data required |
|---|---|---|---|
| $x+y$ | $g$ | $g$ | Shapes only |
| $x\odot y$ | $g\odot y$ | $g\odot x$ | Opposite primal for each requested edge |
| $\sum_i x_i$ | Broadcast scalar $g$ | — | Input shape |
| $z=\tanh x$ | $g\odot(1-z^2)$ | — | Output $z$ |
| $A B$ | $G B^T$ | $A^T G$ | Opposite matrix |
| $Px$ | $P^T g$ | — | Logical index map |

Elementwise contributions in the table must also be reduced over any implicit broadcast axes. The listing implements this directly in the destination index map. Applying a second reduction afterward would be an error.

### 3.1 Matrix multiplication without a materialized transpose

For $A\in\mathbb R^{M\times K}$ and $B\in\mathbb R^{K\times N}$,

$$
Y_{ij}=\sum_{h=0}^{K-1}A_{ih}B_{hj},\qquad
dY=dA\,B+A\,dB.
$$

Using the Frobenius inner product $\langle U,V\rangle_F=\operatorname{tr}(U^TV)$,

$$
dL=\langle G,dY\rangle_F
=\langle GB^T,dA\rangle_F+\langle A^TG,dB\rangle_F.
$$

The reference loop visits $G_{ij}$ and for each $h$ performs

$$
\bar A_{ih}\mathrel{+}=G_{ij}B_{hj},\qquad
\bar B_{hj}\mathrel{+}=A_{ih}G_{ij}.
$$

Each primal read uses its actual layout. Each gradient write uses dense logical coordinates. With both inputs requested, a dense forward costs about $2MKN$ floating-point operations and the two reverse products together about $4MKN$. If only $A$ is requested, the loop can omit $\bar B$ and the saved $A$. For a production CPU kernel, express these as two GEMMs with transpose flags and an accumulation coefficient. Keep this loop as the correctness reference.

### 3.2 Full sum, means and nonlinearities

For $s=\sum_i x_i$, each partial is one. With upstream scalar $q$, every input receives $q$. An empty sum produces zero and its gradient has zero elements. A mean over $N>0$ elements scales the sum by $1/N$. Define an explicit empty-mean policy before adding it to the operation set.

The identity $\tanh'(x)=1-\tanh^2(x)$ makes the output sufficient for first-order backward. Saving only the output is useful when the input is an expensive activation. FP32 tanh can saturate to exactly one in magnitude, making the computed derivative exactly zero. Finite-difference tests near saturation require different scales from tests near the origin.

## 4. Gradient accumulation is a graph property

### 4.1 Count operand occurrences

For a logical value $v$ with consumers $c$, let $I(c,v)$ be all input slots occupied by $v$. Then

$$
\bar v=s_v+\sum_{c}\sum_{i\in I(c,v)}J_{c,i}^T\bar c,
$$

where $s_v$ is any external seed. This listing seeds one root per invocation. When $v$ appears twice in $p=v v$, both slot derivatives are required. If a traversal visits the producer once and also collapses duplicate argument slots, it returns half the correct derivative.

**Worked diamond.** Define $p=x^2$, $a=px$, $b=p+x$, $L=a+b$. At $x=3$, the forward values are $p=9$, $a=27$, $b=12$, $L=39$.

```mermaid
flowchart TD
    X["x = 3"] --> P["p = x squared"]
    P --> A["a = p times x"]
    X --> A
    P --> B["b = p plus x"]
    X --> B
    A --> L["L = 39"]
    B --> L
```

| Reverse operation | Contribution | Accumulated state |
|---|---|---|
| Seed and split final addition | $\bar a=1,\bar b=1$ | Both branches live |
| $b=p+x$ | $\bar p\mathrel{+}=1$, $\bar x\mathrel{+}=1$ | $\bar p=1,\bar x=1$ |
| $a=px$ | $\bar p\mathrel{+}=3$, $\bar x\mathrel{+}=9$ | $\bar p=4,\bar x=10$ |
| $p=xx$ | Two contributions of $4\cdot3$ | $\bar x=34$ |

The independent derivative $3x^2+2x+1$ also gives 34. This exercises both a shared producer and a repeated operand. The diagram labels the square as a single operation. Its record still contains two references to the same ID.

### 4.2 Why one descending sweep suffices

When publishing node $i$, every input $j$ satisfies $j<i$. By descending induction, when the sweep reaches $j$, every reachable consumer has already run. Its temporary cotangent is complete. The pullback can run once, after which the temporary can be released unless the user requested that value. The proof depends on immutable append order. A graph importer must validate acyclicity and topologically order imported values before using this algorithm.

The engine allocates a destination only when an active edge reaches it. Both slots of a repeated operand resolve to the same buffer. The sequential additions perform the reduction. Do not declare these output pointers disjoint in a future optimized kernel without first guarding the repeated-ID case.

## 5. View math and broadcast reduction

### 5.1 Two different maps

Use $q$ for a row-major logical index of a view. Its physical read address is determined by the tensor layout. Its backward destination is determined by the recorded parent-coordinate map.

$$
p_{\mathrm{physical}}(i)=o+\sum_k i_k s_k,\qquad
p_{\mathrm{parent}}(i)=o_P+\sum_k i_k t_k.
$$

The first map is relative to a storage allocation. The second is relative to a hypothetical dense logical parent. Its strides are computed from the parent's shape and the current view transformation. A nested view must undo one transformation per edge. Jumping straight to the storage base loses the intermediate gradient and can apply an earlier reversal twice.

If $P_{jq}=1$ precisely when view output $j$ selects parent index $q$, then $v=Px$ and

$$
\bar x_q=\sum_{j:p_{\mathrm{parent}}(j)=q}\bar v_j.
$$

This is a gather followed by its adjoint scatter-add. The sparse matrix is conceptual. `View.logical` stores just a layout.

| View | Forward map to parent | Adjoint |
|---|---|---|
| Dense reshape | Same row-major linear index | Restore parent shape |
| Swap axes | Exchange two coordinates | Apply inverse swap |
| Slice | $i_k=a+h j_k$ | Add into selected coordinates, zero elsewhere |
| Reverse | $i_k=d_k-1-j_k$ | Reverse cotangent order |
| Expand singleton | Repeatedly select coordinate zero | Sum the repeated positions |

A stepped slice checks both endpoints in its parent dimension. A negative step is valid. A zero step is rejected in favor of explicit expansion. The test for two overlapping slices of a four-element vector sums positions $[0,1,2]$ and $[1,2,3]$, producing $(1,2,2,1)$. Replacing addition with assignment would lose the middle contributions.

### 5.2 Implicit broadcast is a pullback on each binary edge

For $X$ shaped $[B,1,F]$ and $Y$ shaped $[1,T,1]$, write $Z_{btf}=X_{b0f}Y_{0t0}$. Then

$$
\bar X_{b0f}=\sum_t G_{btf}Y_{0t0},\qquad
\bar Y_{0t0}=\sum_{b,f}G_{btf}X_{b0f}.
$$

The expanded layout of $\bar X$ has effective strides $[F,0,1]$ and that of $\bar Y$ has $[0,1,0]$. Repeated writes to the same dense logical destination are intentional. That expanded metadata is private to the reduction kernel. A public zero-stride tensor remains read-only under the unique contiguous write policy.

For implicit broadcast, `Tape.pull` reduces directly into the original operand's logical shape. For explicit `View.expand`, the binary kernel treats the expanded value as a distinct operand, then the explicit view pullback reduces it. This preserves an intermediate's own gradient.

The join of zero and one is zero. An empty product has no elements. A broadcast scalar's derivative through that empty product is the sum of no contributions, hence zero. `dest` still creates the active zero gradient, which is distinguishable from an unrequested or disconnected gradient.

### 5.3 End-to-end regression from the audit

$$
X=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},\qquad b=(10,20,30).
$$

Reverse columns to obtain $V$, compute $P=V\odot b$, $Q=P+P$, and sum $Q$ to produce $L$.

$$
P=\begin{bmatrix}30&40&30\\60&100&120\end{bmatrix},\qquad L=760.
$$

| Requested value | Correct logical gradient |
|---|---|
| Product $P$ | Two rows of $(2,2,2)$ |
| Reversed view $V$ | Two rows of $(20,40,60)$ |
| Base $X$ | Two rows of $(60,40,20)$ |
| Bias $b$ | $(18,14,10)$ |

For a second pass requesting only $b$, the tape needs the values of $V$ but does not need to propagate a gradient into $V$ or $X$. This example separates the forward values required for a derivative from the destinations receiving that derivative.

## 6. Tape state and target selection

### 6.1 The call sequence

1. Construct a `Tape` at a stable address with a live allocator. Register a parameter once and reuse its ID for tied weights. Use `leaf(tensor,false)` for constants.
2. Record operations through the tape. Every public operation returns a new `Id`. To read a forward output later, call `exportValue` before sealing. The caller owns the returned handle.
3. Call `seal` when recording ends. It releases forward owners that no supported future pullback needs. Recording and forward exports now reject calls.
4. Call `backward(root, seed, targets, mode)`. Pass `null` for an implicit scalar seed. Targets must be distinct, tracked and connected to the root.
5. Call `gradient(id)` to retain a committed result. Each returned tensor needs exactly one `deinit` from the caller. Repeat backward as needed.
6. Use `zeroGrad` to clear all committed gradient handles while keeping the sealed tape replayable. Use `reset` to drop the tape's saved and committed owners, advance the epoch and start recording again. Use `deinit` for final teardown.

```mermaid
flowchart TD
    R["Recording"] --> S["Seal and drop unused primals"]
    S --> V["Validate root, seed, targets and saves"]
    V --> W["Private reverse sweep"]
    W --> C["Commit requested gradients"]
    C --> V
    V --> E["Error preserves earlier gradients"]
    W --> E
    E --> V
    C --> D["Reset and advance epoch"]
    D --> R
```

Reset and teardown are also legal without running backward. The diagram focuses on replay and error behavior.

### 6.2 Three identities

| Identity | Used for | Example of an incorrect substitution |
|---|---|---|
| Tape pointer, epoch and value index | Logical variable identity | Keying gradients by storage merges independent leaves |
| Storage header address while owned | Payload lifetime and alias detection | Keying lifetimes by value ID frees shared bytes too early |
| Storage version | Detecting a changed saved value | Using a reference count as a version overlooks mutation history |

Two separate `leaf` calls on the same tensor intentionally create independent differentiation variables. If the loss is $a^2+b$ with both leaves initialized from the same scalar 2, the gradients are 4 and 1. Register one ID and reuse it if the desired derivative is 5. For weight tying, canonicalize the parameter identity at model construction.

The public ID stores the tape address. Do not move or copy the tape after producing IDs. Reset detects stale IDs on the same live tape. A destroyed and reinitialized tape at the same address can reuse an epoch. No ID may outlive the original tape object. A future C ABI should use a generation-managed handle table to enforce this across object destruction.

### 6.3 Two marking passes

The first pass moves forward from the requested targets. For each node in append order set

$$
\operatorname{path}(i)=[i\in T]\lor\bigvee_{j\in\operatorname{inputs}(i)}\operatorname{path}(j).
$$

A node on this set could transmit a gradient to a target. It might be disconnected from the chosen root. The second pass starts at the root, moving backward only through inputs whose path bit is set. This yields the intersection of the target descendants and root ancestors, both including the starting values.

A requested intermediate can stop the sweep there if no earlier target lies on its inputs. If both the intermediate and its parent are requested, the intermediate retains its complete result and still propagates to the parent. A target disconnected from the root returns `error.Disconnected`. A connected path whose numerical derivative happens to be zero returns a zero tensor.

Let $V$ denote all values and $E$ all operand occurrences. Metadata scans cost $O(V+E)$ and the workspace contains $O(V)$ slots. Only active nodes execute numerical pullbacks. The implementation still scans the whole tape even for one tiny target. A future persistent graph can cache active schedules for recurring target sets.

## 7. Save masks and forward lifetime

### 7.1 Derive the mask from the requested edges

Use bit 0 for the first input and bit 1 for the second. For multiplication or matrix multiplication, if $D$ is the edge mask, then

$$
S=((D\mathbin{\&}1)\ll1)\mathbin{|}((D\mathbin{\&}2)\gg1).
$$

| Active derivative edges | Needed forward input values | Example |
|---|---|---|
| `00` | Neither | Root equals the only target |
| `01` | Second only | Input gradient through frozen weights |
| `10` | First only | Weight gradient with fixed observations |
| `11` | Both | Training adjacent layers |

Addition, full sum and the supported views need no input values. Their metadata remains available after dropping primals. Tanh saves its own output when tracked. The input mask for tanh is zero even though its pullback has a value dependency.

**Two levels of selection.** During recording, the engine does not yet know the eventual target list. `publish` uses the tracked flags to conservatively retain everything a later request could need. During `prepare` it recomputes actual requirements for the requested paths. A saved operand used only by an irrelevant branch does not invalidate an unrelated VJP. The memory retained at seal may exceed the minimum for a single request. That is the cost of allowing other targets on replay.

### 7.2 The old stale-value case

Suppose $f=x y$ at $x=2,y=3$. An unrecorded backward routine reading a later $x=7$ returns $\bar y=7$ for a unit seed. The original evaluation requires $\bar y=2$. If $y$ is tracked, this tape retains $x$. The normal `set` method rejects mutation while that storage has another owner. A writer that participates in the version protocol is also detected before reverse execution.

If only $x$ is tracked and $y$ is frozen, $x$ can be released by the tape after sealing. Mutating that external $x$ cannot change the formula $\bar x=g y$. The frozen $y$ stays pinned. The test covering this rule deliberately increments a required version to simulate an external write and verifies that a failed accumulation leaves the previous result untouched.

A retained owner is a pin, not a byte snapshot. Writing through an unchecked pointer can bypass version detection. Keep raw writable access internal. For foreign devices or asynchronous integrations, add a write lease, completion token and checked version transition. If a consumer must mutate while training still requires the old values, explicitly copy or recompute the saved data.

### 7.3 Saving versus recomputation

For a chain of $N$ equal-sized activations of $A$ bytes, retaining all activations costs roughly $NA$. Divide it into segments of length $k$, save segment boundaries, and recompute one segment at a time during backward. A simple bound ignoring endpoints and workspace is

$$
M(k)\approx A\left(\left\lceil\frac Nk\right\rceil+k\right).
$$

The smooth approximation has derivative $A(1-N/k^2)$, minimized near $k=\sqrt N$. For 1,024 layers and 1 MiB per activation, 32-layer segments give a rough 64 MiB activation budget instead of 1 GiB. This is a model, not a measurement. Nonuniform layer sizes, branches, required outputs, gradients and scratch change the optimum.

Checkpointing is not implemented. Correct replay must reproduce all stochastic masks, state versions, parameter values and numerical settings. A recurrent step that updates external state cannot simply run a second time. Save the boundary state and recompute into isolated storage.

## 8. Ownership, allocation and failure behavior

### 8.1 Follow one owner through a step

| Event | Ownership effect |
|---|---|
| `Tensor.from` | Caller owns the storage |
| `leaf` | Tape retains its own owner and version |
| Creating a view | A second logical value retains the same header with different layout |
| `exportValue` | Caller receives another owner independent of the tape's release |
| `seal` | Tape drops every primal without a keep flag |
| Successful backward | Requested slots transfer to committed gradient owners |
| `gradient` | Caller retains the committed allocation |
| Replacing a gradient | Tape drops its old owner. Any caller snapshot remains valid |
| `reset` | All remaining tape-owned tensors are released and metadata capacity is retained |
| `deinit` | Metadata arrays are released too |

Plain Zig assignment copies bits. It never calls `retain` automatically. Inputs passed by value are borrowed for that call. An independent handle must be acquired with `retain` or a public export. Use one `defer handle.deinit()` for each owner. Never call `deinit` on an internal borrowed copy or duplicate an owning tape by assignment.

### 8.2 Publishing and committing safely

**Forward publication.** The operation creates its output under scoped cleanup. `publish` first reserves space in the node, value and optional view-map arrays. It then retains the output. After that point only non-failing appends and flag changes remain. A failed reserve can change capacity, but no partial node is published. Reallocation can move an array, so internal records use indices. Never hold an element pointer across an append that can grow the array.

**Reverse execution.** The active mask and saved versions are validated before the numerical sweep. Each gradient destination begins as a fresh zeroed tensor. A failed allocation or invalid save unwinds every temporary owned by the slot array. Committed gradients remain unchanged. Once the sweep succeeds, the commit loop uses only arithmetic, owner transfers and releases. It performs no further fallible allocation.

This provides all-or-nothing publication for returned errors on one thread. It is not a concurrent transaction. Floating-point overflow can produce nonfinite values without returning an error. Add a finite-value validation pass before commit for mixed precision or a strict training policy. Never rely on rollback after bypassing the ownership contract.

### 8.3 Why committed results and work buffers are separate

Reusing an old intermediate gradient as this pass's initial upstream seed would propagate earlier contributions again. A second pass could then overcount even if the new root seed was correct. `.accumulate` adds the previous result only at commit. It cannot influence traversal.

During reverse, temporary non-target gradients are released immediately after their producer's pullback. A value requested as a target remains available until commit. Any previously exported gradient retains its own old allocation. This makes a snapshot stable across `zeroGrad`, replacement and reset as long as its backing allocator is still alive.

### 8.4 Measured object sizes and the actual cost of a small view

The following `@sizeOf` measurements were made on Linux x86-64 with Zig 0.15.2. They exclude allocator bookkeeping and dynamic payload bytes.

| Type | Bytes | Purpose |
|---|---:|---|
| `Node` | 16 | Operation and input/map indices |
| `Value` | 408 | Shape, flags, optional saved tensor and optional committed gradient |
| `Layout` | 144 | Bounded eight-axis index map |
| `Slot` | 168 | Temporary flags and optional gradient owner |
| `Id` | 24 | Public tape identity, epoch and index |
| `Storage` | 48 | Allocator, data slice, refcount and version |

A million nodes would use about 592 MB in decimal units for one node, one value and one reverse slot each, before view maps, capacity slack and tensor data. The 16-byte node is only one part of the bill. A production design should store layout IDs, put saved handles in a separate compact array and move gradient destinations into a sparse or planned table. This reference favors clear ownership over minimum metadata.

For a two-element view of a $2^{20}$-float parent, the earlier physical per-edge approach produced two 4 MiB buffers. The next logical per-edge experiment used two 8-byte buffers. The tape test for `sum(v+v)` requests only `v` and commits **one 8-byte gradient** with values $(2,2)$. Root and other temporary gradients, the existing parent and metadata are additional. The test checks that no parent gradient is committed and the tape releases its parent references at seal. Asking for the parent as well requires a dense parent gradient under this design.

### 8.5 Arena rules

The included bounded example places an arena over 65,536 bytes and runs 32 scoped iterations. Each invocation deinitializes its tape before resetting the arena. Individual releases can leave arena bytes reserved until reset, so logical release does not guarantee immediate physical reuse. Arena capacity retention can itself fail. Check the return value.

The allocator interface borrows backing state. Persistent weights should use a longer-lived allocator. An exported gradient allocated in the step arena must be copied to persistent storage before the arena resets, even if its reference count is positive. `Tape.reset` keeps its metadata capacity. Do not externally reset its backing arena while continuing to use that same tape. Destroy it first, or give the metadata a different allocator.

## 9. Training and accumulation policies

| Call | Effect on requested targets | Other committed targets |
|---|---|---|
| `.replace` | New pass result replaces the prior one | Unchanged |
| `.accumulate` | Adds this pass to the prior result once | Unchanged |
| `zeroGrad` | Clears all tape-owned results | All cleared |
| `reset` | Clears results, saved data and IDs | All cleared |

**Microbatches.** For a batch split into parts with $n_k$ examples, and per-part mean losses $L_k$, the global mean is

$$
L=\sum_k\frac{n_k}{\sum_j n_j}L_k,\qquad
\nabla L=\sum_k\frac{n_k}{\sum_j n_j}\nabla L_k.
$$

Supply the size fractions as scalar seeds if all losses live on one tape and share the same parameter IDs. If each microbatch has its own tape, transfer contributions to an external optimizer accumulator before resetting each tape. A tape-local `.accumulate` call cannot span a reset. Equal weighting is incorrect for an undersized final microbatch. Keep parameters fixed until all contributions have arrived.

**Optimizer boundary.** Compute all required gradients, validate them, obtain owned handles, release saved forward references, then update unique parameters. The SGD test minimizes $(w-3)^2$ with learning rate $1/4$ from zero.

$$
w_{k+1}=w_k-\tfrac14\,2(w_k-3)=\tfrac12 w_k+\tfrac32,\quad
w_k=3(1-2^{-k}).
$$

At step 12 the expected value is 2.999267578125. The test holds a gradient handle across the tape reset. It uses an allocator that remains alive. The parameter and gradient have different storage.

For global norm clipping, aggregate by independent parameter once, compute $n=\sqrt{\sum_p\|g_p\|_2^2}$ and use $\min(1,\tau/\max(n,\epsilon))$ for nonnegative threshold $\tau$. Clip after microbatch accumulation, before an optimizer update. Do not include both a view and its base as independent parameters when they represent the same trainable quantity.

## 10. Shared weights and recurrent audio models

Unroll $h_t=a h_{t-1}+u_t$ for $T$ samples with one shared parameter ID. A scalar final-state loss gives

$$
\bar a=\sum_{t=1}^T\bar h_t h_{t-1},\qquad
\bar h_{t-1}\mathrel{+}=a\bar h_t,\qquad
\bar u_t\mathrel{+}=\bar h_t.
$$

For $h_0=0$, $u_t=1$ and $T=3$, $h_3=1+a+a^2$. At $a=0.5$ the derivative is 2. The recurrence test reuses the same ID at all three steps. Each time step creates a new state ID. This is backpropagation through time using the same scalar tape.

For a vector recurrence $h_t=F_\theta(h_{t-1},u_t)$ with $L=\sum_t\ell_t(h_t)$, define

$$
\lambda_t=\nabla_{h_t}\ell_t+J_{h_t}F_\theta(h_t,u_{t+1})^T\lambda_{t+1},
\qquad \lambda_T=\nabla_{h_T}\ell_T,
$$

where the recurrence applies for $t<T$. Each parameter occurrence adds $(\partial F_t/\partial\theta)^T\lambda_t$. Products of state Jacobians explain vanishing and exploding gradients. In the scalar constant-coefficient case, a signal crossing $k$ steps scales by $a^k$.

For truncated training, export the final state before sealing a segment, carry its numerical value to the next tape and register it as a frozen leaf to stop cross-segment derivatives. This changes the optimization problem. For exact full-history gradients, retain the full dependency path or recompute segments and pass boundary cotangents backward in reverse segment order.

For Relay, train off the audio thread. This tape performs allocations, retains owners and can grow arrays. An inference plan should contain prepared weights, fixed per-stream state and preallocated workspace. A recurrent model's output should agree across different callback partitions to its declared tolerance. Training on fixed blocks alone is insufficient evidence of streaming correctness.

## 11. Validation and reproduction

**Observed on Linux x86-64 with Zig 0.15.2.** All 15 tests passed in Debug and ReleaseSafe. These tests belong to this standalone module. The former prototype's unrelated research kernels and physical-gradient API are excluded.

| Tests | Behavior exercised |
|---|---|
| 1–2 | The 760 loss, requested intermediate derivatives, replay, snapshots, diamond and repeated square |
| 3–5 | Frozen inputs, save verification, noncontiguous seed, explicit view chains, overlapping branches |
| 6–9 | Zero extents, invalid requests, stale epochs, partial targets and separate variables sharing storage |
| 10 | Fourteen numerical derivative checks through transpose, matrix multiply, bias addition, tanh, square and sum |
| 11–12 | Shared-weight recurrence and a 12-step SGD loop |
| 13–15 | Failure injection with rollback, bounded arena exercise and selective save verification |

### Independent finite-difference oracle

The test objective is $L=\sum_{ij}\tanh^2((XW^T)_{ij}+b_j)$ for two $2\times3$ matrices and two bias entries. The oracle uses explicit FP64 loops independent of the tape's dispatch, indexing and saved values. Start from the exact FP32 inputs promoted to FP64. For each of 14 coordinates compute

$$
d_i=\frac{L(p+h e_i)-L(p-h e_i)}{2h},\qquad h=10^{-5}.
$$

The test requires absolute error at most $2\times10^{-6}$ for this fixture. The centered truncation error is $O(h^2)$ for a smooth objective while rounding error grows roughly as $O(\epsilon/h)$. This step is suitable for the FP64 oracle at the selected scale. FP32-only evaluations normally need a larger step. Use a sweep and report absolute and relative errors when broadening the suite.

For larger models, add a directional check $v^T\bar x\approx s^T(f(x+h v)-f(x-h v))/(2h)$. For a view, test the adjoint identity $\langle P x,g\rangle=\langle x,P^Tg\rangle$ on randomized compatible layouts. Compare one target against a subset of a full reverse run. These are recommended next tests, beyond the included fixtures.

## 12. Complete standalone native Zig module

The first 217 lines retain the runtime's signed layout, owning tensor and saved-value primitives. The remaining code defines the reverse engine and tests. Source landmarks refer to the extracted file.

| Lines | Responsibility |
|---|---|
| 1–217 | Layout, tensor storage and versioned saves |
| 218–321 | Shape descriptors, node masks, logical view maps and slots |
| 322–461 | Tape lifecycle, record publication, eager operators and sealing |
| 462–552 | Save validation, target marking, destinations and pullbacks |
| 553–598 | Reverse execution, commit and test helpers |
| 599–868 | Executable examples and regression tests |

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

fn expectGrad(t: *Tape, id: Id, expected: []const f32) !void {
    var g = try t.gradient(id);
    defer g.deinit();
    try T.expectEqualSlices(f32, expected, g.st.data);
}
fn input(t: *Tape, d: []const usize, x: []const f32, track: bool) !Id {
    var v = try Tensor.from(t.a, d, x);
    defer v.deinit();
    return t.leaf(v, track);
}
test "audit trace, shared producer, partial targets and snapshot" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 }, true);
    const b = try input(&t, &.{3}, &.{ 10, 20, 30 }, true);
    const v = try t.view(x, .{ .slice = .{ .axis = 1, .start = 2, .len = 3, .step = -1 } });
    const p = try t.binary(.mul, v, b);
    const q = try t.binary(.add, p, p);
    const loss = try t.sum(q);
    var f = try t.exportValue(loss);
    defer f.deinit();
    try T.expectEqual(@as(f32, 760), try f.get(0));
    t.seal();
    try t.backward(loss, null, &.{ x, b, v, p }, .replace);
    try expectGrad(&t, p, &.{ 2, 2, 2, 2, 2, 2 });
    try expectGrad(&t, v, &.{ 20, 40, 60, 20, 40, 60 });
    try expectGrad(&t, x, &.{ 60, 40, 20, 60, 40, 20 });
    try expectGrad(&t, b, &.{ 18, 14, 10 });
    var old = try t.gradient(b);
    defer old.deinit();
    try t.backward(loss, null, &.{b}, .accumulate);
    try expectGrad(&t, b, &.{ 36, 28, 20 });
    try T.expectEqual(@as(f32, 18), try old.get(0));
    try expectGrad(&t, x, &.{ 60, 40, 20, 60, 40, 20 });
    try t.backward(loss, null, &.{b}, .replace);
    try expectGrad(&t, b, &.{ 18, 14, 10 });
    t.zeroGrad();
    try T.expectError(error.NoGradient, t.gradient(b));
}
test "diamond and repeated square" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{}, &.{3}, true);
    const p = try t.binary(.mul, x, x);
    const a = try t.binary(.mul, p, x);
    const b = try t.binary(.add, p, x);
    const l = try t.binary(.add, a, b);
    t.seal();
    try t.backward(l, null, &.{ x, p }, .replace);
    try expectGrad(&t, x, &.{34});
    try expectGrad(&t, p, &.{4});
}
test "frozen coefficient, release, stale read and atomic result" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{}, &.{3});
    defer y.deinit();
    const a = try t.leaf(x, true);
    const b = try t.leaf(y, false);
    const l = try t.binary(.mul, a, b);
    t.seal();
    try x.set(0, 7);
    try T.expectError(error.Shared, y.set(0, 7));
    try T.expectError(error.Frozen, t.backward(l, null, &.{b}, .replace));
    try t.backward(l, null, &.{a}, .replace);
    try expectGrad(&t, a, &.{3});
    y.st.version += 1;
    try T.expectError(error.Modified, t.backward(l, null, &.{a}, .accumulate));
    try expectGrad(&t, a, &.{3});
    try t.reset();
    try y.set(0, 5);
}
test "explicit seed through swap, reshape and expand" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const a = try input(&t, &.{2}, &.{ 1, 2 }, true);
    const col = try t.view(a, .{ .reshape = &.{ 2, 1 } });
    const m = try t.view(col, .{ .expand = &.{ 2, 3 } });
    const y = try t.view(m, .{ .swap = .{ 0, 1 } });
    t.seal();
    try T.expectError(error.SeedRequired, t.backward(y, null, &.{a}, .replace));
    var src = try Tensor.from(alloc, &.{ 3, 2 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer src.deinit();
    var seed = try src.slice(1, 1, 2, -1);
    defer seed.deinit();
    try t.backward(y, seed, &.{ a, m }, .replace);
    try expectGrad(&t, m, &.{ 2, 4, 6, 1, 3, 5 });
    try expectGrad(&t, a, &.{ 12, 9 });
}
test "overlapping branches scatter once" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{4}, &.{ 1, 2, 3, 4 }, true);
    const a = try t.view(x, .{ .slice = .{ .axis = 0, .start = 0, .len = 3, .step = 1 } });
    const b = try t.view(x, .{ .slice = .{ .axis = 0, .start = 1, .len = 3, .step = 1 } });
    const z = try t.sum(try t.binary(.add, a, b));
    t.seal();
    try t.backward(z, null, &.{x}, .replace);
    try expectGrad(&t, x, &.{ 1, 2, 2, 1 });
}
test "empty join reduces into a zero scalar" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{ 0, 3 }, &.{}, true);
    const b = try input(&t, &.{}, &.{2}, true);
    const z = try t.sum(try t.binary(.mul, x, b));
    t.seal();
    try t.backward(z, null, &.{ x, b }, .replace);
    try expectGrad(&t, x, &.{});
    try expectGrad(&t, b, &.{0});
}
test "invalid requests and stale ids" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var other = Tape.init(alloc);
    defer other.deinit();
    const x = try input(&t, &.{}, &.{3}, true);
    const z = try input(&t, &.{}, &.{2}, true);
    try T.expectError(error.InvalidId, other.sum(x));
    try T.expectError(error.NotSealed, t.backward(x, null, &.{x}, .replace));
    t.seal();
    try T.expectError(error.Sealed, t.sum(x));
    try T.expectError(error.Disconnected, t.backward(x, null, &.{z}, .replace));
    try T.expectError(error.Duplicate, t.backward(x, null, &.{ x, x }, .replace));
    try T.expectError(error.NoTargets, t.backward(x, null, &.{}, .replace));
    var seed = try Tensor.from(alloc, &.{1}, &.{1});
    defer seed.deinit();
    try T.expectError(error.Shape, t.backward(x, seed, &.{x}, .replace));
    try t.backward(x, null, &.{x}, .replace);
    try t.reset();
    _ = try input(&t, &.{}, &.{1}, true);
    try T.expectError(error.InvalidId, t.exportValue(x));
}
test "tiny target uses logical bytes and prunes parent" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var base = try Tensor.zeros(alloc, &.{1048576});
    defer base.deinit();
    const x = try t.leaf(base, true);
    const v = try t.view(x, .{ .slice = .{ .axis = 0, .start = 2, .len = 2, .step = 1 } });
    const l = try t.sum(try t.binary(.add, v, v));
    t.seal();
    try T.expectEqual(@as(usize, 1), base.st.refs);
    try t.backward(l, null, &.{v}, .replace);
    try expectGrad(&t, v, &.{ 2, 2 });
    try T.expectError(error.NoGradient, t.gradient(x));
}
test "same storage separate logical leaves" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    const a = try t.leaf(x, true);
    const b = try t.leaf(x, true);
    const z = try t.binary(.add, try t.binary(.mul, a, a), b);
    t.seal();
    try t.backward(z, null, &.{ a, b }, .replace);
    try expectGrad(&t, a, &.{4});
    try expectGrad(&t, b, &.{1});
}

// Independent scalar f64 objective. Parameters are X (2x3), W (2x3), bias (2).
fn objective(p: [14]f64) f64 {
    var total: f64 = 0;
    for (0..2) |r| for (0..2) |c| {
        var s = p[12 + c];
        for (0..3) |k| s += p[r * 3 + k] * p[6 + c * 3 + k];
        const z = std.math.tanh(s);
        total += z * z;
    };
    return total;
}
test "14 coordinates against independent double precision finite differences" {
    const p = [_]f32{ 0.2, -0.3, 0.4, 0.6, 0.5, -0.2, -0.7, 0.2, 0.3, 0.4, -0.2, 0.5, 0.1, -0.15 };
    var ref: [14]f64 = undefined;
    for (p, 0..) |v, i| ref[i] = v;
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{ 2, 3 }, p[0..6], true);
    const w = try input(&t, &.{ 2, 3 }, p[6..12], true);
    const b = try input(&t, &.{2}, p[12..], true);
    const wt = try t.view(w, .{ .swap = .{ 0, 1 } });
    const h = try t.tanhAct(try t.binary(.add, try t.mm(x, wt), b));
    const l = try t.sum(try t.binary(.mul, h, h));
    var f = try t.exportValue(l);
    defer f.deinit();
    try T.expectApproxEqAbs(objective(ref), @as(f64, try f.get(0)), 2e-6);
    t.seal();
    try t.backward(l, null, &.{ x, w, b }, .replace);
    var i: usize = 0;
    for ([_]Id{ x, w, b }) |id| {
        var g = try t.gradient(id);
        defer g.deinit();
        for (g.st.data) |v| {
            const old = ref[i];
            const eps = 1e-5;
            ref[i] = old + eps;
            const hi = objective(ref);
            ref[i] = old - eps;
            const lo = objective(ref);
            ref[i] = old;
            try T.expectApproxEqAbs((hi - lo) / (2 * eps), @as(f64, v), 2e-6);
            i += 1;
        }
    }
    try T.expectEqual(@as(usize, 14), i);
}
test "unrolled scalar recurrence" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const a = try input(&t, &.{}, &.{0.5}, true);
    const u = try input(&t, &.{}, &.{1}, false);
    var h = try input(&t, &.{}, &.{0}, false);
    for (0..3) |_| h = try t.binary(.add, try t.binary(.mul, h, a), u);
    t.seal();
    try t.backward(h, null, &.{a}, .replace);
    try expectGrad(&t, a, &.{2});
}
test "SGD with state surviving reset" {
    var w = try Tensor.from(alloc, &.{}, &.{0});
    defer w.deinit();
    var t = Tape.init(alloc);
    defer t.deinit();
    for (0..12) |_| {
        const id = try t.leaf(w, true);
        const offset = try input(&t, &.{}, &.{-3}, false);
        const e = try t.binary(.add, id, offset);
        const l = try t.binary(.mul, e, e);
        t.seal();
        try t.backward(l, null, &.{id}, .replace);
        var g = try t.gradient(id);
        defer g.deinit();
        try t.reset();
        try w.set(0, try w.get(0) - 0.25 * try g.get(0));
    }
    try T.expectApproxEqAbs(@as(f32, 3), try w.get(0), 0.001);
}
fn exercise(a: A) !void {
    var t = Tape.init(a);
    defer t.deinit();
    const x = try input(&t, &.{2}, &.{ 1, 2 }, true);
    const v = try t.view(x, .{ .swap = .{ 0, 0 } });
    const l = try t.sum(try t.binary(.mul, v, v));
    t.seal();
    try t.backward(l, null, &.{x}, .replace);
    t.backward(l, null, &.{ x, v }, .accumulate) catch |err| {
        try expectGrad(&t, x, &.{ 2, 4 });
        try T.expectError(error.NoGradient, t.gradient(v));
        return err;
    };
    try expectGrad(&t, x, &.{ 4, 8 });
    try expectGrad(&t, v, &.{ 2, 4 });
}
test "allocation failures unwind and preserve committed gradients" {
    try T.checkAllAllocationFailures(alloc, exercise, .{});
}
test "scoped arena over a fixed budget" {
    var bytes: [65536]u8 = undefined;
    var f = std.heap.FixedBufferAllocator.init(&bytes);
    var arena = std.heap.ArenaAllocator.init(f.allocator());
    defer arena.deinit();
    for (0..32) |_| {
        try exercise(arena.allocator());
        try T.expect(arena.reset(.retain_capacity));
    }
}
test "unused modified branch does not block a valid VJP" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const a = try input(&t, &.{}, &.{2}, true);
    const b = try input(&t, &.{}, &.{4}, true);
    const z = try t.binary(.mul, a, b);
    t.seal();
    t.values.items[a.i].primal.?.t.st.version += 1;
    try t.backward(z, null, &.{a}, .replace);
    try expectGrad(&t, a, &.{4});
    try T.expectError(error.Modified, t.backward(z, null, &.{b}, .replace));
}
```

## 13. Integration and next implementation decisions

### Adding a primitive

For each new operation, specify its arity, shape and dtype constraints, forward implementation, logical pullback, values required for each derivative edge, and tests for an absent derivative edge. Extend `Node.arity` and `Node.needs`, then implement recording and the `pull` branch. An operation saving its own output also needs the output keep and verification paths. The present tanh case makes that dependency explicit. As the operation set grows, move these decisions into a compile-time checked schema table so a missing save cannot silently diverge from its kernel.

For example, a ReLU extension can save one bit per element for the predicate $x>0$. The pullback multiplies $g$ by the predicate. Choose a subgradient at zero and test it separately. A bit mask saves memory relative to a pinned FP32 output when the output would otherwise die. If something else already keeps the activation alive, an extra mask can increase peak memory. Measure retained backing bytes across the entire step.

### Parallel and deterministic execution

The serial implementation writes into shared logical destinations in a fixed order. Two independent concurrency hazards emerge when threading it. Multiple consumers can contribute to the same input, and one broadcast rule can map many output positions to one input position. A ready counter resolves when a producer can run. It does not make simultaneous writes safe.

Start with disjoint destination tiles. If that is impractical, use worker-local partial gradients and merge them with a fixed reduction tree. Preserve operand multiplicity when computing counters. Define whether each completion means a consumer finished all its slots or a single edge finished. Use the same unit at initialization and decrement. Handle failures by cancelling unpublished work, joining all writers, and then releasing shared storage.

For FP16 or BF16 primals, maintain FP32 gradient accumulation as a separate dtype rule. If using loss scaling, unscale once, check for nonfinite values before committing optimizer updates, and coordinate skips across all parameters. This module implements FP32 only.

### Recommended engineering order

1. Separate the compact node array from a sparse saved-value table and profile the metadata and payload high-water marks independently.
2. Add axis reductions, a fused linear layer and tested loss functions. Preserve the scalar loop as the oracle for fast paths.
3. Add a one-shot backward mode that frees saved owners after their last pullback. Document how errors affect retryability before changing the replayable contract.
4. Compile a frozen schedule with explicit read, write and lifetime intervals. Count a saved operand as live even when its forward consumers are finished.
5. Add parallel kernels after deterministic reduction tests. Keep graph execution and training state separate from the prepared inference runner.

**The invariant to carry forward** is that a derivative belongs to a logical value, a saved operand belongs to a specific forward evaluation, and an allocation can be reused only after every owner and outstanding reader is finished.
