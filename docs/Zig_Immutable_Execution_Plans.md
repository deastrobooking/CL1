# Immutable execution plans and graph scheduling in native Zig

**Engineering guide 04** · Operator fusion, kernel selection, workspace binding and allocation-free CPU replay  
Zig 0.15.2 · One standalone module · FP32 · Linux x86-64 validation

The simplest way to make a callback predictable is to move decisions out of it. This prototype turns a small tensor graph into a sequence of calls with known shapes, selected functions and prebound buffers. During replay the runner walks the calls in order. It does not traverse the original graph, decide which nodes to fuse, look up an operator by name, calculate workspace offsets or request memory.

The running example is a linear layer with bias and rectification,

$$
Y_{ij}=\operatorname{ReLU}\left(\sum_{k=0}^{K-1}X_{ik}W_{kj}+b_j\right).
$$

For $M=64,K=32,N=64$, the unfused plan has three calls and 32 KiB of temporary storage. The fused plan has one call and no intermediate workspace for this layer. Both still need the input, weights, bias and output. The included benchmark measures the four combinations of scalar or vector execution and fusion on or off.

## 1. Reproduce the work

The entire module, tests and benchmark are in Section 12. Save this guide with its supplied filename and run these commands with Zig 0.15.2 on PATH.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_Immutable_Execution_Plans.md > plan.zig
zig version
zig fmt --check plan.zig
zig test plan.zig
zig test plan.zig -O ReleaseSafe
zig test plan.zig -O ReleaseFast
zig run plan.zig -O ReleaseFast
```

There are no external packages. The benchmark uses a host timer and prints outside the runner. For an application, import the extracted module and use `Graph`, `Plan.compile`, `Runner.bind` and `Runner.run`. The tests include complete call sequences. Do not append this module to earlier guides.

| Capability | Implemented contract |
|---|---|
| Graph | Up to 32 logical values. One output per producer. Multiple exposed results. Forward references allowed |
| Shapes | Fixed two-dimensional, dense row-major FP32. A scalar is represented as $1\times1$ |
| Mathematical operations | Input, elementwise addition and multiplication, matrix multiplication, ReLU, full sum |
| Scheduling | Stable serial topological order, shape inference, live-subgraph marking and multiplicity-aware use counts |
| Fusion | Multiply plus add, matrix product plus row bias, matrix product plus row bias plus ReLU |
| Kernel variants | Scalar and eight-lane explicit vectors with scalar tails. Sum remains a serial reduction |
| Storage | Half-open lifetimes, aligned first-fit workspace, pairwise overlap checks, caller-owned ports |
| Replay | Bound function pointers and slices. No allocator argument, no allocation calls, no graph mutation |

The 32-value bound serves the reference implementation. The code deliberately excludes arbitrary signed strides, runtime shape changes, automatic differentiation, asynchronous devices and parallel workers. Sections 9 and 13 explain how to extend the earlier tape and storage designs without weakening their ownership rules.

## 2. Separate the graph, plan and runner

A graph answers **what to compute**. A plan answers **which operations execute, in what order, with what temporary storage**. A runner answers **which concrete slices and functions this invocation uses**.

```mermaid
flowchart TD
    G["Mutable graph and outputs"] --> V["Validate and infer shapes"]
    V --> S["Topological order and live edges"]
    S --> F["Select fusion groups"]
    F --> K["Select kernel variants"]
    K --> W["Compute lifetimes and offsets"]
    W --> P["Immutable logical plan"]
    P --> B["Bind inputs, outputs and workspace"]
    B --> R["Prepared runner"]
    R --> E["Execute ordered calls"]
```

| Object | Created by | Owns | May be shared |
|---|---|---|---|
| `Graph` | Model builder | Fixed node array and export flags | Read-only during compilation |
| `Plan` | Compiler | Shapes, order, decisions, steps and offsets by value | Yes, as a read-only descriptor |
| `Ports` | Host | Slice descriptors only | Can be replaced after binding |
| `Runner` | Binder | Snapshot of calls, function pointers and slice descriptors | Only with exclusive or otherwise synchronized mutable storage |
| Backing arrays | Host or storage manager | Actual bytes | Immutable inputs can be shared. Concurrent writers require distinct ranges |

### 2.1 What immutability means in this implementation

Compile into a `const` value. Methods inspecting an existing plan take `*const Plan`. The plan contains no input or workspace addresses. Compilation copies the scheduling information it needs. The runner copies the concrete slice descriptors and selected function pointers and no longer refers to the graph, plan or port table. Replacing a graph or the port table after binding does not retarget existing calls.

The underlying arrays remain borrowed. Their contents can change **between** runs. Their addresses, lengths and exclusivity must remain valid through the last run. A const slice descriptor does not freeze its elements. Changing an input address requires a new binding. Output or workspace reuse by another runner requires serialization or separate storage.

Zig structs can still be modified by a caller who owns a mutable instance. This is an API invariant rather than a tamper-proof representation. `Plan.verify` can recompile a trusted graph with an expected policy and compare the resulting fields. `Runner.bind` assumes a well-formed compiler-produced plan. Do not deserialize untrusted bytes directly into these structs. Never persist process-local function pointers.

### 2.2 Why two compilation boundaries help

The value-independent compiler can run before a model's input arrays exist. A host can then bind the same plan to one runner per stream. Graph scheduling stays fixed while each stream has distinct output and scratch storage. A future optimized implementation can cache kernel code separately from a placement plan, then bind many executions without treating an address change as a new model.

For the reference, the plan selects a kernel tag and the scalar/vector choice. Binding turns that pair into a specialized function pointer. This separation is visible in `Plan.compile` and `select`. There is still one indirect call per scheduled kernel during replay.

## 3. Shape inference and graph scheduling

### 3.1 Graph semantics

Let $G=(V,E)$ be a directed multigraph. A vertex produces one logical tensor. For every operand position $j$ of node $v$, include an edge $(u,v,j)$ from its producer. For $z=p+p$ there are two occurrences of $p$. A legal order $\pi$ satisfies

$$
\pi(u)<\pi(v)\quad\forall (u,v,j)\in E.
$$

Count occurrences consistently. A scheduler initializing the pending count to two and decrementing it once for a duplicated producer would report a false cycle. A fusion pass treating those two occurrences as one might discard data a second slot still reads.

All operations here are pure. There are no writes through input operands, external side effects or hidden state transitions. This permits dead-code elimination based solely on exposed outputs and lets an eligible producer move to its consumer's location. A stateful extension must add ordering dependencies before using the same transformations.

### 3.2 Deterministic Kahn scheduling

Initialize each pending count to the node's arity. At each iteration select the smallest unscheduled ID with zero pending operands. Record it, infer its output shape, and scan all consumer slots to decrement those reading that producer. If no ready node exists while vertices remain, the graph contains a cycle.

Proof of safety follows from the invariant that a pending count equals the number of incoming slots whose producer has yet to run. A zero count therefore means every referenced shape is known. Inductively, all emitted instructions have their mathematical prerequisites. Conversely, any finite nonempty acyclic graph has a source, so a stalled traversal detects an invalid dependency structure.

The reference checks **the entire graph before pruning**. Even a dead cycle, unknown operand ID or impossible matrix multiplication is rejected. This is useful during model development. A permissive importer may choose to prune before validation, but it must define how it handles malformed references during reachability analysis.

The fixed implementation scans all nodes and edges for each selection, costing $O(V(V+E))$ time and $O(V)$ additional scheduling storage. Under the two-input limit this is quadratic. At larger scales, build adjacency lists and a ready queue for $O(V+E)$ scheduling, or use a priority queue for an explicit tie-break at $O((V+E)\log V)$.

### 3.3 An out-of-order graph

The first test deliberately assigns the final operation ID zero.

| ID | Definition | Initial pending slots | Reachable from output 0 |
|---:|---|---:|---|
| 0 | Add value 2 to itself | 2 | Yes |
| 1 | Input $[1,3]$ | 0 | Yes |
| 2 | Multiply value 1 by itself | 2 | Yes |
| 3 | Unused input $[8,8]$ | 0 | No |

The ready order is $1,2,0,3$. When input 1 finishes, both product slots become available, and 2 wins the tie against 3. Node 0 becomes ready after 2. The reverse reachability pass removes 3. For input $(1,2,3)$, the output is $(2,8,18)$. Value 2 has two live operand occurrences, so the multiply-add matcher leaves it alone.

### 3.4 Shape rules

For each pair of broadcast extents, the join is

$$
J(x,y)=\begin{cases}
y & x=1,\\
x & y=1\ \text{or}\ x=y,\\
\mathrm{error} & \mathrm{otherwise}.
\end{cases}
$$

This preserves $J(0,1)=0$. A maximum-based rule would turn an empty tensor into a nonempty one. Apply the rule independently to rows and columns. For matrix multiplication, $A:[M,K]$ and $B:[K,N]$ yield $[M,N]$. The full sum always yields $[1,1]$ and the empty sum is zero. A product with $K=0$ produces zeros before any bias or activation.

A shape's element count is $rc$ and its FP32 payload occupies $4rc$ bytes. Both products are checked for overflow before placement. The two-dimensional convention differs from the rank-zero scalar used in the earlier tape. A bridge must explicitly map scalar values to $1\times1$ and preserve original rank metadata when returning gradients.

### 3.5 Liveness and use counts

Mark all exported roots. Visit the topological order backward. For each marked consumer, mark its input producers and increment their use counts per slot. Every path from an output is followed, and unmarked consumers contribute no uses. The result is a graph of operations that can affect observable outputs.

This has an immediate API consequence. The binder expects exactly the inputs that survive pruning. Supplying an extra input for a dead branch returns `error.PortMismatch`. This happened during randomized testing. The harness was corrected to inspect the plan's live inputs. A production frontend may prefer to expose a stable external signature and perform this filtering in an adapter.

## 4. Choosing an order when many schedules are legal

Correct order is a constraint. Efficient order is a separate optimization problem. Give each vertex a predicted cost $c_v$ and define the remaining critical-path length

$$
L(v)=c_v+\max_{w\in\operatorname{succ}(v)}L(w),
$$

with zero continuation for a sink. Compute it in reverse topological order. For $P$ identical processors, a simple lower bound on makespan is

$$
T_P\ge\max\left(\frac{\sum_v c_v}{P},\ \max_v L(v)\right).
$$

The lower bound excludes memory contention, communication and launch overhead. A serial runner gains no parallelism from choosing a long path first, but schedule choices can change peak live memory and cache locality.

For ready node $v$, estimate the net live-byte change as

$$
\Delta M(v)=B_{\mathrm{new}}(v)-\sum_{u\in U_v} B(u),
$$

where $U_v$ contains **distinct** internal storage groups whose final uses complete at $v$. Exclude exported, saved and outstanding asynchronous values. A producer used twice by this node is freed just once. The instantaneous peak during the kernel still includes the input group and its new output unless in-place execution is proven.

Example with two independent branches. Each branch produces a 1 MiB temporary then reduces it to a single external scalar. Producing both temporaries first requires 2 MiB. Producing and reducing one branch before the next uses 1 MiB. Both orders are mathematically valid. A memory-sensitive scheduler could rank ready work by projected peak, then by remaining path length and finally stable ID. That heuristic is an extension. The listing uses lowest-ID ties so baseline schedules remain easy to reproduce.

## 5. Operator fusion as a legal graph transformation

### 5.1 Patterns that actually execute

| Original operations | Replacement | Extra conditions |
|---|---|---|
| $p=x\odot y,\ z=p+c$ | `mul_add` | The product is the first add operand and has the final output shape |
| $p=XW,\ z=p+b$ | `mm_bias` | Bias shape is $[1,N]$ and product shape equals the output |
| $p=XW,\ z=p+b,\ y=\operatorname{ReLU}(z)$ | `mm_bias_relu` | Both intermediate values are unexposed and single-use |

The matcher runs backward from consumers, preferring the longer supported linear-layer pattern. It marks absorbed producers `folded` and records the combined instruction at the original sink position. A second pass emits the selected instructions in forward order. No fused allocation is required for an absorbed logical intermediate.

A candidate disappears only if its live use count is exactly one and it is not exposed. Matching the first add operand is intentional. The code does not commute arbitrary input expressions. A multiply-add whose product must itself be expanded to a larger output shape is left unfused. Other legal patterns can be added after their shape and numerical contracts are tested.

### 5.2 Proof for moving a producer

Let $p=f(a,b)$ feed only $z=g(p,c)$. All arguments to $f$ occur earlier than $p$, and $p$ occurs before $z$. Input $c$ is ready by $z$. Evaluating $g(f(a,b),c)$ at $z$ therefore reads only available values. Since $p$ has exactly one consumer occurrence and is unobserved, removing its standalone instruction preserves all required outputs under the declared numerical policy.

The placement proof must be rebuilt afterward. If $a$ was a temporary whose last use was $p$, moving $f$ to $z$ extends $a$'s lifetime. A different branch may have been scheduled in between. A memory plan derived before fusion could overwrite $a$ too early. This is why `Plan.compile` derives intervals from the **final step arguments**, including every absorbed producer's inputs.

### 5.3 Fusion barriers

- **Fan-out.** If $p$ also feeds a live reduction, removing it would require recomputation or a multi-output kernel. The reference retains it.
- **Export.** If a debugging tool or model requests the pre-activation, it must remain visible. Exposing the bias sum still permits `mm_bias` followed by a separate ReLU.
- **Saved values.** A training pass may need an intermediate with no other forward readers. Include it as an output or an explicit backward use before eliminating it.
- **Effects.** Advancing RNG state, mutating a cache or submitting external work cannot be reordered as a pure function without explicit ordering semantics.
- **Different numerical semantics.** Changing accumulation order, dropout masks, precision or NaN behavior requires a separate contract.
- **Layout.** A packed matrix or negative stride cannot be silently interpreted as row-major contiguous storage.

### 5.4 Fusion and floating-point contraction

Loop fusion controls when intermediates are stored. Fused multiply-add in the arithmetic sense controls how often a value is rounded. These decisions are independent. In strict FP32 arithmetic, the intended separate rounding is

$$
r=\operatorname{RN}(\operatorname{RN}(xy)+z).
$$

A contracted operation computes $\operatorname{RN}(xy+z)$. Set $x=1+2^{-13}$, $y=1-2^{-13}$, $z=-1$. The exact product is $1-2^{-26}$. Its FP32 rounded value is 1. Separate rounding produces zero, whereas contraction retains $-2^{-26}$. The last test checks the strict result in the eight-wide body and the scalar tail. The listing uses default strict arithmetic and does not request fast float mode or explicit `@mulAdd`.

The activation is defined by the conditional $x>0$ followed by $x$ or positive zero. Thus it maps NaN, negative infinity and negative zero to positive zero and preserves positive infinity. Some frameworks propagate NaN through ReLU. Choose and document the desired behavior before treating a library kernel as equivalent.

## 6. Fusion economics and kernel selection

### 6.1 Calculate the traffic saved

For a matrix result with $E=MN$ elements of $w$ bytes each, fully materializing the product and the bias sum introduces two writes and two later reads. Under a simple payload model, fusion removes

$$
\Delta B=4Ew.
$$

For $64\times64$ FP32, this is 65,536 bytes of logical traffic. The temporary capacity removed is only $2Ew=32,768$ bytes because reads and writes are counted separately in traffic. These numbers do not predict DRAM traffic. Cache residency, write allocation, repeated loads and register spills change actual transfers.

For $x\odot y+c$ with equally sized dense arrays, an unfused multiply and add move six scalar payloads per output, including the intermediate write and read. Fusion moves four. At the same two arithmetic operations per output, ideal FP32 intensity rises from $2/24$ to $2/16$ FLOP per byte. Broadcast scalars change the traffic model.

### 6.2 Estimate whether fusion is worth it

A lower-bound model for kernel $k$ is

$$
T_k\gtrsim t_{\mathrm{dispatch}}+
\max\left(\frac{F_k}{P_{\mathrm{eff}}},\frac{B_k}{W_{\mathrm{eff}}}\right),
$$

where $F_k$ counts arithmetic work, $B_k$ counts payload traffic, $P_{\mathrm{eff}}$ is measured compute throughput and $W_{\mathrm{eff}}$ is effective bandwidth for the relevant memory level. Estimate

$$
\Delta T=\sum_{k\in\text{region}}T_k-
(T_{\mathrm{fused}}+T_{\mathrm{pack}}+T_{\mathrm{spill}}+T_{\mathrm{recompute}}).
$$

Only include costs not already counted by the measured kernel time. Positive $\Delta T$ predicts a gain. A fused epilogue attached to a slow matrix loop can still lose to an optimized standalone GEMM plus two simple passes. Always measure the actual candidates. This prototype applies any supported legal fusion when enabled. It does not autotune.

### 6.3 The actual selection rule

The compiler sets the vector flag for a non-reduction instruction when `policy.simd` is enabled and the output has at least eight columns. Binding resolves the kernel tag and vector flag to a function pointer. Zig `comptime` parameters specialize the inner loops. There is no per-element operator switch at runtime for the specialized operation.

For dense inputs, a read at row $i$ and column $j$ uses $i s_r+j s_c$, where

$$
s_r=\begin{cases}0&r=1\\c&r\ne1\end{cases},
\qquad
s_c=\begin{cases}0&c=1\\1&c\ne1.\end{cases}
$$

With $s_c=0$, vector loads splat one scalar across lanes. Otherwise the runner loads eight adjacent elements. The vector path processes $\lfloor N/8\rfloor$ complete groups per row followed by $N\bmod8$ scalar elements. An empty output returns immediately. No read crosses a row boundary. The benchmark's explicit vector path means portable `@Vector(8,f32)` code. The compiler decides which machine instructions implement it.

### 6.4 The matrix microkernel

For each output row and eight-column segment, initialize an eight-lane accumulator $v$ to zero. For each $k$ in increasing order,

$$
v\leftarrow v+\operatorname{splat}(X_{ik})\odot W_{k,j:j+8}.
$$

Apply the optional bias and activation before the final store. Lane $\ell$ computes output $(i,j+\ell)$. This arrangement keeps the $K$ reduction serial within each lane and avoids a horizontal reduction. It works well as a teaching baseline for row-major weights. The standalone full sum runs in fixed scalar order. A parallel sum would need an explicitly defined reduction tree.

A more advanced microkernel computes several output rows concurrently so one weight vector feeds several accumulators. For an $M_R\times N_R$ register tile, a rough count of vector accumulators is $M_R\lceil N_R/V\rceil$ for width $V$. Add live weight vectors, input broadcasts and epilogue temporaries to estimate register pressure. A first cache-tiling budget is

$$
w(M_CK_C+K_CN_C+M_CN_C)\le\eta C_{\mathrm{cache}},
$$

where $\eta<1$ reserves room for other data. Tune using target hardware. Larger tiles can increase cache misses or spill registers.

### 6.5 A production selector

Keep the current scalar path available as a reference. Add candidates for layout-aware striding, packed weights, target-specific SIMD, tiled GEMM and a vendor library. Reject anything violating dtype, shape, alias, scratch, accuracy or latency policy. Among legal candidates choose the lowest measured cost, with a stable tie-break. Include CPU features, vector width, compiler version and layout class in a tuning cache.

Packing a weight takes $T_p$. If raw and packed calls cost $T_r$ and $T_c$, respectively, the packed version wins after $q$ uses when $q(T_r-T_c)>T_p$. Invalidate packed data when the source version changes. Candidate benchmarking and repacking belong on the control worker.

## 7. Deriving a verified workspace from the lowered schedule

### 7.1 Allocate only materialized internal values

Compile the final ordered list before assigning addresses. A live input is external. A materialized exposed result writes directly to its external output. A folded value occupies no separate range. Every other live instruction result becomes one workspace group. The code checks that every scheduled argument is ready before using it and that every requested output has a producer or input.

Let $d_i$ be the instruction defining temporary $i$, $U_i$ its consumer instruction indices and $m_i$ its count of FP32 elements. Define

$$
b_i=d_i,\qquad e_i=1+\max(\{d_i\}\cup U_i),\qquad I_i=[b_i,e_i).
$$

A reader and its output overlap during the same instruction. This rules out accidental self-overwrite. For two internal values simultaneously live in time, require disjoint workspace intervals,

$$
b_i<e_j\ \land\ b_j<e_i
\ \Longrightarrow\
a_i+m_i\le a_j\quad\text{or}\quad a_j+m_j\le a_i.
$$

Offsets $a_i$ are in floats. A 64-byte-aligned workspace uses multiples of 16 elements for group starts. Endpoints need not be rounded if there is no following group. Zero-element temporaries occupy no bytes.

### 7.2 Placement algorithm

Stable-sort by birth and preserve group index for ties. For each nonempty group, consider offset zero. If the candidate intersects any temporally live range, advance to the largest aligned end among the conflicting ranges and repeat. A candidate cannot become valid by moving right while its leading edge still lies before that conflicting end. Each jump eliminates at least one previously blocking interval. The procedure terminates and returns the first feasible aligned range for this placement order.

The existing verifier compares the requirements, checks byte arithmetic and alignment, verifies containment in the supplied capacity, recomputes peak extent and checks each pair of simultaneously live groups. This small implementation has $O(G^3)$ worst-case placement work for $G$ internal groups and $O(G^2)$ verification. These run during setup. A larger compiler would use indexed free ranges and an end-ordered active set.

The ideal payload lower bound and planned extent are

$$
M_{\mathrm{live}}=\max_t\sum_{i:b_i\le t<e_i}m_i,\qquad
M_{\mathrm{plan}}=\max_i(a_i+m_i).
$$

Multiply by four for bytes. Empty sets have peak zero. The difference can reflect fragmentation and start alignment. No in-place alias optimization is assumed. The peak covers the active workspace prefix only. Exposed results are separately owned by the caller.

### 7.3 A complete reuse trace

Take four sequential ReLUs over sixteen floats. Redundant activations are intentional in this test. No algebraic simplification pass removes them. The final result is external.

| Call | Reads | Writes | New internal lifetime | Offset |
|---:|---|---|---|---:|
| 0 | Input | A | $[0,2)$ | 0 |
| 1 | A | B | $[1,3)$ | 16 |
| 2 | B | C | $[2,4)$ | 0 |
| 3 | C | Host output | External | — |

A and C share the same bytes because their live intervals touch at an exclusive endpoint. B occupies the second range. The peak is 32 floats, exactly 128 bytes, compared with 192 bytes for three separate arrays. The test exhausts a 128-byte fixed allocator, binds the plan, replaces the graph and port table, and performs 4,096 runs. Each iteration poisons the workspace with NaNs before replay. Correct finite outputs show the internal values needed by that fixture were initialized before use.

### 7.4 Fusion changes lifetime and sometimes increases pressure

Consider a temporary $a$ of 1,024 floats consumed by a reduction producing a single scalar $p$. A later scalar transform uses $p$ after another branch creates a 1,024-float temporary. Fusing the reduction into the later transform, if implemented, could keep the entire $a$ alive across the second branch and erase only one scalar. Evaluate peak live memory after fusion. A policy optimizing scratch capacity may reject a region even when it saves a dispatch. The prototype does not fuse reductions.

## 8. Workspace binding and alias contracts

### 8.1 Binding is the last fallible stage before replay

A valid binding supplies the exact live input and exposed output slices indexed by graph ID. Slots with no role remain null. An exposed input is already a readable external result. Provide its input slice only. There is no copy into an additional output. An empty live tensor still requires a non-null optional containing a zero-length slice.

The binder performs these checks before it hands the caller a runner.

1. Require workspace capacity at least `placement.peak`. The Zig slice type requires 64-byte base alignment. A zero-peak caller can use a small aligned dummy array.
2. Require exactly the active ports. Compare each slice length to the inferred element count.
3. Reject any input or output intersecting the active workspace prefix. A larger unused suffix is outside this runner's allocation.
4. Reject any writable output overlapping any input or another output, including partial overlap. Read-only inputs may share bytes.
5. Resolve every internal value to a sub-slice at the verified offset, create input read descriptors and choose the function pointer.

The binder builds a local result. It never writes tensor data. A rejected binding leaves output and workspace bytes untouched. For a conventional external ABI, validate the foreign pointer alignment and supplied capacity before constructing any aligned Zig slice. `@alignCast` is a checked assertion under safety-enabled builds. It is not a recovery strategy for untrusted pointers.

### 8.2 Dense overlap predicate

Given two nonempty FP32 slices with start addresses $x,y$ and byte lengths $a,b$, their half-open ranges intersect if

$$
\operatorname{overlap}=
\begin{cases}
y-x<a,&x\le y,\\
x-y<b,&x>y.
\end{cases}
$$

Subtracting the smaller start avoids manufacturing an address past the end of a region. Empty slices do not overlap. This predicate assumes valid Zig slices over ordinary host memory. Two different virtual addresses mapping the same physical pages require an external storage-identity check. Arbitrary strided views require the more conservative signed-stride analysis from guide 03.

### 8.3 Proof that a prepared call can omit repeated checks

Under the module's contract, the compiler proved the shape of every argument and output. The binder checked all external lengths. The placement verifier proved that simultaneously live internal ranges are disjoint. The binder then materialized the slices. Each kernel writes every element of its output, uses only the reads encoded by its step and returns before the next call. Therefore, by induction over the ordered calls, every intermediate consumed has a dominating completed definition and its bytes remain valid through its final reader.

The proof fails if the host frees an array early, launches overlapping writers, changes the meaning of a bound input's layout, or runs a kernel asynchronously after it returns. Binding captures addresses, not ownership of resources. The engine above this layer must uphold those conditions.

## 9. Allocation-free execution and integration with the tape

### 9.1 The hot path

`Runner.run` iterates a fixed prefix of prepared records. Each record contains one function pointer, three read descriptors, an output slice, a shape and an inner dimension. Unused call-array entries are undefined and never visited. No allocator, dynamic container growth, locking, compilation, logging, graph traversal or target selection appears in the replay code. Kernel locals and vector registers still consume machine resources.

There is no workspace clearing pass. Correctness relies on total writes. The matrix loop starts its accumulator at zero. Elementwise outputs cover every valid column including tails. Full sum explicitly initializes its scalar accumulator. Future scatter-add or recurrent kernels requiring existing data must declare whether a destination is initialized, carried between calls or explicitly cleared.

The exhausted-allocator test confirms that this runner succeeds while the supplied backing allocator has no spare bytes. The runner never receives that allocator. The test alone cannot intercept arbitrary global allocation by a future library. Preserve the source-level contract, add allocator instrumentation when integrating foreign kernels and run callback timing under contention.

### 9.2 A training plan needs extra observable values

Suppose $V=\operatorname{reverse}(X)$, $P=V\odot b$, $Q=P+P$ and $L=\sum Q$. A training schedule requesting $\bar X$ and $\bar b$ needs the values of $V$ and $b$ during backward. The forward product's value is unnecessary for these first derivatives. Changing the middle expression to $Q=P\odot P$ makes the value of $P$ necessary again.

For a combined training compiler, compute requested derivative paths and save masks before operator fusion. Model each saved read as an additional use or expose the intermediate explicitly. Then lower reverse operations and gradient accumulation, place workspaces and verify the schedule. A value's physical group must remain live until the last forward, backward, transfer or export reader finishes.

For the present read-only forward compiler, `expose` is a conservative way to retain a computed intermediate in caller storage. It is not a full tape. The caller must prevent subsequent replay from overwriting a saved output before backward. Use separate activation banks for overlapping training steps, or serialize forward and backward and explicitly release the previous step's owners.

### 9.3 Add destructive updates only with explicit effects

A pure data graph does not order `read(old_state)` against a destructive replacement of its storage. Introduce a versioned state chain. A read-after-write edge orders a consumer after the producer of the version it reads. A write-after-read edge places a destructive update after the final old-state reader. A write-after-write edge orders updates of one physical state.

For $h_{t+1}=A h_t+B u_t$, replacing each component of $h_t$ as soon as its new value is calculated can destroy inputs needed by later rows. A two-buffer state swap is the safe default. A diagonal state update may allow in-place execution with a kernel-specific proof. No such mutation is allowed by the supplied public binding contract.

### 9.4 Prepared execution for Relay

Build a complete runner on a control thread. Keep the workspace, persistent parameters and stream state alive in a generation-managed owner. A host that changes input or output pointers every callback should use stable staging arrays, prebound buffer banks or a separate bounded address-patching API. The current binder checks a full port table and is intended for setup. Staging introduces copies, which must be included in timing measurements.

Publish a ready generation at a block boundary, read it once for the invocation and acknowledge that generation after the last sample. Reclaim old owners only after every participating stream has acknowledged completion. A second active callback cannot safely share an output or writable workspace. An asynchronous device requires a real completion fence before reuse.

For $F$ frames at sample rate $f_s$, the full callback deadline is $F/f_s$. At 48 kHz and 64 frames this is about 1.333 ms for the **whole** host graph. Reserve a smaller model budget. Warm every planned shape, touch memory pages, test variable block lengths and measure worst observed time, deadline misses, locks and allocations. Splitting an input into smaller preplanned chunks is correct only when the model and state transitions preserve chunk equivalence.

## 10. Validation record

**All 13 tests passed in Debug, ReleaseSafe and ReleaseFast with Zig 0.15.2 on Linux x86-64.** The source includes each fixture and the benchmark. The randomized comparison uses a deterministic seed. Agreement is evidence for these cases, not a proof of all possible graphs.

| Test | What it establishes |
|---:|---|
| 1 | Stable order for forward references, duplicated edge counts and an unused input |
| 2 | Missing outputs, invalid IDs, dead cycles, incompatible matrices and size overflow are rejected |
| 3 | Four fusion/SIMD policy combinations match an independent FP64 linear-layer calculation at ten widths |
| 4 | Two exposed intermediate arrays survive and overlapping outputs are rejected |
| 5 | Wrong capacity, missing port, overlapping slices and wrong size fail before any write |
| 6 | Row, column and scalar broadcasts work through a fused multiply-add and full reduction |
| 7 | Two live consumers block fusion, while a dead consumer does not |
| 8 | Recompilation detects an altered instruction and changed SIMD policy |
| 9 | Zero inner dimension preserves bias. An empty elementwise result sums to zero |
| 10 | Three temporaries fit two ranges through 4,096 poison-and-replay iterations on fixed backing memory |
| 11 | Two runners bound to separate outputs preserve an exposed pre-activation |
| 12 | 128 generated branched graphs match the unfused scalar result for two outputs each |
| 13 | A rounding-sensitive multiply-add and nonfinite ReLU values match the declared semantics |

The width sweep uses $1,7,8,9,15,16,17,31,32,33$. The FP64 calculation uses small dyadic inputs so exact equality is appropriate for these fixtures. Randomized pointwise tests compare the optimized and scalar variants of the same graph implementation. For general matrix sizes and model data, compare to an independent implementation using an absolute-plus-relative criterion

$$
|y-\widehat y|\le \epsilon_{\mathrm{abs}}+\epsilon_{\mathrm{rel}}\max(|y|,|\widehat y|).
$$

For strict reproducibility also compare bit patterns, especially signed zero and NaN behavior. Exact numeric equality in these tests does not distinguish both signs of zero. Add differential tests against an external BLAS backend before adopting one.

## 11. Measured microbenchmark

### 11.1 Setup

The included `main` evaluated $[64,32]\times[32,64]$, a length-64 row bias and ReLU on an x86-64 Linux host reporting Intel Xeon Platinum 8573C. It used Zig 0.15.2 ReleaseFast. Each variant warmed up for 32 calls. The benchmark collected 31 batches of 64 replays each, divided each batch duration by 64 and reported the median, minimum and maximum **batch averages**. Inputs and weights were fixed, outputs were checked against the scalar unfused result and the timed loop included an optimization barrier.

One observed run produced the following values. Times exclude compilation, binding, staging, the initial warm-up and output validation. They include loop overhead. Execution occurred in a shared environment without CPU isolation.

| Explicit vector path | Fusion | Calls | Workspace | Median µs | Min µs | Max µs |
|---|---|---:|---:|---:|---:|---:|
| Off | Off | 3 | 32 KiB | 81.472 | 72.814 | 114.118 |
| Off | On | 1 | 0 | 75.659 | 67.062 | 101.043 |
| On | Off | 3 | 32 KiB | 13.197 | 11.491 | 19.442 |
| On | On | 1 | 0 | 12.184 | 9.568 | 25.004 |

For this fixture, enabling fusion on the explicit vector path reduced the observed median by approximately $100(1-12.184/13.197)=7.68\%$. The largest batch average increased from 19.442 to 25.004 µs. This is too little evidence to claim an improvement in worst-case latency. The explicit vector path accounted for most of the median improvement in this particular comparison. The scalar-source variant may still receive compiler optimizations.

Counting just matrix multiply operations, the fused vector median corresponds to $2(64)(32)(64)/(12.184\times10^{-6})\approx21.52$ GFLOP/s. This is a workload-specific effective rate including epilogue time in the denominator. No BLAS comparison, CPU affinity control, cache-miss counter or hardware-level SIMD inspection was performed. Do not extrapolate the rate to a different CPU or workload.

### 11.2 Memory accounting

On the tested target, `@sizeOf(Plan)` was 2,728 bytes, `@sizeOf(Runner)` was 4,616 bytes and `@sizeOf(Call)` was 144 bytes. The runner includes capacity for all 32 call records. Do not add those records twice. The example also owns a 64 × 32 input, 32 × 64 weights, 64 bias elements and 64 × 64 output, totaling 33,024 bytes. A fused workspace peak of zero concerns **internal materialized temporaries only**.

The benchmark reserves a maximum-sized backing array for all four variants so it can run them in the same program. A deployment allocating exactly the chosen plan's required workspace could omit that array for this fused graph. The unused benchmark capacity is not a measured process-memory saving.

## 12. Complete standalone native Zig source

| Extracted lines | Code |
|---|---|
| 1–106 | Checked lifetime requirements and deterministic placement |
| 107–178 | Shapes, graph builder, operation and kernel types |
| 179–324 | Compiler, reachability, fusion, lowering, placement and verification |
| 325–410 | Port ranges, broadcast descriptors, scalar and SIMD kernels |
| 411–464 | Workspace binding and prepared runner |
| 465–788 | Fixtures and 13 tests |
| 789–826 | Optional benchmark entry point |

```zig
const std = @import("std");
const T = std.testing;
fn signed(x: usize) !isize {
    return std.math.cast(isize, x) orelse error.Overflow;
}
const groups = 32;
const pad = 16; // elements, 64 bytes
fn addSize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b);
}
fn aligned(n: usize) !usize {
    return (try addSize(n, pad - 1)) & ~@as(usize, pad - 1);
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
            if (lo % pad != 0) return error.Alignment;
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
pub const Id = u8;
const limit = groups;
pub const Shape = struct {
    rows: usize,
    cols: usize,
    pub fn len(s: Shape) !usize {
        const n = try std.math.mul(usize, s.rows, s.cols);
        _ = try std.math.mul(usize, n, 4);
        return n;
    }
    fn axis(x: usize, y: usize) !usize {
        if (x == 1) return y;
        if (y == 1 or x == y) return x;
        return error.ShapeMismatch;
    }
    fn join(a: Shape, b: Shape) !Shape {
        return sh(try axis(a.rows, b.rows), try axis(a.cols, b.cols));
    }
};
pub fn sh(r: usize, c: usize) Shape {
    return .{ .rows = r, .cols = c };
}
pub const Op = enum { input, add, mul, mm, relu, sum };
pub const Node = struct {
    op: Op,
    a: Id = 0,
    b: Id = 0,
    shape: Shape = sh(0, 0), // input only
    fn arity(n: Node) usize {
        return switch (n.op) {
            .input => 0,
            .relu, .sum => 1,
            else => 2,
        };
    }
    fn arg(n: Node, i: usize) Id {
        return if (i == 0) n.a else n.b;
    }
};
pub const Graph = struct {
    n: usize = 0,
    nodes: [limit]Node = @splat(.{ .op = .input }),
    outputs: [limit]bool = @splat(false),
    pub fn push(g: *Graph, node: Node) !Id {
        if (g.n >= limit) return error.GraphFull;
        const i: Id = @intCast(g.n);
        g.nodes[i] = node;
        g.n += 1;
        return i;
    }
    pub fn input(g: *Graph, r: usize, c: usize) !Id {
        return g.push(.{ .op = .input, .shape = sh(r, c) });
    }
    pub fn emit(g: *Graph, op: Op, a: Id, b: Id) !Id {
        if (op == .input) return error.UseInput;
        return g.push(.{ .op = op, .a = a, .b = b });
    }
    pub fn expose(g: *Graph, id: Id) !void {
        if (id >= g.n or id >= limit) return error.BadId;
        g.outputs[id] = true;
    }
};
pub const Policy = struct { fusion: bool = true, simd: bool = true };
pub const Kernel = enum { add, mul, relu, sum, mm, mul_add, mm_bias, mm_bias_relu };
const Step = struct {
    op: Kernel = .add,
    dst: Id = 0,
    args: [3]Id = @splat(0),
    argc: usize = 0,
    vector: bool = false,
};
const Decision = enum { dead, input, standalone, exported, fanout, folded, combined };
pub const Plan = struct {
    policy: Policy,
    n: usize,
    shapes: [limit]Shape = @splat(sh(0, 0)),
    live: [limit]bool = @splat(false),
    outputs: [limit]bool = @splat(false),
    order: [limit]Id = @splat(0),
    uses: [limit]usize = @splat(0),
    decision: [limit]Decision = @splat(.dead),
    steps: [limit]Step = @splat(.{}),
    count: usize = 0,
    group: [limit]?usize = @splat(null),
    placement: Placement = .{},
    pub fn compile(g: *const Graph, policy: Policy) !Plan {
        if (g.n > limit) return error.GraphFull;
        var p = Plan{ .policy = policy, .n = g.n };
        var pending: [limit]usize = @splat(0);
        var done: [limit]bool = @splat(false);
        var roots: usize = 0;
        for (g.nodes[0..g.n], 0..) |node, i| {
            pending[i] = node.arity();
            for (0..node.arity()) |j| if (node.arg(j) >= g.n) return error.BadId;
            if (g.outputs[i]) {
                roots += 1;
                p.outputs[i] = true;
                p.live[i] = true;
            }
        }
        if (roots == 0) return error.NoOutput;
        // Kahn's algorithm with a lowest-ID ready tie break.
        for (0..g.n) |k| {
            const id: Id = for (0..g.n) |i| {
                if (!done[i] and pending[i] == 0) break @intCast(i);
            } else return error.Cycle;
            done[id] = true;
            p.order[k] = id;
            const n = g.nodes[id];
            const a = if (n.arity() > 0) p.shapes[n.a] else sh(0, 0);
            const b = if (n.arity() > 1) p.shapes[n.b] else sh(0, 0);
            p.shapes[id] = switch (n.op) {
                .input => n.shape,
                .relu => a,
                .sum => sh(1, 1),
                .add, .mul => try a.join(b),
                .mm => if (a.cols == b.rows) sh(a.rows, b.cols) else return error.ShapeMismatch,
            };
            _ = try p.shapes[id].len();
            for (g.nodes[0..g.n], 0..) |consumer, i| for (0..consumer.arity()) |j| {
                if (consumer.arg(j) == id) pending[i] -= 1;
            };
        }
        var k = g.n;
        while (k != 0) {
            k -= 1;
            const i = p.order[k];
            if (!p.live[i]) continue;
            const n = g.nodes[i];
            for (0..n.arity()) |j| {
                const a = n.arg(j);
                p.live[a] = true;
                p.uses[a] += 1;
            }
        }
        // Match from sinks toward producers. Emit at the sink's original position.
        var chosen: [limit]?Step = @splat(null);
        k = g.n;
        while (k != 0) {
            k -= 1;
            const i = p.order[k];
            if (!p.live[i] or p.decision[i] == .folded) continue;
            const n = g.nodes[i];
            if (n.op == .input) {
                p.decision[i] = .input;
                continue;
            }
            p.decision[i] = if (p.outputs[i]) .exported else if (p.uses[i] > 1) .fanout else .standalone;
            var step = Step{ .op = switch (n.op) {
                .input => unreachable,
                .add => .add,
                .mul => .mul,
                .mm => .mm,
                .sum => .sum,
                .relu => .relu,
            }, .dst = i, .argc = n.arity() };
            for (0..n.arity()) |j| step.args[j] = n.arg(j);
            if (policy.fusion) {
                const tail = n.op == .relu;
                const add_id = if (tail) n.a else i;
                const add_node = g.nodes[add_id];
                if (add_node.op == .add and (!tail or p.canFold(add_id))) {
                    // Keep original operand order even for addition.
                    const first = add_node.a;
                    const producer = g.nodes[first];
                    const bias = p.shapes[add_node.b];
                    const out = p.shapes[i];
                    const linear = producer.op == .mm and bias.rows == 1 and bias.cols == out.cols;
                    const affine = producer.op == .mul and !tail;
                    if ((linear or affine) and p.canFold(first) and std.meta.eql(p.shapes[first], out)) {
                        step.op = if (affine) .mul_add else if (tail) .mm_bias_relu else .mm_bias;
                        step.args = .{ producer.a, producer.b, add_node.b };
                        step.argc = 3;
                        p.decision[first] = .folded;
                        if (tail) p.decision[add_id] = .folded;
                        p.decision[i] = .combined;
                    }
                }
            }
            step.vector = policy.simd and step.op != .sum and p.shapes[i].cols >= 8;
            chosen[i] = step;
        }
        for (p.order[0..p.n]) |i| if (chosen[i]) |step| {
            p.steps[p.count] = step;
            p.count += 1;
        };
        var rs: [limit]Req = undefined;
        var total: usize = 0;
        var ready: [limit]bool = @splat(false);
        for (0..p.n) |i| ready[i] = p.decision[i] == .input;
        for (p.steps[0..p.count], 0..) |step, j| {
            const time: u32 = @intCast(j);
            for (step.args[0..step.argc]) |a| {
                if (!ready[a]) return error.MissingProducer;
                if (p.group[a]) |m| try rs[m].through(time);
            }
            const id = step.dst;
            if (!p.outputs[id]) {
                p.group[id] = total;
                rs[total] = .{ .count = try p.shapes[id].len(), .birth = time, .end = time + 1 };
                total += 1;
            }
            ready[id] = true;
        }
        for (0..p.n) |i| if (p.outputs[i] and !ready[i]) return error.MissingProducer;
        p.placement = try Placement.build(rs[0..total]);
        return p;
    }
    fn canFold(p: *const Plan, i: Id) bool {
        return p.uses[i] == 1 and !p.outputs[i];
    }
    // Optional setup audit for a trusted, well-typed in-memory plan.
    pub fn verify(p: *const Plan, g: *const Graph, policy: Policy) !void {
        const fresh = try compile(g, policy);
        if (!std.meta.eql(p.*, fresh)) return error.PlanMismatch;
    }
};

pub const Ports = struct {
    inputs: [limit]?[]const f32 = @splat(null),
    outputs: [limit]?[]f32 = @splat(null),
};
fn intersects(a: []const f32, b: []const f32) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len * 4 else x - y < b.len * 4;
}
const Read = struct {
    data: []const f32 = &.{},
    row: usize = 0,
    col: usize = 0,
    fn at(r: Read, i: usize, j: usize) f32 {
        return r.data[i * r.row + j * r.col];
    }
    fn lane(r: Read, i: usize, j: usize) V {
        const b = i * r.row + j * r.col;
        if (r.col == 0) return @splat(r.data[b]);
        return r.data[b..][0..8].*;
    }
};
const V = @Vector(8, f32);
const Call = struct {
    fnptr: *const fn (*const Call) void,
    a: Read,
    b: Read,
    c: Read,
    out: []f32,
    shape: Shape,
    inner: usize,
};
fn relu(comptime F: type, x: F) F {
    if (F == f32) return if (x > 0) x else 0;
    const zero: V = @splat(0);
    return @select(f32, x > zero, x, zero);
}
fn eval(comptime op: Kernel, comptime F: type, call: *const Call, i: usize, j: usize) F {
    const get = if (F == f32) Read.at else Read.lane;
    const a = call.a;
    const b = call.b;
    const c = call.c;
    switch (op) {
        .add => return get(a, i, j) + get(b, i, j),
        .mul => return get(a, i, j) * get(b, i, j),
        .relu => return relu(F, get(a, i, j)),
        .mul_add => return get(a, i, j) * get(b, i, j) + get(c, i, j),
        .mm, .mm_bias, .mm_bias_relu => {
            var acc: F = if (F == f32) 0 else @splat(0);
            for (0..call.inner) |k| {
                const x: F = if (F == f32) a.at(i, k) else @splat(a.at(i, k));
                acc += x * get(b, k, j);
            }
            if (op != .mm) acc += get(c, i, j);
            return if (op == .mm_bias_relu) relu(F, acc) else acc;
        },
        .sum => unreachable,
    }
}
fn kernel(comptime op: Kernel, comptime vector: bool) *const fn (*const Call) void {
    return struct {
        fn invoke(c: *const Call) void {
            if (op == .sum) {
                var sum: f32 = 0;
                for (c.a.data) |v| sum += v;
                c.out[0] = sum;
                return;
            }
            if (c.out.len == 0) return;
            for (0..c.shape.rows) |i| {
                var j: usize = 0;
                const row = i * c.shape.cols;
                if (vector) while (c.shape.cols - j >= 8) : (j += 8) {
                    c.out[row + j ..][0..8].* = eval(op, V, c, i, j);
                };
                while (j < c.shape.cols) : (j += 1) c.out[row + j] = eval(op, f32, c, i, j);
            }
        }
    }.invoke;
}
fn select(op: Kernel, vector: bool) *const fn (*const Call) void {
    return switch (op) {
        inline else => |tag| if (vector) kernel(tag, true) else kernel(tag, false),
    };
}
pub const Runner = struct {
    count: usize = 0,
    calls: [limit]Call = undefined,
    pub fn bind(p: *const Plan, ports: *const Ports, workspace: []align(64) f32) !Runner {
        if (workspace.len < p.placement.peak) return error.WorkspaceTooSmall;
        const work = workspace[0..p.placement.peak];
        var data: [limit][]const f32 = @splat(&.{});
        var dst: [limit]?[]f32 = @splat(null);
        for (0..limit) |i| {
            const input = p.decision[i] == .input;
            const output = p.outputs[i] and !input;
            if (input != (ports.inputs[i] != null) or output != (ports.outputs[i] != null)) return error.PortMismatch;
            if (!p.live[i]) continue;
            const n = try p.shapes[i].len();
            if (ports.inputs[i]) |s| {
                if (s.len != n) return error.WrongSize;
                if (intersects(s, work)) return error.Aliased;
                data[i] = s;
            }
            if (ports.outputs[i]) |s| {
                if (s.len != n) return error.WrongSize;
                if (intersects(s, work)) return error.Aliased;
                for (ports.inputs) |opt| if (opt) |x| {
                    if (intersects(s, x)) return error.Aliased;
                };
                for (ports.outputs[0..i]) |opt| if (opt) |x| {
                    if (intersects(s, x)) return error.Aliased;
                };
                dst[i] = s;
                data[i] = s;
            }
            if (p.group[i]) |m| {
                const s = work[p.placement.offset[m]..][0..n];
                dst[i] = s;
                data[i] = s;
            }
        }
        var r = Runner{};
        for (p.steps[0..p.count], 0..) |s, i| {
            var ins = [_]Read{ .{}, .{}, .{} };
            for (s.args[0..s.argc], 0..) |id, q| {
                const shape = p.shapes[id];
                ins[q] = .{ .data = data[id], .row = if (shape.rows == 1) 0 else shape.cols, .col = if (shape.cols == 1) 0 else 1 };
            }
            r.calls[i] = .{ .fnptr = select(s.op, s.vector), .a = ins[0], .b = ins[1], .c = ins[2], .out = dst[s.dst].?, .shape = p.shapes[s.dst], .inner = p.shapes[s.args[0]].cols };
        }
        r.count = p.count;
        return r;
    }
    pub fn run(r: *const Runner) void {
        for (r.calls[0..r.count]) |*call| call.fnptr(call);
    }
};

fn makeLinear(m: usize, k: usize, n: usize) !Graph {
    var g = Graph{};
    const x = try g.input(m, k);
    const w = try g.input(k, n);
    const b = try g.input(1, n);
    const y = try g.emit(.mm, x, w);
    const z = try g.emit(.add, y, b);
    const o = try g.emit(.relu, z, 0);
    try g.expose(o);
    return g;
}
test "out of order nodes, duplicated edge and dead input" {
    var g = Graph{};
    _ = try g.emit(.add, 2, 2);
    _ = try g.input(1, 3);
    _ = try g.emit(.mul, 1, 1);
    _ = try g.input(8, 8);
    try g.expose(0);
    const p = try Plan.compile(&g, .{});
    try T.expectEqualSlices(Id, &.{ 1, 2, 0, 3 }, p.order[0..4]);
    try T.expect(p.uses[2] == 2 and p.count == 2 and !p.live[3]);
    var work: [3]f32 align(64) = undefined;
    var out: [3]f32 = undefined;
    var io = Ports{};
    io.inputs[1] = &.{ 1, 2, 3 };
    io.outputs[0] = &out;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expectEqualSlices(f32, &.{ 2, 8, 18 }, &out);
}
test "reject malformed graphs including dead cycles" {
    var g = Graph{};
    _ = try g.input(2, 3);
    try T.expectError(error.NoOutput, Plan.compile(&g, .{}));
    try g.expose(0);
    _ = try g.emit(.relu, 2, 0);
    try T.expectError(error.BadId, Plan.compile(&g, .{}));
    _ = try g.emit(.relu, 1, 0);
    try T.expectError(error.Cycle, Plan.compile(&g, .{}));
    g.nodes[1] = .{ .op = .mm, .a = 0, .b = 0 };
    try T.expectError(error.ShapeMismatch, Plan.compile(&g, .{}));
    g.nodes[1] = .{ .op = .input, .shape = sh(std.math.maxInt(usize), 2) };
    try T.expectError(error.Overflow, Plan.compile(&g, .{}));
}
test "four execution policies against f64 linear bias relu" {
    for ([_]usize{ 1, 7, 8, 9, 15, 16, 17, 31, 32, 33 }) |n| {
        const g = try makeLinear(3, 5, n);
        var x: [15]f32 = undefined;
        var w: [165]f32 = undefined;
        var b: [33]f32 = undefined;
        for (&x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 7)) - 3) / 4;
        for (&w, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 11)) - 5) / 8;
        for (&b, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 5)) - 2) / 2;
        var ref: [99]f32 = undefined;
        for (0..3) |i| for (0..n) |j| {
            var a: f64 = b[j];
            for (0..5) |k| a += @as(f64, x[5 * i + k]) * w[k * n + j];
            ref[i * n + j] = @floatCast(@max(a, 0));
        };
        for ([_]bool{ true, false }) |fusion| for ([_]bool{ true, false }) |simd| {
            const p = try Plan.compile(&g, .{ .fusion = fusion, .simd = simd });
            try T.expect(p.count == if (fusion) @as(usize, 1) else 3);
            try T.expect(p.steps[0].vector == (simd and n >= 8));
            if (fusion) try T.expect(p.placement.peak == 0);
            var out: [100]f32 = @splat(-999);
            var work: [224]f32 align(64) = @splat(std.math.nan(f32));
            var io = Ports{};
            io.inputs[0] = &x;
            io.inputs[1] = w[0 .. 5 * n];
            io.inputs[2] = b[0..n];
            io.outputs[5] = out[0 .. 3 * n];
            const r = try Runner.bind(&p, &io, &work);
            r.run();
            try T.expectEqualSlices(f32, ref[0 .. 3 * n], out[0 .. 3 * n]);
            try T.expect(out[3 * n] == -999);
        };
    }
}
test "exposed matrix and exposed bias sum block erasure" {
    var g = try makeLinear(1, 2, 2);
    try g.expose(3);
    try g.expose(4);
    const p = try Plan.compile(&g, .{});
    try T.expect(p.count == 3 and p.placement.peak == 0);
    var work: [1]f32 align(64) = undefined;
    var a: [2]f32 = undefined;
    var b: [2]f32 = undefined;
    var c: [2]f32 = undefined;
    var io = Ports{};
    io.inputs[0] = &.{ 1, 2 };
    io.inputs[1] = &.{ 2, -1, 3, -2 };
    io.inputs[2] = &.{ 1, 1 };
    io.outputs[3] = &a;
    io.outputs[4] = &b;
    io.outputs[5] = &c;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expectEqualSlices(f32, &.{ 8, -5 }, &a);
    try T.expectEqualSlices(f32, &.{ 9, -4 }, &b);
    try T.expectEqualSlices(f32, &.{ 9, 0 }, &c);
    io.outputs[4] = &a;
    try T.expectError(error.Aliased, Runner.bind(&p, &io, &work));
}
test "input port constraints reject before any writes" {
    const g = try makeLinear(1, 2, 2);
    const p = try Plan.compile(&g, .{ .fusion = false });
    var work: [18]f32 align(64) = @splat(123);
    var overlap: [3]f32 = @splat(55);
    var io = Ports{};
    io.inputs[0] = overlap[0..2];
    io.inputs[1] = &.{ 1, 2, 3, 4 };
    io.inputs[2] = &.{ 0, 0 };
    try T.expectError(error.WorkspaceTooSmall, Runner.bind(&p, &io, work[0..17]));
    try T.expectError(error.PortMismatch, Runner.bind(&p, &io, &work));
    io.outputs[5] = overlap[1..3];
    try T.expectError(error.Aliased, Runner.bind(&p, &io, &work));
    io.outputs[5] = work[0..2];
    try T.expectError(error.Aliased, Runner.bind(&p, &io, &work));
    io.outputs[5] = overlap[0..1];
    try T.expectError(error.WrongSize, Runner.bind(&p, &io, &work));
    try T.expect(work[0] == 123 and overlap[1] == 55);
}
test "row column scalar broadcasts and live terminal reduction" {
    var g = Graph{};
    const a = try g.input(2, 1);
    const b = try g.input(1, 9);
    const c = try g.input(1, 1);
    const m = try g.emit(.mul, a, b);
    const z = try g.emit(.add, m, c);
    const sum = try g.emit(.sum, z, 0);
    try g.expose(sum);
    const p = try Plan.compile(&g, .{});
    try T.expect(p.steps[0].op == .mul_add and p.count == 2);
    var work: [18]f32 align(64) = undefined;
    var dst: [1]f32 = undefined;
    var io = Ports{};
    io.inputs[a] = &.{ 1, 2 };
    io.inputs[b] = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    io.inputs[c] = &.{1};
    io.outputs[sum] = &dst;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expect(dst[0] == 153);
}
test "shared product with two live consumers and one dead consumer" {
    var g = Graph{};
    const x = try g.input(1, 8);
    const p = try g.emit(.mul, x, x);
    const a = try g.emit(.add, p, x);
    const b = try g.emit(.relu, p, 0);
    _ = try g.emit(.sum, p, 0);
    try g.expose(a);
    try g.expose(b);
    const plan = try Plan.compile(&g, .{});
    try T.expect(plan.uses[p] == 2 and plan.count == 3 and plan.decision[p] == .fanout);
    g.outputs[b] = false;
    const smaller = try Plan.compile(&g, .{});
    try T.expect(smaller.count == 1 and smaller.steps[0].op == .mul_add);
}
test "changed policy and altered instruction detected" {
    const g = try makeLinear(2, 3, 8);
    var p = try Plan.compile(&g, .{});
    try p.verify(&g, .{});
    try T.expectError(error.PlanMismatch, p.verify(&g, .{ .simd = false }));
    p.steps[0].args[0] = 1;
    try T.expectError(error.PlanMismatch, p.verify(&g, .{}));
}
test "empty inner dimension and empty scalar reduction" {
    const g = try makeLinear(1, 0, 9);
    const p = try Plan.compile(&g, .{});
    var work: [1]f32 align(64) = undefined;
    var out: [9]f32 = undefined;
    var io = Ports{};
    io.inputs[0] = &.{};
    io.inputs[1] = &.{};
    io.inputs[2] = &.{ 1, -1, 2, -2, 3, -3, 4, -4, 5 };
    io.outputs[5] = &out;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expectEqualSlices(f32, &.{ 1, 0, 2, 0, 3, 0, 4, 0, 5 }, &out);
    var h = Graph{};
    const x = try h.input(0, 3);
    const b = try h.input(1, 3);
    const a = try h.emit(.add, x, b);
    const y = try h.emit(.sum, a, 0);
    try h.expose(y);
    const q = try Plan.compile(&h, .{});
    var io2 = Ports{};
    io2.inputs[x] = &.{};
    io2.inputs[b] = &.{ 1, 2, 3 };
    io2.outputs[y] = out[0..1];
    const r2 = try Runner.bind(&q, &io2, &work);
    r2.run();
    try T.expect(out[0] == 0);
}
test "4096 replays on exhausted fixed memory, ping pong and frozen bindings" {
    var g = Graph{};
    const x = try g.input(1, 16);
    var id = x;
    for (0..4) |_| id = try g.emit(.relu, id, 0);
    try g.expose(id);
    const p = try Plan.compile(&g, .{});
    try T.expectEqualSlices(usize, &.{ 0, 16, 0 }, p.placement.offset[0..3]);
    try T.expect(p.placement.peak == 32 and try p.placement.lowerBound() == 32);
    var backing: [128]u8 align(64) = undefined;
    var f = std.heap.FixedBufferAllocator.init(&backing);
    const mem = try f.allocator().alloc(f32, 32);
    try T.expectError(error.OutOfMemory, f.allocator().alloc(u8, 1));
    var src: [16]f32 = undefined;
    var dst: [16]f32 = undefined;
    var io = Ports{};
    io.inputs[x] = &src;
    io.outputs[id] = &dst;
    const runner = try Runner.bind(&p, &io, @alignCast(mem));
    io = .{};
    g = .{};
    for (0..4096) |j| {
        const v = @as(f32, @floatFromInt(j)) - 100;
        @memset(&src, v);
        @memset(mem, std.math.nan(f32));
        runner.run();
        for (dst) |d| try T.expect(d == @max(v, 0));
    }
    try T.expectEqual(@as(usize, 128), f.end_index);
}
test "one plan, isolated runners, unfused tail and pinned intermediate" {
    var g = try makeLinear(1, 1, 8);
    try g.expose(4);
    const p = try Plan.compile(&g, .{});
    try T.expect(p.steps[0].op == .mm_bias and p.steps[1].op == .relu);
    var work: [1]f32 align(64) = undefined;
    var x = [_]f32{2};
    var y = [_]f32{-2};
    var ao: [8]f32 = undefined;
    var bo: [8]f32 = undefined;
    var at: [8]f32 = undefined;
    var bt: [8]f32 = undefined;
    var ports = Ports{};
    ports.inputs[0] = &x;
    ports.inputs[1] = &.{ 1, 1, 1, 1, 1, 1, 1, 1 };
    ports.inputs[2] = &.{ 1, 1, 1, 1, 1, 1, 1, 1 };
    ports.outputs[4] = &at;
    ports.outputs[5] = &ao;
    const a = try Runner.bind(&p, &ports, &work);
    ports.inputs[0] = &y;
    ports.outputs[4] = &bt;
    ports.outputs[5] = &bo;
    const b = try Runner.bind(&p, &ports, &work);
    a.run();
    b.run();
    try T.expect(at[0] == 3 and bt[0] == -1 and ao[0] == 3 and bo[0] == 0);
}
test "randomized branched graphs match unfused scalar replay" {
    var rand = std.Random.DefaultPrng.init(42);
    const rng = rand.random();
    for (0..128) |_| {
        var g = Graph{};
        _ = try g.input(2, 13);
        _ = try g.input(2, 13);
        for (0..15) |_| {
            const last: Id = @intCast(g.n - 1);
            const a: Id = if (rng.boolean()) last else rng.uintLessThan(Id, last + 1);
            const b = rng.uintLessThan(Id, last + 1);
            const op = ([_]Op{ .add, .mul, .relu })[rng.uintLessThan(u8, 3)];
            _ = try g.emit(op, a, b);
        }
        try g.expose(16);
        try g.expose(10);
        const slow = try Plan.compile(&g, .{ .simd = false, .fusion = false });
        const fast = try Plan.compile(&g, .{});
        var x: [26]f32 = undefined;
        var y: [26]f32 = undefined;
        for (&x, &y) |*a, *b| {
            a.* = rng.float(f32) - 0.5;
            b.* = rng.float(f32) - 0.5;
        }
        var ref: [52]f32 = undefined;
        var dst: [52]f32 = undefined;
        var io = Ports{};
        if (slow.live[0]) io.inputs[0] = &x;
        if (slow.live[1]) io.inputs[1] = &y;
        io.outputs[10] = ref[0..26];
        io.outputs[16] = ref[26..];
        var work: [512]f32 align(64) = undefined;
        const r = try Runner.bind(&slow, &io, &work);
        r.run();
        io.outputs[10] = dst[0..26];
        io.outputs[16] = dst[26..];
        const q = try Runner.bind(&fast, &io, &work);
        @memset(&work, std.math.nan(f32));
        q.run();
        try T.expectEqualSlices(f32, &ref, &dst);
    }
}
test "strict separate rounding and ReLU exceptional values" {
    var g = Graph{};
    const x = try g.input(1, 9);
    const y = try g.input(1, 1);
    const z = try g.input(1, 1);
    const a = try g.emit(.mul, x, y);
    const b = try g.emit(.add, a, z);
    const c = try g.emit(.relu, b, 0);
    try g.expose(b);
    try g.expose(c);
    var work: [16]f32 align(64) = undefined;
    const eps = 0x1p-13;
    var io = Ports{};
    io.inputs[x] = &.{ 1 + eps, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 0, 1, 2, 3, 1 + eps };
    io.inputs[y] = &.{1 - eps};
    io.inputs[z] = &.{-1};
    var raw: [9]f32 = undefined;
    var out: [9]f32 = undefined;
    io.outputs[b] = &raw;
    io.outputs[c] = &out;
    for ([_]bool{ true, false }) |on| {
        const p = try Plan.compile(&g, .{ .fusion = on, .simd = on });
        const r = try Runner.bind(&p, &io, &work);
        r.run();
        try T.expect(raw[0] == 0 and raw[8] == 0 and std.math.isNan(raw[1]));
        try T.expect(out[1] == 0 and std.math.isPositiveInf(out[2]) and out[3] == 0);
    }
}

// Optional host-side microbenchmark. Timer and reporting stay outside Runner.run.
pub fn main() !void {
    const g = try makeLinear(64, 32, 64);
    var x: [64 * 32]f32 = undefined;
    var w: [32 * 64]f32 = undefined;
    var bias: [64]f32 = undefined;
    var out: [64 * 64]f32 = undefined;
    var work: [8192]f32 align(64) = undefined;
    var rand = std.Random.DefaultPrng.init(313);
    const rng = rand.random();
    for (&x) |*v| v.* = rng.float(f32) - 0.5;
    for (&w) |*v| v.* = rng.float(f32) - 0.5;
    for (&bias) |*v| v.* = rng.float(f32) - 0.5;
    var io = Ports{};
    io.inputs[0] = &x;
    io.inputs[1] = &w;
    io.inputs[2] = &bias;
    io.outputs[5] = &out;
    std.debug.print("Plan={} Runner={} Call={} bytes\n", .{ @sizeOf(Plan), @sizeOf(Runner), @sizeOf(Call) });
    var reference: [4096]f32 = undefined;
    for ([_]bool{ false, true }) |vector| for ([_]bool{ false, true }) |fusion| {
        const p = try Plan.compile(&g, .{ .fusion = fusion, .simd = vector });
        const runner = try Runner.bind(&p, &io, &work);
        for (0..32) |_| runner.run();
        if (!vector and !fusion) reference = out else if (!std.mem.eql(f32, &out, &reference)) return error.Parity;
        var samples: [31]u64 = undefined;
        var timer = try std.time.Timer.start();
        for (&samples) |*sample| {
            timer.reset();
            for (0..64) |_| {
                runner.run();
                std.mem.doNotOptimizeAway(&out);
            }
            sample.* = timer.read() / 64;
        }
        std.mem.sort(u64, &samples, {}, std.sort.asc(u64));
        std.debug.print("simd={} fusion={} calls={} workspace_B={} median_ns={} min_ns={} max_ns={}\n", .{ vector, fusion, p.count, p.placement.peak * 4, samples[15], samples[0], samples[30] });
    };
}
```

## 13. Migration into the larger engine

### 13.1 Keep the execution contract explicit

The existing tensor framework can support three stages without duplicating operator semantics. Eager code records logical values and optional derivatives. The compiler lowers an approved region using the registry's mathematical contracts. A runner executes prepared physical calls. Each stage should have an independent acceptance test.

| Integration | Required decision | Acceptance gate |
|---|---|---|
| Logical gradients | Which values must survive forward? | Shared producers, frozen weights and selected intermediates match the eager tape |
| Arbitrary layouts | Which stride classes can a kernel read directly? | Reversed, transposed and offset fixtures match a dense copy |
| Workspace tickets | When is the active prefix reusable? | A delayed reader blocks retirement even after the CPU loop returns |
| Plan cache | Which changes invalidate code or placement? | Mutating shape, dtype, alias class, policy or CPU requirements invalidates the affected entry |
| Parallel execution | Which reads, writes and partial reductions can coexist? | Random legal schedules agree with serial output under the chosen numerical policy |
| Stateful audio | Who owns the next state and when is it visible? | Independent streams, reset behavior and partitioned processing match reference results |

### 13.2 Cache identity and plan reports

A portable graph record should contain stable operation IDs, schema versions, normalized shapes, ordered operands, typed constants, target set, numerical settings and declared side effects. A device plan adds placement, kernel family, ISA, alignment requirements and compiler version. The bound runner remains process-local. Recreate it from validated live resources. Raw Zig struct bytes can contain padding, implementation-specific representation or undefined inactive array elements and should not serve as a serialization format.

For an explainable plan report, emit one row per logical ID with its inferred shape, live operand uses, export flag, decision, implementing instruction, kernel tag and storage group. Emit a second table for workspace birth, exclusive end, size and offset. The prototype already retains most of these fields. It does not record every rejected pattern or its reason. Add a rejection enum during matching before expanding the fusion grammar.

### 13.3 Parallel scheduling without invalidating the memory plan

The current integer interval proof assumes each call returns before its successor begins. A parallel schedule can execute two temporaries at overlapping wall-clock times even if a linearized listing places one after the other. To reuse the same bytes, require a proven ordering from every final reader of the old group to the first destructive writer of the new group. Either allocate separate space or add an explicit ordering edge. Recompute the schedule after adding that edge and reject cycles.

Keep parallel reductions separate from simple pointwise work. Partition disjoint output tiles when possible. For overlapping contributions, give each worker private partials and use an explicit merge tree. Include per-worker scratch and in-flight transfers in the workspace budget. A latency-sensitive runner should avoid waiting on shared worker pools whose completion time it cannot bound.

### 13.4 The next three implementation milestones

1. **Tiled CPU kernels.** Pack long-lived weights, add register blocking, tune vector widths per architecture and compare scalar, current vector and BLAS candidates on identical shapes. Preserve the strict reference path.
2. **Automatic tape lowering.** Generate the combined forward and backward schedule for a small trainable linear layer. Preserve requested gradients and saved operand versions. Validate the complete parameter update against the earlier tape.
3. **Prepared audio runner.** Introduce per-stream immutable bindings, stable I/O banks, state ownership and measured deadline tests. Publish plan generations outside the callback and retire the previous owners only after acknowledged completion.

The central invariant is that the schedule, storage proof and bound addresses must describe the same operations for the entire invocation. If a transformation changes an operand's last reader, regenerate the lifetime plan. If the host changes an address, rebind it. If an asynchronous consumer can outlive the invocation, extend ownership through its actual completion.
