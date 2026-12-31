# Inside a native Zig tensor runtime

**Engineering guide 01 · Storage, strided views, operator dispatch and memory ownership**  
Zig 0.15.2 · CPU reference implementation · Linux x86-64 validation · December 2026

A tensor answers two different questions. **Which values do I mean?** The layout maps logical coordinates to storage. **Who keeps those values alive?** The ownership protocol controls the allocation. Keeping these questions separate lets a transposed matrix, a broadcast bias, a reversed audio window and a tensor-train core share the same machinery.

Start with a deliberately awkward case. Reverse the columns of a matrix, multiply each row by a learned vector, then differentiate the sum. The whole forward pass needs only one new data buffer. Backward must reverse the order of one gradient and sum the other across rows. A runtime that gets this example right has solved several problems that a fast contiguous matrix benchmark never exercises.

## Reading and running the guide

1. **Sections 1–4** derive the index map, legal views, broadcasting and gradients.
2. **Sections 5–8** specify ownership, allocation, dispatch and execution costs.
3. **Section 9** contains the complete source, including tests. Extract that single block to reproduce the prototype.
4. **Sections 10–14** apply the same design to Clifford layers, tensor trains, latent refinement, state-space memory and optical backends.
5. **Sections 15–16** define the integration gates and research record.

Save this document under its supplied name. From the same directory, run the following with Zig 0.15.2 on PATH. The awk command extracts only the Zig source.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' ZML_Tensor_Runtime.md > runtime.zig
zig fmt --check runtime.zig
zig test runtime.zig
zig test runtime.zig -O ReleaseSafe
```

There are no package dependencies, downloads, Python bindings or build scripts in the implementation. The test runner is the entry point. In a Zig application, import the extracted module with `@import("runtime.zig")`. Use `Tensor.from`, defer each owner's `deinit`, then call `run` with `@intFromEnum(Op.mul)` or `runInto` with a preallocated destination.

| Capability | Delivered behavior | Boundary |
|---|---|---|
| Layout | Rank 0–8, signed element strides, offsets, swaps, stepped slices, dense reshape, expand | No arbitrary public writable striding |
| Numeric storage | CPU `f32`, ordinary slice alignment | No assumed SIMD alignment or mixed precision |
| Execution | Binary add and multiply, shared inference, scalar reference, reusable destination | No graph compiler, device queue or parallel scheduler |
| Differentiation | One-operation vector-Jacobian products, physical scatter, saved versions | Caller supplies matching forward operands. No automatic tape traversal |
| Memory | Explicit allocators, retained views, unique mutation, arena and bounded-buffer tests | Single thread, manual ownership, no general cache implementation |
| Research | Five small mathematical reference functions with tests | Independent examples, outside the two-entry registry |

## 1. Map coordinates to storage

### 1.1 Logical domain

For rank $r$, dimensions $d_k\ge0$, signed element strides $s_k$ and element origin $o$, define

$$
D=\prod_{k=0}^{r-1}\{0,\ldots,d_k-1\},\qquad
N=\prod_{k=0}^{r-1} d_k,\qquad
p(i)=o+\sum_{k=0}^{r-1} i_k s_k.
$$

A scalar has rank zero and one element by the empty product convention. A shape with any zero extent contains no elements. Both details affect execution. A scalar kernel must run once. An empty kernel must never evaluate a coordinate, even if its pointer has a nonzero numerical address.

For element width $w$, the byte address is $B+w p(i)$. The allocation owns the base $B$. A view changes only $o,d,s$. Freeing an interior address would lose the original allocation identity.

For row-major storage, $s_k=\prod_{j=k+1}^{r-1}d_j$. A dense shape $[2,3,4]$ has strides $[12,4,1]$. The location of $[1,2,3]$ is $12+8+3=23$, or byte offset 92 for `f32`. The last byte used is 95.

### 1.2 A proof of bounds that also handles negative strides

Each term $i_ks_k$ reaches its extremes at the endpoints of its independent interval. For a nonempty layout compute

$$
\delta_k=(d_k-1)s_k,\quad
p_{\min}=o+\sum_k\min(0,\delta_k),\quad
p_{\max}=o+\sum_k\max(0,\delta_k).
$$

The layout is addressable exactly when $0\le p_{\min}$ and $p_{\max}<C$, where $C$ is the allocation capacity in elements. Checking the first and last logical items fails for mixed signs. For shape $[2,3]$, strides $[3,-1]$, origin 2, those two items touch offsets 2 and 3 while the true extrema are 0 and 5.

Use checked arithmetic **before** any pointer arithmetic. Validate the element count, byte count, signed conversions, stride products and bounds sums. The implementation conservatively rejects metadata whose intermediate products overflow, even for some mathematically empty shapes. Empty layouts accept an origin in $[0,C]$ and never dereference it. Constructors are the trust boundary. Do not construct arbitrary `Tensor` records from external data.

### 1.3 Addressable does not imply writable

Consider shape $[2,2]$ with strides $[1,1]$. Logical offsets are $0,1,1,2$. The allocation is large enough. Two output writes still collide. An exact collision exists if a nonzero integer displacement $v$ satisfies

$$
\sum_k v_ks_k=0,\qquad |v_k|\le d_k-1.
$$

A useful sufficient test for injectivity sorts nontrivial axes by increasing absolute stride. Begin with covered span $S=0$. Require $|s_k|>S$ at each axis and update $S\gets S+(d_k-1)|s_k|$. The largest differing axis then dominates every possible smaller-axis displacement. This test can reject safe layouts. The prototype takes a stricter route and allows writes only to unique row-major contiguous destinations. It also rejects input/output sharing in `runInto`, even for disjoint slices of one allocation.

### 1.4 Inverting a dense logical index

For $0\le j<N$, start with $q=j$. Visit axes from the last to the first, extract $i_k=q\bmod d_k$, then replace $q$ with $\lfloor q/d_k\rfloor$. Accumulate the signed strides. This works for any valid input and is the oracle used by `pos`. Its division cost makes it a poor inner loop for large kernels. Keep it as a reference when introducing faster iterators.

## 2. View algebra

Every basic view in this prototype is an affine substitution $i=Aj+b$. Substitution into the parent gives

$$
p'(j)=o+s^Tb+(A^Ts)^Tj.
$$

The new origin is $o+s^Tb$ and the new stride vector is $A^Ts$. Chaining two views composes their maps. You never need parent pointers for indexing.

| Operation | Shape rule | Origin and stride rule |
|---|---|---|
| Swap axes $u,v$ | Swap extents | Swap strides |
| Slice axis $k$ with start $a$, length $m$, step $h$ | Replace extent by $m$ | $o'=o+as_k$, $s'_k=hs_k$ for nonempty slice |
| Reverse | Preserve extent | $o'=o+(d_k-1)s_k$, $s'_k=-s_k$ for nonempty axis |
| Insert singleton | Insert 1 | Any stride works, choose 0 |
| Broadcast singleton | Replace 1 by target | Set stride to 0 |
| Dense reshape | Preserve product | Recompute pitches, preserve origin |
| Materialize | Preserve shape | New allocation, dense pitches, origin 0 |

For a nonempty slice, check both $a$ and $a+(m-1)h$ against the **parent axis**. Checking storage bounds alone would let a slice run into the next row. Negative steps are valid. A zero step is rejected because broadcasting already expresses repeated reads.

A singleton's stride is irrelevant to contiguity. Scanning from the innermost dimension, require $s_k$ to equal the running dense pitch whenever $d_k>1$. A transpose can cover every byte exactly once and still fail this test. A reshape that would change the logical order must fail or explicitly copy. A future reshape implementation can coalesce adjacent compatible axes and split individual runs.

**Audio example.** Stereo interleaved samples $[L_0,R_0,L_1,R_1,\ldots]$ have shape $[F,2]$, strides $[2,1]$. Swapping axes produces $[2,F]$ with strides $[1,2]$. Reading a channel is now easy, but it remains interleaved in memory. A planar-only DSP kernel needs an explicit pack. Sliding windows of width $W$ and hop $H$ over $F\ge W$ mono samples have shape $[1+\lfloor(F-W)/H\rfloor,W]$ and strides $[H,1]$. For $H<W$, windows overlap. Their adjoint is overlap-add. This window view is a design example beyond the public constructors.

## 3. Broadcasting without replication

Right-align the operand dimensions. Pad missing leading axes with ones. For a pair of extents use

$$
J(a,b)=
\begin{cases}
b & a=1\\
a & b=1\ \text{or}\ a=b\\
\text{error} & \text{otherwise}.
\end{cases}
$$

Using the maximum is incorrect for $(0,1)$. The valid result is zero. Once the output shape is fixed, a missing or singleton input axis receives effective stride zero. A direct broadcast to a target also verifies that the input can reach exactly that target.

| Operand | Original shape | Padded shape | Effective strides |
|---|---|---|---|
| X | $[2,1,4]$ | $[2,1,4]$ | $[4,0,1]$ |
| Y | $[3,1]$ | $[1,3,1]$ | $[0,1,0]$ |
| Z | $[2,3,4]$ | $[2,3,4]$ | $[12,4,1]$ |

For $Z_{ijk}=X_{i0k}Y_{j0}$, the physical reads are $4i+k$ and $j$. Eleven input floats produce 24 output floats. The storage saving applies to the expanded inputs. The result still occupies 96 bytes unless a consumer fuses with the operation.

**A shape bug worth testing.** An NCHW activation $[B,C,H,W]$ plus a vector $[C]$ aligns that vector with width. If $C=W$ the bug can pass shape validation. Reshape the bias to $[1,C,1,1]$ and test both equal and unequal channel/width cases.

## 4. Backward as the transpose of an index map

Conceptually let $P$ be a sparse matrix with one 1 per logical row, selecting its physical offset. The view is $v=Px$. For upstream cotangent $g$,

$$
dL=g^T P\,dx=(P^Tg)^T dx,\qquad
(P^Tg)_q=\sum_{j:p(j)=q}g_j.
$$

Never allocate $P$. Its action is a gather and its transpose is a scatter-add. This one equation covers broadcast reduction, reversal, transposition, slicing, indexing with repetition and overlapping windows.

For $z_j=f(x_{u(j)},y_{v(j)})$, the updates are

$$
\bar x_{u(j)}\mathrel{+}=\bar z_j f_x,\qquad
\bar y_{v(j)}\mathrel{+}=\bar z_j f_y.
$$

Addition has partials $(1,1)$ and multiplication has $(y,x)$. If a logical gradient is required instead of a base-storage gradient, first reduce the padded and singleton broadcast axes, then return the input's logical shape. Choose exactly one place to apply each view's adjoint. Applying a physical scatter and then differentiating the same view again double-counts the mapping.

### Worked end-to-end trace

$$
X=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},\quad
V=\begin{bmatrix}3&2&1\\6&5&4\end{bmatrix},\quad
b=(10,20,30).
$$

$V$ has origin 2 and strides $[3,-1]$. The bias gets strides $[0,1]$.

$$
Z=V\odot b=\begin{bmatrix}30&40&30\\60&100&120\end{bmatrix},
\qquad L=\sum Z=380.
$$

For $\bar Z$ filled with ones,

$$
\bar X=\begin{bmatrix}30&20&10\\30&20&10\end{bmatrix},
\qquad \bar b=(3+6,2+5,1+4)=(9,7,5).
$$

The implementation returns two flat buffers in backing-storage order. If the same variable enters twice, as in $x\odot x$, add both contributions to its accumulator to obtain $2x\odot\bar z$. A full tape needs logical value IDs and explicit alias information. Independent variables can intentionally share bytes. Storage identity alone cannot always determine differentiation identity.

### Numerical test

For a fixed upstream vector $g$ let $F(x)=g^Tf(x)$. Check coordinate $i$ with

$$
D_i(h)=\frac{F(x+he_i)-F(x-he_i)}{2h}.
$$

For smooth functions the leading truncation error scales as $h^2$ while cancellation costs roughly $\epsilon/h$ at unit scale. Start near $h=\epsilon^{1/3}\max(1,|x_i|)$, sweep a few sizes and compare with absolute plus relative tolerance. The included bilinear tests use exactly representable values and $h=2^{-10}$, with `f64` loss accumulation and `f32` kernels. Do not reuse their tolerance blindly for nonlinear operations. At a nondifferentiable point test the declared subgradient separately.

## 5. Ownership and mutation

### 5.1 Separate the handle, allocation and allocator

`Tensor` holds a layout by value and a pointer to a stable `Storage` header. The header owns the full slice, its allocator interface, the reference count and the mutation version. The allocator interface itself borrows its backing state. That state must remain at a stable address and outlive the final release.

```mermaid
flowchart TD
    A["Base handle"] --> S["Storage header"]
    B["Reversed view"] --> S
    C["Saved operand"] --> S
    S --> P["Full data slice"]
    S --> M["Allocator interface"]
    M --> H["Longer lived allocator state"]
```

| Operation | Ownership effect | Cost |
|---|---|---|
| `zeros` or `from` | New owner, refs = 1 | Header plus data, initialized |
| `retain` | Independent owner, refs + 1 | Metadata copy |
| `slice`, `broadcast`, `permute2`, `reshape` | Validated owner, refs + 1 | No data copy |
| `copy` | New independent dense storage | One logical traversal |
| Function parameter by value | Borrow under this API convention | No automatic retain |
| `deinit` | Consume one owner, free on transition to zero | No recursive parent chain |
| `Saved.save` | Retained snapshot of identity and version | Data remains shared |

**Zig assignment does not run a copy constructor.** After `var b = a` there is still one ownership token. Use `var b = try a.retain()` when both variables will call `deinit`. For a handoff, transfer responsibility and never use the old token again. A borrowed record must never escape the owning scope. Setting a released variable to `undefined` cannot invalidate other accidental copies. Keep raw fields internal by convention in this prototype. For an ABI use an opaque handle table with generation checks and explicit retain/release. Never expose a writable storage slice as a stable public contract.

### 5.2 Trace one lifetime

| Event | References | Version | Consequence |
|---|---:|---:|---|
| Allocate X | 1 | 0 | Unique dense writes possible |
| Set an item | 1 | 1 | Version recorded after validation |
| Reverse into V | 2 | 1 | Shared writes rejected |
| Save V for a backward rule | 3 | 1 | Saved owner protects the data |
| Release X and V | 1 | 1 | Saved handle keeps storage alive |
| Verify and consume saved data | 1 | 1 | Backward may read |
| Release saved owner | 0 | — | Free data then header |

The mutation policy is intentionally conservative. A uniquely retained reversed view still fails the contiguous requirement. A saved version is a second line of defense for future sanctioned writes. Raw writes that bypass the version barrier remain invisible. The standalone `backward` function does not create or verify saved records automatically. A tape must retain and verify operands before calling it. For addition the mathematical rule needs only metadata. The generic implementation still reads the two values, so both operands must remain valid even for addition.

### 5.3 Error paths and concurrency

In `zeros`, allocate the header and immediately install `errdefer` before allocating the payload. In `from`, a failed length check releases the completed tensor. In `backward`, allocate the first gradient with rollback before requesting the second. Move all potentially failing validation before the final allocation or install rollback for that allocation too. Validation precedes writes in `runInto`, so a reported shape error does not partially change the destination.

The counter is single-threaded. Atomic increments alone cannot make a concurrent uniqueness check safe. A new reader might acquire ownership between the check and the write. For CPU parallelism, freeze owners during execution, give each worker disjoint output ranges and join before releasing. For reductions, use private partials and a defined reduction tree. For asynchronous devices, retain a submission reference until the completion event fires. A host reference reaching zero is insufficient evidence that the device has finished.

## 6. Allocator design and memory budgets

### 6.1 Match the allocation to its lifetime

| Domain | Recommended implementation | Release condition |
|---|---|---|
| Weights, optimizer moments | Persistent aligned allocator or slabs | Model unload after all readers finish |
| Eager intermediates | General allocator first, bounded cache later | Last owner and completion event |
| Tape nodes, IDs, attributes | Step arena | Backward complete and saved handles released |
| CPU kernel scratch | Fixed buffer per worker | Worker finishes the kernel |
| Recurrent state | Explicit session-owned buffers | Sequence reset or session close |
| Compiled inference | Planned workspace with offsets | Plan retirement after final use |
| Audio callback | Prepared inputs, outputs, weights and state | Control thread retires old plan |

A per-step arena has no knowledge of tensor reference counts. Resetting it while a retained view survives invalidates that view. Reference counting manages logical ownership within the allocator's lifetime. It cannot extend the lifetime of the allocator. If an output must survive, call `copy` with a longer-lived allocator before reset. If arena metadata refers to persistent buffers, walk the saved entries and release them before dropping the metadata.

The bounded arena test nests an arena over a fixed allocator. This exercises a specific workload for 100 steps. Arena capacity retention may itself require work or fail, and arbitrary arena growth over a fixed backing store can strand earlier blocks. For a strict callback budget, prepare a buffer once, check its high-water mark in setup and keep arena reset off the callback.

### 6.2 Alignment, fragmentation and caching

For required alignment $a>0$ and byte cursor $u$, the aligned cursor is

$$
u'=a\left\lceil\frac{u}{a}\right\rceil,\qquad
0\le u'-u<a.
$$

Assume the workspace base already satisfies $a$. For power-of-two alignment a checked addition of $a-1$ followed by masking implements the formula. A 64-byte-aligned base plus an offset of one float is only guaranteed four-byte alignment. Check the effective address and row pitch before selecting an aligned vector load. The listing uses ordinary `alloc(f32, n)` and promises only natural alignment.

A first reusable block cache can round each nonzero request $b$ to $c=2^{\lceil\log_2 b\rceil}$. Then $b\le c<2b$. A 4,100-byte request consumes 8,192 bytes, wasting 4,092. Add intermediate size classes for common activation sizes when measurements justify them. Track requested bytes, active block capacities, idle cached bytes, pending device bytes and reserved bytes separately.

$$
F_{\mathrm{internal}}=1-\frac{\sum b_{\mathrm{live}}}{\sum c_{\mathrm{live}}},\qquad
F_{\mathrm{external}}=1-\frac{\max b_{\mathrm{free}}}{\sum b_{\mathrm{free}}}.
$$

Use the second metric only within one compatible pool and report it as unavailable when no free block exists. Cache keys include device, memory kind, size class and alignment. Keep pending blocks out of free lists. On a miss, try an eligible larger block, then a backing allocation. Under a byte cap, evict completed idle blocks before retrying once. Record the original allocation length and alignment so the backing allocator receives exactly what it returned. Never zero only the requested prefix and then expose uninitialized padding as tensor data.

### 6.3 Planning a fixed workspace

Assign every storage group a lifetime $[b_i,e_i)$ ending **after** its last read. Merge aliases, extend lifetimes through saved values and account for asynchronous work. For byte sizes $m_i$ a lower bound is

$$
M_{\min}=\max_t\sum_{i:b_i\le t<e_i}m_i.
$$

Sort by birth time, release expired intervals, select the smallest compatible free span, align, split and coalesce. The result may exceed the lower bound because of fragmentation. Input and output buffers used in the same kernel overlap in time unless an in-place contract explicitly allows reuse.

| Group | Lifetime | Capacity | Workspace offset |
|---|---|---:|---:|
| A | $[0,3)$ | 16 MiB | 0 |
| B | $[1,5)$ | 32 MiB | 16 MiB |
| C | $[3,6)$ | 16 MiB | 0 |
| D | $[5,8)$ | 32 MiB | 16 MiB |

The peak is 48 MiB versus 96 MiB for independent reserved blocks. If backward saves A through time 5, A cannot share C's offset. Recompute the plan after deciding what to save or recompute. A persistent parameter allocation is outside this 48 MiB total.

### 6.4 Training and inference budgets

A model with $P$ FP32 parameters, FP32 gradients and two FP32 Adam moments uses $16P$ bytes before activations, temporary workspaces and allocator overhead. At $P=10^7$ this is 160 MB, approximately 152.6 MiB. For mixed precision, count master weights separately only if they actually exist. For a tiny view of a large storage, retained memory equals the backing allocation. Copying 4 KiB can release a pinned 256 MiB parent if the view held the last reference.

For a DAW block of $F$ frames at rate $f_s$, the entire callback deadline is $F/f_s$. At 48 kHz and 64 frames the deadline is about 1.333 ms for the complete graph. Reserve time for the host and other plugins. Measure maximum and high-percentile callback durations under contention, page faults, allocations, locks and underruns. The fixed-buffer test proves a narrow allocation property. It gives no timing guarantee.

## 7. An operator contract shared by eager and graph execution

The registry assigns stable integer IDs 1 and 2 to add and multiply. Both are pure binary, same-dtype, single-output operations. That shared signature is why one `Spec` is enough here. The registry checks for duplicate names and IDs and verifies entry count at compile time. Raw IDs pass through a checked lookup. Serializing enum order or function addresses would make persisted models dependent on a particular build.

```mermaid
flowchart TD
    E["Eager call"] --> R["Resolve ID and schema"]
    G["Decoded graph node"] --> R
    R --> V["Infer output and validate layouts"]
    V --> P["Build operand stride maps"]
    P --> F["Forward evaluation"]
    P --> B["Local backward rule"]
    F --> D["Fresh or reusable destination"]
    B --> S["Scatter contributions"]
```

Graph decoding in this diagram is a future consumer. The prototype executes a single call. `Plan` contains metadata and function pointers without borrowed payload pointers. A cached plan would need guards on rank, sizes, strides, offsets, dtype, device and relevant attributes. Revalidate storage capacities and alias restrictions at binding time.

| Contract field to add | Example | Why it matters |
|---|---|---|
| Domain, ID, schema version | core / 2 / 1 | Distinguish old semantics from new implementations |
| Operand schema | two tensor inputs plus optional attributes | Reject invalid arity before dispatch |
| Type rule | BF16 inputs, FP32 accumulator | Separate storage from compute precision |
| Alias rule | output aliases input 0 for a view | Extend liveness and constrain mutation |
| Effects | pure, state read, state write, random, external submission | Prevent illegal elimination or reordering |
| Saved data | input value, output, mask, shape only | Plan the backward lifetime |
| Kernel requirements | contiguous trailing axis, alignment, scratch | Select a compatible implementation |
| Numerical policy | strict or relaxed, reproducible reductions | Define parity and fusion permissions |

Keep matrix multiplication, reductions, scans and opaque device submissions in distinct signature families. A scalar evaluator cannot express their iteration domains. For a reduction, the schema must define empty-input behavior, axes, retained dimensions and accumulation precision. For a state update, make the incoming and outgoing state explicit graph values so common-subexpression elimination cannot erase a required update.

## 8. From a correctness oracle to fast kernels

The reference loop uses two mixed-radix decompositions per element and indirect scalar calls. It deliberately spends $O(Nr)$ work on indexing. The allocating path also clears the destination before overwriting it. Optimize in this order.

1. Hoist the operator switch out of the element loop and specialize the inner function at compile time.
2. Collapse adjacent axes only if **every** operand and output permits it. Ignoring singleton axes, require $s_k=d_{k+1}s_{k+1}$ for each layout. Two zero strides also satisfy this relation.
3. For general layouts, carry a coordinate counter. Increment the innermost physical position by its stride. At the end of a run, rewind by $(d_k-1)s_k$ from the last valid item and carry to the next axis. Avoid transient out-of-bounds pointers.
4. Classify inner strides. Unit/unit allows vector loads. Unit/zero allows a vector plus splat. Negative unit stride may use a reversed vector. Irregular access falls back to the oracle until a packing benchmark wins.
5. Vectorize complete runs with `@Vector` and handle tails explicitly. Avoid writing past the slice even when a cache block is larger.
6. Partition by output tiles for forward and by destination ownership for backward. Maintain a serial deterministic mode.

For FP32 addition, the ideal uncached payload is two reads and one write, 12 bytes per addition. Arithmetic intensity is about $1/12$ FLOP per byte. At a hypothetical 60 GB/s sustainable bandwidth, the bandwidth ceiling is 5 billion additions/s. Write allocation, actual cache reuse, initialization and indexing change observed traffic. Compare throughput against a locally measured streaming baseline. No benchmark result is implied here.

For packing, let $T_p$ be one-time pack cost and $T_s,T_c$ the per-use strided and contiguous costs. Pack when $K(T_s-T_c)>T_p$. A transpose consumed once may be cheaper as a view. A repeatedly used weight matrix may benefit from a version-keyed packed copy. Invalidate that copy when the source version changes.

## 9. Complete executable reference

This is the entire module. The tests at the bottom double as examples of successful calls, cleanup, failure injection and mathematical comparisons. The five research functions use fixed-size values to isolate the math. Their shapes and effects would need explicit schemas before inclusion in the dynamic runtime.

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

pub const Op = enum(u16) { add = 1, mul = 2 };
fn add(x: f32, y: f32) f32 {
    return x + y;
}
fn mul(x: f32, y: f32) f32 {
    return x * y;
}
fn dadd(_: f32, _: f32, g: f32) [2]f32 {
    return .{ g, g };
}
fn dmul(x: f32, y: f32, g: f32) [2]f32 {
    return .{ g * y, g * x };
}
const Spec = struct {
    id: Op,
    name: []const u8,
    infer: *const fn (Layout, Layout) E!Layout = Layout.join,
    eval: *const fn (f32, f32) f32,
    vjp: *const fn (f32, f32, f32) [2]f32,
    needs_values: bool,
};
const registry = [_]Spec{
    .{ .id = .add, .name = "add", .eval = add, .vjp = dadd, .needs_values = false },
    .{ .id = .mul, .name = "mul", .eval = mul, .vjp = dmul, .needs_values = true },
};
comptime {
    if (registry.len != std.meta.fields(Op).len) @compileError("missing op");
    for (registry, 0..) |x, i| {
        for (registry[0..i]) |y| {
            if (x.id == y.id or std.mem.eql(u8, x.name, y.name)) @compileError("duplicate op");
        }
    }
}
fn lookup(id: u16) E!Spec {
    for (registry) |s| if (@intFromEnum(s.id) == id) return s;
    return error.UnknownOp;
}
const Plan = struct {
    op: Spec,
    x: Layout,
    y: Layout,
    out: Layout,
    fn init(id: u16, x: Tensor, y: Tensor) !Plan {
        const op = try lookup(id);
        const out = try op.infer(x.l, y.l);
        const a = try x.l.expand(out);
        const b = try y.l.expand(out);
        try a.check(x.st.data.len);
        try b.check(y.st.data.len);
        return .{ .op = op, .x = a, .y = b, .out = out };
    }
};
fn execute(p: Plan, x: Tensor, y: Tensor, dst: []f32) void {
    for (dst, 0..) |*v, j| v.* = p.op.eval(x.st.data[p.x.pos(j)], y.st.data[p.y.pos(j)]);
}
pub fn run(a: A, id: u16, x: Tensor, y: Tensor) !Tensor {
    const p = try Plan.init(id, x, y);
    const z = try Tensor.zeros(a, p.out.d[0..p.out.rank]);
    execute(p, x, y, z.st.data);
    return z;
}
pub fn runInto(id: u16, x: Tensor, y: Tensor, z: Tensor) !void {
    const p = try Plan.init(id, x, y);
    if (z.st == x.st or z.st == y.st or z.st.refs != 1 or !try z.l.contiguous()) return error.Shared;
    if (!std.mem.eql(usize, p.out.d[0..p.out.rank], z.l.d[0..z.l.rank])) return error.Shape;
    try z.l.check(z.st.data.len);
    const base: usize = @intCast(z.l.origin);
    const n = try z.l.count();
    z.st.version = try std.math.add(u64, z.st.version, 1);
    execute(p, x, y, z.st.data[base..][0..n]);
}

// Gradient buffers use physical coordinates of each operand's backing store.
pub const Grads = struct {
    x: Tensor,
    y: Tensor,
    pub fn deinit(g: *Grads) void {
        g.y.deinit();
        g.x.deinit();
    }
};
pub fn backward(a: A, id: u16, x: Tensor, y: Tensor, g: Tensor) !Grads {
    const p = try Plan.init(id, x, y);
    if (!std.mem.eql(usize, p.out.d[0..p.out.rank], g.l.d[0..g.l.rank])) return error.Shape;
    var dx = try Tensor.zeros(a, &.{x.st.data.len});
    errdefer dx.deinit();
    const n = try p.out.count();
    const dy = try Tensor.zeros(a, &.{y.st.data.len});
    for (0..n) |j| {
        const u = p.x.pos(j);
        const v = p.y.pos(j);
        const pair = p.op.vjp(x.st.data[u], y.st.data[v], g.st.data[g.l.pos(j)]);
        dx.st.data[u] += pair[0];
        dy.st.data[v] += pair[1];
    }
    return .{ .x = dx, .y = dy };
}

// Independent reference kernels for future operator families.
pub fn geometric(a: [8]f32, b: [8]f32) [8]f32 {
    var out: [8]f32 = @splat(0);
    for (a, 0..) |x, i| for (b, 0..) |y, j| {
        var sign: f32 = 1;
        for (0..3) |k| {
            const bit = @as(usize, 1) << @intCast(k);
            if (i & bit != 0 and @popCount(j & (bit - 1)) % 2 == 1) sign = -sign;
        }
        out[i ^ j] += sign * x * y;
    };
    return out;
}
// Two TT matrix cores [o0,i0,r] and [r,o1,i1], all extents 2.
const Cube = [2][2][2]f32;
const Mat = [2][2]f32;
pub fn tt(a: Cube, b: Cube, x: Mat) Mat {
    var tmp: Cube = std.mem.zeroes(Cube);
    var out: Mat = std.mem.zeroes(Mat);
    for (0..2) |r| for (0..2) |i| for (0..2) |q| for (0..2) |j| {
        tmp[r][i][q] += b[r][q][j] * x[i][j];
    };
    for (0..2) |p| for (0..2) |q| for (0..2) |i| for (0..2) |r| {
        out[p][q] += a[p][i][r] * tmp[r][i][q];
    };
    return out;
}
pub fn refine(z0: f32, target: f32, steps: usize) f32 {
    var z = z0;
    for (0..steps) |_| {
        const candidate = z + 0.5 * (target - z);
        if (@abs(target - candidate) >= @abs(target - z)) break;
        z = candidate;
    }
    return z;
}
// Stable zero-order hold for h' = -rate h + u, finite nonnegative inputs rate and dt.
pub fn hold(h: f64, u: f64, rate: f64, dt: f64) f64 {
    const t = rate * dt;
    const gain = if (t < 1e-5) dt * (1 - t / 2 + t * t / 6) else (1 - @exp(-t)) / rate;
    return @exp(-t) * h + gain * u;
}
pub fn balanced(field: f64, local: f64) f64 {
    const p = field + local;
    const m = field - local;
    return (p * p - m * m) / (4 * local);
}

const T = std.testing;
const alloc = T.allocator;
test "reverse slice survives parent release" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    var v = x.slice(1, 2, 3, -1) catch |e| {
        x.deinit();
        return e;
    };
    x.deinit();
    defer v.deinit();
    try T.expectEqual(@as(f32, 3), try v.get(0));
    try T.expectError(error.Shared, v.set(0, 7));
    var y = try v.copy(alloc);
    defer y.deinit();
    try T.expectEqualSlices(f32, &.{ 3, 2, 1, 6, 5, 4 }, y.st.data);
}
test "transpose and reshape" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer x.deinit();
    var y = try x.permute2(0, 1);
    defer y.deinit();
    try T.expectError(error.Shape, y.reshape(&.{6}));
    try T.expectEqual(@as(f32, 4), try y.get(1));
    var flat = try x.reshape(&.{6});
    defer flat.deinit();
    try T.expect(flat.st == x.st);
    try T.expectError(error.Bounds, x.slice(1, 2, 2, 1));
}
test "broadcast and VJP with reversed input" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer x.deinit();
    var v = try x.slice(1, 2, 3, -1);
    defer v.deinit();
    var b = try Tensor.from(alloc, &.{3}, &.{ 10, 20, 30 });
    defer b.deinit();
    var z = try run(alloc, 2, v, b);
    defer z.deinit();
    try T.expectEqualSlices(f32, &.{ 30, 40, 30, 60, 100, 120 }, z.st.data);
    var g = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 1, 1, 1, 1, 1 });
    defer g.deinit();
    var d = try backward(alloc, 2, v, b, g);
    defer d.deinit();
    try T.expectEqualSlices(f32, &.{ 30, 20, 10, 30, 20, 10 }, d.x.st.data);
    try T.expectEqualSlices(f32, &.{ 9, 7, 5 }, d.y.st.data);
}
test "singleton to zero, scalar and errors" {
    var x = try Tensor.zeros(alloc, &.{ 0, 3 });
    defer x.deinit();
    var s = try Tensor.from(alloc, &.{}, &.{2});
    defer s.deinit();
    var z = try run(alloc, 1, x, s);
    defer z.deinit();
    try T.expectEqual(@as(usize, 0), try z.l.count());
    try T.expectError(error.Bounds, z.get(0));
    try T.expectError(error.UnknownOp, run(alloc, 99, x, s));
    try T.expectError(error.Shape, x.broadcast(&.{ 1, 3 }));
    var big = try s.broadcast(&.{ 2, 3 });
    defer big.deinit();
    try T.expectEqual(@as(f32, 2), try big.get(5));
    try T.expectError(error.Shared, big.set(1, 7));
}
test "saved lifetime and mutation check" {
    var x = try Tensor.zeros(alloc, &.{1});
    defer x.deinit();
    try x.set(0, 1);
    var s = try Saved.save(x);
    defer s.deinit();
    try T.expectError(error.Shared, x.set(0, 2));
    try s.verify();
    x.st.version += 1; // simulate an external write barrier
    try T.expectError(error.Modified, s.verify());
}
test "invalid address spans and rank" {
    var l = try Layout.dense(&.{3});
    l.s[0] = -1;
    try T.expectError(error.Bounds, l.check(3));
    l.s[0] = std.math.maxInt(isize);
    try T.expectError(error.Overflow, l.check(3));
    try T.expectError(error.Rank, Layout.dense(&.{ 1, 1, 1, 1, 1, 1, 1, 1, 1 }));
    try T.expectError(error.Shape, Tensor.from(alloc, &.{2}, &.{1}));
}
fn loss(id: u16, x: Tensor, y: Tensor, g: Tensor) !f64 {
    var z = try run(alloc, id, x, y);
    defer z.deinit();
    var total: f64 = 0;
    for (z.st.data, 0..) |v, i| total += @as(f64, v) * try g.get(i);
    return total;
}
test "both operands of every registry entry against centered differences" {
    var x = try Tensor.from(alloc, &.{ 2, 1 }, &.{ 0.25, -1.5 });
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{3}, &.{ 1, 2, -0.5 });
    defer y.deinit();
    var g = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, -1, 2, 3, 0.5, 1 });
    defer g.deinit();
    for (registry) |op| {
        const id = @intFromEnum(op.id);
        var grads = try backward(alloc, id, x, y, g);
        defer grads.deinit();
        for ([_]Tensor{ x, y }, [_]Tensor{ grads.x, grads.y }) |t, d| {
            for (d.st.data, 0..) |analytic, i| {
                const old = try t.get(i);
                const h = 1.0 / 1024.0;
                try t.set(i, old + h);
                const upper = try loss(id, x, y, g);
                try t.set(i, old - h);
                const lower = try loss(id, x, y, g);
                try t.set(i, old);
                try T.expectApproxEqAbs(@as(f64, analytic), (upper - lower) / (2 * h), 1e-5);
            }
        }
    }
}
fn lifecycle(a: A) !void {
    var x = try Tensor.zeros(a, &.{ 2, 2 });
    defer x.deinit();
    var z = try run(a, 1, x, x);
    defer z.deinit();
    var g = try backward(a, 1, x, x, z);
    defer g.deinit();
}
test "every allocation failure unwinds" {
    try T.checkAllAllocationFailures(alloc, lifecycle, .{});
}
test "bounded step arena" {
    var backing: [4096]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&backing);
    var step = std.heap.ArenaAllocator.init(fixed.allocator());
    defer step.deinit();
    for (0..100) |_| {
        try lifecycle(step.allocator());
        try T.expect(step.reset(.retain_capacity));
    }
}
test "small layout sweep compared with direct coordinates" {
    for (1..6) |m| for (1..6) |n| {
        var x = try Tensor.zeros(alloc, &.{ m, n });
        defer x.deinit();
        for (0..m * n) |i| try x.set(i, @floatFromInt(i));
        var t = try x.permute2(0, 1);
        defer t.deinit();
        var v = try t.slice(0, n - 1, n, -1);
        defer v.deinit();
        for (0..n) |r| for (0..m) |c| {
            try T.expectEqual(@as(f32, @floatFromInt(c * n + n - 1 - r)), try v.get(r * m + c));
        };
    };
}
test "Clifford signs, tensor train, refinement, hold, balanced readout" {
    var x: [8]f32 = @splat(0);
    var y = x;
    x[1] = 1;
    y[2] = 1;
    try T.expect(geometric(x, y)[3] == 1 and geometric(y, x)[3] == -1 and geometric(x, x)[0] == 1);
    var a: Cube = std.mem.zeroes(Cube);
    var b = a;
    for (0..2) |i| {
        a[i][i][0] = 1;
        b[0][i][i] = 1;
        a[i][1 - i][1] = 2;
        b[1][i][i] = 1;
    }
    const z = tt(a, b, .{ .{ 1, 2 }, .{ 3, 4 } });
    try T.expectEqualDeep(@as(Mat, .{ .{ 7, 10 }, .{ 5, 8 } }), z);
    try T.expectEqual(@as(f32, 7), refine(0, 8, 3));
    try T.expectEqual(@as(f64, 7), hold(1, 3, 0, 2));
    try T.expectApproxEqAbs(hold(1, 3, 2, 1), hold(hold(1, 3, 2, 0.5), 3, 2, 0.5), 1e-12);
    try T.expectEqual(@as(f64, -2), balanced(-2, 3));
}
test "reusable output with exhausted fixed allocator" {
    var backing: [1024]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&backing);
    const a = fixed.allocator();
    var x = try Tensor.from(a, &.{2}, &.{ 1, 2 });
    defer x.deinit();
    var b = try Tensor.from(a, &.{}, &.{5});
    defer b.deinit();
    var y = try Tensor.zeros(a, &.{2});
    defer y.deinit();
    const rest = try a.alloc(u8, backing.len - fixed.end_index);
    defer a.free(rest);
    try T.expectError(error.OutOfMemory, run(a, 1, x, b));
    for (0..1000) |_| try runInto(1, x, b, y);
    try T.expectEqualSlices(f32, &.{ 6, 7 }, y.st.data);
    try T.expectError(error.Shared, runInto(1, x, b, x));
}
test "nonzero output offset and empty slice" {
    var root = try Tensor.zeros(alloc, &.{4});
    var z = root.slice(0, 1, 2, 1) catch |e| {
        root.deinit();
        return e;
    };
    root.deinit();
    defer z.deinit();
    var x = try Tensor.from(alloc, &.{2}, &.{ 3, 4 });
    defer x.deinit();
    try runInto(2, x, x, z);
    try T.expectEqualSlices(f32, &.{ 0, 9, 16, 0 }, z.st.data);
    var empty = try z.slice(0, 2, 0, 1);
    defer empty.deinit();
    try T.expectEqual(@as(usize, 0), try empty.l.count());
}
```

## 10. Geometric algebra as a structured channel operation

The five research directions change different parts of the design. Geometric algebra changes channel multiplication. Tensor trains change parameter storage and contraction order. Latent refinement changes control flow. State-space layers change memory lifetime. Optical computing changes the device contract. Keeping these distinctions explicit avoids forcing every experiment through a dense matrix interface.

### 10.1 Encode basis blades

Use Euclidean $Cl(3,0)$ with $e_i^2=1$ and $e_ie_j=-e_je_i$ for distinct axes. A multivector has $2^3=8$ real coefficients. Store the mask order

$$
[1,e_1,e_2,e_{12},e_3,e_{13},e_{23},e_{123}].
$$

A mask's population count gives its grade. For vectors $u,v$,

$$
uv=u\cdot v+u\wedge v,\qquad
u\wedge v=\sum_{i<j}(u_i v_j-u_j v_i)e_{ij}.
$$

For $u=(1,2,0)$ and $v=(3,0,4)$ the result is $3-6e_{12}+4e_{13}+8e_{23}$. Exchanging the operands preserves the scalar and flips the bivector. General multivectors need the full blade product.

For masks $a,b$, define $N(a,b)=\sum_{i\in a}\#\{j\in b:j<i\}$. Each crossing changes sign. Repeated basis axes cancel into the metric factors $g_i$.

$$
e_a e_b=(-1)^{N(a,b)}
\left(\prod_{i\in a\cap b}g_i\right)e_{a\oplus b}.
$$

The `geometric` function uses $g_i=1$. A table of 64 signed destinations can replace its bit counting. For general dimension $d$, naive pairwise multiplication costs $4^d$ coefficient products. Linear scaling in the number of sites assumes fixed algebra dimension, fixed channel work and bounded interaction count per site.

### 10.2 Adjoint, rotations and runtime placement

Write $\sigma_{ab}$ for the sign including metric. The local gradients for $c=ab$ are

$$
\bar a_i=\sum_j \sigma_{ij}b_j\bar c_{i\oplus j},\qquad
\bar b_j=\sum_i \sigma_{ij}a_i\bar c_{i\oplus j}.
$$

A rotor in the $e_{12}$ plane is $R=\cos(\theta/2)-e_{12}\sin(\theta/2)$. A vector transforms as $v'=Rv\widetilde R$, with reversion reversing basis order. A claimed equivariant layer must satisfy $f(\rho(R)x)=\rho(R)f(x)$ for its declared representation. A scalar invariant instead satisfies $f(\rho(R)x)=f(x)$. Arbitrary coefficientwise nonlinearities, biases or component mixing can break either property. Test a known quarter turn, norm preservation, random rotations and the entire layer.

Use shape $[B,N,C,8]$ for site-local work. Broadcast only the leading axes and validate the trailing algebra dimension. A structure-of-arrays alternative $[B,C,8,N]$ can vectorize across sites. Measure the whole chain including transposes. The paper's Nano comparison on CIFAR-100 reports 77.82% with 1.4M parameters versus an 11.2M ResNet-18 comparator, an eightfold parameter ratio [1]. That is evidence for a particular model and task. Test the value of a feed-forward block through an ablation on your own dataset.

## 11. Tensor networks and compressed operators

### 11.1 Tensor trains and matrix product operators

A tensor train factorizes a tensor into cores with bond ranks $r_0=r_d=1$.

$$
T_{i_1\ldots i_d}=G_1[i_1]G_2[i_2]\cdots G_d[i_d],
\quad G_k[i_k]\in\mathbb R^{r_{k-1}\times r_k}.
$$

A matrix with $M=\prod_k m_k$ output features and $N=\prod_k n_k$ input features pairs each output mode with an input mode.

$$
W_{\mathbf o,\mathbf i}
=\sum_{\alpha_1,\ldots,\alpha_{d-1}}
\prod_{k=1}^d G_k[\alpha_{k-1},o_k,i_k,\alpha_k].
$$

Dense storage costs $MN$ scalars. The train costs $\sum_k r_{k-1}m_kn_kr_k$ [2]. For a $4096\times4096$ matrix with four modes of 8 on each side and internal ranks 16, the count becomes

$$
64(16+256+256+16)=34{,}816
$$

versus $16{,}777{,}216$ dense parameters. At FP32 this is 136 KiB versus 64 MiB. The ratio describes representational capacity at chosen ranks. An arbitrary dense matrix may require much larger ranks to approximate accurately.

### 11.2 Execute without reconstructing the matrix

The two-core `tt` example first computes

$$
U_{riq}=\sum_j B_{rqj}X_{ij},\qquad
Y_{pq}=\sum_{i,r}A_{pir}U_{riq}.
$$

For rank $R$ this order needs $Rn_0m_1$ temporary scalars and $Rn_0m_1(n_1+m_0)$ multiply-accumulates. The other order needs $Rm_0n_1$ temporary scalars and $Rm_0n_1(n_0+m_1)$ multiply-accumulates. Select the order using both workspace and time. The tiny rank-two test has 16 stored core entries, equal to the dense $4\times4$ matrix. Its purpose is to check index order. The test encodes the identity plus twice a row swap.

For backpropagation,

$$
\bar A_{pir}=\sum_q\bar Y_{pq}U_{riq},\quad
\bar U_{riq}=\sum_p A_{pir}\bar Y_{pq},\quad
\bar B_{rqj}=\sum_i\bar U_{riq}X_{ij},\quad
\bar X_{ij}=\sum_{r,q}B_{rqj}\bar U_{riq}.
$$

Save $U$ or recompute it according to the activation budget. For a long chain, store prefix or suffix environments at selected boundaries. Represent the operator as a descriptor retaining an ordered set of ordinary dense tensors with a mode permutation and compatible bond ranks. It has no single affine stride map for the virtual dense matrix.

### 11.3 Compression and verification

To initialize from dense weights, reshape and interleave paired modes, unfold the first mode pair into rows, compute a thin SVD, keep a chosen rank, store the left singular vectors as a core and propagate $\Sigma V^T$. Repeat. With orthogonal TT-SVD truncations, discarded squared singular-value tails $\delta_k^2$ give the bound $\|W-\widehat W\|_F^2\le\sum_k\delta_k^2$. Choose each tail at most $\epsilon^2\|W\|_F^2/(d-1)$ for a relative Frobenius target $\epsilon$ when $d>1$. This controls weight error. Validate task quality and latency separately.

CompactifAI reports 70% fewer parameters and a 93% memory reduction for a LLaMA 7B experiment combining tensor-network compression **with quantization** [3]. As a scale check, $7\times10^9$ FP32 weights occupy 28 GB in decimal units. Seven percent is 1.96 GB. Starting from FP16 changes that arithmetic. Always state baseline precision, quantization metadata, KV cache and peak workspace before quoting a deployment footprint.

The THOR AI example uses tensor-train cross interpolation to approximate a high-dimensional integrand from selected evaluations [4]. With quadrature weights $w_{k,i}$, a separable weighted sum can be contracted as $\prod_k(\sum_i w_{k,i}G_k[i])$. The reported over-400-fold comparison concerns particular materials simulations. It does not predict an inference speedup for the Zig contraction.

## 12. Latent refinement, branching and parallel decoding

### 12.1 One reusable update

Model a continuous state $z_k$ and conditioning input $x$ by

$$
z_{k+1}=F_\theta(z_k,x),\qquad
E_k=J_\phi(z_k,x).
$$

Use a fixed step budget, a finite-value check and an acceptance rule. The listing's `refine` uses $F(z,t)=z+\tfrac12(t-z)$ and $J=|t-z|$. The residual halves at every exact step, so $z_k=t+2^{-k}(z_0-t)$. From 0 toward 8, three iterations give 7. This illustrates a control policy. A learned verifier needs training, calibration and independent evaluation. Lower energy can reflect verifier exploitation.

A vector implementation needs current and candidate tensors, a score buffer and explicit per-example active masks. For batch $B$, width $D$ and element size $w$, two state buffers cost $2BDw$. A beam of $K$ candidates per sample can raise this to $2BKDw$, plus scores, ancestry and model caches. Reuse buffers only after their last consumer. A training tape that saves every step still costs $O(TBD)$ state elements for $T$ steps.

For a shared-weight recurrence, backward accumulates

$$
\bar z_k=(\partial_z F_\theta)^T\bar z_{k+1},\qquad
\bar\theta=\sum_k(\partial_\theta F_\theta(z_k,x))^T\bar z_{k+1}.
$$

An explicit search tree needs parent IDs, a frontier and pruning. A feedback loop over a single hidden vector does not provide a BFS completeness guarantee. Coconut feeds hidden representations into subsequent reasoning steps and describes breadth-first-like behavior [5]. Tiny Recursive Models explore repeated computation with a small shared model on puzzle tasks [6]. Compare quality at equal wall time, memory and step budgets.

### 12.2 Parallel token proposals

Allocate a block of candidate tokens, mask, positions, scores and accepted-prefix count. A verify stage must commit only accepted positions to persistent state. Keep speculative KV entries in a scratch region until commit. When a proposal is rejected, restore the logical cursor and discard invalid suffixes. For sampling, preserve the algorithm's required acceptance distribution and random-number state.

TiDAR combines diffusion-style proposals with autoregressive verification and reports 4.71–5.91 times the tokens per second in its comparisons [7]. The ratio depends on model size, acceptance, hardware and batching. Report both time to first token and accepted tokens per second. No speedup from that paper is assigned here to Mercury or to arbitrary parallel decoders.

## 13. State-space dynamics and adaptive memory

### 13.1 Discretize the dynamics

For $\dot h=Ah+Bu$ and $y=Ch+Du$, with constant input over interval $\Delta$,

$$
h_{t+1}=e^{A\Delta}h_t+
\left(\int_0^\Delta e^{A\tau}d\tau\right)Bu_t.
$$

If $A$ is invertible the integral is $A^{-1}(e^{A\Delta}-I)$. The integral also covers singular systems. In the scalar stable case $A=-\lambda$, $B=1$,

$$
a=e^{-\lambda\Delta},\quad
b=\begin{cases}
(1-e^{-\lambda\Delta})/\lambda & \lambda>0\\
\Delta & \lambda=0
\end{cases},\qquad
h'=ah+bu.
$$

For $t=\lambda\Delta$ near zero, $b=\Delta(1-t/2+t^2/6-t^3/24+\cdots)$. The listing uses the first three terms below $10^{-5}$ to avoid cancellation. Its inputs require finite nonnegative rate and interval and reasonable representable magnitudes. Negative input signals are fine. With $u$ constant, two half-steps must agree with one full step within tolerance. The test checks this and the integrator limit.

For a one-pole audio smoother use $\dot h=\lambda(x-h)$, hence $u=\lambda x$, $\lambda=2\pi f_c$, $\Delta=1/f_s$. The steady output then approaches $x$ for positive $\lambda$. Passing $x$ directly as $u$ would give a different DC gain. Store state by stream and channel, keep it across callback boundaries and test whole-buffer versus arbitrary chunk partitions.

### 13.2 Scan and memory complexity

For diagonal recurrences, compose two affine maps in temporal order.

$$
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,a_2b_1+b_2).
$$

This is associative in exact arithmetic, enabling a parallel prefix scan when the coefficients are available. For a selective layer the coefficients may depend on inputs [8]. If they depend on previous hidden outputs in a nonlinear way, the same precomputed scan may no longer apply. Floating-point evaluation order can also change results.

| Resource | Conventional causal attention | Fixed-width recurrent inference |
|---|---|---|
| All-pairs score work for length $L$ | Quadratic in $L$ at fixed width | Linear sequence traversal |
| Explicit score matrix | Quadratic if materialized, avoidable by tiling | Absent for a pure recurrence |
| Persistent sequence memory | Standard KV cache grows linearly | Constant in $L$ for fixed state and fixed batch |
| Training saved values | Implementation and checkpoint dependent | Can grow linearly without recomputation |

For $n$ layers, batch $B$, length $L$, $H_{kv}$ key/value heads, head width $d$ and $w$ bytes per element,

$$
M_{KV}=2nBLH_{kv}dw.
$$

With 32 layers, batch 1, 8192 tokens, eight KV heads, width 128 and two-byte values, the cache occupies 1 GiB. Doubling length doubles that cache. A diagonal state of shape $[n,B,D,S]$ needs $nBDSw$ bytes, plus any causal convolution history and auxiliary buffers. A hybrid with attention still pays for its attention layers.

### 13.3 Mutable neural memory

Titans investigates learned test-time memory updates [9]. A simple illustrative associative memory maps a key $k$ to value $v$ through $M$. For $\ell=\tfrac12\|Mk-v\|^2$,

$$
\nabla_M\ell=(Mk-v)k^T,\qquad
M_{t+1}=(1-\gamma)M_t-\eta(M_tk_t-v_t)k_t^T.
$$

This teaching rule is separate from the paper's full mechanism. Register it with explicit state input and output. Keep session memory isolated from shared base weights, define reset and checkpoint boundaries, and pin a version until the corresponding backward or inference read completes. With $M\in\mathbb R^{d_v\times d_k}$ the state occupies $d_vd_kw$ bytes per session before optimizer statistics. Fixed length-independent space can still be large.

## 14. Optical and analog execution

A coherent linear device may be modeled as a complex field transformation $y=Hx$. A simple photodetector measures intensity $|y|^2$, which discards the field sign or phase. For a real field $y$ and nonzero real reference $\ell$, a balanced difference recovers

$$
\frac{(y+\ell)^2-(y-\ell)^2}{4\ell}=y.
$$

The `balanced` helper verifies this identity only. A complex field requires quadratures or another appropriate readout. A very large reference relative to the field can produce cancellation in finite-precision subtraction. The actual POMMM work reports parallel tensor processing through coherent propagation [10]. Its implementation should be evaluated against its own encoding and readout design.

A useful device simulator would implement

$$
\widehat y=Q_{\rm out}\left(g\odot[(H+\delta H)Q_{\rm in}(x)]+b+\epsilon\right).
$$

Here $g,b$ model calibration, $\delta H$ drift, $\epsilon$ noise and $Q$ conversion or clipping. Fit these terms from measurements. Record calibration ID, temperature range where relevant, saturation counts and uncertainty. Compare a digital reference with normalized error $\|\widehat y-y\|_2/\max(\|y\|_2,\epsilon_0)$ and task-level accuracy.

For an unpipelined request use

$$
T=T_{\rm pack}+T_{\rm transfer}+T_{\rm encode}+T_{\rm propagate}
+T_{\rm detect}+T_{\rm convert}+T_{\rm unpack}.
$$

For a pipeline, steady-state throughput is constrained by the slowest stage and available parallelism. Count laser power, converters, control electronics, memory traffic, recalibration and cooling when estimating joules per accepted result. A single propagation does not remove these costs.

The backend contract should expose capability discovery, plan creation, staging requirements, submission, completion and destruction. Keep staging buffers alive through completion. Reject unsupported precision or shape before submission and fall back to the CPU only when the policy allows it. An asynchronous accelerator with unbounded completion time should stay outside a synchronous audio callback.

## 15. Integration gates

### What was exercised

The included source was tested with Zig 0.15.2 on Linux x86-64 in Debug and ReleaseSafe. Both modes passed all 13 tests. The result covers the cases below.

| Test group | What an error would reveal |
|---|---|
| Owner release, transpose, reshape, copy | Dangling view or accidental reinterpretation |
| Reversed multiplication and its VJP | Incorrect signed addressing or broadcast accumulation |
| Empty, scalar, invalid rank, overflow and unknown op | Missing validation at a boundary |
| Saved operand | Mutation bypass or forgotten version check |
| Both operands of add and multiply | Incorrect local derivative or reduction axis |
| Failure injection | Leaks on the tested allocation sequence |
| Bounded arena | Failure to complete 100 scoped iterations |
| 25 shapes, transpose followed by reverse | Incorrect composition of maps |
| Five research helpers | Basic algebra, contraction, iteration and readout regressions |
| Exhausted allocator and nonzero output origin | Hidden dependence on the supplied allocator or wrong destination offset |

The source is a reference for valid API usage. It does not enforce linear types, protect against fabricated headers or detect all stale borrowed copies. The test allocator cannot prove absence of every possible lifetime error. No GPU, physical optical hardware, full training run or speed benchmark was used.

### What to build next

| Order | Implementation | Gate before promotion |
|---|---|---|
| 1 | Generated small layouts and view chains | Compare each logical element and physical gradient against an independent coordinate implementation, including repeated references |
| 2 | Stride iterator and contiguous SIMD | Parity on empty inputs, tails, odd offsets, NaNs and infinities under declared numeric policy |
| 3 | Sum, mean, matrix multiply and bias | Independent numeric reference, finite differences, empty reduction policy |
| 4 | Tape and value IDs | Branching graphs, repeated input $x^2$, saved-version rejection, cleanup on failure |
| 5 | Planned workspace | Trace every allocation and lifetime, poison expired spans, verify no live overlap |
| 6 | Typed schemas and graph interpreter | Eager versus decoded graph on identical inputs and captured state |
| 7 | Streaming state and structured kernels | Chunk invariance for scans, dense reconstruction for small TT, rotation tests for geometric layers |
| 8 | Device execution | Explicit transfer accounting, completion-aware release and measured numerical tolerances |

For the first integrated training proof, use $XW+b$ followed by mean squared error. Exercise noncontiguous inputs and bias reduction. Compare every gradient before applying SGD. Then run the same step with the graph interpreter. For a first audio proof, use the one-pole recurrence with state per channel and drive it with an impulse split at every possible block boundary. Both examples make a silent shape or lifetime error observable.

## 16. Research record and further reading

The following sources motivate the extensions. The measurements above are reported by their authors or the identified institutional summary. The reference code is an independent teaching implementation.

1. [CliffordNet, version 2](https://arxiv.org/abs/2601.06793v2) — CIFAR-100 comparison and local geometric interactions.
2. [Tensorizing Neural Networks](https://arxiv.org/abs/1509.06569) — tensor-train representation of dense layers.
3. [CompactifAI](https://arxiv.org/abs/2401.14109) — combined compression and quantization experiment.
4. [University of New Mexico report on THOR AI](https://news.unm.edu/news/ai-tensor-network-based-computational-framework-cracks-a-100-year-old-physics-challenge) — institutional account of the materials benchmark.
5. [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769) — Coconut and hidden-state feedback.
6. [Less is More — Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871) — iterative refinement on reasoning tasks.
7. [TiDAR](https://arxiv.org/abs/2511.08923) — parallel proposals with autoregressive verification.
8. [Mamba](https://arxiv.org/abs/2312.00752) — selective state spaces and scan execution.
9. [Titans](https://arxiv.org/abs/2501.00663) — neural memory at test time.
10. [Direct tensor processing with coherent light](https://www.nature.com/articles/s41566-025-01799-7) — optical matrix multiplication and physical demonstrations.

**Design rule to carry forward.** For each new operation, specify its logical map, physical reads and writes, retained values, numerical policy and release condition. Those five answers determine whether the same runtime can safely execute it in an eager training step, a planned inference graph or a streaming audio engine.
