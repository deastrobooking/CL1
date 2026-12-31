# Storage ownership and lifetime verification

**Native Zig engineering guide 03** · Generational handles, alias proofs, memory planning and deterministic buffer reuse  
Zig 0.15.2 · CPU FP32 · One scheduler thread · Standalone source and tests in Section 12

A forward product can be dead while a reversed view of its input remains essential for backward. That is the central storage problem in the previous autograd experiment. A compiler can reuse the product's bytes for an input gradient if it proves the old product is dead, the destination fits, and no external reader still needs the old contents. A valid pointer alone tells us none of this.

The prototype implements two checks at different times. **A plan verifier** checks the proposed addresses against declared lifetimes. **A session** protects live owners and rejects reuse when a reader outlasts the plan. The planner can be wrong about timing and the session can still refuse the overwrite.

## 1. Run and inspect

Save this document under its supplied name. Use Zig 0.15.2 on PATH. Extract the only Zig block into a clean directory with the following commands.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_Storage_Ownership.md > storage.zig
zig fmt --check storage.zig
zig test storage.zig
zig test storage.zig -O ReleaseSafe
```

The test runner is the entry point. There is no external package or build script. The module includes the signed layout primitives it needs. It is a standalone companion to the logical gradient engine. Its integration test executes the same forward and backward math by hand under the new storage rules. It does not patch the original tape or automatically lower arbitrary Zig code.

| Start here | What you will learn |
|---|---|
| Sections 2–3 | Which identities survive reuse and how to invalidate stale handles |
| Sections 4–5 | How to prove two views disjoint and a destination safe to write |
| Sections 6–7 | How to derive lifetimes, place buffers and verify the result |
| Section 8 | Why a 21-float live set occupies 54 floats in the teaching example |
| Sections 9–10 | How late readers, exports and the autograd tape affect reuse |
| Sections 11–12 | What was measured, what was tested and how to reproduce it |
| Section 13 | How to turn this reference into a prepared engine for Relay |

### Scope

The application supplies a dedicated, 64-byte-aligned mutable workspace. The prototype supports 32 root storage groups, 64 simultaneous ownership tickets and rank up to eight. Bounds, capacities and alignment are explicit. Operations return errors on resource exhaustion. Planning and replay use fixed metadata and stack locals. No heap allocator is used in the storage implementation.

The fixed limits make behavior inspectable. They are not performance targets. The code scans the ticket table, runs bounded alias checks and zeroes groups at activation. Real-time deadline compliance requires timing measurements. All concurrent-device examples model read completion with explicit calls. No GPU, driver or concurrent writer is involved.

## 2. Five identities with different jobs

| Identity | What it means | When it changes |
|---|---|---|
| Logical value | The variable differentiated by the tape | Every recorded output, including views |
| Storage group | A root allocation and its authorized aliases in one replay | A new definition of unrelated contents |
| Workspace range | Where a group resides in this plan | Another group can occupy it after expiration |
| Ownership ticket | One live right to access or retain a group | Every open, view, retain, save or submitted read |
| Content version | Which writes have occurred within a group | Each successful nonempty write operation |

The previous tape's value IDs still belong in the math layer. A reversed row and its base are distinct variables and can have different cotangents. They belong to the same physical group. A later gradient can occupy precisely the base's original address while belonging to another group. No gradient table should be keyed by a workspace pointer.

```mermaid
flowchart TD
    X["Base value X"] --> A["Group 0"]
    V["Reversed value V"] --> A
    S["Saved operand for backward"] --> A
    A --> M["Workspace interval"]
    G["Later unrelated gradient"] --> B["Group 4"]
    B --> M
```

The two groups in this conceptual diagram may share the same range only at different times. The concrete schedule in Section 8 keeps the input alive and reuses the product's range instead.

### 2.1 Root ownership versus borrowing

The application owns the workspace and lends exclusive access to one session. A root ticket allows creation of checked views relative to its full capacity. A view ticket allows reads and eligible writes within its layout. A retained ticket gives a second owner an independent release obligation. Saved and in-flight tickets extend lifetime and block mutation.

A group is a schedule resource. Releasing its last ticket stops access, but it does not immediately create a new allocation opportunity outside the plan. `open` is permitted once at the declared birth step. The scheduler decides which later group can reuse those addresses. Rewind starts the next replay only after all tickets have closed.

This hybrid avoids two errors. Pure reference counting cannot derive a good workspace layout before execution. Pure static placement cannot know when an external read completes late.

## 3. Generational tickets and stale-handle rejection

### 3.1 Why a single reference count is insufficient

Suppose owners A and B share one allocation with reference count two. A copies its handle by assignment and releases both copies. A plain decrement can consume B's remaining reference. A generation field on the allocation alone cannot distinguish A's duplicate token from B's independent ownership while that allocation remains live.

Issue an individual ticket for each independent owner. The handle is

$$
h=(d,i,g),
$$

where $d$ is a nonzero session domain, $i$ is a table index and $g$ is a generation. For session $S$, the resolution predicate is

$$
\operatorname{valid}(h,S)=(d=S.d)\land(i<K)\land S_i.\mathrm{active}\land(g=S_i.\mathrm{generation}).
$$

Perform the bounds check before accessing the slot. After resolution, check the ticket kind for the requested operation. A saved read additionally verifies its captured version.

| Event | Slot 0 | Slot 1 | Outcome |
|---|---|---|---|
| Open A | Live, generation 1 | Free, generation 1 | A receives $(d,0,1)$ |
| Assign C = A | Unchanged | Unchanged | C is another copy of the same token |
| Retain A as B | Live, generation 1 | Live, generation 1 | B receives $(d,1,1)$ |
| Release A | Free, generation 2 | Live, generation 1 | C becomes stale |
| Retain B as D | Live, generation 2 | Live, generation 1 | D receives $(d,0,2)$ |
| Release C | Unchanged | Unchanged | Invalid handle, B and D survive |

Copying a handle is fine for short borrows with a clear owner. Call `retain` before storing an independent owner. Every successful retain must eventually be released. The prototype derives liveness by scanning the tickets. A production fast path can maintain a group count as a cache and check it against the table in diagnostics.

### 3.2 Wraparound, session identity and replay

With a $b$-bit wrapping counter recycled $f$ times per second, the approximate repeat time is $2^b/f$. At one million releases per second, a 32-bit counter repeats in about 71.6 minutes. A 64-bit counter would take approximately 584,500 years at the same rate. Correctness should still specify exhaustion behavior.

The implementation retires a slot after its maximum generation is released. It does not wrap. A version increment that would overflow fails before touching data. Rewind clears the time cursor, opened flags and per-group versions. It preserves slot generations and retirement. Resetting generations would resurrect an old handle on the next pass.

**Host obligation.** Assign a unique nonzero domain to each session whose handles might be confused with one another. Reusing a domain after destroying and reconstructing a session can make old handles appear valid. Use a checked process-wide counter or generation-managed session registry in production. The constructor only rejects zero. It cannot prove the caller has never reused an ID. Do not copy a session by value after initialization. Two copies would have independent metadata controlling the same borrowed bytes.

A handle is a checked identifier within a trusted program. Its fields can be fabricated. Encapsulate the table, versions, plan and workspace behind the engine boundary. Never expose mutable internals through a plugin ABI.

### 3.3 Ticket state machine

```mermaid
flowchart TD
    F["Free slot"] --> I["Issue active ticket"]
    I --> O["Root or view"]
    I --> S["Saved read"]
    I --> D["In-flight read"]
    O --> R["Release"]
    S --> R
    D --> C["Confirmed completion"]
    C --> N["Invalidate ticket"]
    R --> N
    N --> G{"Generation exhausted?"}
    G -->|No| F
    G -->|Yes| T["Retired permanently"]
```

A regular release on an in-flight ticket is rejected. Only `complete` accepts that kind. The trusted backend adapter must call it after the actual completion event. A second completion fails by generation or inactivity. Releasing an ordinary owner does not cancel the device's independent read ticket.

## 4. Alias analysis for signed strided tensors

### 4.1 Physical address sets

Let the rank be $r$, extents $d_k$, element strides $s_k$, origin $o$ and group capacity $C$ FP32 elements. Define

$$
D=\prod_k\{0,\ldots,d_k-1\},\qquad
p(i)=o+\sum_k i_k s_k,\qquad
A(L)=\{p(i):i\in D\}.
$$

For a group placed at offset $a$ in a workspace beginning at byte address $B$, the byte interval occupied by scalar $i$ is

$$
[B+4(a+p(i)),\ B+4(a+p(i)+1)).
$$

All offsets inside the Zig implementation are **elements**. The storage proof depends on equal-width scalar elements. A mixed-width reinterpretation would require byte-range intersections. Comparing starting addresses alone would miss a one-byte view into a four-byte float. Packed quantized blocks need block-aware geometry.

Two simultaneously active groups are disjoint by the verified plan. Two views of one group require comparison of their sets. A group crossing the end of its declared lifetime blocks advancement, so the runtime cannot silently treat it as an unrelated new group at the same address.

### 4.2 Bounds and empty domains

For nonempty $D$, each signed term reaches its extremes at the endpoints of its axis. Define

$$
\delta_k=(d_k-1)s_k,\qquad
l=o+\sum_k\min(0,\delta_k),\qquad
u=o+\sum_k\max(0,\delta_k).
$$

The entire view fits exactly when $0\le l$ and $u<C$. Its containing interval is $[l,u+1)$. For shape $[2,3]$, strides $[3,-1]$ and origin 2, the physical addresses in logical order are $2,1,0,5,4,3$. The first and last logical elements alone do not reveal the extremes.

The empty domain has no address set. Accept an origin from zero through capacity, inclusive, and never dereference it. A scalar has rank zero and one element. Validate signed conversions, element counts, products and endpoint sums before indexing. The reference conservatively rejects metadata when an intermediate overflows, even if another factor might later yield zero.

### 4.3 Four possible answers

| Result | Proven fact | Default action for a write with another live owner |
|---|---|---|
| `disjoint` | No scalar is shared | May proceed if other checks pass |
| `same_map` | Equal shape, origin and effective strides for all nontrivial axes | Reject under the public writer |
| `overlap` | At least one shared scalar | Reject |
| `unknown` | The bounded tests did not decide | Reject or plan a separate destination |

Empty views return `disjoint` first. Two different logical orders can touch identical sets and still return `overlap`. Scaling a view by itself is handled as one ticket. The public writer rejects a second overlapping ticket even when both interpret each logical coordinate identically.

### 4.4 Fast disjointness tests

First compare containing intervals. If $u_A<l_B$ or $u_B<l_A$, intersection is impossible. Overlapping intervals alone prove little. Even and odd lanes of interleaved stereo overlap in their bounding intervals while touching distinct samples.

For each nontrivial axis, every address displacement is an integer multiple of its stride. Let

$$
g_A=\gcd\{|s_k|:d_k>1\},\qquad g=\gcd(g_A,g_B).
$$

If $g>0$ and $l_A\bmod g\ne l_B\bmod g$, the two sets are disjoint. Each minimum is itself an address, so it can replace the origin in this test. The condition is necessary for intersection. Matching residues alone cannot prove an intersection among finite grids.

For $A=\{0,2,4,6,8,10\}$ and $B=\{11,9,7,5,3,1\}$, $g=2$ and the residues differ. Negative strides do not change the proof. When all relevant strides vanish, the gcd can be zero. Skip the modulo operation and use endpoint or direct tests.

Equal minima or equal maxima prove at least one common element. Otherwise, enumerate all pairs when $N_A N_B\le4096$. The code tests $N_A\le\lfloor4096/N_B\rfloor$ after ruling out empty views, avoiding an overflowing product. Larger unresolved cases return `unknown`. Direct enumeration costs at most 4,096 pairs times the index conversion cost for one comparison. A writer may need to compare many tickets.

**Why keep a third safety outcome?** Consider two 100-element progressions beginning at 0 and 1 with strides 2 and 3. They meet at 4. Their endpoints differ, their global gcd is one, and the pair budget is exceeded. The reference returns `unknown` and blocks mutation. A false negative for an optimization costs time. A mistaken disjointness proof can corrupt an activation.

## 5. Internal aliasing and safe mutation

### 5.1 Distinct coordinates within one view

A view is injective if no two different logical indices share an address. For a nonempty view a collision exists precisely when some nonzero integer vector $v$ satisfies

$$
\sum_k v_k s_k=0,\qquad |v_k|\le d_k-1.
$$

Every such vector can be realized by taking its positive and negative parts as two legal coordinates. A zero stride on a nontrivial axis immediately proves a collision. For $[2,2]$ and strides $[1,1]$, offsets are $0,1,1,2$. The vector $(1,-1)$ witnesses the duplicate even though both strides are nonzero.

### 5.2 A sufficient proof with a bounded fallback

Ignore singleton axes. Sort the remaining axes in ascending order of absolute pitch. Start with $W=0$. At every axis require

$$
|s_k|>W,\qquad W\leftarrow W+(d_k-1)|s_k|.
$$

Take the largest sorted axis where two coordinates differ. Its displacement is at least its pitch magnitude. All smaller axes together can cancel at most the previously accumulated $W$. The strict inequality prevents a collision. Signs do not affect this argument.

Failure of the inequality does not prove a collision. Shape $[3,2]$ with strides $[2,3]$ touches $0,3,2,5,4,7$. At the second sorted axis, 3 is no larger than 4, yet all six elements are distinct. The implementation checks coordinate pairs exactly for up to 64 elements when the sufficient proof fails. Larger unproven destinations are rejected. The name `error.NonInjective` in this teaching API includes “injectivity unproven.” A production diagnostic should distinguish these cases.

### 5.3 Full write contract

`writeCheck` resolves the ticket, verifies write authority, establishes internal injectivity, then scans other active tickets in that group. A saved or in-flight reader prevents writes anywhere in the group. For ordinary owners each other layout must prove disjoint. An earlier overlap may report `Aliased` before a later pin is examined. Both outcomes prevent mutation.

Group-wide pinning is conservative. It makes one content version meaningful for all saved views. Allowing a write to an unrelated lane during a saved read would require finer-grained versions or a dirty-range history. Merely relaxing the alias rule would cause false version failures on the saved view.

A successful scalar write increments the group version once. A successful nonempty scale increments once for the entire kernel. Complete validation and checked version advancement precede stores. Empty scale performs no write. A generic copy, transpose or matrix multiply needs an additional input/output dependency proof. The elementwise scale implementation only reads and rewrites its own injective locations. Do not transfer that permission automatically to other kernels.

**Stereo example.** Build left and right views from one root. Release the full-coverage root after all views have been acquired. The remaining tickets can write separate lanes. Keeping the root live means its owner could observe both lanes, so the strict public policy rejects those writes. The test exercises a reversed right channel and verifies the actual underlying sample positions.

## 6. Derive storage lifetimes from the actual schedule

### 6.1 Define once, consume many times

Normalize each logical value to a root storage group before analyzing lifetimes. A reshape, transpose or slice can create a new logical variable while continuing to name the same allocation. A materializing copy creates a new group. Mutating a buffer creates a new content version. The schedule in this module models one definition per group; a compiler must separately order destructive updates.

For group $i$, use birth $b_i$ and the set $U_i$ of scheduled uses. Let

$$
e_i=1+\max(\{b_i\}\cup U_i),\qquad I_i=[b_i,e_i).
$$

A group with no consumers still occupies its defining step. A read at step 7 keeps its buffer live through that step and allows ordinary reuse at step 8. A producer also writing at step 7 cannot take that range without a dedicated in-place contract.

`derive` accepts a nondecreasing serial stream of definitions and uses. It rejects uses before definitions, duplicate definitions, missing groups, time reversal, an invalid group index and an unrepresentable exclusive endpoint. It builds in a local table and copies results out only after validation. Order within a step matters for defining and then reading a new value.

The event stream must include all of the following wherever applicable.

- Forward reads and materialization copies.
- The last backward operation that needs a saved input or output.
- Uses of every view normalized to its physical base.
- Transfers through their final completion requirement.
- Externally retained outputs up to their final declared read.
- Scratch that is concurrently occupied by nested kernels or parallel workers.

A saved operand is represented by an additional future use. A repeated edge such as $p+p$ can occur twice on the same step. It changes gradient accumulation but has no additional effect on the maximum last-use time. Keeping the duplicate in the event stream makes the trace faithful to the arithmetic graph.

### 6.2 Activation memory and its lower bound

For size $m_i$ in elements, the simultaneously live payload at step $t$ is

$$
L(t)=\sum_i m_i\,[b_i\le t<e_i],\qquad
M_{\mathrm{live}}=\max_t L(t).
$$

It suffices to evaluate the sum at birth steps because no other step can increase the live set. This gives an $O(G^2)$ lower-bound calculation for $G$ groups. An event sweep can reduce it to $O(G\log G)$ by sorting endpoints and applying deaths before births at equal times.

This bound assumes whole-group lifetimes, distinct live allocations and no special in-place sharing. Padding, fixed offsets and fragmentation can raise the required workspace. Persistent model weights outside the workspace and host-side metadata must be counted separately.

### 6.3 A backward use changes placement

Consider A with 16 floats live on $[0,2)$, B with 32 on $[1,4)$ and C with 16 on $[2,4)$. A and C fit at offset zero. B occupies $[16,48)$ in element coordinates. The peak is 48 floats. A backward rule needing A at step 3 extends its lifetime to $[0,4)$. C now requires a separate range. The peak becomes 64 floats. The test compares both plans and checks that the first plan fails verification against the new requirements.

A compiler should therefore decide what to save, re-evaluate or fuse **before finalizing the plan**. Changing a derivative rule, checkpoint schedule or exported target invalidates the memory proof even when all forward shapes are unchanged.

## 7. Deterministic placement and an independent check

### 7.1 The placement constraints

Let $a_i$ be a group start in elements and $B_i=[a_i,a_i+m_i)$ its memory interval. With a 64-byte-aligned base and FP32 elements, starts are multiples of 16. A valid placement satisfies

$$
a_i\equiv0\pmod{16},\quad a_i+m_i\le M,\quad
I_i\cap I_j\ne\varnothing\Longrightarrow B_i\cap B_j=\varnothing
$$

for distinct nonempty groups. Minimize $M=\max_i(a_i+m_i)$ subject to those constraints. Empty buffers are assigned offset zero and participate in no spatial collision. Their handles still have lifetimes.

Two positive-length half-open intervals $[a,b)$ and $[c,d)$ intersect exactly when $a<d$ and $c<b$. Use that same test in time and address space. Equality permits reuse at an endpoint.

### 7.2 Stable first fit

The implementation sorts by increasing birth and preserves original group index for ties. For each group, start the candidate offset at zero. Find previously placed, simultaneously live groups whose ranges intersect the candidate. Move the candidate to the greatest aligned end of those conflicts. Repeat until none remain.

For alignment $A=16$, the rounded offset is

$$
\operatorname{alignUp}(x)=A\left\lceil x/A\right\rceil=(x+A-1)\ \mathrm{AND}\ \neg(A-1).
$$

The bitwise expression requires a power-of-two alignment and checked addition. If a candidate range intersects an existing range, moving its start to the right without crossing that range's end cannot resolve the collision. Jumping to the maximum conflicting end therefore skips no valid later start for that group. Every jump advances beyond at least one previous range. At most $G$ jumps are necessary per group, each scanning at most $G$ predecessors. Worst-case planning cost is $O(G^3)$ with $O(G)$ fixed metadata. This is reasonable for the teaching limit of 32 groups. It is not a global optimum or a large-model algorithm.

For a production graph, maintain active intervals in an end-ordered heap and free address spans in a sorted structure. When an interval ends, return its range, merge adjacent spans and evaluate alignment at the candidate address. Resolve ties by a stable tuple such as lowest waste, lowest address and group ID. Avoid using iteration order of a randomized hash table to break ties.

### 7.3 What the verifier actually proves

`Plan.verify` compares the embedded requirements with a caller-supplied reference, verifies all offsets, checks byte arithmetic and workspace capacity, recomputes the high-water mark and tests every pair of simultaneously live groups for spatial collision. It does not rerun the greedy placement algorithm. Any feasible layout meeting these checks can pass.

The reference requirements must come from the actual schedule. Passing an untrusted serialized plan's own requirements back to itself cannot detect a missing backward read. For cached plans, regenerate requirements from the current graph and compare them with the loaded plan. Include dtype, shape, view relationships, operation schema, target set, fusion decisions, numeric policy, device and alignment requirements in the cache identity.

The independent generated-plan test uses a different method. It walks every integer time step and marks occupied scalar addresses in a Boolean table, rejecting double occupancy. This tests the verifier and placement logic against an explicit discrete simulation. For very large models, sample known trouble spots and use interval endpoints instead of a full address bitmap.

### 7.4 Deterministic offsets versus deterministic arithmetic

For fixed group indices and inputs, stable sorting and integer comparisons produce the same offsets. The handle table chooses the first available nonretired slot. Replays deliberately issue fresh handle generations. Determinism refers to placement and the given serial arithmetic order. It does not imply bitwise numerical equality across different compiler settings, vector widths, thread counts or devices.

## 8. End-to-end autograd replay

### 8.1 The objective

Use the same input matrix, reversed columns and bias as the logical-gradient guide.

$$
X=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},\quad
V_{ij}=X_{i,2-j},\quad b=(10,20,30).
$$

Let $P=V\odot b$, $Q=P+P$ and $L=\sum_{ij}Q_{ij}$. The reversed view uses origin 2 and strides $[3,-1]$ over the six-element X group. It needs a ticket and a mapping, with no independent data allocation.

$$
P=\begin{bmatrix}30&40&30\\60&100&120\end{bmatrix},\qquad
L=2(30+40+30+60+100+120)=760.
$$

The sum and repeated addition yield $\bar P=2$ everywhere. Only the saved input view and bias are needed for the product derivatives.

$$
\bar X_{i,2-j}=2b_j,\quad
\bar b_j=2\sum_i V_{ij},\qquad
\bar X=\begin{bmatrix}60&40&20\\60&40&20\end{bmatrix},\quad
\bar b=(18,14,10).
$$

Here the test fuses the known scalar seed, doubling, product pullback and reverse scatter into one loop. No full cotangent tensor for P or Q is needed. The earlier tape supports general seeds and targets. This exact schedule applies to this objective and its requested gradients.

### 8.2 Declared lifetimes and resulting placement

| ID | Group | Floats | Lifetime | Offset in floats | Occupied bytes |
|---:|---|---:|---|---:|---|
| 0 | X and reversed V | 6 | $[0,5)$ | 0 | $[0,24)$ |
| 1 | Bias | 3 | $[0,5)$ | 16 | $[64,76)$ |
| 2 | P | 6 | $[1,3)$ | 32 | $[128,152)$ |
| 3 | Q | 6 | $[2,4)$ | 48 | $[192,216)$ |
| 4 | Input gradient | 6 | $[4,6)$ | 32 | $[128,152)$ |
| 5 | Bias gradient | 3 | $[4,6)$ | 48 | $[192,204)$ |

| Step | Live groups | Live floats | Required action |
|---:|---|---:|---|
| 0 | X, bias | 9 | Fill base, create reversed view, release full root |
| 1 | X, bias, P | 15 | Compute product, save view and bias, release normal input tickets |
| 2 | X, bias, P, Q | 21 | Double P and release it |
| 3 | X, bias, Q | 15 | Sum Q into a local scalar and release Q |
| 4 | X, bias, input gradient, bias gradient | 18 | Reuse P and Q ranges, evaluate gradients, release saved readers |
| 5 | Both gradients | 9 | Check results, release exports and rewind |

At the peak, payload is $21\times4=84$ bytes. The plan reserves $54\times4=216$ bytes. Where did the other 132 bytes go? The first three gaps are 10, 13 and 10 elements, respectively. With four simultaneous nonempty ranges each requiring a distinct 16-element start, the fourth begins at offset 48 or later. In this ordering its six elements end at 54.

An equally aligned append-only layout in group order would start the six arrays at 0, 16, 32, 48, 64 and 80. The last three floats end at 83, or 332 bytes. Reuse saves 116 bytes relative to that baseline, about 34.9%. Six unaligned arrays with no reuse would total just 30 floats or 120 bytes. **Alignment can cost more than reuse saves on small tensors.** A production allocator should support natural alignment for tiny scalar data and stricter alignment only for kernels that require it.

A better equal-birth order could place the shorter bias group last among some simultaneous ranges when planning globally. A simple alignment-aware lower bound for $k$ active nonempty groups whose sizes are at most one alignment unit is $(k-1)A+\min_i m_i$. At step 2 this gives 51 floats. Reaching that bound with the entire schedule still requires a consistent global placement. The first-fit result is a reproducible feasible plan.

## 9. Dynamic lifetime checks when the plan meets reality

### 9.1 Delayed completion

Suppose A and B share the same 16-element range. A is live on $[0,2)$ and B on $[2,3)$. At step 0, A is submitted to a device for reading. The host releases its ordinary root. The device still owns a separate in-flight ticket.

```mermaid
flowchart TD
    A["Submit read of A"] --> R["Release host ticket"]
    R --> B["Attempt step 2"]
    B --> D{"Read completed?"}
    D -->|No| H["Return StillLive and keep time unchanged"]
    H --> C["Receive completion and close ticket"]
    C --> B
    D -->|Yes| N["Open B and initialize its range"]
```

In the test, the original first element is 88. A blocked advance preserves both time and value. Attempting to open B early fails. After confirmed completion the session advances, the new group opens and the first element is zero. This demonstrates fail-closed behavior with a simulated event. The code does not invoke a fence or discover completion by polling hardware.

`advance` scans **all** live tickets and rejects crossing any declared end. It can block even when the next range is spatially disjoint. This conservatism catches discrepancies early. The prototype also permits skipping unused steps. It verifies access lifetimes, not that the host executed every required mathematical kernel. A production driver should own the program counter and validate the instruction stream.

### 9.2 Multiple queues and ordering

For asynchronous execution, let $R_i$ be the final readers of group $i$ and $W_j$ the first destructive write of a future group sharing the range. Safe reuse requires

$$
\forall r\in R_i,\qquad \operatorname{complete}(r)\prec\operatorname{begin}(W_j),
$$

where $\prec$ means a proven happens-before relation. It can arise from one ordered queue, an event waited on by another queue, or a completion observed by the host. A smaller host submission index alone is insufficient. When no ordering path exists, allocate separate space or introduce an explicit dependency and measure the cost.

The session is single-threaded. An event callback on another thread must enqueue a completion record for the session owner. An atomic generation counter alone cannot protect a sequence of resolve, check and write. The state may change between those operations. Prefer one scheduler owner per workspace, immutable kernel descriptors and explicit handoff of completed events.

### 9.3 Cache, export and error policy

A released group is no longer accessible through its invalidated tickets. Its bytes may remain in the workspace until a subsequent open clears them. Clearing on open establishes an initialization contract and makes gradient scatter safe. It is not a guarantee that dead bytes are immediately erased. For a full-overwrite kernel, a future plan can elide clearing only after proving every output position is initialized before its first read.

For an output that must outlive this invocation, choose one of three policies. Copy it into persistent storage before release, reserve dedicated caller-owned memory, or extend its interval and keep a live ticket. Never carry a raw workspace slice through rewind. For a failed setup, do not publish the partially built session. During execution, a resource failure returns before that operation's write. Earlier successful operations remain committed. This is per-operation safety, not rollback of the entire graph.

## 10. Integrating with the logical autograd engine

### 10.1 The translation boundary

| Earlier tape concept | Lowered representation | Ownership obligation |
|---|---|---|
| `Id` | Logical value index plus group and layout | Keep gradient identity distinct from storage identity |
| `Tensor.retain` | New independent ticket | Release it once |
| `View.logical` | Parent-coordinate scatter metadata | Keep it separate from the physical view address |
| `Saved.save` | Reader ticket plus a future use of the root group | Verify version before any backward commit |
| `Slot.g` | Planned logical gradient group | Accumulate repeated edges into one destination |
| `gradient` snapshot | Persistent copy or explicit exported group | Do not overwrite it on the next gradient pass |
| `Tape.reset` | Close old owners, then rewind | Refuse if an asynchronous reader is outstanding |

Start by freezing one specific backward request. Mark its active paths and compute the required saved inputs, as in the previous guide. Normalize every view to its root for lifetime planning. Preserve each logical map for differentiation. Emit definitions and uses in the final execution order, including fused kernels, transfer completions and requested exports. Then build and verify offsets. Only now create tickets for execution.

If the user can call backward repeatedly with different targets, one optimized single-use schedule cannot discard arbitrary primals after its first pullback. Choose between a replayable tape whose saved values remain live through the last allowed request, and a one-shot compiled training plan with a fixed target set. An optimizer update must wait until every derivative needing the old parameter version has finished.

### 10.2 Three aliasing pitfalls in training

**Tied parameter.** A single logical weight used twice needs two mathematical contributions and normally one accumulated gradient. Independent tickets for its readers do not imply independent gradient buffers.

**Independent leaves sharing storage.** Two logical variables can read the same data while receiving distinct cotangents. The planner groups their primal readers together. It keeps their gradients separate unless the mathematical API explicitly ties them.

**Saved view of a large parent.** A six-element view of a million-element root keeps the entire root alive. A compact copy can reduce memory if the parent has no other consumers. Let $M$ be the parent capacity and $m$ the saved view capacity. Over the interval after the last ordinary read, the potential reduction is $M-m$ bytes. During the copy both allocations coexist. Evaluate the peak before and after the transformation and include the packing time. Saving a small view by reference can be optimal when another branch already keeps its root live.

### 10.3 Separation from real-time inference

For Relay, compile the model, choose alignments, pack weights and verify the maximum block-size plan on a control worker. Each active stream must have its own mutable workspace and recurrent state. Publish a complete prepared object at a block boundary. Retire an older plan only after every reader acknowledges the generation it finished.

A 64-frame block at 48 kHz permits $64/48000$ seconds, about 1.333 ms for the entire audio graph. The per-sample `write` method below intentionally repeats safety checks. Do not deploy that inner loop directly. Resolve and validate the whole kernel invocation once, run an internal bounded loop, then end the borrow before advancing. Require ranges to remain immovable during that loop. Measure maximum observed latency, high percentiles, missed deadlines, allocations, page faults and lock contention on target hardware.

## 11. Verification record

The complete listing passed **14 tests in Debug and 14 in ReleaseSafe** with Zig 0.15.2 on Linux x86-64. The tests use small deterministic fixtures, a seeded plan generator and independent address-set checks. No device execution or latency benchmark was performed.

| Test group | Evidence |
|---|---|
| Stale, duplicate and foreign handles | A copied token cannot consume an independent owner, even after the old slot is reused |
| Exhaustion | A forced maximum generation retires its slot, maximum content version blocks a write, and a full table rejects a new save |
| Reader lifetime | A reversed saved view survives its base owner, blocks mutation and reports a simulated version change |
| Delayed transfer | A late read prevents advancing into a reused range, and a duplicate completion fails |
| Layout proofs | Same maps, reversals, disjoint interleaving, zero strides, bounds errors and uncertain aliases |
| Exhaustive small domain | 233 valid one-dimensional descriptors over eight elements, 54,289 ordered pairs checked against explicit bit sets |
| Multidimensional writes | 49 stride pairs for a 3 × 3 layout checked against a separate occupancy mask |
| Plan corruption | Stale requirements, inadequate capacity, misalignment, collision and endpoint overflow are rejected |
| Generated plans | 256 schedules of twelve groups each, built twice and checked against a time-by-address occupancy table |
| Event validation | Use before definition, duplicate definition, missing definition and time reversal leave output unchanged |
| Training trace | 256 complete fixed-workspace replays with loss 760, both expected gradients and fresh owners |

In the one-dimensional sweep, origins range from 0 through 8, lengths from 0 through 5 and steps from −3 through 3. Invalid combinations must fail bounds checks. For each valid layout, the independent oracle sets one bit per addressed scalar. A duplicate is detected when the number of set bits is smaller than the logical length. Two sets intersect when their bitwise AND is nonzero. The oracle does not call the production index conversion to calculate those bits.

### Measured metadata sizes

| Type | Bytes on tested target |
|---|---:|
| `Handle` | 24 |
| `Layout` | 144 |
| `Ticket` | 176 |
| `Req` | 16 |
| `Plan` | 784 |
| `Session` including its plan and ticket table | 12,368 |

These are `@sizeOf` results from a separate diagnostic build. The workspace, caller stack and compiler temporaries are additional. The session stores a full layout in every ticket for clarity. In a real model, move immutable layouts into a deduplicated plan table and store compact layout indices in the tickets. Allocate the session once outside the callback. For this tiny example, reporting 216 workspace bytes as the entire runtime footprint would be misleading.

## 12. Complete standalone source

| Extracted lines | Component |
|---|---|
| 1–98 | Signed layout validation, index conversion and span metadata |
| 99–165 | Pairwise alias classifier and injectivity proof |
| 166–258 | Requirements, deterministic placement, verifier and lower bound |
| 259–406 | Tickets, versions, session operations and test helpers |
| 407–615 | Ownership, alias and planning tests |
| 616–747 | Event derivation, full replay and additional layout tests |

```zig
const std = @import("std");
const R = 8;
const E = error{ Rank, Overflow, Bounds, Shape };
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
};
const T = std.testing;
fn magnitude(x: isize) usize {
    return @abs(x);
}
fn gcd(x: usize, y: usize) usize {
    var a = x;
    var b = y;
    while (b != 0) {
        const c = a % b;
        a = b;
        b = c;
    }
    return a;
}
const Proof = struct {
    lo: usize,
    hi: usize,
    step: usize,
    // Precondition: checked and nonempty.
    fn of(l: Layout) Proof {
        var lo: isize = l.origin;
        var hi = lo;
        var g: usize = 0;
        for (0..l.rank) |i| {
            if (l.d[i] <= 1) continue;
            const span = @as(isize, @intCast(l.d[i] - 1)) * l.s[i];
            if (span < 0) lo += span else hi += span;
            g = gcd(g, magnitude(l.s[i]));
        }
        return .{ .lo = @intCast(lo), .hi = @intCast(hi), .step = g };
    }
};
pub const Relation = enum { disjoint, same_map, overlap, unknown };
const max_pairs = 4096;
fn same(a: Layout, b: Layout) bool {
    if (a.origin != b.origin or a.rank != b.rank) return false;
    for (0..a.rank) |i| if (a.d[i] != b.d[i] or
        (a.d[i] > 1 and a.s[i] != b.s[i])) return false;
    return true;
}
// Both layouts are relative to the same allocation, in f32 elements.
pub fn classify(a: Layout, b: Layout, cap: usize) !Relation {
    try a.check(cap);
    try b.check(cap);
    const n = try a.count();
    const m = try b.count();
    if (n == 0 or m == 0) return .disjoint;
    if (same(a, b)) return .same_map;
    const x = Proof.of(a);
    const y = Proof.of(b);
    if (x.hi < y.lo or y.hi < x.lo) return .disjoint;
    const d = gcd(x.step, y.step);
    if (d != 0 and x.lo % d != y.lo % d) return .disjoint;
    if (x.lo == y.lo or x.hi == y.hi) return .overlap;
    if (n > max_pairs / m) return .unknown;
    for (0..n) |i| for (0..m) |j| {
        if (a.pos(i) == b.pos(j)) return .overlap;
    };
    return .disjoint;
}
// True is a proof. False may reflect a conservative rejection.
pub fn writable(l: Layout, cap: usize) !bool {
    try l.check(cap);
    const n = try l.count();
    if (n <= 1) return true;
    var order: [R]usize = undefined;
    var len: usize = 0;
    for (0..l.rank) |i| {
        if (l.d[i] <= 1) continue;
        if (l.s[i] == 0) return false;
        var j = len;
        while (j > 0 and magnitude(l.s[order[j - 1]]) > magnitude(l.s[i])) : (j -= 1)
            order[j] = order[j - 1];
        order[j] = i;
        len += 1;
    }
    var width: usize = 0;
    for (order[0..len]) |i| {
        const stride = magnitude(l.s[i]);
        if (stride <= width) {
            if (n > max_pairs / n) return false;
            for (0..n) |j| for (0..j) |k| {
                if (l.pos(j) == l.pos(k)) return false;
            };
            return true;
        }
        width += stride * (l.d[i] - 1);
    }
    return true;
}
const groups = 32;
const tickets = 64;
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
pub const Plan = struct {
    n: usize = 0,
    req: [groups]Req = @splat(.{ .count = 0, .birth = 0, .end = 0 }),
    offset: [groups]usize = @splat(0),
    peak: usize = 0,
    pub fn build(rs: []const Req) !Plan {
        if (rs.len > groups) return error.TooManyGroups;
        var p = Plan{ .n = rs.len };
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
    pub fn verify(p: *const Plan, rs: []const Req, capacity: usize) !void {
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
    pub fn lowerBound(p: *const Plan) !usize {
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
pub const Handle = struct { domain: u64, slot: u8, generation: u64 };
const Kind = enum { root, view, saved, flight };
const Ticket = struct {
    generation: u64 = 1,
    active: bool = false,
    retired: bool = false,
    group: usize = 0,
    kind: Kind = .root,
    version: u64 = 0,
    layout: Layout = .{},
};
pub const Session = struct {
    domain: u64,
    plan: Plan,
    mem: []align(64) f32,
    now: u32 = 0,
    opened: [groups]bool = @splat(false),
    versions: [groups]u64 = @splat(0),
    table: [tickets]Ticket = @splat(.{}),

    pub fn init(domain: u64, p: *const Plan, rs: []const Req, mem: []align(64) f32) !Session {
        if (domain == 0) return error.BadDomain;
        try p.verify(rs, mem.len);
        return .{ .domain = domain, .plan = p.*, .mem = mem };
    }
    fn resolve(s: *const Session, h: Handle) !*const Ticket {
        if (h.domain != s.domain or h.slot >= tickets) return error.InvalidHandle;
        const t = &s.table[h.slot];
        if (!t.active or t.generation != h.generation) return error.InvalidHandle;
        return t;
    }
    fn issue(s: *Session, id: usize, k: Kind, l: Layout) !Handle {
        for (&s.table, 0..) |*t, i| {
            if (t.active or t.retired) continue;
            t.* = .{ .active = true, .generation = t.generation, .group = id, .kind = k, .layout = l, .version = s.versions[id] };
            return .{ .domain = s.domain, .slot = @intCast(i), .generation = t.generation };
        }
        return error.TableFull;
    }
    fn data(s: *const Session, g: usize) []f32 {
        return s.mem[s.plan.offset[g]..][0..s.plan.req[g].count];
    }
    pub fn open(s: *Session, g: usize) !Handle {
        if (g >= s.plan.n) return error.BadGroup;
        const r = s.plan.req[g];
        if (s.now != r.birth) return error.WrongStep;
        if (s.opened[g]) return error.AlreadyOpened;
        const h = try s.issue(g, .root, try Layout.dense(&.{r.count}));
        s.opened[g] = true;
        @memset(s.data(g), 0);
        return h;
    }
    // A view is created from a full-storage root only.
    pub fn view(s: *Session, h: Handle, l: Layout) !Handle {
        const t = try s.resolve(h);
        if (t.kind != .root) return error.NotRoot;
        try l.check(s.plan.req[t.group].count);
        return s.issue(t.group, .view, l);
    }
    pub fn retain(s: *Session, h: Handle) !Handle {
        const t = try s.resolve(h);
        if (t.kind != .root and t.kind != .view) return error.WrongKind;
        return s.issue(t.group, t.kind, t.layout);
    }
    fn pin(s: *Session, h: Handle, k: Kind) !Handle {
        const t = try s.resolve(h);
        if (t.kind != .root and t.kind != .view) return error.WrongKind;
        return s.issue(t.group, k, t.layout);
    }
    pub fn save(s: *Session, h: Handle) !Handle {
        return s.pin(h, .saved);
    }
    pub fn submitRead(s: *Session, h: Handle) !Handle {
        return s.pin(h, .flight);
    }
    fn close(s: *Session, h: Handle, flight: bool) !void {
        const t = try s.resolve(h);
        if ((t.kind == .flight) != flight) return error.WrongKind;
        const p = &s.table[h.slot];
        p.active = false;
        if (p.generation == std.math.maxInt(u64)) p.retired = true else p.generation += 1;
    }
    pub fn release(s: *Session, h: Handle) !void {
        try s.close(h, false);
    }
    // Called only by the trusted event adapter after actual completion.
    pub fn complete(s: *Session, h: Handle) !void {
        try s.close(h, true);
    }
    pub fn advance(s: *Session, step: u32) !void {
        if (step < s.now) return error.TimeReversal;
        for (&s.table) |*t| if (t.active and s.plan.req[t.group].end <= step) return error.StillLive;
        s.now = step;
    }
    pub fn rewind(s: *Session) !void {
        for (&s.table) |*t| if (t.active) return error.StillLive;
        s.now = 0;
        s.opened = @splat(false);
        s.versions = @splat(0);
    }
    pub fn read(s: *const Session, h: Handle, j: usize) !f32 {
        const t = try s.resolve(h);
        if (t.kind == .flight) return error.WrongKind;
        if (t.kind == .saved and t.version != s.versions[t.group]) return error.Modified;
        if (j >= try t.layout.count()) return error.Bounds;
        return s.data(t.group)[t.layout.pos(j)];
    }
    fn writeCheck(s: *Session, h: Handle) !*const Ticket {
        const t = try s.resolve(h);
        if (t.kind != .root and t.kind != .view) return error.WrongKind;
        const cap = s.plan.req[t.group].count;
        if (!try writable(t.layout, cap)) return error.NonInjective;
        for (&s.table, 0..) |*other, i| {
            if (!other.active or i == h.slot or other.group != t.group) continue;
            if (other.kind == .saved or other.kind == .flight) return error.Pinned;
            if (try classify(t.layout, other.layout, cap) != .disjoint) return error.Aliased;
        }
        return t;
    }
    pub fn write(s: *Session, h: Handle, j: usize, v: f32) !void {
        const t = try s.writeCheck(h);
        if (j >= try t.layout.count()) return error.Bounds;
        s.versions[t.group] = try std.math.add(u64, s.versions[t.group], 1);
        s.data(t.group)[t.layout.pos(j)] = v;
    }
    pub fn scale(s: *Session, h: Handle, alpha: f32) !void {
        const t = try s.writeCheck(h);
        const n = try t.layout.count();
        if (n == 0) return;
        s.versions[t.group] = try std.math.add(u64, s.versions[t.group], 1);
        const d = s.data(t.group);
        for (0..n) |j| d[t.layout.pos(j)] *= alpha;
    }
};
fn line(origin: isize, n: usize, stride: isize) !Layout {
    var l = try Layout.dense(&.{n});
    l.origin = origin;
    l.s[0] = stride;
    return l;
}
fn req(n: usize, b: u32, e: u32) Req {
    return .{ .count = n, .birth = b, .end = e };
}
fn one(mem: []align(64) f32, domain: u64) !Session {
    const rs = [_]Req{req(mem.len, 0, 1)};
    const p = try Plan.build(&rs);
    return Session.init(domain, &p, &rs, mem);
}
test "copy is one ticket, retain is another, stale and foreign handles" {
    var mem: [16]f32 align(64) = undefined;
    var mem2: [16]f32 align(64) = undefined;
    var s = try one(&mem, 1);
    var other = try one(&mem2, 2);
    const a = try s.open(0);
    const copy = a;
    const b = try s.retain(a);
    try T.expectError(error.InvalidHandle, other.read(a, 0));
    try T.expectError(error.Aliased, s.write(a, 0, 3));
    try s.release(a);
    const c = try s.retain(b);
    try T.expect(c.slot == a.slot and c.generation != a.generation);
    try T.expectError(error.InvalidHandle, s.release(copy));
    try s.release(c);
    try s.write(b, 0, 3);
    try T.expectEqual(@as(f32, 3), try s.read(b, 0));
    try s.release(b);
    try s.rewind();
    const d = try s.open(0);
    try T.expectError(error.InvalidHandle, s.read(b, 0));
    try T.expectEqual(@as(f32, 0), try s.read(d, 0));
    try s.release(d);
}
test "retire on generation overflow and reject version wrap" {
    var mem: [1]f32 align(64) = undefined;
    var s = try one(&mem, 3);
    s.table[0].generation = std.math.maxInt(u64);
    const a = try s.open(0);
    s.versions[0] = std.math.maxInt(u64);
    try T.expectError(error.Overflow, s.write(a, 0, 7));
    try T.expectEqual(@as(f32, 0), try s.read(a, 0));
    try s.release(a);
    try s.rewind();
    const b = try s.open(0);
    try T.expect(b.slot == 1 and s.table[0].retired);
    try s.release(b);
}
test "exhaustion never consumes another owner" {
    var mem: [4]f32 align(64) = undefined;
    var s = try one(&mem, 4);
    var hs: [tickets]Handle = undefined;
    hs[0] = try s.open(0);
    for (1..tickets) |i| hs[i] = try s.retain(hs[0]);
    try T.expectError(error.TableFull, s.save(hs[0]));
    for (hs) |h| try s.release(h);
    try s.rewind();
}
test "saved tensor keeps view alive, blocks writing and validates version" {
    var mem: [6]f32 align(64) = undefined;
    var s = try one(&mem, 5);
    const a = try s.open(0);
    try s.write(a, 5, 19);
    const v = try s.view(a, try line(5, 3, -1));
    const saved = try s.save(v);
    try s.release(v);
    try T.expectError(error.Pinned, s.scale(a, 2));
    try s.release(a);
    try T.expectEqual(@as(f32, 19), try s.read(saved, 0));
    try T.expectError(error.StillLive, s.advance(1));
    s.versions[0] += 1; // simulate a foreign write barrier
    try T.expectError(error.Modified, s.read(saved, 0));
    try s.release(saved);
    try s.advance(1);
}
test "late device read delays reuse without advancing time" {
    const rs = [_]Req{ req(16, 0, 2), req(16, 2, 3) };
    const p = try Plan.build(&rs);
    var mem: [16]f32 align(64) = undefined;
    var s = try Session.init(6, &p, &rs, &mem);
    const a = try s.open(0);
    try s.write(a, 0, 88);
    const f = try s.submitRead(a);
    try T.expectError(error.Pinned, s.write(a, 0, 77));
    try s.release(a);
    try s.advance(1);
    try T.expectError(error.WrongKind, s.release(f));
    try T.expectError(error.StillLive, s.advance(2));
    try T.expect(s.now == 1 and mem[0] == 88);
    try T.expectError(error.WrongStep, s.open(1));
    try s.complete(f);
    try T.expectError(error.InvalidHandle, s.complete(f));
    try s.advance(2);
    const b = try s.open(1);
    try T.expectEqual(@as(f32, 0), try s.read(b, 0));
    try s.release(b);
}
test "strided disjoint views can write after full owner release" {
    var mem: [12]f32 align(64) = undefined;
    var s = try one(&mem, 7);
    const root = try s.open(0);
    const even = try s.view(root, try line(0, 6, 2));
    const odd = try s.view(root, try line(11, 6, -2));
    try T.expectError(error.Aliased, s.write(even, 0, 5));
    try s.release(root);
    try s.write(even, 2, 7);
    try s.write(odd, 0, 3);
    try s.scale(odd, 2);
    try T.expect(mem[4] == 7 and mem[11] == 6);
    try s.release(even);
    try s.release(odd);
}
test "same, overlap, bounds, unknown and zero-stride" {
    const a = try line(0, 5, 1);
    try T.expectEqual(Relation.same_map, try classify(a, a, 5));
    try T.expectEqual(Relation.overlap, try classify(a, try line(4, 5, -1), 5));
    try T.expectError(error.Bounds, classify(a, try line(2, 4, -1), 5));
    try T.expectEqual(Relation.unknown, try classify(try line(0, 100, 2), try line(1, 100, 3), 300));
    try T.expectEqual(Relation.disjoint, try classify(try line(1, 100, 2), try line(0, 100, 2), 200));
    var m = try Layout.dense(&.{ 2, 2 });
    m.s[0] = 1;
    try T.expect(!try writable(m, 4));
    var mem: [4]f32 align(64) = undefined;
    var s = try one(&mem, 8);
    const x = try s.open(0);
    const y = try s.view(x, try line(1, 4, 0));
    try s.release(x);
    try T.expectError(error.NonInjective, s.scale(y, 2));
    try s.release(y);
}
test "enumerate all bounded small 1D pairs independently" {
    const Case = struct { l: Layout, bits: u16 };
    var cases: [512]Case = undefined;
    var count: usize = 0;
    for (0..9) |o| for (0..6) |n| for (0..7) |u| {
        const stride = @as(isize, @intCast(u)) - 3;
        const start: isize = @intCast(o);
        var bits: u16 = 0;
        var valid = true;
        for (0..n) |j| {
            const p = start + stride * @as(isize, @intCast(j));
            if (p < 0 or p >= 8) {
                valid = false;
                break;
            }
            bits |= @as(u16, 1) << @intCast(p);
        }
        const l = try line(start, n, stride);
        if (!valid) {
            try T.expectError(error.Bounds, l.check(8));
            continue;
        }
        try T.expectEqual(@popCount(bits) == n, try writable(l, 8));
        cases[count] = .{ .l = l, .bits = bits };
        count += 1;
    };
    for (cases[0..count]) |a| for (cases[0..count]) |b| {
        const rel = try classify(a.l, b.l, 8);
        try T.expect(rel != .unknown);
        try T.expectEqual(a.bits & b.bits == 0, rel == .disjoint);
    };
}
test "planning with saved uses, partial capacity and corrupted offsets" {
    var rs = [_]Req{ req(16, 0, 2), req(32, 1, 4), req(16, 2, 4) };
    const base = try Plan.build(&rs);
    try T.expect(base.peak == 48 and base.offset[2] == 0);
    try rs[0].through(3);
    try T.expectError(error.PlanMismatch, base.verify(&rs, 64));
    var p = try Plan.build(&rs);
    try T.expect(p.peak == 64 and try p.lowerBound() == 64);
    try T.expectError(error.WorkspaceTooSmall, p.verify(&rs, 63));
    p.offset[2] = 1;
    try T.expectError(error.Alignment, p.verify(&rs, 64));
    p.offset[2] = 0;
    try T.expectError(error.Collision, p.verify(&rs, 64));
    try T.expectError(error.Overflow, rs[0].through(std.math.maxInt(u32)));
}
test "empty groups, gaps, unsorted inputs, step boundaries" {
    const rs = [_]Req{ req(3, 1, 2), req(1, 0, 2), req(0, 0, 1), req(8, 2, 3) };
    const p = try Plan.build(&rs);
    try T.expectEqualSlices(usize, &.{ 16, 0, 0, 0 }, p.offset[0..4]);
    try T.expect(p.peak == 19 and try p.lowerBound() == 8);
    var mem: [19]f32 align(64) = undefined;
    var s = try Session.init(9, &p, &rs, &mem);
    const h = try s.open(2);
    try T.expectError(error.Bounds, s.read(h, 0));
    try T.expectError(error.AlreadyOpened, s.open(2));
    try s.release(h);
    try s.advance(1);
    try T.expectError(error.TimeReversal, s.advance(0));
    try T.expectError(error.BadInterval, Plan.build(&.{req(1, 2, 2)}));
}
test "generated plans versus independent time by address occupancy" {
    var rng = std.Random.DefaultPrng.init(2026);
    const random = rng.random();
    for (0..256) |_| {
        var rs: [12]Req = undefined;
        for (&rs) |*r| {
            const b = random.uintLessThan(u32, 8);
            r.* = req(random.uintLessThan(usize, 33), b, b + 1 + random.uintLessThan(u32, 5));
        }
        const p = try Plan.build(&rs);
        const q = try Plan.build(&rs);
        try T.expectEqualDeep(p, q);
        try T.expect(p.peak <= 576 and p.peak >= try p.lowerBound());
        for (0..13) |step| {
            var busy: [576]bool = @splat(false);
            for (rs, 0..) |r, i| {
                if (step < r.birth or step >= r.end) continue;
                for (p.offset[i]..p.offset[i] + r.count) |j| {
                    try T.expect(!busy[j]);
                    busy[j] = true;
                }
            }
        }
    }
}

// A single serial producer per group. A save or export includes its final
// consumer as a use. Views are normalized to root group IDs before entry.
const LifeEvent = union(enum) {
    define: struct { group: usize, count: usize },
    use: usize,
};
pub const Event = struct { step: u32, what: LifeEvent };
pub fn derive(events: []const Event, out: []Req) !void {
    if (out.len > groups) return error.TooManyGroups;
    var work: [groups]Req = undefined;
    var seen: [groups]bool = @splat(false);
    var last: u32 = 0;
    for (events) |e| {
        if (e.step < last) return error.TimeReversal;
        last = e.step;
        switch (e.what) {
            .define => |v| {
                if (v.group >= out.len) return error.BadGroup;
                if (seen[v.group]) return error.Duplicate;
                const r = req(v.count, e.step, try std.math.add(u32, e.step, 1));
                try r.valid();
                work[v.group] = r;
                seen[v.group] = true;
            },
            .use => |g| {
                if (g >= out.len) return error.BadGroup;
                if (!seen[g]) return error.BeforeBirth;
                try work[g].through(e.step);
            },
        }
    }
    for (seen[0..out.len]) |ok| if (!ok) return error.Missing;
    @memcpy(out, work[0..out.len]);
}
fn def(t: u32, i: usize, n: usize) Event {
    return .{ .step = t, .what = .{ .define = .{ .group = i, .count = n } } };
}
fn useAt(t: u32, i: usize) Event {
    return .{ .step = t, .what = .{ .use = i } };
}
test "reject invalid schedules before publication" {
    var rs = [_]Req{req(7, 1, 2)};
    try T.expectError(error.BeforeBirth, derive(&.{useAt(0, 0)}, &rs));
    try T.expectError(error.Duplicate, derive(&.{ def(0, 0, 3), def(1, 0, 4) }, &rs));
    try T.expectError(error.Missing, derive(&.{}, &rs));
    try T.expectError(error.TimeReversal, derive(&.{ def(2, 0, 1), useAt(1, 0) }, &rs));
    try T.expect(rs[0].count == 7);
}
test "autograd trace, 256 deterministic forward and backward replays" {
    const events = [_]Event{
        def(0, 0, 6), def(0, 1, 3),
        useAt(1, 0),  useAt(1, 1),
        def(1, 2, 6), useAt(2, 2),
        useAt(2, 2),  def(2, 3, 6),
        useAt(3, 3),  useAt(4, 0),
        useAt(4, 1),  def(4, 4, 6),
        def(4, 5, 3), useAt(5, 4),
        useAt(5, 5),
    };
    var rs: [6]Req = undefined;
    try derive(&events, &rs);
    const p = try Plan.build(&rs);
    try T.expectEqualSlices(usize, &.{ 0, 16, 32, 48, 32, 48 }, p.offset[0..6]);
    try T.expect(p.peak == 54 and try p.lowerBound() == 21);
    var mem: [54]f32 align(64) = undefined;
    var s = try Session.init(10, &p, &rs, &mem);
    var reversed = try Layout.dense(&.{ 2, 3 });
    reversed.origin = 2;
    reversed.s[1] = -1;
    for (0..256) |_| {
        const x = try s.open(0);
        const b = try s.open(1);
        for (0..6) |i| try s.write(x, i, @floatFromInt(i + 1));
        for (0..3) |i| try s.write(b, i, @floatFromInt(10 * (i + 1)));
        const v = try s.view(x, reversed);
        try s.release(x);
        try s.advance(1);
        const product = try s.open(2);
        for (0..6) |i| try s.write(product, i, (try s.read(v, i)) * (try s.read(b, i % 3)));
        const sv = try s.save(v);
        const sb = try s.save(b);
        try s.release(v);
        try s.release(b);
        try s.advance(2);
        const q = try s.open(3);
        for (0..6) |i| try s.write(q, i, 2 * try s.read(product, i));
        try s.release(product);
        try s.advance(3);
        var loss: f32 = 0;
        for (0..6) |i| loss += try s.read(q, i);
        try T.expectEqual(@as(f32, 760), loss);
        try s.release(q);
        try s.advance(4);
        const dx = try s.open(4);
        const db = try s.open(5);
        for (0..6) |i| {
            const c = i % 3;
            try s.write(dx, reversed.pos(i), 2 * try s.read(sb, c));
            try s.write(db, c, try s.read(db, c) + 2 * try s.read(sv, i));
        }
        try s.release(sv);
        try s.release(sb);
        try s.advance(5);
        for ([_]f32{ 60, 40, 20, 60, 40, 20 }, 0..) |a, i| try T.expectEqual(a, try s.read(dx, i));
        for ([_]f32{ 18, 14, 10 }, 0..) |a, i| try T.expectEqual(a, try s.read(db, i));
        try s.release(dx);
        try s.release(db);
        try s.rewind();
    }
}
test "bounded two-dimensional injectivity and large uncertainty" {
    for (0..7) |i| for (0..7) |j| {
        var l = try Layout.dense(&.{ 3, 3 });
        l.s[0] = @as(isize, @intCast(i)) - 3;
        l.s[1] = @as(isize, @intCast(j)) - 3;
        l.origin = 12;
        var mask: u32 = 0;
        for (0..3) |r| for (0..3) |c| {
            const pos = 12 + @as(isize, @intCast(r)) * l.s[0] + @as(isize, @intCast(c)) * l.s[1];
            mask |= @as(u32, 1) << @intCast(pos);
        };
        try T.expectEqual(@popCount(mask) == 9, try writable(l, 25));
    };
    var mem: [300]f32 align(64) = undefined;
    var s = try one(&mem, 11);
    const h = try s.open(0);
    const a = try s.view(h, try line(0, 100, 2));
    const b = try s.view(h, try line(1, 100, 3));
    try s.release(h);
    try T.expectError(error.Aliased, s.scale(a, 2));
    try s.release(a);
    try s.release(b);
}
```

## 13. Production migration and acceptance gates

### 13.1 Preserve the verifier as the reference

The primary optimization is to move repeated proofs out of hot loops. Keep this small implementation as an oracle. Compile immutable descriptors containing root group, normalized logical shape, validated min/max, stride gcd, destination injectivity and alignment class. Cache proofs only when their input metadata is immutable. Recheck external binding addresses, sizes and possible alias relationships on every rebind.

For aligned vector access, base alignment is insufficient. With scalar width $w$, vector alignment $A$ and effective origin $o$, require $(B+w(a+o))\bmod A=0$. For successive rows, also require $w\,s_{\mathrm{row}}\bmod A=0$ when the kernel assumes every row begins aligned. A 64-byte-aligned root sliced by one FP32 element starts four bytes later. Choose an unaligned kernel or explicitly pack it.

### 13.2 Progressively replace slow paths

| Stage | Change | Acceptance test |
|---|---|---|
| 1 | Introduce a trusted domain registry and opaque session wrapper | Recreate a session in the same memory, reject all prior handles |
| 2 | Separate immutable layout IDs from live ticket metadata | Preserve the bit-set oracle results and reduce measured session bytes |
| 3 | Cache validated kernel bindings for the duration of one invocation | Compare every result with checked scalar access and reject stale bindings |
| 4 | Add a per-group list of active tickets and a free-slot queue | Randomized retain, release and rewind traces agree with the full-table scan |
| 5 | Support per-buffer alignment and best-fit placement | Compare peak bytes, alignment waste and preparation time on actual traces |
| 6 | Lower an actual captured backward schedule into events | Match every requested gradient, including duplicate operands and saved frozen weights |
| 7 | Introduce real backend completion events | Force out-of-order completions and cancellation. No reuse before final acknowledgement |
| 8 | Harden the prepared audio runner | No allocation or lock on replay, bounded shape checks, independent stream state and measured deadline margin |

### 13.3 Debug instrumentation worth keeping

Record the group ID, slot, generation, content version, operation, time step and range for every lifetime transition in a fixed-capacity diagnostic ring. When a step is blocked, report the oldest outstanding ticket and its kind. When a write is rejected, record whether the reason was a saved reader, an actual intersecting address, or an incomplete alias proof. Drain the ring away from real-time execution.

In debug builds, poison retired spans only after the final reader completes and before reuse. Verify that live aliases never observe the poison. Add a guard region around the workspace and compare unchanged guard bytes after randomized runs. A pool or arena can conceal a dangling logical access because the underlying allocation is still mapped. Generation checks and poisoned spans catch different errors.

### 13.4 Final architecture decision

Keep mathematical identity in the tape, alias proofs in the layout layer, lifetimes in the execution schedule and ownership checks in the session. An optimization may reuse bytes only when the plan proves the old and new lifetimes compatible **and** the session confirms that every required old reader has finished. When either condition is uncertain, keep the workspaces separate or return a recoverable error before the write.
