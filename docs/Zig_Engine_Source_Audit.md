# A native Zig engine for training and predictable inference

**Source audit of ZGML, Zigrad, ZML, GGML and Tinygrad**  
31 December 2026 · Architecture decision record · Baseline from `ZML_Tensor_Runtime.md`

## 1. Decision

**Keep the existing Zig layout and scalar kernels. Build the next increment around logical gradients and explicit lifetimes.** The first production boundary should be a small, immutable CPU execution plan that can run with caller-provided storage. Keep graph construction, automatic differentiation and device compilation outside that boundary.

Two experiments changed the order of work. The standalone backward call can use a different operand value from the one used for forward. A two-element view can also cause two full parent-sized gradient allocations. Faster SIMD would speed up parts of the existing path while leaving both problems intact. Section 10 includes a tested Zig extension addressing the local cases. Section 11 contains the reproduction probes.

| Reference | Adopt the mechanism | Change it for our engine | Build ourselves |
|---|---|---|---|
| ZGML | Primitive graph, explicit view rules, fusion legality checks | Keep last-axis-fastest ordering, make copies visible | Typed view records and an explainable CPU plan |
| Zigrad | Eager local derivatives, dependency accounting, separate scratch | Replace implicit scratch replacement and hot locks with prepared storage | Indexed tape with per-input save masks and gradient destinations |
| ZML | Separate logical tensors, concrete buffers and executable calls | Make donation fallible and explicit at the API boundary | Native CPU runner and optional compiler adapter |
| GGML | Count consumers and views separately, reserve before execution | Treat exported values, pins and outstanding work as independent blockers | Fixed-capacity workspace planner with no automatic growth during replay |
| Tinygrad | Reverse only relevant edges, lower writes into ordered states, plan after scheduling | Use typed Zig passes and checked plan guards | Versioned effect model, small rewrite set and reproducible plan reports |

**What to defer.** A GPU compiler, a general symbolic algebra system, a second automatic differentiation engine and a large custom allocator can wait. Keep an ordinary allocator for eager use until traces identify a recurring allocation problem. Implement the fixed workspace first because it gives a directly testable contract for Relay.

### Evidence and scope

The audit used full source archives retrieved at the following GitHub HEAD revisions. Each code link points to an immutable revision and line range. Dates are Git committer dates in UTC. These are snapshots, not a promise about later releases. The license column describes the root file only. Review individual notices and dependencies before reusing code.

| Project | Commit | UTC date | Root notice |
|---|---|---|---|
| ZGML | [`d6a98d6fe610d8ad4437dd586b855c5ea392a2b1`](https://github.com/candrewlee14/zgml/commit/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1) | 2026-04-27 | [MIT](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/LICENSE) |
| Zigrad | [`3f9f9496185977fb07832a066221823fe2862acd`](https://github.com/Marco-Christiani/Zigrad/commit/3f9f9496185977fb07832a066221823fe2862acd) | 2026-09-24 | [LGPL v3 text](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/LICENSE) |
| ZML | [`5816e84561a1dfa314e8cf8c4b5cb136fa549e34`](https://github.com/zml/zml/commit/5816e84561a1dfa314e8cf8c4b5cb136fa549e34) | 2026-12-24 | [Apache 2.0](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/LICENSE) |
| GGML | [`f60c9ab38a8d62bbc237960727709361c9bbb0fe`](https://github.com/ggml-org/ggml/commit/f60c9ab38a8d62bbc237960727709361c9bbb0fe) | 2026-12-31 | [MIT](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/LICENSE) |
| Tinygrad | [`b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf`](https://github.com/tinygrad/tinygrad/commit/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf) | 2026-12-31 | [MIT terms](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/LICENSE) |

**Evidence labels.** “Observed” describes selected source paths. “Ran” describes local execution. “Proposed” describes a design choice for our runtime. No performance ranking follows from these tests. Source review targeted layout, ownership, differentiation, scheduling, memory reuse and execution. It did not cover every backend, file or operator.

| Subject | Executed locally on Linux x86-64 | Limits |
|---|---|---|
| Our prototype | Extracted the supplied module, checked it against the working copy, ran its 13 tests and two diagnostic probes. Added three extension tests | Single-threaded FP32 |
| ZGML | Zig 0.16.0 metadata probe plus five filtered test-runner entries with BLAS and WebGPU disabled | Four named behaviors and one imported test block |
| Zigrad | Zig 0.15.2 standalone shape-module probe | No full training or device build |
| ZML | Inspected compiler, shapes, buffers, executable wrapper and tests | Static only. Bazel was unavailable. No PJRT execution |
| GGML | Built `ggml-base` in Release and executed a C allocation probe on CPU buffers | No numerical CPU kernel timing |
| Tinygrad | Python 3.12.16 with `DEV=PYTHON`, reversed multiply, differentiation and empty broadcast | Native CPU path requested an unavailable Clang. The Python backend tests semantics only |

Toolchain differences matter. Compare [build.zig.zon L1–9](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/build.zig.zon#L1-L9) and [build.zig.zon L1–10](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/build.zig.zon#L1-L10) with [MODULE.bazel L137–148](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/MODULE.bazel#L137-L148). ZGML declares 0.16.0 as its minimum, Zigrad declares 0.14.0 and ZML's build pins 0.17.1. Keep our tested 0.15.2 baseline while evaluating designs in isolated checkouts. Minimum version declarations do not establish compatibility with every later Zig version.

## 2. Findings in our own code

Line numbers here refer to the first Zig block extracted from the supplied runtime guide. The source is 566 lines. Preserve these results as regression fixtures.

### 2.1 Forward identity is missing from the derivative call

**Ran.** For $f=x y$, with $x=2,y=3$, forward returned 6. I then set $x=7$ and called `backward` with upstream gradient 1. It returned $\bar y=7$. Differentiating the original evaluation would give 2.

This follows the existing API contract. `run` returns an independent tensor without a record of its inputs. `backward` rebuilds a plan from whatever arguments are supplied now. `Saved` already provides a retained owner and version check, but the two entry points do not connect it to an operation. See `set` and `Saved` at lines 197–215 and `run` through `backward` at 274–315.

**Proposed.** Keep stateless local differentiation for explicit mathematical queries. Expose a separate training call returning a recorded value. Save required input owners before publication, verify all versions before modifying any gradient, then accumulate. If a forward record is invalid, return an error before committing any results. A retained reference prevents normal writes under the current uniqueness rule. A version check also detects sanctioned external writes that increment the version. Neither protects against an untracked raw pointer.

### 2.2 The current gradient coordinate system can dominate memory

**Ran.** Allocate $2^{20}$ floats, slice the first two, and call `backward(add,v,v,g)`. Both returned gradients are sized by `st.data.len`. Two FP32 buffers therefore occupy

$$
2\cdot 1{,}048{,}576\cdot4=8{,}388{,}608\ \text{bytes}.
$$

For the two *logical operands* only $2\cdot2\cdot4=16$ bytes are required. The extension below produced 16 bytes of gradient payload. That figure excludes the retained 4 MiB parent, output, headers and any final leaf accumulator. If a dense parent gradient is requested, allocate it once and scatter the summed contributions. A sparse or delayed scatter may avoid that allocation when the parent is frozen or only the view is a target.

The distinction is semantic. For $v=P x$, the binary operation returns $\bar v$. The view rule computes $\bar x=P^T\bar v$. The original API directly returns a physical contribution to $\bar x$. Running the same view rule afterward would reverse or reduce it twice. Give the two types separate names in production.

### 2.3 Measure metadata before growing the graph

**Ran.** On this target `@sizeOf(Layout)=144`, `Tensor=152`, `Storage=48` and `Plan=480` bytes. These are object sizes, not evidence that the compiler copies that many bytes on each call. Persisting 100,000 full binary plans would consume 48,000,000 bytes before edges, gradients or payloads. Most nodes need only IDs until lowering.

**Proposed.** Keep full layouts in a graph-owned table. Use a 32-bit index for each graph-local value, layout and node. Bounds-check counts before narrowing. Store compact spans for operands and saved data. Expand a full stride plan only for executable kernels. Do not cache an owning `Tensor` record by plain assignment. Zig assignment does not retain storage.

### 2.4 What already works

- Keep the signed min/max span check, checked shape arithmetic and scalar versus empty distinction. Preserve the existing singleton-to-zero broadcast rule.
- Keep `runInto` as the conservative public writer. It rejects shared, noncontiguous and input-aliasing outputs. The exhausted-allocator test covers reuse for this API.
- Keep the generic mixed-radix scalar loop as an oracle. At line 272 it performs indirect dispatch and both coordinate decompositions inside the loop. Specialize only after parity coverage.
- Keep explicit materialization. The current `reshape` rejects layouts outside its supported contiguous case. Add a separately named copy-permitting operation.
- Change `Spec.needs_values` to a per-result, per-operand save contract. The current generic loop loads both values even for addition, whose derivative needs neither.

## 3. ZGML • Build a graph with a small mathematical vocabulary

### Observed execution path

1. [src/op.zig L1–44](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/op.zig#L1-L44) defines primitive tags. [src/tensor.zig L17–31](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor.zig#L17-L31) places producer information on the tensor. The user API can express composite operations without making every convenience method a primitive.
2. [src/tensor.zig L175–205](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor.zig#L175-L205) sets the first stride to one, fills successive pitches and chooses owned versus borrowed data. [src/tensor/api.zig L72–96](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor/api.zig#L72-L96) creates structural views sharing data while preserving an operand link and separate gradient metadata. Ordinary unary paths can allocate result storage during graph construction. Lazy evaluation does not imply fully deferred memory placement.
3. [src/graph.zig L1293–1326](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/graph.zig#L1293-L1326) inserts visited nodes before traversing sources. That handles shared subgraphs. [src/graph.zig L184–223](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/graph.zig#L184-L223) traverses the original forward range in reverse to build derivatives, then traces parameter gradient roots into the executable graph.
4. [src/graph.zig L232–268](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/graph.zig#L232-L268) transfers fusion plans and starts backward liveness filtering. [src/graph.zig L1381–1421](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/graph.zig#L1381-L1421) selects planned steps or an unfused fallback and supports separate forward and backward ranges.

**Why this matters.** If $p=x y$ and $L=p+p$, emit the producer once, preserve both incoming uses of $p$ and add the two cotangents. A visited set deduplicates producers. It must never collapse input slots. The same distinction controls fan-out during fusion.

### The axis convention requires an adapter

**Ran.** For shape `[2,3]`, the ZGML probe printed strides `[1,2]`. A length-two vector broadcast to that shape produced `[1,0]`, and the matrix transpose produced `[2,1]`. Our dense `[2,3]` has strides `[3,1]`. Our length-three row bias receives `[0,1]`.

[src/tensor/api.zig L277–294](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor/api.zig#L277-L294) aligns on the low-index side of its internal representation. [src/tensor/api.zig L467–480](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor/api.zig#L467-L480) materializes a noncontiguous target before constructing a dense reshape. [src/tensor.zig L573–587](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor.zig#L573-L587) distinguishes standard dense strides from the additional zero-origin requirement.

**Proposed.** For an interop path preserving linear order, map our logical $[B,C]$ to external extents $[C,B]$ and reverse stride and axis metadata together. Map logical axis $k$ to $r-1-k$ for a simple reversal. Remap reduction axes, permutation attributes and semantic tags too. This is an encoding change. Do not silently transpose the tensor's mathematical meaning. Unsigned external pitches cannot represent every reversed view. Pack or reject such a view explicitly. Test unequal extents, offset windows and singleton axes.

### Which derivative and fusion rules to adopt

[src/tensor/backward.zig L47–57](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor/backward.zig#L47-L57) reduces broadcasts and reshapes ordinary reshape gradients. [src/tensor/backward.zig L90–102](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor/backward.zig#L90-L102) sends arbitrary strided view gradients through scatter-add. The scatter-add case itself has an empty branch in this switch. Do not infer complete higher-order derivative support from a correct first-order view rule.

[src/fusion.zig L408–439](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/fusion.zig#L408-L439) requires a fusible chain, one use of an intermediate, equal shape and an appropriate operand relationship. It accepts the reversed producer position for commutative cases and checks the side input. This is a useful first fusion pass because its rejection conditions are inspectable.

**Ran.** Filtered tests covered duplicate traversal, zero-stride expansion, fused versus unfused output and backward after fusion. See [src/graph.zig L1795–1818](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/graph.zig#L1795-L1818), [src/graph.zig L2177–2227](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/graph.zig#L2177-L2227) and [src/tensor.zig L782–795](https://github.com/candrewlee14/zgml/blob/d6a98d6fe610d8ad4437dd586b855c5ea392a2b1/src/tensor.zig#L782-L795). This is narrow evidence. Matching a small subtraction-square example does not establish correct fusion of strided training graphs.

**Build here.** Start with multiply followed by add. Require a pure producer, no exported intermediate, no backward requirement for the intermediate, compatible layouts and a legal numerical policy. A fused loop can still execute separate multiply and add in strict mode. A contracted FMA changes rounding. Log a rejection reason such as `saved_for_backward` or `second_consumer`. Keep the original graph immutable and build the fusion groups in a side table.

## 4. Zigrad • Learn from eager reverse execution

### Observed execution path

[src/ndtensor.zig L834–867](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/ndtensor.zig#L834-L867) computes the multiplication result and installs a local backward callback. Each derivative branch checks for a requested child, multiplies the upstream cotangent by the other input, then unbroadcasts into the destination with accumulation. Each temporary has scoped cleanup. This is a clear first-order rule to compare against our combined scatter loop.

[src/graph/node.zig L290–346](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/graph/node.zig#L290-L346) adapts a typed context to a generic callback. Empty captures require no payload. Small captures fit inline. Larger ones use allocator storage. [src/graph/builder.zig L26–50](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/graph/builder.zig#L26-L50) recycles intrusive nodes through size-keyed chains backed by an arena. [src/graph/node.zig L113–155](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/graph/node.zig#L113-L155) distinguishes acquisition from attachment and activity.

[src/graph.zig L55–116](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/graph.zig#L55-L116) locks for backward, clears traversal containers while retaining capacity, recursively discovers dependencies and uses a stack for execution. Repeated discovery increments a pending count. A node becomes runnable when earlier contributions have been accounted for. Eager teardown can deinitialize unacquired nodes. The count here tracks additional encounters. Copying that initialization into a scheduler expecting total outstanding edges would introduce an off-by-one error.

**Proposed.** For an append-only eager tape, require each input ID to precede its output. Mark the requested backward slice and walk it once in descending order. This eliminates an extra recursive discovery pass for the common case. For imported DAGs, topologically sort once during validation. Add pending counters only when parallel ready queues justify them. Keep a debug assertion that no edge contributes after its destination is finalized.

### A measured compatibility difference

[src/ndarray/shape.zig L247–264](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/ndarray/shape.zig#L247-L264) right-aligns extents, validates singleton compatibility and chooses their maximum. **Ran.** Directly calling this shape helper on `[0,3]` and `[1,3]` returned `[1,3]`. The local Zig contract and Tinygrad probe returned `[0,3]`. This is a difference in the helper on the tested operands. The result says nothing about whether the whole framework intends to support empty tensors.

For our join, return $b$ when $a=1$, return $a$ when $b=1$ or $a=b$, and reject otherwise. For dimensions drawn from $\{0,1,2,3\}$ exhaust every pair in both orders. An empty output has no reads. The derivative to a broadcast singleton is the additive identity of an empty reduction.

### Separate scratch from cached allocations

[src/allocators/caching_allocator.zig L80–130](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/allocators/caching_allocator.zig#L80-L130) handles empty allocations specially, routes other requests to small or large pools and distinguishes allocator and device failures. [src/allocators/block_pool.zig L186–246](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/allocators/block_pool.zig#L186-L246) rounds and splits blocks. [src/allocators/block_pool.zig L267–326](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/allocators/block_pool.zig#L267-L326) checks neighboring fragments during free. [src/allocators/caching_allocator.zig L133–155](https://github.com/Marco-Christiani/Zigrad/blob/3f9f9496185977fb07832a066221823fe2862acd/src/allocators/caching_allocator.zig#L133-L155) replaces the scratch allocation on growth, including freeing its earlier backing memory.

**Adopt** scratch as a separately measured resource. **Change** its lifetime. A nested kernel requesting more scratch must never invalidate the outer kernel's active slice. During preparation, compute peak simultaneous scratch per worker. Assign checked offsets for nested scopes. Make growth a setup-only operation. Return `WorkspaceTooSmall` from preparation instead of panicking during execution. Count idle cached bytes separately from workspace bytes.

**Implementation consequence.** Use typed operation records for built-ins. Reserve type-erased callbacks for extensions with an explicit alignment, destruction and serialization contract. If free lists are added, key them by size and alignment class. Never assume equal byte size proves interchangeable alignment. For the first serial tape, a contiguous node array plus a variable-length attribute arena is sufficient.

## 5. ZML • Make executable ownership explicit

### Observed compiler path

[zml/core/tensor.zig L26–59](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/tensor.zig#L26-L59) gives a logical tensor an ID and shape. [zml/core/shape.zig L17–43](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/shape.zig#L17-L43) carries dimensions, type, tags and sharding. [zml/core/buffer.zig L86–123](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/buffer.zig#L86-L123) deals separately with concrete buffer destruction and shards. This separation lets an operation express a result before any address is bound to it.

[zml/core/Compiler.zig L483–565](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/Compiler.zig#L483-L565) enters a compiler context, emits MLIR, adds partitioning operations, sets module attributes, runs passes, compiles an executable and transfers input and output metadata. [zml/core/Compiler.zig L931–948](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/Compiler.zig#L931-L948) builds device assignment for partitions. The compiler comments in the first path discuss thread-context and blocking assumptions. A backend adapter should own its compilation context on a control worker. Never initialize a compiler during audio processing.

[zml/core/exe.zig L142–177](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/exe.zig#L142-L177) walks structured inputs and arranges shard handles into per-device argument arrays. [zml/core/buffer.zig L220–231](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/buffer.zig#L220-L231) waits on shard readiness events. These paths distinguish argument binding, execution submission and result readiness.

### Buffer donation has three distinct stages

1. **Declare.** [zml/core/tensor.zig L441–466](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/tensor.zig#L441-L466) promotes donation information for the result. Fully replicated data is checked by byte size. Sharded data receives a stricter shape check because equal global bytes can hide different device-local layouts.
2. **Resolve.** [zml/core/Compiler.zig L753–782](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/Compiler.zig#L753-L782) examines returned values, skips implicit donations and rejects claiming one input twice. [zml/core/Compiler.zig L617–627](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/Compiler.zig#L617-L627) emits the alias attribute. A local optimization hint must survive to the public result before it can affect caller ownership.
3. **Consume.** [zml/core/exe.zig L308–364](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/exe.zig#L308-L364) distinguishes runner cleanup from raw invocation. The runner fills arguments, invokes, disposes of donated input handles and fills output references. A raw caller remains responsible for handle cleanup. Waiting is a separate option.

The tests [zml/core/exe.zig L603–642](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/exe.zig#L603-L642) and [zml/core/exe.zig L643–677](https://github.com/zml/zml/blob/5816e84561a1dfa314e8cf8c4b5cb136fa549e34/zml/core/exe.zig#L643-L677) encode the intended raw and wrapped contracts, including replacement of a caller's state buffer. I read them without executing them.

**Proposed.** Expose three binding modes. `borrow_read` preserves the caller's input. `write_output` requires a unique compatible destination. `donate` consumes a validated input token on successful submission. A pre-submit validation failure leaves ownership unchanged. A failure after submission quarantines the allocation until the backend reports a terminal state. Never silently retry on CPU with an already consumed input.

Application to recurrent audio state is immediate. Let $h_{t+1}=F(h_t,x_t)$. The default plan uses two state slots. Only permit one slot when the kernel is demonstrably safe for self-aliasing, no previous-state read remains and backward needs no snapshot. A dense transition $Ah_t$ generally cannot overwrite $h_t$ element by element because later rows still read earlier coordinates. A diagonal recurrence can often do so.

### What to integrate later

Add a side table of optional semantic axes. Use batch, time, channel and feature labels to detect mismatched bias alignment before lowering. Keep placement out of scalar address calculations. The first adapter should accept a frozen region with specified input and output descriptors and return an executable with workspace and readiness requirements. A one-op device vtable alone cannot express whole-region compilation. Measure that adapter against a native CPU plan before taking on the complete compiler dependency stack.

## 6. GGML • Make memory reuse a proof

### Layout and view normalization

[include/ggml.h L521–548](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/include/ggml.h#L521-L548) stores extents, byte pitches, operation data, sources, view ancestry and a byte offset. [src/ggml.c L1833–1875](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml.c#L1833-L1875) folds an existing view's offset into the new view and points at its base. The same constructor distinguishes context-owned payload allocation from metadata-only construction.

For ordinary FP32, convert element pitches to byte pitches with checked multiplication by four. For a blocked type with $Q$ logical values per $B$ bytes, a complete row of width $n$ divisible by $Q$ occupies $(n/Q)B$ bytes before padding. A coefficient inside a block requires decoding. Assigning a floating-point scalar byte pitch to a four-bit tensor loses the position of block scales and sub-byte lanes. Represent packed storage with an explicit format descriptor, block geometry and decoder. Reject a view crossing a block illegally or materialize a supported unpacked result.

[src/ggml.c L7294–7320](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml.c#L7294-L7320) demonstrates another unit hazard. The view-gradient path adjusts offset and pitches if source and gradient element sizes differ, then routes the contribution into the gradient. Keep our mathematical view mapping in logical coordinates and lower it separately for the actual gradient dtype.

### In-place reuse is a conjunction of conditions

[src/ggml-alloc.c L21–48](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-alloc.c#L21-L48) identifies operations eligible for in-place execution and calls out the backend aliasing requirement. [src/ggml-alloc.c L693–751](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-alloc.c#L693-L751) then checks allocation ownership, output protection, layout compatibility, remaining child count and live views. Its special case for a parent that is itself a view checks the base's remaining users and zero offset. [src/ggml-alloc.c L786–887](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-alloc.c#L786-L887) constructs counts, allocates in graph order and retires parents and view bases.

**Ran.** The probe built $a=x^2$, $b=a^2$ with 1,024 FP32 elements. It marked $x$ as input and output to keep it intact and marked $b$ as output. Only $a$'s export flag changed.

| Export intermediate $a$ | Address of $a$ equals $b$ | Reserved CPU buffer |
|---|---|---:|
| No | Yes | 8,192 bytes |
| Yes | No | 12,288 bytes |

The 4,096-byte difference is one full array. This result concerns allocator placement in this graph. It makes no claim about kernel latency, total process memory or a universal percentage reduction.

**Proposed.** For a candidate parent $p$ and output $q$, require all of the following.

- The selected kernel explicitly accepts aliasing at that operand position and respects the actual read/write order.
- Storage is internal or expressly donated, never an unconsented external buffer.
- No exported alias, saved operand, outstanding transfer or other live user needs the previous contents.
- Layout, capacity, alignment, format, placement and destination injectivity pass validation.
- All reads of the old value happen before destructive writes. A repeated input such as `mul(x,x)` deserves its own kernel proof.

A scalar `refs == 1` check cannot substitute for this analysis. Likewise, a compiler proving final graph use does not authorize mutation of caller-owned data.

### Reservation does not guarantee a bounded callback

[include/ggml-alloc.h L46–74](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/include/ggml-alloc.h#L46-L74) separates sizing, reservation and allocation. [src/ggml-alloc.c L1141–1169](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-alloc.c#L1141-L1169) can automatically reserve again when a single-buffer graph no longer fits. Multiple buffers require explicit intervention in that branch. Keep this flexibility in offline execution only.

[src/ggml-backend.cpp L2267–2310](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-backend.cpp#L2267-L2310) distinguishes asynchronous host staging, caller inputs, copy-slot reuse and synchronization fallbacks. [src/ggml-backend.cpp L2719–2744](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-backend.cpp#L2719-L2744) separates asynchronous graph execution and synchronization. A staging copy is a real consumer of its source. A graph traversal finishing does not prove that a device transfer has finished.

For Relay, reject an incompatible plan during setup or select a prebuilt fallback. Never invoke an auto-reserve, device wait or logging path from a callback. If a host sends an unexpected block length, use a prepared sub-block partition only when the model preserves chunk equivalence. Otherwise use a latency-matched bypass and publish a diagnostic counter outside the callback.

## 7. Tinygrad • Learn which compiler invariants are worth keeping

### Value identity and matching

[tinygrad/uop/ops.py L193–207](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/uop/ops.py#L193-L207) uses weak-reference interning keyed on operation, sources, argument and argument type. The extra type distinction prevents equal-looking Python values from collapsing constants with different semantics. [tinygrad/uop/ops.py L1589–1614](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/uop/ops.py#L1589-L1614) groups patterns by operation and can reject candidates from the available source operations before matching.

Use a graph-local table for pure expressions. Include schema version, exact typed constant bits, ordered input IDs, canonical attributes, result type and numerical policy. For mutable or effectful operations, represent the state dependency explicitly and prohibit ordinary common-subexpression merging. Two random draws with the same apparent shape are different events. Conversely, two reads of the same immutable weight can share a value safely.

### Automatic differentiation and the shape-repair point

[tinygrad/tensor.py L511–533](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/tensor.py#L511-L533) locates live, eligible tensors and accumulates their gradients. The explicit-target path is more suitable for our first tape. [tinygrad/mixin/gradient.py L82–104](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/mixin/gradient.py#L82-L104) defines movement, copy and store rules. [tinygrad/mixin/gradient.py L109–134](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/mixin/gradient.py#L109-L134) computes a reverse path to requested targets, applies local rules and reduces mismatched edge shapes before adding contributions.

This explains an easy misreading. The expansion rule can appear to pass its gradient through unchanged. The shared edge-processing path handles the reduction. Porting only the local rule would silently change the derivative. In our engine, define one owner for reversing each expansion. Either the local kernel produces an already-reduced logical gradient, or the edge normalizer performs the reduction. Record which convention the kernel uses.

**Ran.** The Python backend returned the following for the runtime guide's fixture.

$$
X=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},\quad b=(10,20,30),\quad L=\sum_{ij}X_{i,2-j} b_j.
$$

| Quantity | Returned value |
|---|---|
| Product | `[[30,40,30],[60,100,120]]` |
| Loss | `380` |
| Base gradient | `[[30,20,10],[30,20,10]]` |
| Bias gradient | `[9,7,5]` |
| Separate empty addition | Shape `[0,3]` |

The Zig extension returns the gradient with respect to the *reversed view*, `[10,20,30]` per row. A later reverse-view pullback restores Tinygrad's base gradient. These results agree once the requested variable is identified.

### Mutation introduces ordering edges beyond the arithmetic DAG

[tinygrad/codegen/__init__.py L539–595](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/codegen/__init__.py#L539-L595) tracks states read and superseded, rejects competing writes to the same previous state, adds read-after-write and write-after-read dependencies and checks for cycles while linearizing.

For a concrete counterexample, schedule `y = old_x + 1` and `new_x = 2 * old_x`. Both depend on `old_x`. If `new_x` overwrites storage first, an otherwise valid arithmetic topological order produces `y = 2 * old_x + 1`. Introduce an edge from the final old-state reader to the destructive writer or allocate fresh storage. This is why buffer reuse must be integrated with scheduling.

[tinygrad/codegen/__init__.py L700–727](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/codegen/__init__.py#L700-L727) rewrites contiguous views, resolves calls, lowers copies and then plans memory. [tinygrad/codegen/memory.py L7–59](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/codegen/memory.py#L7-L59) selects internal allocations, finds first and last use, separates copy and compute lanes, rounds to 256-byte blocks, uses TLSF suballocation and rewrites temporaries as slices of arenas. The copy lane extends lifetimes. Its numeric hold heuristic is specific to that scheduler. Our asynchronous plan must use real completion dependencies.

### Capture and replay

[tinygrad/engine/jit.py L109–156](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/engine/jit.py#L109-L156) has distinct initial, capture and replay paths. During capture it separates held storage from internal temporaries and checks expected inputs on replay. This is valuable for an interactive training environment. For deterministic audio, expose explicit `prepare` and `runPrepared` calls instead. The first callback must be as prepared as the thousandth.

Keep a plan cache key separate from a kernel key. The kernel key identifies code specialization. The plan key must also describe external layouts, alias relationships, shape bounds, effects and workspace assumptions. Rebind pointers after validation. Do not include every pointer value in a reusable semantic cache key.

## 8. The design to implement

### 8.1 Three identities, four lifetimes

| Identity | Answers | Example |
|---|---|---|
| `ValueId` | Which mathematical result receives a gradient? | A view and its parent are different values |
| `StorageId` plus generation | Which allocation contains the bytes? | Both values can share one live allocation |
| `Version` | Which contents did a read observe? | An optimizer update changes the version |

The **graph** owns descriptors and edges. A **training step** owns saved references, gradient accumulators and tape metadata. A **session** owns weights, recurrent state and compiled executables. An **invocation** owns bindings, scratch and completion tokens. A plan may be shared across streams only if mutable state and workspace are invocation- or stream-local.

```mermaid
flowchart TD
    A["Eager API"] --> B["Validated operation schema"]
    G["Imported graph"] --> B
    B --> C["Logical values and view maps"]
    C --> D["Requested gradient paths"]
    C --> E["Inference outputs"]
    D --> F["Kernel selection and scheduling"]
    E --> F
    F --> H["Alias checks and workspace offsets"]
    H --> I["Immutable CPU plan"]
    H --> J["Optional compiled region"]
    I --> K["Per-stream runner"]
    J --> K
```

Eager mode can call the same mathematical kernel immediately and append a record. It need not compile a graph per operation. The diagram shows where a captured training step and imported inference model can share lowering.

### 8.2 Registry contract

Replace a single list of scalar callbacks with two tables. The semantic table defines stable operation IDs, input and output counts, type rules, shape rules, effects, derivatives and saved-value masks. The implementation table selects kernels by target, dtype, layout class, alias constraints, scratch and numeric policy. Multiple implementations may serve one schema.

| Mathematical operation | Save for requested derivative | Pullback | Planning consequence |
|---|---|---|---|
| Add | Shapes only | Sum each edge to its input shape | No value pin if the kernel avoids input loads |
| Multiply | Opposite input for each requested edge | Multiply then reduce | Saving a frozen weight can still be necessary |
| Expand | Input shape and mapping | Sum expanded axes | No expanded allocation |
| Reverse or slice | Axis, start, length, step and parent shape | Scatter to parent coordinates | Allocate parent gradient only when reached |
| Matrix product | Other matrix plus transpose metadata | $\bar A=G B^T$, $\bar B=A^T G$ | Include any packed weight version |
| Sum | Axes, input shape and keep-dimension policy | Expand seed | Empty reductions need a defined identity |
| Stateful scan | Initial state, parameters and checkpoints | Reverse recurrence | State transitions cannot be dropped as dead pure nodes |

A frozen parameter can be required to differentiate its input. At $z=xw$, asking only for $\bar x$ still requires $w$. Save requirements must be computed from *requested derivatives*, not from which operand itself needs a gradient.

### 8.3 A complete small trace

Let $v=\mathrm{reverse}(x)$, $p=v\odot b$, $q=p+p$, $L=\mathrm{sum}(q)$. Use the case from Section 7.

| Value | Forward dependencies | Backward action |
|---|---|---|
| `v0` = X | External trainable leaf | Receive the reversed gradient once |
| `v1` = b | External trainable leaf | Receive the row reduction |
| `v2` = reversed X | View of `v0` | Map its logical gradient through reversal |
| `v3` = product | `v2,v1` | Save both if both gradients are requested |
| `v4` = doubled product | `v3,v3` | Contribute twice to the same `ValueId` |
| `v5` = loss | `v4` | Seed scalar 1 and expand |

The expected loss is 760, $\bar b=(18,14,10)$ and each row of $\bar X$ is $(60,40,20)$. This trace catches duplicated producers, lost operand multiplicity, double reversal and absent bias reduction. The forward product itself need not be saved for these first-order rules. Its inputs must survive. Replacing `p+p` with `p*p` changes that save requirement.

### 8.4 Workspace proof and scheduling order

For each storage group $i$ compute birth $b_i$, exclusive end $e_i$, allocated byte capacity $m_i$ and alignment $a_i$. Group aliased views at their common base. Extend through exports, backward reads and pending completion. For a synchronous linear schedule the lower bound is

$$
M_{\min}=\max_t\sum_{i:b_i\le t<e_i}m_i.
$$

A candidate byte offset $o_i$ must satisfy $o_i\bmod a_i=0$ relative to a properly aligned base. Simultaneously live, non-aliasing intervals must have disjoint bytes. At a shared boundary, retire closed intervals before placing new ones. An input read and output write within the same kernel overlap unless the selected kernel proves in-place safety.

1. Infer shapes and effects. Mark requested outputs and backward paths.
2. Compute save masks and choose recomputation boundaries.
3. Select legal fusion groups. Preserve saves and exported intermediates.
4. Insert packing, transfers and effect dependencies. Schedule actual kernels.
5. Form storage groups. Distinguish external, donated, persistent and temporary buffers.
6. Assign offsets using a deterministic aligned free-list policy. Start with smallest fitting span and stable tie-breaking by address.
7. Verify every scheduled read, write and release. If a reuse choice requires a new dependency, reschedule and recompute liveness.
8. Emit the plan and a human-readable explanation. Reject bindings that invalidate the proof.

For multiple asynchronous queues, an earlier host index is insufficient. Require a happens-before relation from final read completion to the next destructive use. If no such relation exists, keep separate space or add an explicit event dependency.

### 8.5 What belongs on the audio thread

| Control worker | Prepared callback |
|---|---|
| Validate model and maximum block size | Check a bounded input descriptor |
| Build schedule and allocate aligned workspace | Bind prevalidated slots |
| Select kernels, pack and warm weights | Run a fixed list of operations |
| Prepare and touch pages of stream state | Update only the current stream's state |
| Publish a complete immutable plan | Consume a ready plan at a block boundary |
| Retire old plans after acknowledgement | Report counters through bounded storage |

Start with one control producer and one audio consumer. Publish a slot index with release semantics after full initialization. Acquire it at the boundary. Acknowledge the last completed generation after its final read. Do not reuse a retired slot until acknowledged. Include a generation to disambiguate recycled indices. Multiple callback threads need separate acknowledgements. Avoid final reference releases that invoke the allocator on the audio thread.

At 48 kHz and 64 frames the entire graph has approximately 1.333 ms per block. Define a smaller model budget from measurements of the host and other processors. Track worst observed time, high percentiles, deadline misses and allocations under realistic contention. Passing a fixed-buffer test alone establishes no real-time deadline guarantee.

## 9. Build sequence and acceptance criteria

### Recommended changes to the module layout

| Increment | Module | Deliverable | Acceptance gate |
|---|---|---|---|
| 1 | `core/layout.zig` | Existing signed layout rules plus explicit view maps | Coordinate enumeration for small shapes, empty extents, reverse of reverse, nonzero origin and overflow |
| 2 | `autograd/record.zig` | Retained operands, requested-edge masks, logical cotangents | Mutation probe, rollback and repeated operand test |
| 3 | `autograd/tape.zig` | Ordered value IDs, fan-in reduction, saved lifecycle | Section 8.3 trace, diamond graph, frozen weight and partial gradient targets |
| 4 | `ops/schema.zig` and `ops/cpu.zig` | Separate semantic signatures from scalar, contiguous and SIMD implementations | Finite differences, independent oracle and parity on odd widths |
| 5 | `graph/lower.zig` | Observable schedule, effect states and explicit copies | Reject competing writes, missing dependencies, cycles and invalid layouts |
| 6 | `memory/plan.zig` | Storage groups and workspace offsets | Reproduce Section 6's alias decisions, verify interval and alignment constraints |
| 7 | `runtime/prepared.zig` | Immutable plan and per-stream workspace | No allocator calls during replay, no premature retirement, independent stream state |
| 8 | `backend/compiled.zig` | Optional executable adapter | Compare transfers, outputs, donation failures and completion lifetimes |

Implement the first three increments before large matrix optimization. Add sum and matrix multiplication before claiming a trainable layer. Start a benchmark harness in parallel with the scalar kernels. Do not use an optimized implementation as its own correctness oracle.

### Benchmark matrix

- **Layout cost.** Test widths 1, 7, 8, 9, 31, 32, 33 and 1,024. Include contiguous, transposed, reversed, stride-two, nonzero offset, scalar splat and row broadcast. Report elements/s and effective payload bandwidth. Separate packing time.
- **Training cost.** Measure forward, record construction, backward and teardown independently. Vary shared fan-out and hold the view length at two while growing the parent. Report peak live, retained, idle and scratch bytes separately.
- **Planner behavior.** Compare no reuse, last-use reuse and view-aware reuse on the same exported values. Poison retired spans in debug builds, randomize legal execution orders and validate external outputs after completion.
- **Gradient tests.** Use nonuniform upstream cotangents. For FP32 operations compare an FP64 reference and centered differences on a sweep of step sizes. Check NaNs and signed zero according to the declared numerical policy. Require exact equality for shape and index transforms.
- **Audio.** Compare the same stateful model evaluated in one call and with randomized partitions. Exercise stream reset, plan replacement, channel reordering and an oversized block. Record the CPU model, ISA, thread affinity, compiler flags, sample rate and block sizes with results.

### How the research directions fit

| Direction | Representation to add | First decisive test |
|---|---|---|
| Clifford layers | Ordinary tensors with a protected coefficient axis and a typed bilinear operator | Compare every basis-blade product and both input derivatives against a scalar table |
| Tensor trains | A descriptor owning ordered cores and contraction workspace | Reconstruct a small dense matrix independently, compare forward and every core gradient |
| Latent refinement | A bounded loop with explicit state and accepted-candidate selection | Compare fixed steps against an unrolled reference and verify rejected candidates leave state untouched |
| State-space audio | Stream-owned scan state and a checkpoint policy | Verify chunk invariance and compare gradients to a short explicit recurrence |
| Analog or optical execution | A staged backend capability with calibration identity and completion events | Validate a measured noise model and end-to-end latency before use |

Keep dense and structured operations in one runtime. A tensor train's virtual matrix is not an affine view. An arbitrary scan is not an elementwise kernel. Add the first-class operation only where the representation or schedule changes the computational contract.

## 10. Tested Zig experiment for the next increment

Append the following block to the extracted baseline module. It uses that module's internal `Plan` and `Layout` helpers. It is an independent experiment, and the original guide remains unchanged. The new record conservatively pins both inputs, including for addition. It returns a separate dense logical derivative for each operand slot. A subsequent tape must combine duplicate IDs and apply each explicit view's adjoint exactly once.

The experiment does not add a graph-wide traversal, automatic base scatter, per-edge save pruning, concurrent mutation support or a fixed-workspace backward pass. `RecordedBinary` owns its output. Borrow `out` or retain it separately if it must outlive the record. Do not release the borrowed field separately. Only checked API writes participate in the version contract.

**Ran.** Zig 0.15.2 passed all 16 tests in Debug and ReleaseSafe, comprising 13 original tests and three additional tests. The new cases check the logical gradient order, protected and modified inputs, the small-view payload and allocation failure cleanup. An invalidated saved version is simulated by changing the internal counter in a test.

```sh
# Use Zig 0.15.2 here. Both Markdown files should be in the current directory.
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' ZML_Tensor_Runtime.md > runtime.zig
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_Engine_Source_Audit.md > patch.zig
cat runtime.zig patch.zig > combined.zig
zig test combined.zig
zig test combined.zig -O ReleaseSafe
```

```zig
const RecordedBinary = struct {
    id: u16,
    x: Saved,
    y: Saved,
    out: Tensor,

    fn forward(a: A, id: u16, x: Tensor, y: Tensor) !RecordedBinary {
        _ = try lookup(id);
        var sx = try Saved.save(x);
        errdefer sx.deinit();
        var sy = try Saved.save(y);
        errdefer sy.deinit();
        return .{ .id = id, .x = sx, .y = sy, .out = try run(a, id, x, y) };
    }
    fn deinit(self: *RecordedBinary) void {
        self.out.deinit();
        self.y.deinit();
        self.x.deinit();
    }
    // Both returned buffers are logical input gradients.
    fn pull(self: *const RecordedBinary, a: A, g: Tensor) !Grads {
        try self.x.verify();
        try self.y.verify();
        const x = self.x.t;
        const y = self.y.t;
        const p = try Plan.init(self.id, x, y);
        if (!std.mem.eql(usize, p.out.d[0..p.out.rank], g.l.d[0..g.l.rank])) return error.Shape;
        const n = try p.out.count();
        var dx = try Tensor.zeros(a, x.l.d[0..x.l.rank]);
        errdefer dx.deinit();
        var dy = try Tensor.zeros(a, y.l.d[0..y.l.rank]);
        errdefer dy.deinit();
        const lx = try dx.l.expand(p.out);
        const ly = try dy.l.expand(p.out);
        for (0..n) |j| {
            const pair = p.op.vjp(x.st.data[p.x.pos(j)], y.st.data[p.y.pos(j)], g.st.data[g.l.pos(j)]);
            dx.st.data[lx.pos(j)] += pair[0];
            dy.st.data[ly.pos(j)] += pair[1];
        }
        return .{ .x = dx, .y = dy };
    }
};
test "recorded reverse logical gradient" {
    var base = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer base.deinit();
    var v = try base.slice(1, 2, 3, -1);
    defer v.deinit();
    var b = try Tensor.from(alloc, &.{3}, &.{ 10, 20, 30 });
    defer b.deinit();
    var f = try RecordedBinary.forward(alloc, 2, v, b);
    defer f.deinit();
    try T.expectError(error.Shared, b.set(0, 7));
    var g = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 1, 1, 1, 1, 1 });
    defer g.deinit();
    var d = try f.pull(alloc, g);
    defer d.deinit();
    try T.expectEqualSlices(f32, &.{ 10, 20, 30, 10, 20, 30 }, d.x.st.data);
    try T.expectEqualSlices(f32, &.{ 9, 7, 5 }, d.y.st.data);
    b.st.version += 1;
    try T.expectError(error.Modified, f.pull(alloc, g));
}
test "recorded tiny repeated view" {
    var x = try Tensor.zeros(alloc, &.{1048576});
    defer x.deinit();
    var v = try x.slice(0, 0, 2, 1);
    defer v.deinit();
    var g = try Tensor.from(alloc, &.{2}, &.{ 3, 4 });
    defer g.deinit();
    var f = try RecordedBinary.forward(alloc, 1, v, v);
    defer f.deinit();
    var d = try f.pull(alloc, g);
    defer d.deinit();
    try T.expectEqual(@as(usize, 16), (d.x.st.data.len + d.y.st.data.len) * 4);
    try T.expectEqualSlices(f32, &.{ 3, 4 }, d.x.st.data);
    try T.expectEqualSlices(f32, &.{ 3, 4 }, d.y.st.data);
}
fn recordedFailure(a: A) !void {
    var x = try Tensor.from(a, &.{}, &.{2});
    defer x.deinit();
    var f = try RecordedBinary.forward(a, 2, x, x);
    defer f.deinit();
    var d = try f.pull(a, x);
    defer d.deinit();
}
test "recorded allocation rollback" {
    try T.checkAllAllocationFailures(alloc, recordedFailure, .{});
}
```

**Next change after the experiment.** Split `Grads` into separate logical and physical types. For two occurrences of `v` in `add(v,v)`, sum the two returned gradients at `ValueId(v)` to obtain `[6,8]` for the test seed. Then scatter once if a parent target exists. Use an explicit saved layout instead of a retained payload when the derivative needs only shape metadata. Do not make that optimization until addition stops loading operand values in its backward loop.

## 11. Reproduction notebook

Run from a fresh local directory with the exact checkouts listed above. The following shell commands use Git and a POSIX shell. Separate compiler commands allow different Zig versions without changing project files. Review external source before executing it. The original audit retrieved commit archives, so the checkout method below is an equivalent way to obtain the same tracked files.

```sh
git init -q zgml
git -C zgml fetch --depth 1 https://github.com/candrewlee14/zgml.git d6a98d6fe610d8ad4437dd586b855c5ea392a2b1
git -C zgml checkout -q --detach FETCH_HEAD
git init -q zigrad
git -C zigrad fetch --depth 1 https://github.com/Marco-Christiani/Zigrad.git 3f9f9496185977fb07832a066221823fe2862acd
git -C zigrad checkout -q --detach FETCH_HEAD
git init -q zml
git -C zml fetch --depth 1 https://github.com/zml/zml.git 5816e84561a1dfa314e8cf8c4b5cb136fa549e34
git -C zml checkout -q --detach FETCH_HEAD
git init -q ggml
git -C ggml fetch --depth 1 https://github.com/ggml-org/ggml.git f60c9ab38a8d62bbc237960727709361c9bbb0fe
git -C ggml checkout -q --detach FETCH_HEAD
git init -q tinygrad
git -C tinygrad fetch --depth 1 https://github.com/tinygrad/tinygrad.git b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf
git -C tinygrad checkout -q --detach FETCH_HEAD
```

### 11.1 Local diagnostic probes

Append these two diagnostic tests to the original `runtime.zig` in a separate copy named `probe.zig`. Run `zig test probe.zig --test-filter audit` with Zig 0.15.2. They print observations of the original behavior. They do not assert that using a changed operand is desirable.

```zig
test "audit saved versus fresh" {
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{}, &.{3});
    defer y.deinit();
    var g = try Tensor.from(alloc, &.{}, &.{1});
    defer g.deinit();
    var f = try run(alloc, 2, x, y);
    defer f.deinit();
    try x.set(0, 7);
    var d = try backward(alloc, 2, x, y, g);
    defer d.deinit();
    std.debug.print("f={d}, dy={d}, Layout={d}, Tensor={d}, Storage={d}, Plan={d}\n", .{ try f.get(0), try d.y.get(0), @sizeOf(Layout), @sizeOf(Tensor), @sizeOf(Storage), @sizeOf(Plan) });
}
test "audit tiny view" {
    var x = try Tensor.zeros(alloc, &.{1048576});
    defer x.deinit();
    var v = try x.slice(0, 0, 2, 1);
    defer v.deinit();
    var d = try backward(alloc, 1, v, v, v);
    defer d.deinit();
    std.debug.print("gradient bytes={d}\n", .{(d.x.st.data.len + d.y.st.data.len) * 4});
}
```

### 11.2 ZGML

Save as `zgprobe.zig`. The code imports the repository under the directory `zgml`. Use Zig 0.16.0. The options module supplies the two booleans normally generated by the build.

```zig
const std = @import("std");
const T = @import("zgml/src/tensor.zig").Tensor(f32);
test "audit" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const x = try T.init(a.allocator(), &.{ 2, 3 });
    const b = try T.init(a.allocator(), &.{2});
    const v = b.broadcastTo(&.{ 2, 3 });
    const t = x.transpose();
    std.debug.print("x={any} b={any} t={any}\n", .{ x.strides[0..2], v.strides[0..2], t.strides[0..2] });
}
```

```sh
zig test zgprobe.zig --test-filter audit
printf 'pub const use_blas=false;\npub const use_wgpu=false;\n' > opts.zig
zig test --dep zgml_options -Mroot=zgml/src/graph.zig -Mzgml_options=opts.zig \
  --test-filter 'fusion - fused compute matches unfused' \
  --test-filter 'avoids duplicate visits' \
  --test-filter 'broadcastTo creates' \
  --test-filter 'backward works after fusion'
```

### 11.3 Zigrad

Save as `shape_test.zig`. Use `zig test shape_test.zig --test-filter probe` with Zig 0.15.2. It prints the two input extents and the returned shape.

```zig
const S = @import("zigrad/src/ndarray/shape.zig");
test "probe" {
    const x = S.init(&.{ 0, 3 });
    const y = S.init(&.{ 1, 3 });
    const z = try x.broadcast(y);
    @import("std").debug.print("x={d} y={d} z={d} {d}\n", .{ x.get(0), y.get(0), z.get(0), z.get(1) });
}
```

### 11.4 GGML

Save as `gprobe.c`. This test only needs ggml-base and the CPU buffer type. It compares assigned data pointers without reading uninitialized payloads.

```c
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <stdio.h>
int main(void){
for(int keep=0;keep<2;keep++){
 struct ggml_context *c=ggml_init((struct ggml_init_params){.mem_size=2<<20,.no_alloc=true});
 struct ggml_tensor *x=ggml_new_tensor_1d(c,GGML_TYPE_F32,1024);
 ggml_set_input(x); ggml_set_output(x);
 struct ggml_tensor *a=ggml_sqr(c,x), *b=ggml_sqr(c,a);
 if(keep) ggml_set_output(a);
 ggml_set_output(b);
 struct ggml_cgraph *g=ggml_new_graph(c);
 ggml_build_forward_expand(g,b);
 ggml_gallocr_t ga=ggml_gallocr_new(ggml_backend_cpu_buffer_type());
 if(!ggml_gallocr_reserve(ga,g)||!ggml_gallocr_alloc_graph(ga,g))return 2;
 printf("keep=%d same=%d bytes=%zu\n",keep,a->data==b->data,ggml_gallocr_get_buffer_size(ga,0));
 ggml_gallocr_free(ga);ggml_free(c);
}}
```

```sh
cmake -S ggml -B ggbuild -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ggbuild -j4 --target ggml-base
cc -Iggml/include gprobe.c -Lggbuild/src -lggml-base -Wl,-rpath,"$PWD/ggbuild/src" -o gprobe
./gprobe
```

### 11.5 Tinygrad

Save as `tinytest.py`. Run `PYTHONPATH=tinygrad DEV=PYTHON python tinytest.py`. The checkout is on the import path so an unrelated installed package should not supply this test.

```python
from tinygrad import Tensor
x=Tensor([[1.,2.,3.],[4.,5.,6.]])
b=Tensor([10.,20.,30.])
y=x.flip(1)*b
l=y.sum()
dx,db=l.gradient(x,b)
print(y.tolist(),l.item(),dx.tolist(),db.tolist())
print((Tensor.zeros(0,3)+Tensor.ones(1,3)).shape)
```

### 11.6 ZML follow-up gate

No local ZML execution is claimed. Before adopting a PJRT route, run the linked raw-call and runner tests in the pinned Bazel workspace with a supported CPU plugin. Add tests for a donated input with another live reader, duplicate donations, an output that aliases an unchanged input, delayed completion and failed submission. Count handle destruction separately from payload reuse. This work is independent of the first native CPU milestone.

## 12. Final decision record

**Adopt now** the small primitive vocabulary, local pullbacks, explicit view inverses, stable IDs, ownership-aware planning and separate executable bindings. These mechanisms address observed issues in the current code.

**Improve deliberately** by retaining signed strides, supporting empty outputs, distinguishing physical from logical gradients, making allocation and copy decisions visible, and rejecting unsafe replay before it touches a destination.

**Build in Zig** the tape, workspace verifier, prepared CPU runner, structured operation descriptors and real-time state lifecycle. Keep external libraries behind optional integration boundaries. Revisit an external compiler only after the small training trace and a stateful audio model run through the same validated schema with measurable memory bounds.
