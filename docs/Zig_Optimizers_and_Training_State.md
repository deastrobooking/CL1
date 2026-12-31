# Optimizers and persistent training state in native Zig

**A continuation of the compiled training engine** · Zig 0.15.2 · CPU · f32 parameters · f64 optimizer arithmetic

The checkpoint test in this chapter interrupts a training run after 37 complete updates and three examples of the next eight-example batch. A fresh optimizer opens the file, consumes the remaining five examples, and continues to update 200. At **every one of the 163 subsequent updates**, the test compares every encoded byte against a separate uninterrupted run. That comparison includes the weights, moments, gradient accumulator, counters, data generator and schedule configuration.

This gives the optimizer a practical specification. Saving ten minutes before a process exits should let us recover the next training decision. A file that restores useful predictions but changes the next update serves a different purpose.

## How to use this chapter

1. [Architecture and invariants](#1-architecture-and-invariants)
2. [Gradient accumulation and clipping](#2-gradient-accumulation-and-clipping)
3. [SGD and momentum](#3-sgd-and-momentum)
4. [Adam and AdamW](#4-adam-and-adamw)
5. [Learning-rate schedules](#5-learning-rate-schedules)
6. [Memory and update transactions](#6-memory-and-update-transactions)
7. [Checkpoint format and recovery](#7-checkpoint-format-and-recovery)
8. [Measured results and test oracles](#8-measured-results-and-test-oracles)
9. [Standalone Zig implementation](#9-standalone-zig-implementation)
10. [Compiled engine integration](#10-compiled-engine-integration)
11. [Scaling the design](#11-scaling-the-design)

The first Zig block is the complete standalone optimizer module, synthetic data source, disk checkpoint implementation and eight tests. It requires only the Zig standard library. The second block is an optional integration test against `train.zig` from `Zig_Training_Engine.md`. Run the following in a fresh directory with this Markdown file. The commands create two source files.

```sh
zig version
awk '/^```zig$/{n++;p=(n==1);next} /^```$/{p=0} p' Zig_Optimizers_and_Training_State.md > optim.zig
awk '/^```zig$/{n++;p=(n==2);next} /^```$/{p=0} p' Zig_Optimizers_and_Training_State.md > bridge.zig
zig fmt --check optim.zig bridge.zig
zig test optim.zig
zig test optim.zig -O ReleaseSafe
zig test optim.zig --test-filter "disk replay"
```

For the optional bridge, place the previous guide in that directory and extract its engine if needed.

```sh
awk '/^```zig$/{p=1;next} p && /^```$/{exit} p' Zig_Training_Engine.md > train.zig
zig test bridge.zig --test-filter "compiled gradients"
zig test bridge.zig -O ReleaseSafe
```

The code targets a small dense model with a compile-time parameter count. It demonstrates the lifetime and numerical rules directly. The final section calculates why the same stack allocation strategy would be unsuitable for a large network.

## 1. Architecture and invariants

### Where the optimizer belongs

The previous execution engine already has an important interface. `Session.run(null)` executes forward and reverse, leaves the current parameters unchanged, and returns a loss plus temporary gradient access. This chapter makes that call the boundary between differentiation and training policy. Calling `run(rate)` would first apply the earlier engine's built-in SGD and then feed the previous gradient to a second optimizer. Use exactly one update owner.

```mermaid
flowchart TD
    A["Current weights and batch"] --> B["Compiled forward and reverse"]
    B --> C["Validate borrowed gradients"]
    C --> D["Add weighted gradient sums"]
    D --> E{"Update window complete?"}
    E -->|No| F["Advance data source"]
    F --> A
    E -->|Yes| G["Mean and global clip"]
    G --> H["Schedule and candidate moments"]
    H --> I{"All candidates finite?"}
    I -->|No| J["Keep the pending window"]
    I -->|Yes| K["Commit weights and moments"]
    K --> L["Advance update clock and clear sums"]
    L --> A
    D --> M["Checkpoint at a safe boundary"]
    L --> M
```

A safe checkpoint boundary follows a completed collection or a completed step. The caller must know whether a restored window is complete. In the disk test, valid pending counts at a checkpoint are zero or three. For a variable batching policy, persist its state and a commit-ready flag as well.

### Four distinct clocks

| Clock | Meaning | Advances when | Needed after restart |
|---|---|---|---|
| Session epoch | Validity of a borrowed result | Another replay begins | Rebuild with the session |
| `cursor` | Total accepted samples | An entire microbatch is accepted | Yes |
| `pending` | Samples accumulated at current weights | Accepted collection, then reset on commit | Yes |
| `steps` | Completed optimizer transactions | All candidate arrays pass validation and commit | Yes |

The data generator also has a state word `rng`. The sample generator proposes a next state locally and passes it into `add` with the gradients. A rejected collection changes neither RNG nor cursor. This is a useful property for exact retries. An external loader that has already advanced a file iterator must separately preserve or reconstruct that position.

Let \(k\) count completed updates. The current parameters are \(\theta_k\). Every gradient in an accumulation window is evaluated at those same weights. The next learning rate is \(\eta(k)\), while Adam's next bias-correction exponent is \(t=k+1\). This offset accounts for much of the restart logic.

### Persistent identity

A model parameter has three identities in this design.

| Identity | Example | Lifetime |
|---|---|---|
| Semantic group key | 101 means regression weight, 102 means bias | Across compatible model versions |
| Flat parameter interval | [0,1) for the weight, [1,2) for bias | Across compatible optimizer snapshots |
| Plan-local port | Slot 1 or 2 in the bridge | One compiled plan |

`Optimizer(N,G)` owns a flat array of \(N\) trainable scalars partitioned into \(G\) contiguous groups. Each group has a unique nonzero key, an exclusive end, a positive learning-rate multiplier and a nonnegative decay coefficient. The first group starts at zero. Each later group starts at the preceding end. The last end must equal \(N\).

For a 2 → 4 → 1 network, one possible table is as follows.

| Parameter | Shape | Scalar interval | Key | LR multiplier | AdamW decay |
|---|---|---|---:|---:|---:|
| Hidden weight | [2,4] | [0,8) | 101 | 1 | 0.01 |
| Hidden bias | [4] | [8,12) | 102 | 1 | 0 |
| Output weight | [4,1] | [12,16) | 201 | 0.5 | 0.01 |
| Output bias | [1] | [16,17) | 202 | 0.5 | 0 |

This table illustrates a policy, not a universal choice of hyperparameters. In the bridge each group corresponds to one gradient port. Bind model leaves directly to subranges of `theta`. A tied parameter should have a single owner and a single gradient after the graph has accumulated all uses. Registering it twice changes both its global norm contribution and the number of updates.

The caller supplies a nonzero `schema` version. Change it when the model, axis order, data policy, meaning of a group, or loss convention changes. The reader compares group keys and lengths, but it cannot infer that a [2,4] matrix became [4,2] from eight scalar entries. Stable identity is part of the checkpoint contract.

## 2. Gradient accumulation and clipping

### Derive the correct minibatch mean

For a microbatch \(B_j\) containing \(n_j>0\) valid samples, suppose the graph computes

\[
L_j(\theta)=\frac{1}{n_j}\sum_{i\in B_j}\ell_i(\theta),\qquad
g_j=\nabla L_j(\theta).
\]

Maintaining a weighted sum \(A\) and count \(C\) gives

\[
A\leftarrow A+n_jg_j,\qquad C\leftarrow C+n_j,\qquad
g=\frac{A}{C}=\nabla_\theta\frac{\sum_j n_j L_j}{\sum_j n_j}.
\]

The equality assumes the loss decomposes over samples at fixed weights. Training-time batch statistics can make several microbatch forwards differ from a single large-batch forward. A token-level mean needs valid token counts. A graph that already returns sums needs a different collection rule. Avoid multiplying sums by the sample count a second time.

The test uses one sample with gradient \((0,4)\) and three samples with mean gradient \((4,4)\). The weighted result is \((3,4)\). Averaging the two means gives \((2,4)\), a different direction. Weighted accumulation resolves the problem before the optimizer sees it.

Three accumulation mechanisms coexist. Autograd sums derivative paths at a shared leaf. The training loop adds contributions across microbatches at fixed weights. Momentum filters gradients across successful parameter changes. Each mechanism has a different reset boundary.

### Global norm clipping

Concatenate all selected gradients once. With threshold \(c>0\), solve the Euclidean projection

\[
\min_u \tfrac12\|u-g\|_2^2\quad\text{subject to}\quad\|u\|_2\le c.
\]

For an active constraint, stationarity of \(\frac12\|u-g\|^2+\frac{\lambda}{2}(\|u\|^2-c^2)\) gives \(u=g/(1+\lambda)\). Substituting the boundary yields

\[
r=\sqrt{\sum_{p}\sum_i g_{p,i}^2},\qquad
s=\begin{cases}c/r&r>c,\\1&r\le c,\end{cases}
\qquad \tilde g=sg.
\]

Zero norm is safe because the division only occurs when the norm exceeds a positive threshold. The code reserves `clip=0` for disabled clipping. For the example \(r=5\), \(c=2.5\), and \(\tilde g=(1.5,2)\). The relative direction is preserved. Clamping coordinates to \([-2.5,2.5]\) would give \((2.5,2.5)\), whose norm exceeds 2.5.

Clipping is nonlinear. With equal microbatch weights, scalar gradients 100 and −98 have mean 1. Clipping each first to magnitude 1 gives mean 0. The prototype clips once after averaging. In a distributed extension, globally reduce weighted sums and counts before clipping the complete gradient.

### What gets clipped

The path is weighted mean → global clipping → optional coupled penalty → moment update → optional decoupled decay → learning-rate application. This means the cap applies to the data gradient. An L2 term, momentum or adaptive preconditioner can make the eventual update larger. For strict displacement control, independently measure the norm of the final proposed update and define whether scaling it also changes the moments.

The implementation squares f64 means derived from f32 gradients. Even a maximum finite f32 squared is around \(1.16\times10^{77}\), comfortably within f64 for realizable vector lengths. An f32 sum of squares can overflow much earlier. For unbounded f64 inputs, use a scaled sum-of-squares algorithm. Maintain a maximum magnitude \(a\) and scaled sum \(q\). Initially \(a=q=0\). For nonzero magnitude \(x>a\), set \(q=1+q(a/x)^2\), then \(a=x\). Otherwise add \((x/a)^2\) for nonzero \(x\). Return \(a\sqrt q\).

## 3. SGD and momentum

### One gradient, one update

For group \(p\), let \(r_p\) be the learning-rate multiplier, \(\lambda_p\) the decay coefficient, and \(\eta_p=r_p\eta(k)\). With data gradient \(\tilde g\), the derivative of \(\frac{\lambda_p}{2}\|\theta_p\|^2\) is \(\lambda_p\theta_p\). The prototype uses

\[
d_t=\tilde g_t+\lambda_p\theta_{t-1},\qquad
u_t=\mu u_{t-1}+d_t,\quad u_0=0,\qquad
\theta_t=\theta_{t-1}-\eta_p u_t.
\]

Set \(\mu=0\) for ordinary SGD. The first buffer equals the first effective gradient. There is no dampening multiplier or Nesterov lookahead. The `m` array stores \(u_t\) in SGD mode. The `v` array stays zero to keep the wire format uniform.

Expanding the recurrence gives

\[
u_t=\sum_{j=1}^t \mu^{t-j}d_j.
\]

For constant \(d\), \(u_t=d(1-\mu^t)/(1-\mu)\). At \(\mu=0.9\) the steady-state magnitude is ten times the constant gradient. This convention differs from a normalized moving average \(\mu u+(1-\mu)d\). Translating a learning rate between implementations requires checking which recurrence they use.

When the learning rate varies, accumulating the previous **displacement** instead of the previous gradient changes the algorithm. In this implementation a schedule change immediately scales the whole momentum buffer. In a displacement recurrence \(v_t=\mu v_{t-1}-\eta_t d_t\), old contributions retain their original learning rates. Store the recurrence convention with the optimizer version.

### Local stability on a quadratic

For \(L(x)=\frac{a}{2}(x-x^\star)^2\) with \(a>0\), constant learning rate, no clipping and no penalty, define \(e_t=x_t-x^\star\). Substitution gives

\[
e_t=(1+\mu-\eta a)e_{t-1}-\mu e_{t-2}.
\]

Its characteristic polynomial is \(z^2-(1+\mu-\eta a)z+\mu\). For \(0\le\mu<1\) both roots lie strictly inside the unit circle when \(0<\eta a<2(1+\mu)\). Complex roots have magnitude \(\sqrt{\mu}\), which explains decaying oscillations on a smooth quadratic. These bounds describe that particular deterministic mode. A nonlinear network with changing curvature, noisy gradients and a time-dependent schedule needs empirical checks.

### Worked momentum update

Use the clipped gradient \((1.5,2)\), initial \((1,2)\), \(\mu=0.5\), base rate 0.1 and group multipliers \((1,0.5)\). With zero decay, the first updated weights are \((0.85,1.9)\). A subsequent zero gradient leaves velocity \((0.75,1)\) and moves the weights again. Omitting a gradient entirely is a separate policy. This engine requires a dense entry for every active group. To freeze a group, rebuild the selection and define a state migration rule.

## 4. Adam and AdamW

### Moment estimates and startup bias

Let \(d_t\) be the effective gradient entering Adam. Componentwise products and division are implied.

\[
\begin{aligned}
m_t &= \beta_1m_{t-1}+(1-\beta_1)d_t,\\
v_t &= \beta_2v_{t-1}+(1-\beta_2)d_t^2,\\
\hat m_t&=m_t/(1-\beta_1^t),\qquad
\hat v_t=v_t/(1-\beta_2^t),\\
a_t&=\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\end{aligned}
\]

The second buffer estimates an uncentered second moment. A centered variance would subtract a squared mean. That subtraction is absent here. The positive \(\epsilon\) is outside the square root. Moving it inside changes the small-gradient behavior substantially.

With \(m_0=0\), expansion gives \(m_t=(1-\beta_1)\sum_{j=1}^t\beta_1^{t-j}d_j\). A stationary mean \(D\) gives \(\mathbb E[m_t]=(1-\beta_1^t)D\). The same argument holds for \(v_t\) and a stationary second moment. Bias correction compensates for the zero initialization. It does not imply that the ratio \(a_t\) is an unbiased gradient estimator.

For \(\beta\) very close to one, directly subtracting \(\beta^t\) from one can lose precision. The code evaluates

\[
1-\beta^t=-\operatorname{expm1}(t\log\beta)
\]

once per coefficient per step and returns 1 directly for \(\beta=0\). This computation uses f64. At the first update, \(\hat m_1=d_1\) and \(\hat v_1=d_1^2\). The direction is \(d_1/(|d_1|+\epsilon)\). A uniform clipping multiplier can almost cancel in this ratio. It still affects future moment history.

### A hand-checkable second step

Take \(d_1=2,d_2=1,\beta_1=1/2,\beta_2=3/4\). The first moments are \(m_1=v_1=1\). On the second update \(m_2=v_2=1\) again, while the corrected values become

\[
\hat m_2=\frac{1}{1-1/4}=\frac43,\qquad
\hat v_2=\frac{1}{1-9/16}=\frac{16}{7}.
\]

At rate 0.1 the second displacement is \(-0.1(4/3)/(\sqrt{16/7}+\epsilon)\). One test uses this exact expression. Another uses \(d_2=-1\), which cancels the first moment while leaving the second positive. Together they check sign, second-moment persistence, exponent indexing and the epsilon convention.

### Coupled Adam versus AdamW

| Variant | Input to moments | Update |
|---|---|---|
| Adam with optional L2 | \(d_t=\tilde g_t+\lambda_p\theta_{t-1}\) | \(\theta_t=\theta_{t-1}-\eta_p a_t\) |
| AdamW | \(d_t=\tilde g_t\) | \(\theta_t=(1-\eta_p\lambda_p)\theta_{t-1}-\eta_p a_t\) |

With AdamW the shrinkage uses the old parameter, and the moment arrays reflect the data gradient only. The code computes the algebraically equivalent single candidate \(x-\eta_p(a_t+\lambda_p x)\). Applying shrinkage after the adaptive update would introduce an extra cross term of order \(\eta_p^2\).

For \(x=2,\lambda=0.2,\eta=0.1\), zero data gradient and fresh buffers, coupled Adam sends 0.4 through the moments and gives approximately 1.9. AdamW gives 1.96 with both moments still zero. A bias with zero decay remains 2. The test exercises both policies.

When the adaptive direction stays zero, the exact real-arithmetic shrinkage after \(T\) updates is

\[
\theta_T=\theta_0\prod_{t=1}^{T}(1-\eta_{p,t}\lambda_p).
\]

For small positive factors \(\eta_{p,t}\lambda_p\), this is approximately \(\theta_0\exp(-\lambda_p\sum_t\eta_{p,t})\). A longer schedule or a different group multiplier changes the total regularization budget. If pure shrinkage should never flip a sign, constrain \(\eta_{p,t}\lambda_p\le1\) in the training policy. The prototype accepts larger finite values and checks representability of the result.


## 5. Learning-rate schedules

### Use one unambiguous index

Let \(k\) be completed updates, \(W\) the number of warmup updates, \(P\) the peak rate, \(F\) the post-warmup floor and \(D>0\) the decay span or staircase period. During warmup,

\[
\eta(k)=P(k+1)/W,\qquad 0\le k<W.
\]

At \(W=0\) the branch is skipped. Afterwards use \(j=k-W\) and \(q=\min(j/D,1)\). The four available curves are

\[
\begin{aligned}
\eta_{\mathrm{constant}} &= P,\\
\eta_{\mathrm{linear}} &= F+(P-F)(1-q),\\
\eta_{\mathrm{cosine}} &= F+\tfrac12(P-F)(1+\cos(\pi q)),\\
\eta_{\mathrm{staircase}} &=\max(F,P\gamma^{\lfloor j/D\rfloor}).
\end{aligned}
\]

The decay floor does not constrain warmup. The first post-warmup update uses the peak again. This produces two adjacent peak updates when warmup is enabled. It is an explicit endpoint choice. For linear and cosine the floor first occurs at update number \(W+D+1\) under one-based update numbering. To finish exactly at the floor on the last of \(T\) updates, choose \(D=T-W-1\) when positive. The disk replay experiment uses \(W=5,D=195,T=200\), so its last update has \(j=194\), just before the exact floor.

For a normalized peak of 1, floor 0.125, two warmup steps, span 4 and staircase factor 0.5, the values below follow directly from the formulas.

| Completed \(k\) | Next update | Constant | Linear | Cosine | Staircase |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.5 | 0.5 | 0.5 | 0.5 |
| 1 | 2 | 1 | 1 | 1 | 1 |
| 2 | 3 | 1 | 1 | 1 | 1 |
| 3 | 4 | 1 | 0.78125 | 0.87186 | 1 |
| 4 | 5 | 1 | 0.56250 | 0.56250 | 1 |
| 5 | 6 | 1 | 0.34375 | 0.25314 | 1 |
| 6 | 7 | 1 | 0.125 | 0.125 | 0.5 |
| 10 | 11 | 1 | 0.125 | 0.125 | 0.25 |

`Report.lr` records the actual base rate just applied. Reading `schedule.rate(o.steps)` after a successful step gives the **next** rate. This matters for diagnostics around schedule boundaries. A zero rate still commits moments, consumes the pending window and advances the clock. To pause training, skip the step entirely.

### Stateless and stateful scheduling

These four curves are pure functions of configuration and committed count. No mutable scheduler object needs serialization. For a validation-driven plateau schedule, persist the best metric, comparison direction, threshold rule, consecutive misses, cooldown, current multiplier and most recent validation ID. Exactly-once processing of validation events is important when a crash occurs between computing the metric and advancing the schedule.

A sample-based schedule can use `cursor - pending` at the start of an update. This counts previously committed examples in this particular no-discard implementation. With a discard or skip policy, maintain an independent committed-samples counter. Replacing an update clock with a token clock changes the training policy and requires a new schema.

## 6. Memory and update transactions

### Lifetime map

| Resource | Storage | Mutation rule |
|---|---|---|
| Plan | Caller-owned, immutable | Recompile if shapes or topology change |
| Session and workspace | Bound for replay | Gradients expire on next replay or workspace reuse |
| `theta` | Persistent [N]f32 | Replaced in place only by commit or successful restore |
| `m` and `v` | Persistent [N]f64 each | Updated together with weights |
| `sum` | Persistent [N]f64 | Grows across accepted microbatches and clears at commit |
| Candidate arrays | Local [N]f32 and two [N]f64 | Discard if any coordinate fails |
| Checkpoint bytes | Separate temporary buffer | Immutable while a save is in progress |

The optimizer owns the backing array. Place the initialized object at a stable address before constructing `Port` slices. A successful restore copies into that same object, preserving addresses. Moving the optimizer after binding would leave pointers referring to the old storage. Rebuild the session after a move. Discard all outstanding results on any restore. The earlier session epoch cannot detect a parameter change made directly by an external owner.

### Transaction A — accept one microbatch

1. Obtain all gradient slices from a valid `Result`. The bridge checks for duplicate slots.
2. Check the proposed sample count, total cursor addition, every group length and all gradient entries.
3. Add the weighted values to f64 accumulators.
4. Publish the new pending count, cursor and data-generator state.

The group order is part of the caller contract. Two equal-length gradients exchanged by mistake can pass length checks. Resolve semantic keys to port numbers once when constructing the binding. A production bridge should also verify that the session is bound to this optimizer, that the result came from gradient-only replay, and that a result is collected at most once. The small generic `collect` adapter trusts the caller on those points.

The maximum pending sample count is \(2^{53}\), so integer counts convert exactly to f64. Multiplication and accumulation still round. With finite f32 gradients and this count bound, the accumulator magnitude remains far below the f64 overflow range. A restored sum is checked against a generous magnitude bound as an additional sanity check.

### Transaction B — commit an update

1. Reject an empty window. Compute the next step with checked integer addition.
2. Compute the base rate, global mean-gradient norm, clipping multiplier and both Adam correction factors.
3. Stage every candidate parameter and moment. Validate finite values and f32 representability.
4. Assign all three arrays. Advance `steps`, set `pending` to zero and clear the weighted sums.
5. Return a report describing the consumed window.

If the second parameter would overflow, the first parameter and every moment still have their old values. The pending gradients remain available for diagnosis. A step failure does not rewind an already accepted data window. Repeating a deterministic failed update with identical inputs will fail again. Choose a deliberate recovery policy such as returning to a prior checkpoint or creating a documented new run with a changed configuration.

This is an all-or-nothing protocol for recoverable errors under exclusive single-thread access. Array assignments are ordinary stores. Concurrent readers need synchronization or an immutable published snapshot. Disk recovery uses a separate protocol.

### Budget the bytes before scaling

For \(N\) parameters the numerical payload is \(4N+8N+8N+8N=28N\) bytes. Staging adds \(20N\). At one million parameters the combined numerical arrays alone consume 48,000,000 bytes, about 45.8 MiB. The fixed stack arrays in this educational implementation are intended for small tests. They can exhaust a normal thread stack long before that scale.

An engine with many weights should allocate persistent arrays and reusable staging through the storage manager at initialization. If memory pressure dominates, validate all candidate values in a first pass and recompute them in a deterministic second pass. Keep the inputs immutable between those passes. A tile-only validation scheme that commits each tile immediately loses rollback guarantees if a later tile fails.

## 7. Checkpoint format and recovery

### What must survive

A resumable checkpoint must preserve every variable that can affect the next accepted batch or update. For this implementation those variables are the four arrays, four clock or data words, and the full configuration. Keeping the loss graph, negative labels and data generation algorithm fixed is an external assumption. Production models also need frozen model weights, nontrainable running statistics, data order, stochastic layer streams, tokenizer or preprocessing versions and any mixed-precision loss-scaling state.

An inference export can omit moments and pending sums. A warm start can import matching weights and initialize a fresh optimizer. A strict resume uses the saved policy and internal state. Record which operation a loader performed so later experiments remain interpretable.

### Version 1 wire format

All numeric fields are serialized explicitly in little-endian order. Floating values are bit-cast to unsigned integers of equal width before writing. This avoids struct padding, pointer values, target-dependent enum layouts and machine-width `usize` fields in the file. The group end is encoded as u64.

| In order | Type | Count |
|---|---|---:|
| Magic `ZIGOPT1` plus a zero byte, format version, \(N\), \(G\), schema, algorithm | u64 words | 6 |
| Curve, peak, floor, warm, span, gamma | u64 or f64 words | 6 |
| Momentum, beta1, beta2, epsilon, clip | f64 | 5 |
| Key, exclusive end, learning-rate multiplier, decay | u64, u64, f64, f64 | \(4G\) words |
| Steps, pending, cursor, RNG | u64 | 4 |
| Weights | f32 | \(N\) |
| First moment or velocity | f64 | \(N\) |
| Second moment | f64 | \(N\) |
| Weighted gradient sum | f64 | \(N\) |
| CRC32 over all preceding bytes | u32 | 1 |

The prefix occupies \(H=8(17+4G)\) bytes. The full file size is

\[
B=H+32+28N+4=172+32G+28N.
\]

For two parameters and two groups this is 292 bytes. Weights start at byte \(H+32\), the first moment at \(H+32+4N\), the second at \(H+32+12N\), and the gradient sum at \(H+32+20N\). The final four bytes hold the checksum.

The loader constructs the expected prefix from the already initialized destination. It requires a byte-for-byte match, including unused settings and exact floating-point encodings. It therefore requires the caller to supply a compatible configuration. It does not discover arbitrary models or silently migrate old versions. An intentional change in learning rate requires a separate explicit migration or warm-start procedure.

### Save protocol

`save` validates the state, encodes it, opens a same-directory temporary file through `Dir.atomicFile`, writes the bytes, flushes the writer, synchronizes the file and finishes the replacement. Cleanup runs even on error. The old completed file remains the intended recovery point until replacement. Use one writer per destination.

Atomic replacement and durability are distinct. The prototype does not explicitly synchronize the parent directory. It makes no guarantee that a rename survives sudden power loss across all filesystems. For critical deployments use versioned files, verify a newly written generation, synchronize directory metadata where supported, and retain at least one previously verified generation. A background writer must own a frozen snapshot until the write ends.

### Restore protocol

The loader reads at most \(B+1\) bytes, so an oversized file is detected without allocating memory based on file contents. It validates the exact length, checksum and configuration prefix. It decodes into an independent candidate, checks finite values, nonnegative second moments and count invariants, then replaces the destination only on success.

The counters satisfy

\[
0\le C\le\min(2^{53},\text{cursor}),\qquad
0\le k\le\text{cursor}-C.
\]

Each successful step consumes at least one sample. When no steps have occurred, the cursor must equal the pending count. At zero pending samples, the accumulator must contain zeros. In SGD mode the second moment must stay zero. The loader rejects several inconsistent states even if the checksum is recomputed. These structural checks cannot prove the file arose from a genuine training history. CRC32 detects accidental corruption and provides no source authentication.

### Reconstructing the next batch

The standalone data generator advances one 64-bit word per example using wrapping arithmetic and turns the high 24 bits into \(x\in[-1,1)\). It generates labels \(y=2x+1\) implicitly. The demo persists the precise next generator state, so no scan from the beginning of the data stream is required. It uses microbatches of sizes three and five. At step 37 with a pending count of three,

\[
\text{cursor}=37\cdot8+3=299.
\]

The next call generates five samples, bringing the count to eight. It then commits update 38 with the exact retained gradient sum from the first three. Restarting the entire window would count three samples twice. Dropping the partial sum would use only the remaining five.

For a shuffled real dataset, preserve the dataset revision, epoch, shuffle algorithm, permutation or reproducible sampler state, committed input position, any incomplete grouping and all stochastic transforms. A prefetch queue may be ahead of accepted training data. Save the logical consumed cursor and regenerate speculative batches, or serialize the whole queue if regeneration is impossible.

## 8. Measured results and test oracles

The combined Zig suite passed 15 tests in Debug and ReleaseSafe on the test host. Eight are optimizer tests, one connects to the compiled engine, and six come from the earlier training engine. The standalone optimizer tests need no earlier files.

### Disk replay experiment

All three runs used the same generator seed, 200 commits, eight samples per update, global clip 1, cosine decay, peak 0.05, floor 0.002 and five warmup updates. SGD used momentum 0.8. Adam and AdamW used \((0.9,0.999)\) and epsilon \(10^{-8}\). AdamW applied decay 0.01 only to the weight. The other two runs used zero decay. These are deterministic correctness exercises with different regularization objectives, not a ranking of optimizers.

For a continuous uniform evaluation distribution \(x\sim U[-1,1]\), \(\mathbb E[x]=0\) and \(\mathbb E[x^2]=1/3\). The analytic evaluation loss is

\[
\mathbb E[(wx+b-(2x+1))^2]=(w-2)^2/3+(b-1)^2.
\]

The discrete training generator approximates that distribution. The table reports this analytic evaluation metric, separate from any individual noisy batch loss.

| Algorithm | Final weight | Final bias | Analytic MSE | Matching post-resume states |
|---|---:|---:|---:|---:|
| Momentum SGD | 1.99999990 | 1.00000050 | \(2.3211\times10^{-13}\) | 163 / 163 |
| Adam | 1.99919400 | 1.00008600 | \(2.2392\times10^{-7}\) | 163 / 163 |
| AdamW | 1.99047520 | 1.00025100 | \(3.0304\times10^{-5}\) | 163 / 163 |

Each run first checks a completed-window checkpoint, then replaces it with the partial-window snapshot. For the resumed trajectory, the reference is recreated from seed 42 and never restored. Comparing canonical checkpoint bytes avoids accidentally comparing uninitialized struct padding. Matching bytes on this host do not guarantee bitwise identity across CPU targets, math libraries, compiler versions or parallel reduction orders.

### Compiled training experiment

The bridge fits the same line using fixed \(X=(-1,0,1)^\top\) and the actual tape → plan → packed GEMM → gradient path. AdamW reduced measured training MSE from 3.6666667 to \(1.5173458\times10^{-7}\) after 200 steps. It then restored the in-memory snapshot from step 50 into the same bound optimizer and replayed the remaining 150 steps. The complete encoded final state matched exactly.

### Failure coverage

| Failure injected | Expected outcome |
|---|---|
| Nonfinite gradient in the second group | No gradient sum, counter or RNG mutation |
| Empty sample count or wrong tensor length | Collection rejected |
| Finite candidate in group one, f32 overflow in group two | Entire pending checkpoint unchanged |
| Duplicate semantic key or beta equal to one | Initialization rejected |
| Truncated file or extra trailing byte | Length error |
| Single-byte corruption | Checksum error |
| Different group key with a valid checksum | Incompatible prefix |
| Negative second moment with recomputed checksum | Invalid state, original destination intact |

## 9. Standalone Zig implementation

The public entry points are `Optimizer(N,G).init`, `add`, `collect`, `step`, `encode`, `restore`, `save` and `load`. Use `add` with mean gradients from any dense model. Use `collect` with the previous session result. Only the test harness generates synthetic data.

```zig
const std = @import("std");
const T = std.testing;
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

const Pair = Optimizer(2, 2);
fn settings(algo: Algorithm) Pair.Config {
    return .{ .schema = 71, .algorithm = algo, .schedule = .{ .peak = 0.1 }, .groups = .{ .{ .key = 101, .end = 1 }, .{ .key = 102, .end = 2 } } };
}
fn pairAdd(o: *Pair, a: f32, b: f32, n: u64) !void {
    try o.add(.{ &.{a}, &.{b} }, n, o.rng);
}
fn snap(o: *const Pair) ![Pair.bytes]u8 {
    var out: [Pair.bytes]u8 = undefined;
    try o.encode(&out);
    return out;
}
test "weighted microbatches, global norm and momentum" {
    var c = settings(.sgd);
    c.momentum = 0.5;
    c.clip = 2.5;
    c.groups[1].lr_mul = 0.5;
    var o = try Pair.init(c, .{ 1, 2 }, 7);
    try pairAdd(&o, 0, 4, 1);
    try pairAdd(&o, 4, 4, 3);
    const r = try o.step();
    try T.expect(r.norm == 5 and r.scale == 0.5 and r.samples == 4);
    try T.expect(o.m[0] == 1.5 and o.m[1] == 2);
    try T.expectApproxEqAbs(@as(f32, 0.85), o.theta[0], 1e-6);
    try T.expectApproxEqAbs(@as(f32, 1.9), o.theta[1], 1e-6);
    try pairAdd(&o, 0, 0, 1);
    _ = try o.step();
    try T.expect(o.m[0] == 0.75 and o.m[1] == 1);
    try T.expectError(error.Empty, o.step());
}
test "Adam two steps and bias correction" {
    var c = settings(.adam);
    c.beta1 = 0.5;
    c.beta2 = 0.75;
    c.eps = 0.01;
    var o = try Pair.init(c, .{ 1, 0 }, 0);
    try pairAdd(&o, 2, 0, 1);
    _ = try o.step();
    const x1: f32 = @floatCast(1.0 - 0.1 * 2.0 / 2.01);
    try T.expectEqual(x1, o.theta[0]);
    try pairAdd(&o, -1, 0, 1);
    _ = try o.step();
    try T.expect(o.m[0] == 0 and o.v[0] == 1 and o.theta[0] == x1);
    try T.expectApproxEqAbs(@as(f64, 0.4375), correction(0.75, 2), 1e-15);
    try T.expect(o.theta[1] == 0);
}
test "Adam L2 enters moments and AdamW decay bypasses them" {
    for ([_]Algorithm{ .adam, .adamw }) |algo| {
        var c = settings(algo);
        c.groups[0].decay = 0.2;
        var o = try Pair.init(c, .{ 2, 2 }, 0);
        try pairAdd(&o, 0, 0, 1);
        _ = try o.step();
        try T.expect(o.theta[1] == 2);
        if (algo == .adamw) {
            try T.expect(o.m[0] == 0 and o.v[0] == 0);
            try T.expectApproxEqAbs(@as(f32, 1.96), o.theta[0], 1e-6);
        } else {
            try T.expect(o.m[0] > 0 and o.v[0] > 0);
            try T.expectApproxEqAbs(@as(f32, 1.9), o.theta[0], 1e-6);
        }
    }
}
test "curve boundaries" {
    var s = Schedule{ .peak = 1, .floor = 0.125, .warm = 2, .span = 4 };
    try s.check();
    try T.expect(s.rate(0) == 0.5 and s.rate(1) == 1 and s.rate(99) == 1);
    s.curve = .linear;
    try T.expect(s.rate(2) == 1 and s.rate(3) == 0.78125 and s.rate(6) == 0.125);
    s.curve = .cosine;
    try T.expectApproxEqAbs(@as(f64, 0.5625), s.rate(4), 1e-15);
    try T.expect(s.rate(7) == 0.125);
    s.curve = .staircase;
    try T.expect(s.rate(5) == 1 and s.rate(6) == 0.5 and s.rate(999) == 0.125);
}
test "reject invalid inputs and prevent partial writes" {
    var c = settings(.sgd);
    c.schedule.peak = 2;
    var o = try Pair.init(c, .{ 1, 2 }, 9);
    const before = try snap(&o);
    try T.expectError(error.NonFinite, pairAdd(&o, 1, std.math.nan(f32), 1));
    try T.expectError(error.BadCount, pairAdd(&o, 1, 2, 0));
    try T.expectError(error.Shape, o.add(.{ &.{1}, &.{} }, 1, 123));
    try T.expectEqualSlices(u8, &before, &try snap(&o));
    try pairAdd(&o, 1, std.math.floatMax(f32), 1);
    const pending = try snap(&o);
    try T.expectError(error.NonFinite, o.step());
    try T.expectEqualSlices(u8, &pending, &try snap(&o));
    c.groups[1].key = 101;
    try T.expectError(error.BadGroup, Pair.init(c, .{ 1, 2 }, 9));
    c = settings(.adam);
    c.beta2 = 1;
    try T.expectError(error.BadConfig, Pair.init(c, .{ 1, 2 }, 9));
}

test "restore rejects damage and incompatible semantics without mutation" {
    var o = try Pair.init(settings(.adamw), .{ 1, 2 }, 11);
    try pairAdd(&o, 1, 2, 1);
    _ = try o.step();
    const good = try snap(&o);
    var bad = good;
    bad[5] ^= 1;
    try T.expectError(error.Checksum, o.restore(&bad));
    try T.expectError(error.Length, o.restore(good[0 .. good.len - 1]));
    const longer = good ++ [_]u8{0};
    try T.expectError(error.Length, o.restore(&longer));
    var c = settings(.adamw);
    c.groups[0].key = 789;
    const other = try Pair.init(c, .{ 0, 0 }, 0);
    try T.expectError(error.Incompatible, o.restore(&try snap(&other)));
    bad = good;
    const v_start = Pair.prefix + 32 + 2 * 4 + 2 * 8;
    std.mem.writeInt(u64, bad[v_start..][0..8], @bitCast(@as(f64, -1)), .little);
    std.mem.writeInt(u32, bad[Pair.bytes - 4 ..], checksum(bad[0 .. Pair.bytes - 4]), .little);
    try T.expectError(error.BadState, o.restore(&bad));
    try T.expectEqualSlices(u8, &good, &try snap(&o));
}

// Tiny replayable data source. One RNG transition per sample.
fn batch(o: *Pair, count: u64) !void {
    var state = o.rng;
    var dw: f64 = 0;
    var db: f64 = 0;
    for (0..@as(usize, @intCast(count))) |_| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const x = real(state >> 40) / 8388608.0 - 1;
        const e = (@as(f64, o.theta[0]) - 2) * x + (@as(f64, o.theta[1]) - 1);
        dw += 2 * e * x;
        db += 2 * e;
    }
    try o.add(.{ &.{@floatCast(dw / real(count))}, &.{@floatCast(db / real(count))} }, count, state);
}
fn trainFrom(o: *Pair, stop: u64) !void {
    while (o.steps < stop) {
        if (o.pending == 0) try batch(o, 3);
        try batch(o, 5);
        _ = try o.step();
    }
}
test "disk replay inside accumulation and on update boundaries" {
    var dir = T.tmpDir(.{});
    defer dir.cleanup();
    for ([_]Algorithm{ .sgd, .adam, .adamw }) |algo| {
        var c = settings(algo);
        c.momentum = 0.8;
        c.schedule = .{ .curve = .cosine, .peak = 0.05, .floor = 0.002, .warm = 5, .span = 195 };
        c.clip = 1;
        if (algo == .adamw) c.groups[0].decay = 0.01;
        var a = try Pair.init(c, .{ 0, 0 }, 42);
        var b = try Pair.init(c, .{ 9, 9 }, 999);
        try trainFrom(&a, 37);
        try a.save(dir.dir, "state.bin");
        try b.load(dir.dir, "state.bin");
        try T.expectEqualSlices(u8, &try snap(&a), &try snap(&b));
        try batch(&a, 3);
        try a.save(dir.dir, "state.bin");
        try b.load(dir.dir, "state.bin");
        try T.expect(b.pending == 3 and b.cursor == 299 and b.steps == 37);
        var baseline = try Pair.init(c, .{ 0, 0 }, 42);
        try trainFrom(&baseline, 37);
        for (38..201) |j| {
            try trainFrom(&baseline, j);
            try trainFrom(&b, j);
            try T.expectEqualSlices(u8, &try snap(&baseline), &try snap(&b));
        }
        const ew = @as(f64, b.theta[0]) - 2;
        const eb = @as(f64, b.theta[1]) - 1;
        const loss = ew * ew / 3 + eb * eb;
        std.debug.print("\n{s}: w={d:.8} b={d:.8} loss={e} bytes={d}\n", .{ @tagName(algo), b.theta[0], b.theta[1], loss, Pair.bytes });
        try T.expect(loss < 0.001);
    }
}
test "nonzero second Adam step and tiny beta correction" {
    var c = settings(.adam);
    c.beta1 = 0.5;
    c.beta2 = 0.75;
    c.eps = 0.01;
    var o = try Pair.init(c, .{ 0, 0 }, 0);
    try pairAdd(&o, 2, 0, 1);
    _ = try o.step();
    const x1: f64 = o.theta[0];
    try pairAdd(&o, 1, 0, 1);
    _ = try o.step();
    const want = x1 - 0.1 * (4.0 / 3.0) / (@sqrt(@as(f64, 16.0 / 7.0)) + 0.01);
    try T.expectApproxEqAbs(want, @as(f64, o.theta[0]), 1e-7);
    try T.expect(correction(0, 1) == 1);
    const beta: f64 = 1 - 0x1p-50;
    try T.expectApproxEqRel(1 - beta, correction(beta, 1), 1e-14);
}
```

## 10. Compiled engine integration

The bridge binds two live subranges of `o.theta`. No parameter copy occurs between the optimizer and the compiled matrix multiply. The tape sample is separate and is destroyed before the first training step. Each iteration collects the gradients before replay can overwrite them. The weight and bias stay in the same memory locations across the restore.

The old packed GEMM implementation repacks every call. A future cache must invalidate its weight packs after every successful optimizer step and restore. Restoring an older checkpoint can revisit a previously used step number with different contents. Key the cache by a fresh model-instance generation and mutation revision, or invalidate the whole cache on restore. The training step alone is insufficient as a cache identity.

```zig
const std = @import("std");
const tr = @import("train.zig");
const opt = @import("optim.zig");
const O = opt.Optimizer(2, 2);

test "compiled gradients feed persistent AdamW" {
    const allocator = std.testing.allocator;
    var o = try O.init(.{
        .schema = 701,
        .algorithm = .adamw,
        .schedule = .{ .curve = .cosine, .peak = 0.08, .warm = 4, .span = 196, .floor = 0.001 },
        .clip = 1,
        .groups = .{ .{ .key = 101, .end = 1, .decay = 0.001 }, .{ .key = 102, .end = 2 } },
    }, .{ 0, 0 }, 42);
    var x = [_]f32{ -1, 0, 1 };
    var minus_y = [_]f32{ 1, -1, -3 };
    var scale = [_]f32{1.0 / 3.0};
    const ports = [_]tr.Port{
        .{ .slot = 0, .dims = &.{ 3, 1 }, .data = &x },
        .{ .slot = 1, .dims = &.{ 1, 1 }, .data = o.theta[0..1] },
        .{ .slot = 2, .dims = &.{1}, .data = o.theta[1..2] },
        .{ .slot = 3, .dims = &.{ 3, 1 }, .data = &minus_y },
        .{ .slot = 4, .dims = &.{}, .data = &scale },
    };
    const plan = build: {
        var tape = tr.Tape.init(allocator);
        defer tape.deinit();
        var ids: [5]tr.Id = undefined;
        for (ports, 0..) |p, i| {
            var x0 = try tr.Tensor.from(allocator, p.dims, p.data);
            defer x0.deinit();
            ids[i] = try tape.leaf(x0, i == 1 or i == 2);
        }
        const y = try tape.binary(.add, try tape.mm(ids[0], ids[1]), ids[2]);
        const e = try tape.binary(.add, y, ids[3]);
        const loss = try tape.binary(.mul, try tape.sum(try tape.binary(.mul, e, e)), ids[4]);
        break :build try tr.Plan.lower(&tape, loss, ids[1..3]);
    };
    const work = try allocator.alignedAlloc(f32, .@"64", plan.floats);
    defer allocator.free(work);
    var s = try tr.Session.bind(&plan, &ports, work);
    const initial = (try s.run(null)).loss;
    var saved: [O.bytes]u8 = undefined;
    for (0..200) |i| {
        const result = try s.run(null);
        try o.collect(result, .{ 1, 2 }, 3, o.rng);
        _ = try o.step();
        if (i == 49) try o.encode(&saved);
    }
    const final = (try s.run(null)).loss;
    var expected: [O.bytes]u8 = undefined;
    try o.encode(&expected);
    try o.restore(&saved);
    while (o.steps < 200) {
        try o.collect(try s.run(null), .{ 1, 2 }, 3, o.rng);
        _ = try o.step();
    }
    var actual: [O.bytes]u8 = undefined;
    try o.encode(&actual);
    try std.testing.expectEqualSlices(u8, &expected, &actual);
    std.debug.print("\ncompiled AdamW MSE {d:.7} -> {e}\n", .{ initial, final });
    try std.testing.expect(final < 0.0001);
}
```

## 11. Scaling the design

### Replace fixed arrays with persistent storage leases

The reference has two useful properties to preserve. Parameter addresses remain stable while a session is bound, and each update has an explicit commit point. For a runtime-sized model, allocate one persistent parameter slab, aligned moment slabs and an accumulation slab from the earlier storage manager. Keep the storage generation and semantic parameter identity separate. A recycled storage slot can hold a different parameter, while a checkpoint can restore the same parameter to a different allocation.

Resolve group IDs into checked byte intervals during binding. Validate dtype, shape, view offsets, writable aliasing and bounds once. Acquire a read lease for forward and backward and an exclusive write lease for commit. A checkpoint writer either blocks the update for the duration of the snapshot copy or reads an immutable generation. The per-step arena may reset as soon as all requested gradients have been collected and all consuming work has completed.

### Make the hot loop cheaper

The current implementation computes Adam correction factors even in SGD mode and reserves an unused second moment for SGD. Select specialized update functions at initialization. A plain SGD path can eliminate both moments. A momentum path requires one. A large AdamW model may prefer f32 moments with f64 norm accumulation. That choice changes the numerical trajectory and wire format. Version it and rerun the analytical tests.

A global clip creates a reduction barrier. First reduce squared means into private per-worker f64 values in fixed-size chunks. Combine chunks in a stable order and broadcast one scale. Then workers update disjoint candidate ranges. If any worker reports an invalid candidate, discard the complete generation. Only publish after all workers finish. Keep one count per logical batch, even if several workers process disjoint gradient chunks.

For mixed precision, accumulate unscaled gradients in a sufficiently wide dtype, check finiteness before clipping, and apply updates to master weights. If a loss scale \(S\) was applied, the measured gradient is \(Sg\). Clipping before division would impose an effective cap of \(c/S\) on the true gradient. A dynamic scaler also needs a checkpointed scale, growth counter, backoff policy and skipped-step semantics.

### Distributed accumulation

For workers \(r\) with local weighted sums \(A_r\) and counts \(C_r\), form

\[
g=\frac{\sum_r A_r}{\sum_r C_r}.
\]

Averaging worker means is wrong when counts differ. With replicated full gradients, compute the norm once per identical replica after the reduction. Summing replica norms again would multiply the squared norm by the replica count. With disjoint parameter shards, sum their local squared norms globally before deriving the scale. All workers must agree on whether to commit, including overflow handling and clock advancement.

### Checkpoint generations for a large model

Use a small manifest with a format version, model identity, optimizer policy, committed update ID, pending counts, tensor descriptors, shard lengths and checksums. Write each shard to a new generation. Verify completeness, then publish the manifest last. On recovery, choose the newest complete compatible generation and check every required shard. Keep the last known-good generation until the replacement has been tested. A mixture of weights at step 200 and moments at step 199 can look numerically plausible while giving an incorrect restart.

For parameter additions, define a migration table by semantic ID and expected shape. Copy compatible weights and moments. Initialize new parameters deterministically. New Adam groups joining an older run need an explicit bias-correction age policy. A single global exponent assumes every group participated from the beginning. If parameters can skip updates independently, store a per-group update counter and specify what happens to moments while inactive.

### Release criteria

Before replacing the reference path, run an uninterrupted baseline and interrupt a second process at every supported boundary. Include the first update, final warmup update, first decay update, last partial batch, zero-gradient batches and a rejected candidate. Compare the next data IDs, raw gradients, clip multiplier, applied rate, parameter deltas, moments and final checkpoint. Use exact comparisons under a fixed deterministic environment and a documented tolerance when changing arithmetic order.

The state needed for exact continuation is the smallest complete description of the **next** training decision. A useful review question for every new feature is whether restoring only the existing checkpoint would reproduce that decision. If the answer changes, the checkpoint schema or reconstruction policy must change with it.
