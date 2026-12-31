# Native audio tensors and differentiable DSP for CL1

**Engineering guide · Zig 0.17.1 · CL1 4f0644a**  
Real waveforms, complex spectra, radix-2 FFT, finite-record STFT, normalized overlap-add, reverse-mode derivatives and a stereo mask training step.

A producer selects seven samples around an edit, processes both channels, then prints the result at the original timeline position. Even that tiny selection must survive a unity mask. Now replace the mask with a learned one and measure an error on the printed signal. What gradient should the network receive for the imaginary part of bin 3 of the very first frame?

This guide builds both paths. The central distinction is between **undoing a transform** and **propagating an error through it**. A packed real FFT discards redundant frequencies. Its inverse restores their energy. Its transpose has to respect the coordinates CL1 actually stored. Getting this wrong can double the learning signal for some bins while every reconstruction test stays green.

[Run the code](#1-run-the-code) · [Tensor contract](#2-the-audio-tensor-contract) · [Fourier kernels](#3-from-the-dft-to-a-butterfly) · [Framing](#5-finite-record-analysis) · [Reconstruction](#6-overlap-add-and-the-dual-window) · [Backpropagation](#8-the-four-operators) · [Training](#10-training-on-the-print) · [Zig module](#14-standalone-zig-module) · [CL1 adapter](#15-cl1-tensor-adapter)

## 1. Run the code

From the repository root, extract the first Zig block for the dependency-free kernels. Append the second for the integration test. These commands only write temporary files.

```sh
guide=docs/Zig_Audio_Tensors_and_Differentiable_DSP.md
work=$(mktemp -d)
awk '/^```zig$/{on=1;next} on && /^```$/{exit} on' "$guide" > "$work/audio.zig"
tools/zig version
tools/zig fmt --check "$work/audio.zig"
tools/zig test "$work/audio.zig"
tools/zig test "$work/audio.zig" -O ReleaseSafe

awk '/^```zig$/{on=1;next} /^```$/{on=0} on' "$guide" > "$work/full.zig"
tools/zig test --dep cl1 -Mroot="$work/full.zig" -Mcl1=src/root.zig
```

The first five tests use only Zig's standard library. The sixth imports the checkout and analyzes a reversed CL1 tensor. The module is a reference implementation with an explicit backward pass. The guide proposes the registry and tape changes separately. There is no model download, file decoder, plugin host or optimizer dependency.

Start with `objective` near the end of the first listing to trace a complete training step. Start with `fft` to inspect the numerical kernel. The final test takes a gradient descent step on a table of complex gains. Replacing that table with network output gives a separator a waveform training signal.

## 2. The audio tensor contract

Let $B$ count examples, $C$ channels, $L$ sample instants per channel, $N$ samples per frame, $H$ samples per hop, $M$ frames and $K=N/2+1$ stored frequencies. $N$ is an even power of two. The code accepts $1\le H\le N$. All examples in one call have the same positive length and rate.

| Value | Dense CL1 axes, slow to fast | Meaning |
|---|---|---|
| Audio | `[B,C,L]` | Planar PCM in floating point, no automatic gain changes |
| Spectrum | `[B,C,M,K,2]` | Real and imaginary components in the last two scalar slots per bin |
| Linked mask | `[B,M,K,2]` | One complex gain per example, frame and frequency, shared across channels |
| Scalar mask | `[B,M,K]` | Optional real-only restriction |
| Analysis and synthesis windows | `[N]` each | Fixed plan data |
| Worker scratch | `[N,2]` | One full complex frame, overwritten each call |

The standalone representation collapses the innermost pair to an `extern struct`. Its `Shape` checks element counts and byte products before any indexing. Construct it with `Shape.init` and keep it immutable. The implementation trusts those fields after construction. Bare slices cannot distinguish two shapes with the same element count.

For coordinates $(b,c,m,k)$ define $\ell=bC+c$. The audio offset is $\ell L+t$, the complex offset is $i=(\ell M+m)K+k$, and the imaginary scalar lives at $2i+1$. The mask offset is $(bM+m)K+k$. Dropping $c$ in this last expression is the broadcast. Its derivative **sums** contributions across channels.

Keep sample rate, channel ordering, absolute sample origin and valid length alongside the tensor. The prototype stores rate and length. A host must carry origin and channel names separately. Convert interleaved files once on ingress. Preserve gain above unity until an explicit output policy. Reject nonfinite PCM at that boundary. A muted channel is valid training data.

For variable-length batches, group equal lengths or run separate shapes. Padding shorter tracks into a batch and averaging over its entire duration changes the objective. A waveform validity mask removes invalid time positions. Spectral supervision also needs a declared boundary convention for partially valid frames. A practical reference is to crop each example to its valid interval before transforming.

### Frequency and time coordinates

At sample rate $f_s$, bin $k$ represents $kf_s/N$ Hz. Adjacent frame origins differ by $H/f_s$ seconds. The center of a frame starting at $s_m$ is $s_m+(N-1)/2$ in sample units. Use the integer origin for reconstruction even when this center is fractional.

| At 48 kHz | Stored bins | Bin spacing | Hop duration | Window duration |
|---|---:|---:|---:|---:|
| $1024/256$ | 513 | 46.875 Hz | 5.333 ms | 21.333 ms |
| $2048/512$ | 1025 | 23.4375 Hz | 10.667 ms | 42.667 ms |

Bin spacing describes the sampling of the spectrum. Two nearby tones may still merge under a broad window main lobe. Zero padding samples that same windowed spectrum more finely. Resolving sustained bass generally requires observing more actual samples.

## 3. From the DFT to a butterfly

Use the negative exponential in analysis. For a complex vector $u$ of length $N$, set $\omega_N=e^{-2\pi i/N}$ and $F_{kj}=\omega_N^{kj}$.

$$
X_k=\sum_{j=0}^{N-1}u_j\omega_N^{kj},
\qquad
u_j=\frac1N\sum_{k=0}^{N-1}X_k\omega_N^{-kj}.
$$

The inner product of columns $j,l$ is $\sum_k\omega_N^{k(l-j)}$. It is $N$ for $j=l$. Otherwise it is a geometric series with zero numerator and nonzero denominator. Hence $F^*F=NI$ and $F^{-1}=F^*/N$. This choice places all normalization in the inverse.

Split the original sum into even and odd indices. Since $\omega_N^2=\omega_{N/2}$, their transforms $E,O$ each have length $N/2$. Since $\omega_N^{N/2}=-1$, one multiplication supplies two outputs.

$$
X_k=E_k+\omega_N^k O_k,\qquad
X_{k+N/2}=E_k-\omega_N^k O_k,\qquad 0\le k<N/2.
$$

A butterfly loads both inputs before either write. At stage width $w$, its root index in the plan is $kN/w$. For $N=8$, the recursive leaf order is $0,4,2,6,1,5,3,7$. Reversing the three low bits puts the samples into this order. Widths 2, 4 and 8 now operate on adjacent groups. The index increment in `fft` carries from the most significant active bit downwards. Each swap runs once when $i<j$.

There are $\log_2 N$ stages and $N/2$ butterflies per stage. A 2048-point transform uses 11,264 butterflies. The inverse conjugates the roots and scales each final sample once. The plan computes roots directly in f64 to avoid accumulating angular drift from repeated multiplication. The f32 path rounds the resulting table once.

For a single butterfly $a'=a+wb$, $b'=a-wb$, its backward rule is

$$
\bar a=\bar a'+\bar b',\qquad
\bar b=w^*(\bar a'-\bar b').
$$

Applying these rules in reverse stage order and undoing the permutation gives $F^*$. One inverse FFT multiplied by $N$ implements the same linear map without recording any butterfly inputs. The inverse FFT's own backward is $F/N$.

## 4. Packing a real transform changes the metric

For real $u$, $X_{N-k}=X_k^*$. DC and Nyquist are self-conjugate and real. Define $R$ to take the first $K$ bins of $Fu$. Define $U$ to project away imaginary endpoint values, mirror interior bins by conjugation and apply the normalized inverse. For $N=8$ the expansion is

$$
[\Re z_0,z_1,z_2,z_3,\Re z_4,z_3^*,z_2^*,z_1^*].
$$

The real synthesis formula makes the multiplicity explicit. With $\theta=2\pi jk/N$,

$$
(Uz)_j=\frac{1}{N}\left[\Re z_0+(-1)^j\Re z_{N/2}
+2\sum_{k=1}^{N/2-1}(\Re z_k\cos\theta-\Im z_k\sin\theta)\right].
$$

Write $Q$ for the diagonal matrix with entries $q_k=1$ at the endpoints and $2$ elsewhere. Parseval on a real frame reads

$$
\sum_j u_j^2=\frac1N\sum_{k=0}^{K-1}q_k |(Ru)_k|^2.
$$

For example, an impulse has $K$ stored unit magnitudes. The weighted sum is $2+2(K-2)=N$. Dividing the unweighted sum by $N$ would report only $K/N$ of its energy.

CL1 gradients use the ordinary real dot product on scalar storage. Identify a pair with a complex number and use $\langle g,z\rangle=\Re\sum_k g_k^*z_k$. Thus $\bar z=\partial L/\partial\Re z+i\,\partial L/\partial\Im z$. Under a Wirtinger convention this equals $2\partial L/\partial z^*$. All formulas below use the pair convention.

Differentiate the synthesis sum with respect to each stored component. Its real column is $q_k\cos\theta/N$, its imaginary column $-q_k\sin\theta/N$, with imaginary endpoints exactly zero. Transposing the analysis rows reverses this weighting.

$$
\boxed{U^*g=QRg/N,\qquad R^*G=NU(Q^{-1}G)}
$$

A quick diagnostic at $N=8$ is to seed just $\Re X_1$ with one. $R^*$ must give a unit cosine. Ordinary inverse synthesis gives a cosine of amplitude $1/4$. Seeding DC gives a constant one through $R^*$ and $1/8$ through $U$. One global gain cannot correct both. The $Q$ inside the transpose is independent of any weighting chosen for a spectral loss.

## 5. Finite-record analysis

Zero-extend the original signal outside $[0,L)$. Retain every hop-aligned frame that touches a real sample, including frames starting before sample zero. Let

$$
P=H\left\lfloor\frac{N-1}{H}\right\rfloor,\quad
s_m=mH-P,\quad M=1+\left\lfloor\frac{L-1+P}{H}\right\rfloor.
$$

The first allowed origin is the smallest multiple of $H$ greater than $-N$. The last is the greatest multiple no larger than $L-1$. When $H$ divides $N$, $P=N-H$. At $1024/256$ the first origin is $-768$, matching the producer prototype.

Define $E_m x$ to gather samples $x[s_m+j]$ for $0\le j<N$, inserting zeros outside the clip. With a real window $a$, write $W_a=\operatorname{diag}(a)$. The analysis operator is

$$
(Ax)_{mk}=(RW_a E_m x)_k
=\sum_{j=0}^{N-1} a_j x[s_m+j]e^{-2\pi i jk/N}.
$$

The phasor uses local $j$. A convention using absolute time would rotate each frame by $e^{-2\pi i k s_m/N}$. Magnitude-only comparisons cannot expose that mismatch. Compare real and imaginary parts when validating another backend.

The code forms $t=mH+j$ in padded coordinates. It subtracts $P$ only after checking $t\ge P$. The shape constructor checks the upper bound on padded arithmetic. This avoids unsigned underflow on negative origins and keeps cropping identical in both directions.

### A seven-sample trace

For $N=8,H=3,L=7$, $P=6,M=5$. Endpoints below are inclusive.

| Frame | Origin | Local indices retained | Original samples |
|---:|---:|---:|---:|
| 0 | −6 | 6–7 | 0–1 |
| 1 | −3 | 3–7 | 0–4 |
| 2 | 0 | 0–6 | 0–6 |
| 3 | 3 | 0–3 | 3–6 |
| 4 | 6 | 0 | 6 |

Sample 6 receives contributions at local indices 6, 3 and 0. Dropping the last frame changes the reconstruction gain and removes a path from the waveform derivative. Inferring length from $M$ also fails. Lengths 7, 8 and 9 produce the same frame count. Retain $L$ as an inverse attribute.

## 6. Overlap-add and the dual window

The transpose $E_m^*$ adds the valid portion of a frame into a length-$L$ destination. It discards padded positions. A repeated input sample collects contributions from every copy made by analysis. With a synthesis window $b$, define

$$
Sz=\sum_m E_m^*W_b U z_m.
$$

Since $UR=I$ on real frames,

$$
(SAx)[t]=x[t]\sum_{m:\,0\le t-s_m<N} a_{t-s_m}b_{t-s_m}.
$$

The condition for exact reconstruction is that the product sum equals one at every retained sample. Ordinary overlap-add with a single window uses a sum of that window. Multiplying by the same window twice gives a sum of **squares**. Confusing the two produces audible periodic gain changes.

For arbitrary retained origins, compute $d[t]=\sum_m a_{t-s_m}^2$ over valid indices, accumulate $\sum_m a_{t-s_m}(Uz_m)_{t-s_m}$ and divide by $d[t]$. A zero denominator means a missing degree of freedom. Adding a small constant to every denominator biases even perfectly reconstructible input. The prototype rejects unusable phases at plan creation.

Our frame schedule includes every overlapping origin. For fixed $t$, the local indices are exactly $j\equiv t\pmod H$ with $0\le j<N$. Each such $j$ defines the included origin $t-j$. So only $H$ denominators are needed.

$$
d_r=\sum_{\substack{0\le j<N\\j\bmod H=r}} a_j^2,\qquad
b_j=\frac{a_j}{d_{j\bmod H}}.
$$

This dual window folds the normalization into synthesis, including both clip edges. At $8/3$, the sets are $\{0,3,6\},\{1,4,7\},\{2,5\}$. A rectangular window therefore needs reciprocals $1/3,1/3,1/2$. A fixed overlap count would modulate a constant signal.

The implementation rejects phase power at or below $10^{-12}$ for nominal unit-scale windows. This is an absolute conditioning policy. Rescale very small custom windows deliberately. For an arbitrary trimmed frame list, missing frames, a nonuniform hop or a different padding map, recompute the actual time-domain coverage. The periodic shortcut depends on the schedule.

### Why the sine window works

Take $a_j=\sin(\pi(j+1/2)/N)$. If $N=JH$ and $J>1$, expand $\sin^2\alpha=(1-\cos 2\alpha)/2$. The oscillatory terms at each phase are the real part of a rotated sum of $J$ roots of unity. Their sum vanishes, giving $d_r=J/2$. Thus a half hop uses $b=a$, a quarter hop $b=a/2$. With $H=N$ this cancellation fails. The dual becomes $1/a_j$ and amplifies errors near the edges.

### Consistency after editing

For valid coverage $SA=I$, so $(AS)^2=AS$. The map $AS$ projects edited coefficients onto spectra realizable by a waveform. In general $ASz\ne z$. Overlapping frames may disagree on the very same sample.

Under the weighted inner product $\sum_m\Re(z_m^*Qy_m)/N$, minimizing $\sum_m\|RW_aE_m x-z_m\|_{Q/N}^2$ yields the normal equation

$$
\operatorname{diag}(d)x=\sum_m E_m^*W_a U z_m.
$$

Indeed $R^*QR/N=I$ and $R^*Q/N=U$. This proves the dual-window synthesis is the least-squares solution in that metric. The projection can be oblique under CL1's unweighted coordinate dot product. Loss on the raw edited bins and loss on a reanalysis of the print answer different questions.

## 7. What the overlap denominator contributes to a gradient

For fixed windows the denominator depends only on geometry. Its derivative with respect to samples or coefficients is zero. Its reciprocal still multiplies the incoming gradient. To see where, let $v_m=Uz_m$, $u_t=\sum_m a_j v_{mj}$ with $j=t-s_m$ restricted to valid indices, and $y_t=u_t/d_t$. Given a waveform cotangent $g$,

$$
\bar u_t=g_t/d_t,\qquad
\bar d_t=-g_t u_t/d_t^2=-g_t y_t/d_t,\qquad
\bar v_{mj}=a_j\bar u_t.
$$

The last expression is gathering $g$ through the dual window. For a **learned** analysis window reused for normalized synthesis, $d_t$ also depends on the parameter. The direct synthesis contribution for each local index is

$$
\bar a_j^{\rm synth}
=\sum_{m:\,t=s_m+j\ {\rm valid}}\frac{g_t}{d_t}(v_{mj}-2a_j y_t).
$$

There is a separate analysis contribution $\bar a_j^{\rm analysis}=\sum_m x[s_m+j](R^*\bar X_m)_j$. Sum over lanes and add both terms if the same parameter is shared. With an identity mask and a loss only on the reconstructed waveform these two paths must cancel wherever coverage stays positive. This gives a useful future test for trainable windows. The listing freezes both tables. Reusing a cached dual while changing only the analysis table would invalidate this derivative and reconstruction.

## 8. The four operators

A vector-Jacobian product (VJP) maps the gradient of a scalar objective with respect to an output back to the input coordinates. Here all four maps are real-linear. The adjoint of a composition reverses the order of its factors.

$$
A^*G=\sum_m E_m^*W_a NU(Q^{-1}G_m),
\qquad
(S^*g)_m=\frac{Q}{N}RW_bE_m g.
$$

| API | Input → output | Window | Packed factor | How the destination is written |
|---|---|---|---|---|
| `stft` | audio → bins | $a$ | 1 | Assign each bin |
| `istft` | bins → audio | $b$ | 1 | Clear, then add frames |
| `stftVjp` | bin error → audio error | $a$ | $N/q_k$ before inverse | Clear, then add frames |
| `istftVjp` | audio error → bin error | $b$ | $q_k/N$ after FFT | Assign each bin |

The implementation shares two loops, `gather` and `scatter`. A compile-time flag selects the transpose factors. No forward samples, complex frames or intermediate butterflies are required for the two linear VJPs. The frame count, original length, hop, window identity and normalization remain necessary.

Three independent checks follow.

1. $\langle Ax,G\rangle=\langle x,A^*G\rangle$ for arbitrary packed $G$, including imaginary endpoint noise.
2. $\langle Sz,g\rangle=\langle z,S^*g\rangle$ for arbitrary $z$, including inconsistent spectra.
3. $A^*S^*g=g$ follows from $SA=I$. This composition alone can hide compensating errors, so keep the first two checks.

Zero extension has a particularly simple transpose. For reflection padding, every reflected copy must add its gradient back to the source sample it copied. Replacing the gather with reflection while leaving the scatter as a crop breaks the first identity.

## 9. Spectral gradients in real coordinates

Write $z=u+iv$ and $p=u^2+v^2$. For a scalar feature $f$ the gradients below assume upstream seed one. Multiply by the actual incoming scalar when composing operations. Choose $\epsilon>0$ in amplitude units.

| Feature | Definition | Pair gradient |
|---|---|---|
| Power | $p$ | $2z$ |
| Smooth amplitude | $\rho=\sqrt{p+\epsilon^2}$ | $z/\rho$ |
| Natural log amplitude | $\log\rho$ | $z/(p+\epsilon^2)$ |
| Amplitude in dB relative to $r>0$ | $20\log_{10}(\rho/r)$ | $(20/\ln 10)z/(p+\epsilon^2)$ |
| Principal phase away from zero and its cut | $\operatorname{atan2}(v,u)$ | $iz/p$ |
| Half squared complex error | $\frac12[(u-u_t)^2+(v-v_t)^2]$ | $z-z_t$ |

The log-amplitude derivative has norm $\sqrt p/(p+\epsilon^2)$, maximized at $\sqrt p=\epsilon$ with value $1/(2\epsilon)$. Shrinking the floor increases the largest slope. At exactly zero the smoothed amplitude gradient is zero, even against a nonzero target. A waveform or complex error can still provide a direction there. Choose the floor in the same FFT normalization as the feature. For a constant unit input, DC is $\sum_j a_j$, which varies across resolutions.

Phase is undefined at silence. A raw squared phase difference also treats two angles just across the wrap as far apart. For a smooth alternative define $v(z)=z/\rho$ and compare normalized complex pairs. For incoming pair $g$,

$$
D v(z)^*g=\frac{g}{\rho}-\frac{z\,\Re(z^*g)}{\rho^3}.
$$

This follows by differentiating the numerator and reciprocal norm separately. Weight the term using target energy if weak bins should contribute little. A weight computed from the prediction adds a derivative path unless explicitly detached.

### Real and complex masks

Let $X=Ax$, $Y_{bcmk}=h_{bmk}X_{bcmk}$, with an endpoint projection applied after multiplication. Write $G$ for the output gradient after the same self-adjoint projection. Vary one pair using $dY=h\,dX+X\,dh$. Moving the complex multipliers across the real inner product gives

$$
\bar X_{bcmk}=h_{bmk}^*G_{bcmk},\qquad
\bar h_{bmk}=\sum_c X_{bcmk}^*G_{bcmk}.
$$

For a real mask retain only $\Re\bar h$. For a sigmoid logit $r$, $\bar r=\Re(\bar h)h(1-h)$. For a complex network head predicting real and imaginary values, pass the two coordinates directly. Constrain imaginary DC and Nyquist gains to zero for a real input. The kernel accepts arbitrary gains and projects the resulting endpoints. On valid spectra those imaginary gain coordinates receive zero gradient.

A common gain preserves the within-bin left/right ratio wherever the denominator and gain are nonzero. That constraint limits stereo changes and also limits separation when the desired source has a different spatial image. A bounded real mask cannot recover a target louder than the local mixture after destructive interference. Even an unbounded complex mask has no control at $X=0$. An additive residual head can supply missing coefficients there.

For a real ratio mask supervised by a target $D$ and a fixed positive normalization $Z$,

$$
L=\frac{1}{2Z}\sum_{c,m,k}w_{mk}|h_{mk}X_{cmk}-D_{cmk}|^2,
\quad
\frac{\partial L}{\partial h_{mk}}=\frac{w_{mk}}Z\sum_c
\left(h_{mk}|X_{cmk}|^2-\Re(X_{cmk}^*D_{cmk})\right).
$$

The unconstrained optimum for positive weight divides the summed cross term by the summed mixture power. Clip to $[0,1]$ for a bounded real oracle. Exclude zero-power bins or define an explicit fallback. If $Z$ depends on a trainable input, the derivative above holds for the mask alone and the input derivative must include the quotient rule.

## 10. Training on the print

The executable fixture uses two examples with two channels each. The paths are

$$
X=Ax,\quad Y=\Pi(hX),\quad y=SY,\quad Z=Ay,\quad T=At,
$$

where $\Pi$ clears endpoint imaginary components and $t$ is the fixed target. With $J=BCL$ and $I=BCMK$, the implemented objective is

$$
e_i=\tfrac12\left[\log(|Z_i|^2+\epsilon^2)-\log(|T_i|^2+\epsilon^2)\right],
\qquad
L=\frac{\|y-t\|_2^2}{2J}+\frac{1}{2I}\sum_i e_i^2.
$$

Each stored bin has equal loss weight. The backward calculation is

$$
\bar Z_i=\frac{e_i Z_i}{I(|Z_i|^2+\epsilon^2)},\quad
\bar y=\frac{y-t}{J}+A^*\bar Z,\quad
\bar Y=S^*\bar y,\quad
(\bar X,\bar h)=\operatorname{maskVjp}(X,h,\bar Y),\quad
\bar x=A^*\bar X.
$$

The addition into $\bar y$ is a graph join. Clearing the buffer for the second contribution drops an entire loss. The code first writes the spectral path and then adds the time path. The first frame question now has a concrete answer. For each example the derivative for $\Im h_{0,3}$ is $\sum_c(\Re X_{c,0,3}\Im\bar Y_{c,0,3}-\Im X_{c,0,3}\Re\bar Y_{c,0,3})$. The trainable coordinates in the test include this one.

If $h=f_\theta(X)$, also accumulate $(D_X f_\theta)^*\bar h$ into $\bar X$ before applying $A^*$. For a fixed mixture and a trainable network only $(D_\theta f_\theta)^*\bar h$ is needed. This is where the full transform backward can be skipped when training solely on precomputed bins.

### Target and remainder

Print drums as $d=y$ and the remainder as $r=x-y$. For independent losses with seeds $g_d,g_r$, the seed reaching synthesis is $g_d-g_r$ and the direct input path adds $g_r$. A second inverse transform is unnecessary. When the reference remainder is exactly $x-t$, both squared waveform losses have equal residual energy. Counting both at unit weight doubles that term relative to spectral losses. Floating-point subtraction and readdition still incur rounding. Measure the null before quantization.

### Multiple resolutions and spectral convergence

To extend the fixture, keep the separation transform fixed. Run analysis plans $A_j$ on the same rendered waveform and label. For each resolution choose its own $\epsilon_j$, coefficient count $I_j$ and weight $\lambda_j$. Accumulate $\sum_j\lambda_j A_j^*\bar Z_j$ into one waveform gradient. A short window exposes transient timing. A long window gives bass harmonics more cycles per observation. Reuse one branch's buffers after its pullback.

For example, with smoothed magnitudes $r_i$ and targets $s_i$, a stabilized spectral convergence term and derivative are

$$
a=\sqrt{\sum_i(r_i-s_i)^2+\delta^2},\quad
b=\sqrt{\sum_i s_i^2+\delta^2},\quad
L_{\rm sc}=(a-\delta)/b,\quad
\bar Z_i=\frac{r_i-s_i}{ab}\frac{Z_i}{r_i}.
$$

Use $\delta>0$ and a fixed target. Near a silent label the denominator can still make the term dominate. Evaluate silence separately with an absolute leakage loss or gate this relative term using fixed target energy. These extensions are design options beyond the single-resolution test.

## 11. Mapping the kernels into CL1

At the checkout used here, `src/core/tensor.zig` owns f32 storage and versions. `src/core/layout.zig` supports signed strides and rank up to eight. The five-dimensional spectrum fits. The adapter in section 15 accepts a real tensor, packs a noncontiguous view through `Tensor.copy`, allocates a fresh result and writes through `writable`. Its complex cast checks pair size, alignment and imaginary offset at compile time. The typed input span is read-only by convention even though `span` returns a mutable slice.

A production integration would use the following boundaries.

| Layer | Proposed work |
|---|---|
| `src/ops/schema.zig` | Assign stable, unused operator IDs. Specify rank, normalization, endpoint projection, padding and supported scalar layout. Preserve existing IDs. |
| `src/autograd/rules.zig` | Extend `Op`, `eval`, `reads` and `pull` together. Dispatch both eager and planned execution to the same math. |
| `src/autograd/tape.zig` | Validate dimensions and output lengths before recording. Preserve transform attributes even after payload release. |
| `src/compile/program.zig` | Own immutable tables for the life of the program. Plan aligned worker scratch and temporary gradient reductions. |
| `src/compile/session.zig` | Give concurrent sessions independent writable buffers. Reuse plans across steps with matching geometry. |

For a fixed transform, `reads` can release both input and output payloads after forward when no other consumer needs them. A mask pullback needs the spectrum for the gain derivative and the gain for the spectrum derivative. Log loss needs prediction and target, or saved equivalent sufficient statistics. A learned window changes these dependencies. The eager tape's save and version checks still apply to every retained tensor.

**Accumulation contract.** The standalone VJPs overwrite their destinations. CL1's `rules.pull` adds into existing logical gradients, permits null destinations and can supply the same destination twice. Use disjoint scratch for each requested result and add it to the engine buffer, or write additive kernels. Skip unrequested work. For the two-output mask VJP, introduce separate optional loops before promising that `reads` can discard one operand. The current combined kernel reads both.

Plan keys should include dtype, $N,H$, window coefficients or a stable digest, origin convention, FFT sign and scaling, packing and endpoint policy. Bind $L$ and frame count in the shape specialization. Preserve sample rate in model metadata even though the butterfly operates in sample units. A model trained on a 48 kHz bin map will otherwise see different physical frequencies at 44.1 kHz.

## 12. Memory, scheduling and chunk boundaries

The hot kernels allocate nothing. The caller owns all slices, with disjoint writable storage, and one `Work` per active worker. Only `fft` is intentionally in-place. Do not overlap waveforms, masks, outputs or scratch. The prototype validates lengths and assumes this alias contract. It expects finite values within the working range of the scalar type. The f64 loss reduction improves summation precision but cannot rescue overflow earlier in f32 transforms.

For scalar byte width $s$, each waveform uses $sBCL$ bytes. One packed spectrum uses $2sBCMK$. The plan stores $N/2$ complex roots and two real windows, or $3Ns$ bytes of array data. Scratch costs $2Ns$ per worker. Plan creation also uses a temporary table of $H$ doubles. Large compile-time sizes should use allocator-backed construction in a release implementation to control stack pressure.

A one-second stereo clip at 48 kHz with $N=2048,H=512$ has $P=1536$, $M=97$, $K=1025$. A waveform takes 384,000 bytes in f32. One spectrum takes 1,590,800 bytes. A linked mask takes 795,400 bytes. The plan takes 24,576 bytes and scratch 16,384 bytes. Keeping five full spectral tensors alive costs much more than the FFT table. Profile lifetimes before optimizing root loads.

The pair of transforms costs $O(BCMN\log N)$ work. First parallelize by lane. Each lane owns an independent overlap-add destination. Channel-shared mask gradients need a fixed reduction order. Parallel frames within a lane need private accumulators or an ownership scheme for output tiles. Adjacent frames writing directly to one channel race. For deterministic comparison preserve summation order as well as the plan.

### Rendering a long track

For a half-open output tile $[u,v)$, include origins satisfying $s_m<v$ and $s_m+N>u$. Compute these on the **global** hop grid. Read full intersecting frames, add any network context frames, synthesize and retain only the owned interval. Zero-pad only at physical track boundaries. Resetting the grid or zero-padding at arbitrary internal chunk edges changes the network inputs even when unity reconstruction still passes.

For sequential processing, once the next unprocessed origin is $s$, future frames cannot affect samples below $s$. Emit those samples after all required model context is available. Flush remaining intersecting frames with right-side zero extension. For a completed frame starting at $s$, the last needed input is $s+N-1$. Extra future context of $q$ frames adds $qH$ samples. Actual latency also depends on block scheduling and publication. Measure it with an impulse through the full host path.

## 13. Verification and failure diagnosis

The tests use synthetic arrays and an independent quadratic DFT in the same scalar language. The oracle does not use the plan's roots or butterfly permutation. The small transform uses a deliberately awkward hop. The two larger transforms exercise the producer configurations in f32.

| Check | Acceptance in the listing | Typical failure |
|---|---|---|
| Complex DFT and inverse | Absolute component error at most $2\times10^{-11}$ in f64 | Reversed sign, broken permutation, missing inverse scale |
| Lengths 1 through 21, two stereo examples | Round trip and both dot products within $2\times10^{-11}$ | Incorrect crop, transpose scaling, cross-lane writes |
| 1024 and 2048 unit masks | Per-sample error at most $2\times10^{-6}$ in f32 | Missing boundary frame, wrong synthesis window |
| Invalid input and silence | Reject bad size, overflow, uncovered phase and invalid floor. Zero loss and slope on silence | Unchecked indexing, division by zero |
| End-to-end gradient | Absolute discrepancy at most $2\times10^{-8}$ for 28 samples and 100 real mask coordinates | Missing conjugation, missing reduction or dropped branch |
| CL1 reversed view | Expected output shape, DC positions and unchanged source | Treating a negative stride as contiguous |

For each scalar coordinate $\theta_i$, the last standalone test evaluates

$$
g_i^{\rm num}=\frac{L(\theta+\eta e_i)-L(\theta-\eta e_i)}{2\eta},
\qquad \eta=10^{-6}.
$$

A centered difference balances $O(\eta^2)$ truncation against cancellation of order machine precision divided by $\eta$. The chosen step is for the f64 fixture. For larger graphs sample random directions and sweep several step sizes. Compare relative errors with a denominator floor and absolute errors near zero. The final descent assertion checks that the gradient sign actually lowers the objective on this fixture.

Before shipping, extend these checks to random windows, direct frame-level reference spectra, nonfinite ingress, allocator failures, prepared versus eager gradients with multiple consumers, chunk-size invariance and full-track stereo nulls. These tests establish numerical behavior on the listed fixtures. Separation quality still needs held-out sessions and separate listening tests for the target and remainder.

## 14. Standalone Zig module

`Audio(f32, 1024, 256)` selects the small producer plan. Use `Shape.init` to obtain `samples`, `coeffs` and `masks` before allocating. Keep the plan constant and pass a separate `Work` to each concurrent call. The compact f64 fixture below rebuilds its plan per evaluation for test isolation.

```zig
const std = @import("std");
const T = std.testing;
fn product(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}
fn real(i: usize) f64 {
    return @floatFromInt(i);
}

pub fn Audio(comptime R: type, comptime n: usize, comptime hop: usize) type {
    if (R != f32 and R != f64) @compileError("expected f32 or f64");
    if (n < 2 or n & (n - 1) != 0 or hop == 0 or hop > n) @compileError("invalid FFT size or hop");
    return struct {
        const Self = @This();
        pub const bins = n / 2 + 1;
        pub const pad = (n - 1) / hop * hop;
        fn scalar(x: f64) R {
            return @floatCast(x);
        }
        pub const C = extern struct {
            r: R = 0,
            i: R = 0,
            fn plus(a: C, b: C) C {
                return .{ .r = a.r + b.r, .i = a.i + b.i };
            }
            fn minus(a: C, b: C) C {
                return .{ .r = a.r - b.r, .i = a.i - b.i };
            }
            fn scale(a: C, s: R) C {
                return .{ .r = a.r * s, .i = a.i * s };
            }
            fn conj(a: C) C {
                return .{ .r = a.r, .i = -a.i };
            }
            fn mul(a: C, b: C) C {
                return .{ .r = a.r * b.r - a.i * b.i, .i = a.r * b.i + a.i * b.r };
            }
            fn dot(a: C, b: C) R {
                return a.r * b.r + a.i * b.i;
            }
        };
        pub const Work = [n]C;
        pub const Shape = struct {
            batch: usize,
            channels: usize,
            len: usize,
            rate: u32,
            frames: usize,
            lanes: usize,
            samples: usize,
            coeffs: usize,
            masks: usize,
            pub fn init(b: usize, c: usize, l: usize, rate: u32) !Shape {
                if (b == 0 or c == 0 or l == 0 or rate == 0) return error.Shape;
                const extent = try std.math.add(usize, l - 1, pad);
                _ = try std.math.add(usize, extent, n);
                const m = extent / hop + 1;
                const lanes = try product(b, c);
                const samples = try product(lanes, l);
                const masks = try product(try product(b, m), bins);
                const coeffs = try product(masks, c);
                _ = try product(samples, @sizeOf(R));
                _ = try product(coeffs, @sizeOf(C));
                return .{ .batch = b, .channels = c, .len = l, .rate = rate, .frames = m, .lanes = lanes, .samples = samples, .coeffs = coeffs, .masks = masks };
            }
            fn check(s: Shape, x: []const R, z: []const C) !void {
                if (x.len != s.samples or z.len != s.coeffs) return error.Shape;
            }
        };
        roots: [n / 2]C,
        analysis: [n]R,
        dual: [n]R,

        pub fn sine() !Self {
            var w: [n]R = undefined;
            for (&w, 0..) |*a, j| a.* = scalar(@sin(std.math.pi * (real(j) + 0.5) / real(n)));
            return init(&w);
        }
        pub fn init(w: *const [n]R) !Self {
            var p: Self = undefined;
            var d: [hop]f64 = @splat(0);
            for (w, 0..) |a, j| {
                if (!std.math.isFinite(a)) return error.Window;
                d[j % hop] += @as(f64, a) * a;
            }
            for (w, 0..) |a, j| {
                const power = d[j % hop];
                if (!std.math.isFinite(power) or power <= 1e-12) return error.Window;
                p.analysis[j] = a;
                p.dual[j] = scalar(@as(f64, a) / power);
            }
            for (&p.roots, 0..) |*v, k| {
                const angle = -2 * std.math.pi * real(k) / real(n);
                v.* = .{ .r = scalar(@cos(angle)), .i = scalar(@sin(angle)) };
            }
            return p;
        }

        pub fn fft(p: *const Self, z: *Work, inverse: bool) void {
            var j: usize = 0;
            for (1..n) |i| {
                var bit: usize = n / 2;
                while (j & bit != 0) : (bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) std.mem.swap(C, &z[i], &z[j]);
            }
            var width: usize = 2;
            while (width <= n) : (width *= 2) {
                const half = width / 2;
                var base: usize = 0;
                while (base < n) : (base += width) {
                    for (0..half) |k| {
                        const root = p.roots[k * (n / width)];
                        const a = z[base + k];
                        const b = z[base + k + half].mul(if (inverse) root.conj() else root);
                        z[base + k] = a.plus(b);
                        z[base + k + half] = a.minus(b);
                    }
                }
            }
            if (inverse) for (z) |*v| {
                v.* = v.scale(1.0 / scalar(real(n)));
            };
        }
        fn edge(k: usize) bool {
            return k == 0 or k == n / 2;
        }
        fn project(v: C, k: usize) C {
            return if (edge(k)) .{ .r = v.r } else v;
        }

        // A or S*. Gather a windowed frame, then pack the positive frequencies.
        fn gather(p: *const Self, s: Shape, x: []const R, z: []C, tmp: *Work, comptime adj: bool) !void {
            try s.check(x, z);
            const w = if (adj) &p.dual else &p.analysis;
            for (0..s.lanes) |l| {
                for (0..s.frames) |m| {
                    for (tmp, 0..) |*v, j| {
                        const t = m * hop + j;
                        v.* = .{ .r = if (t >= pad and t - pad < s.len) x[l * s.len + t - pad] * w[j] else 0 };
                    }
                    p.fft(tmp, false);
                    const off = (l * s.frames + m) * bins;
                    for (0..bins) |k| {
                        const a = project(tmp[k], k);
                        z[off + k] = if (adj) a.scale(if (edge(k)) 1.0 / scalar(real(n)) else 2.0 / scalar(real(n))) else a;
                    }
                }
            }
        }
        // S or A*. Mirror, invert, then add into the retained time interval.
        fn scatter(p: *const Self, s: Shape, z: []const C, x: []R, tmp: *Work, comptime adj: bool) !void {
            try s.check(x, z);
            @memset(x, 0);
            const w = if (adj) &p.analysis else &p.dual;
            for (0..s.lanes) |l| {
                for (0..s.frames) |m| {
                    const off = (l * s.frames + m) * bins;
                    for (0..bins) |k| {
                        const a = project(z[off + k], k);
                        tmp[k] = if (adj) a.scale(if (edge(k)) scalar(real(n)) else scalar(real(n / 2))) else a;
                        if (!edge(k)) tmp[n - k] = tmp[k].conj();
                    }
                    p.fft(tmp, true);
                    for (tmp, 0..) |v, j| {
                        const t = m * hop + j;
                        if (t >= pad and t - pad < s.len) x[l * s.len + t - pad] += v.r * w[j];
                    }
                }
            }
        }
        pub fn stft(p: *const Self, s: Shape, x: []const R, z: []C, tmp: *Work) !void {
            try p.gather(s, x, z, tmp, false);
        }
        pub fn istft(p: *const Self, s: Shape, z: []const C, x: []R, tmp: *Work) !void {
            try p.scatter(s, z, x, tmp, false);
        }
        pub fn stftVjp(p: *const Self, s: Shape, g: []const C, dx: []R, tmp: *Work) !void {
            try p.scatter(s, g, dx, tmp, true);
        }
        pub fn istftVjp(p: *const Self, s: Shape, g: []const R, dz: []C, tmp: *Work) !void {
            try p.gather(s, g, dz, tmp, true);
        }
        fn maskIndex(s: Shape, i: usize) usize {
            const block = s.frames * bins;
            return (i / block / s.channels) * block + i % block;
        }
        pub fn mask(s: Shape, x: []const C, h: []const C, y: []C) !void {
            if (x.len != s.coeffs or h.len != s.masks or y.len != x.len) return error.Shape;
            for (x, y, 0..) |v, *o, i| o.* = project(v.mul(h[maskIndex(s, i)]), i % bins);
        }
        pub fn maskVjp(s: Shape, x: []const C, h: []const C, g: []const C, dx: []C, dh: []C) !void {
            if (x.len != s.coeffs or h.len != s.masks or g.len != x.len or dx.len != x.len or dh.len != h.len) return error.Shape;
            @memset(dh, .{});
            for (x, g, dx, 0..) |v, u, *a, i| {
                const j = maskIndex(s, i);
                const b = project(u, i % bins);
                a.* = b.mul(h[j].conj());
                dh[j] = dh[j].plus(b.mul(v.conj()));
            }
        }
        // Half mean squared log-amplitude difference, target held fixed.
        pub fn logLoss(y: []const C, target: []const C, eps: R, dy: []C) !f64 {
            if (y.len == 0 or y.len != target.len or dy.len != y.len) return error.Shape;
            const floor = @as(f64, eps) * eps;
            if (!(eps > 0) or !(floor > 0) or !std.math.isFinite(floor)) return error.Epsilon;
            var sum: f64 = 0;
            for (y, target, dy) |v, t, *g| {
                const q = @as(f64, v.r) * v.r + @as(f64, v.i) * v.i + floor;
                const r = @as(f64, t.r) * t.r + @as(f64, t.i) * t.i + floor;
                const e = 0.5 * (@log(q) - @log(r));
                sum += e * e;
                const gain = e / real(y.len) / q;
                g.* = .{ .r = scalar(gain * v.r), .i = scalar(gain * v.i) };
            }
            return 0.5 * sum / real(y.len);
        }
    };
}

const D = Audio(f64, 8, 3);
const Z = D.C;
const tol = 2e-11;
fn wave(j: usize) f64 {
    return @sin(0.37 * real(j) + 0.2) + 0.2 * @cos(1.71 * real(j));
}
fn dotReal(a: []const f64, b: []const f64) f64 {
    var total: f64 = 0;
    for (a, b) |v, u| total += v * u;
    return total;
}
fn dotComplex(a: []const Z, b: []const Z) f64 {
    var total: f64 = 0;
    for (a, b) |v, u| total += v.dot(u);
    return total;
}

test "complex FFT versus direct DFT and inverse" {
    const p = try D.sine();
    var x: D.Work = undefined;
    for (&x, 0..) |*v, i| v.* = .{ .r = wave(i), .i = wave(i + 18) };
    var z = x;
    p.fft(&z, false);
    for (z, 0..) |v, k| {
        var a: Z = .{};
        for (x, 0..) |u, j| {
            const angle = -2 * std.math.pi * real(j * k) / 8;
            a.r += u.r * @cos(angle) - u.i * @sin(angle);
            a.i += u.i * @cos(angle) + u.r * @sin(angle);
        }
        try T.expectApproxEqAbs(a.r, v.r, tol);
        try T.expectApproxEqAbs(a.i, v.i, tol);
    }
    p.fft(&z, true);
    for (x, z) |u, v| {
        try T.expectApproxEqAbs(u.r, v.r, tol);
        try T.expectApproxEqAbs(u.i, v.i, tol);
    }
}

test "all frame residues, independent lanes and both Euclidean transposes" {
    const p = try D.sine();
    var tmp: D.Work = undefined;
    const a = T.allocator;
    for (1..22) |len| {
        const s = try D.Shape.init(2, 2, len, 48000);
        const x = try a.alloc(f64, s.samples);
        defer a.free(x);
        const y = try a.alloc(f64, s.samples);
        defer a.free(y);
        const z = try a.alloc(Z, s.coeffs);
        defer a.free(z);
        const g = try a.alloc(Z, s.coeffs);
        defer a.free(g);
        for (x, 0..) |*v, i| v.* = if (i < len) 0 else wave(i);
        for (g, 0..) |*v, i| v.* = .{ .r = wave(i + 3), .i = wave(i + 11) };
        try p.stft(s, x, z, &tmp);
        for (z[0 .. s.frames * D.bins]) |v| try T.expect(v.dot(v) == 0);
        try p.istft(s, z, y, &tmp);
        for (x, y) |u, v| try T.expectApproxEqAbs(u, v, tol);
        try p.stftVjp(s, g, y, &tmp);
        try T.expectApproxEqAbs(dotComplex(z, g), dotReal(x, y), tol);
        try p.istft(s, g, y, &tmp);
        try p.istftVjp(s, x, z, &tmp);
        try T.expectApproxEqAbs(dotReal(x, y), dotComplex(z, g), tol);
        for (z, 0..) |v, i| if (D.edge(i % D.bins)) try T.expect(v.i == 0);
        try p.stftVjp(s, z, y, &tmp);
        for (x, y) |u, v| try T.expectApproxEqAbs(u, v, tol);
    }
}

test "f32 separator sizes, impulses, DC, alternating samples, unit mask" {
    inline for (.{ 1024, 2048 }) |n| {
        const F = Audio(f32, n, n / 4);
        const p = try F.sine();
        var tmp: F.Work = undefined;
        const s = try F.Shape.init(1, 2, n + 13, 48000);
        const a = T.allocator;
        const x = try a.alloc(f32, s.samples);
        defer a.free(x);
        const y = try a.alloc(f32, s.samples);
        defer a.free(y);
        const z = try a.alloc(F.C, s.coeffs);
        defer a.free(z);
        const out = try a.alloc(F.C, s.coeffs);
        defer a.free(out);
        const h = try a.alloc(F.C, s.masks);
        defer a.free(h);
        @memset(h, .{ .r = 1 });
        @memset(x, 0);
        x[0] = 1;
        x[s.len - 1] = -1;
        for (x[s.len..], 0..) |*v, j| v.* = if (j % 2 == 0) 0.75 else -0.25;
        try p.stft(s, x, z, &tmp);
        try F.mask(s, z, h, out);
        try p.istft(s, out, y, &tmp);
        for (x, y) |v, u| try T.expectApproxEqAbs(v, u, 2e-6);
    }
}

test "invalid geometry, workspace views, uncovered phase and silence" {
    try T.expectError(error.Shape, D.Shape.init(1, 1, 0, 48000));
    try T.expectError(error.Overflow, D.Shape.init(1, 1, std.math.maxInt(usize), 1));
    try T.expectError(error.Window, D.init(&.{ 1, 1, 0, 1, 1, 0, 1, 1 }));
    const s = try D.Shape.init(1, 1, 1, 48000);
    const p = try D.sine();
    var w: D.Work = undefined;
    var z: [1]Z = .{.{}};
    try T.expectError(error.Shape, p.stft(s, &.{0}, &z, &w));
    try T.expectError(error.Epsilon, D.logLoss(&.{.{}}, &.{.{}}, 0, &z));
    try T.expect(try D.logLoss(&.{.{}}, &.{.{}}, 1e-4, &z) == 0);
    try T.expect(z[0].dot(z[0]) == 0);
}

// Small, fixed fixture. Explicit intermediates make gradient fan-in visible.
const fixture_len = 2 * 2 * 7;
const count = 2 * 2 * 5 * 5;
const fixture_masks = count / 2;
fn objective(x: *const [fixture_len]f64, h: *const [fixture_masks]Z, dx: *[fixture_len]f64, dh: *[fixture_masks]Z) !f64 {
    const s = try D.Shape.init(2, 2, 7, 48000);
    const p = try D.sine();
    var w: D.Work = undefined;
    var target: [fixture_len]f64 = undefined;
    for (&target, 0..) |*v, i| v.* = 0.3 * wave(2 * i);
    var mix: [count]Z = undefined;
    var masked: [count]Z = undefined;
    var audio: [fixture_len]f64 = undefined;
    var prediction: [count]Z = undefined;
    var label: [count]Z = undefined;
    try p.stft(s, x, &mix, &w);
    try D.mask(s, &mix, h, &masked);
    try p.istft(s, &masked, &audio, &w);
    try p.stft(s, &audio, &prediction, &w);
    try p.stft(s, &target, &label, &w);

    var dp: [count]Z = undefined;
    var da: [fixture_len]f64 = undefined;
    var dm: [count]Z = undefined;
    var dz: [count]Z = undefined;
    var loss = try D.logLoss(&prediction, &label, 0.07, &dp);
    try p.stftVjp(s, &dp, &da, &w);
    for (audio, target, &da) |v, t, *g| {
        const e = v - t;
        loss += 0.5 * e * e / fixture_len;
        g.* += e / fixture_len;
    }
    try p.istftVjp(s, &da, &dm, &w);
    try D.maskVjp(s, &mix, h, &dm, &dz, dh);
    try p.stftVjp(s, &dz, dx, &w);
    return loss;
}

test "every input and linked mask coordinate by central differences, then descend" {
    var x: [fixture_len]f64 = undefined;
    var h: [fixture_masks]Z = undefined;
    for (&x, 0..) |*v, i| v.* = wave(i);
    for (&h, 0..) |*v, i| v.* = .{ .r = 0.5 + 0.1 * wave(i), .i = 0.2 * wave(i + 2) };
    var dx: [fixture_len]f64 = undefined;
    var dh: [fixture_masks]Z = undefined;
    var scratch_x: [fixture_len]f64 = undefined;
    var scratch_h: [fixture_masks]Z = undefined;
    const before = try objective(&x, &h, &dx, &dh);
    const step = 1e-6;
    for (0..fixture_len + 2 * fixture_masks) |i| {
        const j = i -| fixture_len;
        const v = if (i < fixture_len) &x[i] else if (j % 2 == 0) &h[j / 2].r else &h[j / 2].i;
        const g = if (i < fixture_len) dx[i] else if (j % 2 == 0) dh[j / 2].r else dh[j / 2].i;
        const old = v.*;
        v.* = old + step;
        const hi = try objective(&x, &h, &scratch_x, &scratch_h);
        v.* = old - step;
        const lo = try objective(&x, &h, &scratch_x, &scratch_h);
        v.* = old;
        try T.expectApproxEqAbs(g, (hi - lo) / (2 * step), 2e-8);
    }
    for (&h, dh) |*v, g| v.* = v.minus(g.scale(0.1));
    try T.expect(try objective(&x, &h, &dx, &dh) < before);
}
```

## 15. CL1 tensor adapter

Append this block to the first listing using the second command in section 1. The adapter is an eager forward bridge. The caller owns the returned Tensor and must retain the original length and sample rate for synthesis. The test reverses a four-sample impulse. Its new position is sample 3, outside frame zero and at local index 6 of frame one. Checking the second frame's DC component verifies that the adapter reads logical time order.

```zig
const cl1 = @import("cl1");
const Tensor = cl1.tensor.Tensor;

pub fn analyzeTensor(comptime n: usize, comptime hop: usize, a: std.mem.Allocator, p: *const Audio(f32, n, hop), x: Tensor, rate: u32, tmp: *Audio(f32, n, hop).Work) !Tensor {
    const F = Audio(f32, n, hop);
    const dims = x.dims();
    if (dims.len != 3) return error.Shape;
    const s = try F.Shape.init(dims[0], dims[1], dims[2], rate);
    var dense_copy: ?Tensor = null;
    defer if (dense_copy) |*owner| owner.deinit();
    const src: []const f32 = (try x.span()) orelse blk: {
        dense_copy = try x.copy(a);
        break :blk (try dense_copy.?.span()).?;
    };
    var out = try Tensor.zeros(a, &.{ s.batch, s.channels, s.frames, F.bins, 2 });
    errdefer out.deinit();
    const dst = try out.writable();
    comptime {
        if (@sizeOf(F.C) != 2 * @sizeOf(f32) or @alignOf(F.C) != @alignOf(f32) or @offsetOf(F.C, "i") != @sizeOf(f32)) @compileError("complex layout");
    }
    const pairs: [*]F.C = @ptrCast(dst.ptr);
    try p.stft(s, src, pairs[0..s.coeffs], tmp);
    return out;
}

test "CL1 packed spectrum from a reversed time view" {
    const F = Audio(f32, 8, 3);
    const p = try F.sine();
    var w: F.Work = undefined;
    var x = try Tensor.from(T.allocator, &.{ 1, 1, 4 }, &.{ 1, 0, 0, 0 });
    defer x.deinit();
    var view = try x.reverse(2);
    defer view.deinit();
    var out = try analyzeTensor(8, 3, T.allocator, &p, view, 48000, &w);
    defer out.deinit();
    try T.expectEqualSlices(usize, &.{ 1, 1, 4, 5, 2 }, out.dims());
    try T.expectEqual(@as(f32, 0), try out.get(0));
    try T.expectApproxEqAbs(p.analysis[6], try out.get(10), 1e-6);
    try T.expectEqual(@as(f32, 1), try x.get(0));
}
```
