# Hard Function Modeling — Kernels for `ml-core` and `ml-runtime`

Below are the kernels that actually cost you debugging time: GEMM, conv, softmax/CE, layernorm, attention, int8 requant, fixed-point, and the straight-through quant node. Every one is written against comptime shapes (the hot path), with explicit alignment contracts, zero allocation, and the backward pass included — because the backward pass is where the subtle bugs live.

---

## 0. The three rules these kernels obey

1. **Comptime shapes, runtime data.** `comptime M, K, N` lets Zig unroll, choose vector widths, and reject bad shapes at compile time. Batch dim is the one thing that stays runtime — handled by a thin wrapper that loops the comptime kernel.
2. **Alignment is a contract, not a hope.** Every tensor is allocated 32-byte aligned; kernels take `[*]align(32)` and `@ptrCast` to vector loads. Debug builds assert; release builds trust.
3. **No allocation, no branches in inner loops.** Scratch is passed in. Tail handling is a separate comptime branch (`if (N % VLEN != 0)`), never a runtime check.

---

## 1. Vector primitives — the foundation

```zig
const std = @import("std");

pub const VLEN = 8; // f32 lanes: AVX2 = 8, NEON = 4 (use 2×4), scalar = 1
pub const V = @Vector(VLEN, f32);
pub const ALIGN = 32;

inline fn loadV(p: [*]align(ALIGN) const f32) V {
    return @as(*const [VLEN]f32, @ptrCast(p)).*;
}
inline fn storeV(p: [*]align(ALIGN) f32, v: V) void {
    @as(*[VLEN]f32, @ptrCast(p)).* = v;
}
inline fn splat(x: f32) V { return @splat(x); }
inline fn hsum(v: V) f32 { return @reduce(.Add, v); }

/// Horizontal dot of two aligned VLEN-vectors.
inline fn dotV(a: V, b: V) f32 { return hsum(a * b); }
```

**Why `VLEN = 8` and not `std.simd.suggestVectorLength(f32)`?** For deterministic cross-target testing, a fixed width is worth more than optimal width — your golden-output comparisons won't shift when you switch targets. If you want per-target tuning, make it a `build.zig` option, not a runtime value.

---

## 2. GEMM — forward and both backwards

This is the kernel everything else calls. The register-blocked form keeps `MR` rows of `C` in vector registers across the `k` loop.

```zig
const MR = 4; // register rows of C

/// C[M×N] = A[M×K] @ B[K×N], all row-major, N % VLEN == 0.
pub fn gemmNN(
    comptime M: usize, comptime K: usize, comptime N: usize,
    a: [*]align(ALIGN) const f32,
    b: [*]align(ALIGN) const f32,
    c: [*]align(ALIGN) f32,
) void {
    comptime std.debug.assert(N % VLEN == 0);
    const NC = N / VLEN;

    var i: usize = 0;
    while (i + MR <= M) : (i += MR) {
        var j: usize = 0;
        while (j < NC) : (j += 1) {
            var acc: [MR]V = .{splat(0.0)} ** MR;
            var k: usize = 0;
            while (k < K) : (k += 1) {
                const bv = loadV(b + k * N + j * VLEN);
                inline for (0..MR) |r| {
                    acc[r] = @mulAdd(V, splat(a[(i + r) * K + k]), bv, acc[r]);
                }
            }
            inline for (0..MR) |r| storeV(c + (i + r) * N + j * VLEN, acc[r]);
        }
    }
    // tail rows (< MR)
    while (i < M) : (i += 1) {
        var j: usize = 0;
        while (j < NC) : (j += 1) {
            var acc: V = splat(0.0);
            var k: usize = 0;
            while (k < K) : (k += 1) {
                acc = @mulAdd(V, splat(a[i * K + k]), loadV(b + k * N + j * VLEN), acc);
            }
            storeV(c + i * N + j * VLEN, acc);
        }
    }
}

/// C[M×N] = A[M×K] @ B^T[K×N]  where B is stored N×K (i.e. B^T is K×N).
/// The "NT" form — used by every backward pass.
pub fn gemmNT(
    comptime M: usize, comptime K: usize, comptime N: usize,
    a: [*]align(ALIGN) const f32,   // M×K
    b: [*]align(ALIGN) const f32,   // N×K  (row j is the K-vector B^T[:,j])
    c: [*]align(ALIGN) f32,         // M×N
) void {
    comptime std.debug.assert(K % VLEN == 0);
    const KC = K / VLEN;

    var i: usize = 0;
    while (i < M) : (i += 1) {
        var j: usize = 0;
        while (j < N) : (j += 1) {
            var acc: V = splat(0.0);
            var kk: usize = 0;
            while (kk < KC) : (kk += 1) {
                const av = loadV(a + i * K + kk * VLEN);
                const bv = loadV(b + j * K + kk * VLEN);
                acc = @mulAdd(V, av, bv, acc);
            }
            c[i * N + j] = hsum(acc);
        }
    }
}
```

**Backward of `C = A @ B`** (given `dC`):

```zig
pub fn gemmBackward(
    comptime M: usize, comptime K: usize, comptime N: usize,
    a: [*]align(ALIGN) const f32,     // M×K
    b: [*]align(ALIGN) const f32,     // K×N
    dc: [*]align(ALIGN) const f32,    // M×N
    da: [*]align(ALIGN) f32,          // M×K  (accumulated into, not overwritten)
    db: [*]align(ALIGN) f32,          // K×N  (accumulated into)
) void {
    // dA[M×K] += dC[M×N] @ B^T[N×K]      → gemmNT(M, N, K) with (dc, b, da)
    // dB[K×N] += A^T[K×M] @ dC[M×N]      → gemmTN(K, M, N) with (a, dc, db)
    gemmNTAcc(M, N, K, dc, b, da);
    gemmTNAcc(K, M, N, a, dc, db);
}
```

`gemmTNAcc` is the transposed-A form (`C += A^T @ B`). The clean way to get it without writing a third kernel is to **transpose A into a scratch buffer once** and call `gemmNN` — the transpose is `O(MK)` and the GEMM is `O(MKN)`, so for small models it's free. Write the transpose as its own 20-line kernel and keep only two GEMM kernels total.

**Accumulation semantics matter:** backward kernels *accumulate* (`+=`) because a tensor can feed multiple consumers. Make `*Acc` variants explicit and have the tape zero gradients before the backward walk.

---

## 3. Conv2d via im2col

```zig
pub fn im2col(
    comptime Cin: usize, comptime H: usize, comptime W: usize,
    comptime KH: usize, comptime KW: usize,
    comptime stride: usize, comptime pad: usize,
    x: [*]align(ALIGN) const f32,   // Cin×H×W
    col: [*]align(ALIGN) f32,       // (Cin*KH*KW) × (Hout*Wout)
) void {
    const Hout = (H + 2 * pad - KH) / stride + 1;
    const Wout = (W + 2 * pad - KW) / stride + 1;
    var c: usize = 0;
    while (c < Cin) : (c += 1) {
        var kh: usize = 0;
        while (kh < KH) : (kh += 1) {
            var kw: usize = 0;
            while (kw < KW) : (kw += 1) {
                const row = (c * KH + kh) * KW + kw;
                var oh: usize = 0;
                while (oh < Hout) : (oh += 1) {
                    const ih = oh * stride + kh;
                    var ow: usize = 0;
                    while (ow < Wout) : (ow += 1) {
                        const iw = ow * stride + kw;
                        const dst = col[row * (Hout * Wout) + oh * Wout + ow];
                        if (ih >= pad and ih - pad < H and iw >= pad and iw - pad < W) {
                            col[row * (Hout * Wout) + oh * Wout + ow] =
                                x[(c * H + (ih - pad)) * W + (iw - pad)];
                        } else {
                            col[row * (Hout * Wout) + oh * Wout + ow] = 0.0;
                        }
                    }
                }
            }
        }
    }
}
```

Then conv forward is literally `gemmNN(Cout, Cin*KH*KW, Hout*Wout, w, col, y)` after reshaping the weight to `Cout × (Cin*KH*KW)`.

**col2im is the backward** — the transpose of im2col, accumulating:

```zig
pub fn col2imAcc(
    comptime Cin: usize, comptime H: usize, comptime W: usize,
    comptime KH: usize, comptime KW: usize,
    comptime stride: usize, comptime pad: usize,
    dcol: [*]align(ALIGN) const f32,
    dx: [*]align(ALIGN) f32,        // accumulated into
) void {
    // exact mirror of im2col with +=
    const Hout = (H + 2 * pad - KH) / stride + 1;
    const Wout = (W + 2 * pad - KW) / stride + 1;
    var c: usize = 0;
    while (c < Cin) : (c += 1) {
        var kh: usize = 0;
        while (kh < KH) : (kh += 1) {
            var kw: usize = 0;
            while (kw < KW) : (kw += 1) {
                const row = (c * KH + kh) * KW + kw;
                var oh: usize = 0;
                while (oh < Hout) : (oh += 1) {
                    const ih = oh * stride + kh;
                    var ow: usize = 0;
                    while (ow < Wout) : (ow += 1) {
                        const iw = ow * stride + kw;
                        if (ih >= pad and ih - pad < H and iw >= pad and iw - pad < W) {
                            dx[(c * H + (ih - pad)) * W + (iw - pad)] +=
                                dcol[row * (Hout * Wout) + oh * Wout + ow];
                        }
                    }
                }
            }
        }
    }
}
```

**The bug that bites everyone here:** `Hout`/`Wout` must be computed identically in forward and backward. Put them in a `ConvShape` comptime struct returned by a single function so the two paths can't drift.

---

## 4. Softmax, log-softmax, and fused cross-entropy

```zig
/// Numerically stable softmax over one row.
pub fn softmaxRow(x: []const f32, out: []f32) void {
    var m: f32 = -std.math.inf(f32);
    for (x) |v| m = @max(m, v);
    var s: f32 = 0.0;
    for (x, out) |v, *o| {
        o.* = @exp(v - m);
        s += o.*;
    }
    const inv = 1.0 / s;
    for (out) |*o| o.* *= inv;
}
```

**Fused softmax + cross-entropy forward and backward** — this is the one worth fusing, because materializing `p` for every batch row is both slow and where people get the scaling wrong:

```zig
pub fn softmaxCEFwd(
    comptime B: usize, comptime N: usize,
    logits: [*]align(ALIGN) const f32,   // B×N
    targets: []const u32,                // B
    dlogits: [*]align(ALIGN) f32,        // B×N  — written in-place, ready for backward
) f32 {
    var loss: f32 = 0.0;
    const inv_b: f32 = 1.0 / @as(f32, @floatFromInt(B));
    var b: usize = 0;
    while (b < B) : (b += 1) {
        const row = logits[b * N ..][0..N];
        var m: f32 = -std.math.inf(f32);
        for (row) |v| m = @max(m, v);
        var s: f32 = 0.0;
        for (row) |v| s += @exp(v - m);
        const lse = m + @log(s);
        loss += lse - row[targets[b]];
        const dst = dlogits[b * N ..][0..N];
        for (row, dst) |v, *o| o.* = @exp(v - lse);
        dst[targets[b]] -= 1.0;
        for (dst) |*o| o.* *= inv_b;
    }
    return loss * inv_b;
}
```

The result in `dlogits` is already the scaled gradient — no separate backward pass needed for the loss node. This is the single highest-value fusion in the whole training loop: it eliminates two `B×N` intermediate tensors and one full pass over them.

---

## 5. LayerNorm — forward and backward

```zig
pub fn layernormFwd(
    comptime B: usize, comptime D: usize,
    x: [*]align(ALIGN) const f32,      // B×D
    gamma: [*]align(ALIGN) const f32,  // D
    beta: [*]align(ALIGN) const f32,   // D
    out: [*]align(ALIGN) f32,          // B×D
    mean_out: [*]align(ALIGN) f32,     // B
    rstd_out: [*]align(ALIGN) f32,     // B  (1/stddev)
) void {
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(D));
    const eps: f32 = 1e-5;
    var b: usize = 0;
    while (b < B) : (b += 1) {
        const xr = x[b * D ..][0..D];
        var mu: f32 = 0.0;
        for (xr) |v| mu += v;
        mu *= inv_d;
        var var_: f32 = 0.0;
        for (xr) |v| { const d = v - mu; var_ += d * d; }
        var_ *= inv_d;
        const rstd = 1.0 / @sqrt(var_ + eps);
        mean_out[b] = mu;
        rstd_out[b] = rstd;
        const orow = out[b * D ..][0..D];
        for (xr, gamma, beta, orow) |xv, g, bt, *o| {
            o.* = (xv - mu) * rstd * g + bt;
        }
    }
}
```

Backward needs `mean` and `rstd` saved from forward (that's why they're outputs):

```zig
pub fn layernormBwd(
    comptime B: usize, comptime D: usize,
    x: [*]align(ALIGN) const f32,
    gamma: [*]align(ALIGN) const f32,
    mean: [*]align(ALIGN) const f32,
    rstd: [*]align(ALIGN) const f32,
    dout: [*]align(ALIGN) const f32,
    dx: [*]align(ALIGN) f32,           // accumulated
    dgamma: [*]align(ALIGN) f32,       // accumulated
    dbeta: [*]align(ALIGN) f32,        // accumulated
) void {
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(D));
    var b: usize = 0;
    while (b < B) : (b += 1) {
        const xr = x[b * D ..][0..D];
        const dr = dout[b * D ..][0..D];
        const mu = mean[b];
        const rs = rstd[b];
        // two reductions over the row
        var s1: f32 = 0.0; // Σ dout·gamma
        var s2: f32 = 0.0; // Σ dout·gamma·x̂
        for (xr, gamma, dr) |xv, g, dv| {
            const xhat = (xv - mu) * rs;
            const dyg = dv * g;
            s1 += dyg;
            s2 += dyg * xhat;
        }
        s1 *= inv_d;
        s2 *= inv_d;
        const dxr = dx[b * D ..][0..D];
        for (xr, gamma, dr, dxr) |xv, g, dv, *o| {
            const xhat = (xv - mu) * rs;
            o.* += rs * (dv * g - s1 - xhat * s2);
        }
        for (dr, gamma, dgamma, dbeta) |dv, g, *dg, *db| {
            const xhat = 0.0; // placeholder — see note
            _ = xhat; _ = g; _ = dv; _ = dg; _ = db;
        }
        // dgamma / dbeta accumulation is over the whole batch, not per row —
        // hoist to a second pass (below).
    }
}
```

The per-row `dgamma`/`dbeta` loop above is deliberately a stub: those accumulate **across the batch**, so do them in a separate pass after the per-row `dx` loop:

```zig
    // second pass: dgamma[D] += Σ_b dout[b,d]·x̂ ; dbeta[D] += Σ_b dout[b,d]
    b = 0;
    while (b < B) : (b += 1) {
        const xr = x[b * D ..][0..D];
        const dr = dout[b * D ..][0..D];
        const mu = mean[b]; const rs = rstd[b];
        for (xr, dr, dgamma, dbeta) |xv, dv, *dg, *db| {
            dg.* += dv * (xv - mu) * rs;
            db.* += dv;
        }
    }
```

The **classic LayerNorm-backward bug** is folding the `dgamma` accumulation into the per-row loop and accidentally applying `rstd[b]` from the wrong row. Two passes are clearer and cache-fine.

---

## 6. Attention — online softmax forward, recompute backward

For small models the sequence is short, but the online form is worth it because it avoids an `S×S` matrix and is the right shape to port to a fixed-point runtime later.

```zig
pub fn attentionFwd(
    comptime S: usize, comptime D: usize,
    q: [*]align(ALIGN) const f32,   // S×D
    k: [*]align(ALIGN) const f32,   // S×D
    v: [*]align(ALIGN) const f32,   // S×D
    out: [*]align(ALIGN) f32,       // S×D
    lse_out: [*]align(ALIGN) f32,   // S   — saved for backward
) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var i: usize = 0;
    while (i < S) : (i += 1) {
        var m: f32 = -std.math.inf(f32);
        var l: f32 = 0.0;
        var acc: [D]f32 = .{0.0} ** D;
        var j: usize = 0;
        while (j < S) : (j += 1) {
            var s: f32 = 0.0;
            var d: usize = 0;
            while (d < D) : (d += 1) s += q[i * D + d] * k[j * D + d];
            s *= scale;
            const m_new = @max(m, s);
            const corr = @exp(m - m_new);
            const p = @exp(s - m_new);
            l = l * corr + p;
            d = 0;
            while (d < D) : (d += 1) acc[d] = acc[d] * corr + p * v[j * D + d];
            m = m_new;
        }
        const inv_l = 1.0 / l;
        var d: usize = 0;
        while (d < D) : (d += 1) out[i * D + d] = acc[d] * inv_l;
        lse_out[i] = m + @log(l);
    }
}
```

Backward needs `D_i = Σ_d dO[i,d]·O[i,d]` precomputed, then a second pass over `(i,j)`:

```zig
// precompute D_i
var d_i: [S]f32 = undefined;
for (0..S) |i| {
    var s: f32 = 0.0;
    for (0..D) |d| s += dout[i * D + d] * out[i * D + d];
    d_i[i] = s;
}

// then for each (i,j):
//   P_ij   = exp(S_ij - lse_i)
//   dV_j  += P_ij * dO_i
//   dP_ij  = dO_i · V_j
//   dS_ij  = P_ij * (dP_ij - D_i) / sqrt(D)
//   dQ_i  += dS_ij * K_j
//   dK_j  += dS_ij * Q_i
```

The recomputation of `S_ij` in backward is the price of not storing the `S×S` matrix. For embedded-scale `S` (≤ 128) it's a clear win — storing `S²` floats per head per layer is often the largest single activation in the model.

---

## 7. AdamW — the whole optimizer step

```zig
pub const AdamW = struct {
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    wd: f32 = 0.01,
    t: u64 = 0,

    pub fn step(
        self: *AdamW,
        comptime numel: usize,
        w: [*]align(ALIGN) f32,
        g: [*]align(ALIGN) const f32,
        m: [*]align(ALIGN) f32,   // first moment
        v: [*]align(ALIGN) f32,   // second moment
        lr: f32,
    ) void {
        self.t += 1;
        const b1t = 1.0 - std.math.pow(f32, self.beta1, @floatFromInt(self.t));
        const b2t = 1.0 - std.math.pow(f32, self.beta2, @floatFromInt(self.t));
        const bc1 = 1.0 / b1t;
        const bc2 = 1.0 / b2t;

        var i: usize = 0;
        while (i + VLEN <= numel) : (i += VLEN) {
            const gw = loadV(g + i);
            const mw = loadV(m + i);
            const vw = loadV(v + i);
            const ww = loadV(w + i);

            const m_new = @mulAdd(V, splat(self.beta1), mw, splat(1.0 - self.beta1) * gw);
            const v_new = @mulAdd(V, splat(self.beta2), vw,
                                  splat(1.0 - self.beta2) * gw * gw);
            storeV(m + i, m_new);
            storeV(v + i, v_new);

            const mhat = m_new * splat(bc1);
            const vhat = v_new * splat(bc2);
            const denom = @sqrt(vhat) + splat(self.eps);
            const upd = mhat / denom + splat(self.wd) * ww;
            storeV(w + i, ww - splat(lr) * upd);
        }
        // scalar tail
        while (i < numel) : (i += 1) {
            const gi = g[i];
            m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * gi;
            v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * gi * gi;
            const mhat = m[i] * bc1;
            const vhat = v[i] * bc2;
            w[i] -= lr * (mhat / (@sqrt(vhat) + self.eps) + self.wd * w[i]);
        }
    }
};
```

`std.math.pow` on the bias-correction is fine — it's once per step. The inner loop must not call anything that isn't `@mulAdd`/`@sqrt`.

---

## 8. Int8 GEMM with i32 accumulate and requantize

This is the runtime kernel. The i8×i8→i32 widening is the subtle part — you cannot reduce in i16 without overflow (`127×127×8 > 32767`).

```zig
/// C_i32[M×N] = A_i8[M×K] @ B_i8[K×N], accumulate into C (already zeroed or accumulated).
pub fn gemmI8(
    comptime M: usize, comptime K: usize, comptime N: usize,
    a: [*]const i8,
    b: [*]const i8,
    c: [*]i32,
) void {
    const IV = @Vector(16, i8);
    const I32V = @Vector(16, i32);
    comptime std.debug.assert(K % 16 == 0);

    var i: usize = 0;
    while (i < M) : (i += 1) {
        var j: usize = 0;
        while (j < N) : (j += 1) {
            var acc: I32V = @splat(0);
            var k: usize = 0;
            while (k < K) : (k += 16) {
                const av: IV = @as(*const [16]i8, @ptrCast(a + i * K + k)).*;
                // B is K×N, so column j is strided — collect 16 elements
                var bbuf: [16]i8 = undefined;
                inline for (0..16) |t| bbuf[t] = b[(k + t) * N + j];
                const bv: IV = bbuf;
                const aw: I32V = av;   // widening coercion i8 → i32
                const bw: I32V = bv;
                acc = @mulAdd(I32V, aw, bw, acc);
            }
            c[i * N + j] += @reduce(.Add, acc);
        }
    }
}
```

**The strided B access is the performance killer.** In practice you store the quantized weight **already transposed** (`N×K`) so the inner loop reads contiguous 16-byte chunks — that's the layout your exporter must emit, and it's why `gemmNT` is the runtime workhorse, not `gemmNN`.

Requantize:

```zig
/// out_i8 = clamp(round(acc * mult / 2^shift), -128, 127)
/// mult and shift come from: mult / 2^shift ≈ (s_a * s_b) / s_out
pub inline fn requantize(acc: i32, mult: i32, shift: u5) i8 {
    const prod: i64 = @as(i64, acc) * @as(i64, mult);
    const round: i64 = @as(i64, 1) << (shift - 1);
    const shifted = (prod + round) >> shift;
    return @intCast(std.math.clamp(shifted, -128, 127));
}

pub fn gemmI8Requant(
    comptime M: usize, comptime K: usize, comptime N: usize,
    a: [*]const i8, b: [*]const i8,   // b is N×K (transposed)
    out: [*]i8,
    mult: i32, shift: u5,
) void {
    var c_tmp: [M * N]i32 = undefined;
    gemmI8(M, K, N, a, b, &c_tmp);   // note: transposed-b variant
    for (0..M * N) |idx| out[idx] = requantize(c_tmp[idx], mult, shift);
}
```

**Rounding-mode parity is the whole ballgame.** The `+ round` before the shift is round-half-up; PyTorch's `quantize_per_tensor` uses round-half-to-even. If your golden-output diff is exactly 1 LSB on ~50% of values, that's why. Pick one — I recommend matching whatever your reference implementation does — and put it in **one** function that both the fake-quant (training) and real-quant (runtime) paths call.

---

## 9. Fixed-point Q-format GEMM (no-FPU targets)

For Cortex-M0 / M3 without an FPU, f32 is emulated in software at ~10× the cost. Q-format is exact and cheap.

```zig
/// Q1.15: value = x / 2^15, range [-1, 1). Use Q3.12 for accumulators.
pub const Q15_FRAC = 15;
pub const Q12_FRAC = 12;

/// (a * b) >> frac with round-half-up, saturating to i16.
pub inline fn qmulSat(a: i32, b: i32, comptime frac: u5) i16 {
    const prod: i64 = @as(i64, a) * @as(i64, b);
    const rounded = prod + (@as(i64, 1) << (frac - 1));
    const shifted = rounded >> frac;
    return @intCast(std.math.clamp(shifted, -32768, 32767));
}

/// Q-format GEMM: A[M×K] Q3.12, B[N×K] Q3.12 (transposed), C[M×N] Q3.12.
/// Accumulate in i32 (each product is i32 at Q7.24 after the *without* shift,
/// then a single shift at the end — one rounding, not K of them).
pub fn gemmQ(
    comptime M: usize, comptime K: usize, comptime N: usize,
    a: [*]const i16, b: [*]const i16, c: [*]i16,
) void {
    comptime std.debug.assert(K % 8 == 0);
    const V16 = @Vector(8, i16);
    const V32 = @Vector(8, i32);

    var i: usize = 0;
    while (i < M) : (i += 1) {
        var j: usize = 0;
        while (j < N) : (j += 1) {
            var acc: V32 = @splat(0);
            var k: usize = 0;
            while (k < K) : (k += 8) {
                const av: V16 = @as(*const [8]i16, @ptrCast(a + i * K + k)).*;
                const bv: V16 = @as(*const [8]i16, @ptrCast(b + j * K + k)).*;
                const aw: V32 = av;
                const bw: V32 = bv;
                acc = @mulAdd(V32, aw, bw, acc);
            }
            const sum: i32 = @reduce(.Add, acc);
            // one shift at the end: Q3.12 * Q3.12 = Q6.24 → >>12 → Q6.12
            c[i * N + j] = @intCast(std.math.clamp((sum + (1 << 11)) >> 12, -32768, 32767));
        }
    }
}
```

**The key discipline:** accumulate the full `K` in i32 *before* shifting. Shifting inside the loop introduces K rounding errors instead of one, and that error compounds exactly like the LayerNorm-backward bug — silently, and only at larger `K`.

**VDR-Zig's Q16 finding is worth heeding here:** keeping the remainder after the right shift (rather than discarding) measurably improves quality at the same bit width. If your target has the cycles, carry a few extra fractional bits in the accumulator and round once at the very end — that's what the `i32` accumulation above buys you.

---

## 10. The straight-through quantizer node

This is the training-side piece that makes QAT work. Forward applies real quantization; backward is the identity. It's a tagged-union op in the tape with a trivial backward closure — but the **rounding function must be shared with §8**.

```zig
pub const QuantParams = struct {
    scale: f32,
    zero_point: i32,
    qmin: i32 = -128,
    qmax: i32 = 127,
};

/// Fake-quant forward: x → clamp(round(x/scale) + zp) → (q - zp)*scale
pub fn fakeQuantForward(
    comptime numel: usize,
    x: [*]align(ALIGN) const f32,
    out: [*]align(ALIGN) f32,
    p: QuantParams,
) void {
    const inv_s = 1.0 / p.scale;
    var i: usize = 0;
    while (i < numel) : (i += 1) {
        const qf = x[i] * inv_s;
        // round-half-to-even, matching PyTorch
        const q = @round(qf);   // @round is half-away-from-zero in Zig!
        _ = q;
        const qi: i32 = @intFromFloat(@round(qf));
        const clamped = std.math.clamp(qi + p.zero_point, p.qmin, p.qmax);
        out[i] = @as(f32, @floatFromInt(clamped - p.zero_point)) * p.scale;
    }
}
```

**Read that comment carefully.** Zig's `@round` is round-half-away-from-zero, **not** round-half-to-even — PyTorch's `round` is half-to-even. If you want bit-exact parity with PyTorch (and you do, per the model2vec-zig result of `< 1e-5` absolute diff), implement round-half-to-even explicitly:

```zig
/// Round-half-to-even, matching IEEE 754 and PyTorch's round().
inline fn roundEven(x: f32) f32 {
    const fl = @floor(x);
    const diff = x - fl;
    if (diff > 0.5) return fl + 1.0;
    if (diff < 0.5) return fl;
    // exactly .5 → round to even
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}
```

Then backward is the identity: `dx = dout`. The tape node's backward closure is one line:

```zig
fn fakeQuantBackward(dout: [*]const f32, dx: [*]f32, numel: usize) void {
    @memcpy(dx[0..numel], dout[0..numel]);
}
```

**This is the whole STE.** The gradient flows through the clamp and round as if they weren't there. Combined with per-channel scales (a `scale[]` array indexed by output channel), this gets you QAT with 4 lines of backward code.

---

## 11. The calibration pass (for PTQ, and for initializing QAT scales)

Before QAT, you need per-tensor or per-channel min/max. This is a forward-only pass with running statistics:

```zig
pub fn calibrateMinMax(
    comptime numel: usize,
    x: [*]align(ALIGN) const f32,
    rmin: *f32, rmax: *f32,
) void {
    var mn: f32 = rmin.*;
    var mx: f32 = rmax.*;
    var i: usize = 0;
    while (i + VLEN <= numel) : (i += VLEN) {
        const v = loadV(x + i);
        mn = @min(mn, @reduce(.Min, v));
        mx = @max(mx, @reduce(.Max, v));
    }
    while (i < numel) : (i += 1) {
        mn = @min(mn, x[i]);
        mx = @max(mx, x[i]);
    }
    rmin.* = mn; rmax.* = mx;
}

/// Symmetric per-tensor: scale = max(|min|, |max|) / 127
pub fn symmetricScale(rmin: f32, rmax: f32) f32 {
    const amax = @max(@abs(rmin), @abs(rmax));
    return if (amax == 0.0) 1.0 else amax / 127.0;
}
```

Run calibration over a representative sample (~100 batches), then either export those scales (PTQ) or use them to initialize `QuantParams` for QAT.

---

## 12. Testing hooks — the four gates from the research

Wire these into `zig test` per kernel:

1. **Operator gradient check** — finite-difference the forward kernel, compare to the backward. Tolerance ~1e-3 relative for f32.
2. **Kernel parity vs reference** — dump the same inputs to PyTorch, compare outputs. Tolerance ~1e-5 absolute (model2vec-zig's bar).
3. **Data-rendering parity** — the preprocessing/tokenization gate. Cross-Stack's result says this is the gate worth 500× more held-out loss than arithmetic bugs. **Build it first.**
4. **Trajectory gate** — train N steps in Zig and in PyTorch on the same seed; compare loss curve within 0.15%.

For the int8 and fixed-point paths, add a fifth: **bit-exact comparison against the Python reference quantizer** — not tolerance, exact equality. If `gemmI8Requant`'s output differs from PyTorch's `quantize_per_tensor` by even one byte, you have a rounding-mode bug (§8 / §10), and you want to find it now, not after burning a week on "why is my accuracy 0.5% lower."

---

## What I'd build in what order

1. `gemmNN` + `gemmNT` + transpose → test against PyTorch. **Nothing else works until these are bit-comparable.**
2. `softmaxCEFwd` → gradient-check against finite differences. This one kernel validates your whole tape.
3. `layernormFwd` + `layernormBwd` → the two-pass `dgamma` structure. Validate against `torch.nn.functional.layer_norm`.
4. `im2col` + `gemmNN` + `col2imAcc` → one conv layer, one backward. Validate against `torch.nn.functional.conv2d`.
5. `attentionFwd` + recompute backward → validate against a 2-token case where you can hand-check every element.
6. `AdamW.step` → one step, compare weight deltas to `torch.optim.AdamW`.
7. `fakeQuantForward` with **round-half-to-even** → compare to `torch.fake_quantize_per_tensor_affine`, assert exact equality.
8. `gemmI8Requant` → compare to `torch.quantized` int8 matmul, assert exact equality.
9. `gemmQ` → no PyTorch reference exists; validate against the i8 path by converting both to f32 and checking the fixed-point version is within one Q-step.

The ordering is deliberate: each kernel's test is cheap once the previous one is trusted, and steps 7–8 are where bit-exactness has to be established, because after that it's all downstream of the quantizer's rounding convention.

# The Training Loop, Tape Integration, and the Export Path

The kernels from the last section are the **arithmetic**. What's missing is the **control plane**: the tape that records the graph, the loop that resets it each step, the data pipeline that feeds it, and the export path that turns a trained model into something Zant can compile. This is where the subtle bugs migrate — not in the matmul, but in parameter/activation lifetime and gradient accumulation semantics.

---

## 1. Tape design: fixed capacity, parameter watermark, arena reset

The ecosystem has converged on a very specific pattern. micrograd-zig's engine is a reverse-mode tape with **fixed capacity (no runtime allocs)**, and its training loop does exactly one thing at the top of each step:

```zig
tape.len = param_mark; // forward
```

The `param_mark` is the tape length **after** parameters were allocated. Everything after that mark is activations and transient nodes, and resetting `len` to the mark discards them wholesale before the next forward pass. zsl-mnist does the same thing with its `zsl.autodiff.Var(f32)` tape: every op records sequentially onto the tape, building a DAG, and `backward()` traverses it in reverse applying the chain rule.

Here's the structure that gives you that behavior with arena-backed storage:

```zig
pub const NodeId = u32;

pub const Node = struct {
    op: Op,
    inputs: []const NodeId,   // arena-allocated slice
    output: Tensor,            // data + shape
    grad: ?Tensor,             // lazily allocated on first backward write
    backward_fn: ?*const fn (self: *Node, tape: *Tape, dout: Tensor) void,
};

pub const Tape = struct {
    arena: std.heap.ArenaAllocator,
    nodes: std.ArrayListUnmanaged(Node) = .empty,
    /// All nodes with id < param_mark are parameters; >= are activations/transients.
    param_mark: NodeId = 0,
    training: bool = true,

    pub fn init(backing: std.mem.Allocator) Tape {
        return .{ .arena = std.heap.ArenaAllocator.init(backing) };
    }

    /// Allocate a leaf (parameter or input). Always appended before activations
    /// during model construction.
    pub fn leaf(self: *Tape, t: Tensor) !NodeId {
        const id: NodeId = @intCast(self.nodes.items.len);
        try self.nodes.append(self.arena.allocator(), .{
            .op = .leaf,
            .inputs = &.{},
            .output = t,
            .grad = null,
            .backward_fn = null,
        });
        return id;
    }

    /// End model construction: everything so far is a parameter.
    pub fn freezeParams(self: *Tape) void {
        self.param_mark = @intCast(self.nodes.items.len);
    }

    /// Discard activations, keep parameters. Call at top of every step.
    pub fn resetActivations(self: *Tape) void {
        self.nodes.shrinkRetainingCapacity(self.param_mark);
        // Gradients on params must be zeroed separately (see §3).
    }

    pub fn record(self: *Tape, op: Op, inputs: []const NodeId,
                  output: Tensor, bwd: *const fn (*Node, *Tape, Tensor) void) !NodeId {
        const id: NodeId = @intCast(self.nodes.items.len);
        try self.nodes.append(self.arena.allocator(), .{
            .op = op,
            .inputs = try self.arena.allocator().dupe(NodeId, inputs),
            .output = output,
            .grad = null,
            .backward_fn = bwd,
        });
        return id;
    }

    pub fn backward(self: *Tape, root: NodeId) !void {
        // Seed root gradient with 1.0 (loss is scalar).
        self.nodes.items[root].grad = Tensor.scalar(self.arena.allocator(), 1.0);
        // Reverse topological order: node ids are in forward-record order,
        // so a simple reverse index walk is already topologically correct.
        var i: usize = self.nodes.items.len;
        while (i > 0) {
            i -= 1;
            const node = &self.nodes.items[i];
            if (node.grad == null) continue;
            if (node.backward_fn) |bwd| bwd(node, self, node.grad.?);
        }
    }
};
```

**Why reverse-index order is valid:** nodes are appended in forward order, so any node's inputs always have smaller IDs. Walking `len-1 → 0` guarantees every consumer is processed before its producers, which is exactly reverse topological order for a straight-line tape. No explicit sort, no recursion depth on a deep model. This is the same trick micrograd-zig relies on by resetting `tape.len` rather than rebuilding a graph object.

**The arena discipline** is the second half of this. A generic `ArenaAllocator` that you reset per step is the simple version, but the ecosystem has a sharper design worth knowing: a **buffer pool that recycles buffers within a single forward pass** bounds steady-state memory and coexists with refcounted views and the tape, whereas a plain per-forward arena regresses on all three. Start with the arena; migrate to a pool only when you see memory peaks that a reset can't fix.

---

## 2. The training loop: forward, loss, backward, step

The loop itself is almost boring, which is the point. Every subtlety lives in the four lines around `resetActivations`.

```zig
pub const TrainConfig = struct {
    steps: usize,
    batch_size: usize,
    lr: f32,
    grad_clip: ?f32 = 1.0,
    log_every: usize = 100,
};

pub fn train(
    comptime M: usize, comptime K: usize, comptime N: usize,
    model: *Mlp(M, K, N),
    tape: *Tape,
    loader: *DataLoader,
    opt: *AdamW,
    cfg: TrainConfig,
) !void {
    var step: usize = 0;
    while (step < cfg.steps) : (step += 1) {
        // 1. Drop last step's activations, keep params.
        tape.resetActivations();

        // 2. Zero parameter gradients (params are ids < param_mark).
        for (tape.nodes.items[0..tape.param_mark]) |*n| {
            if (n.grad) |g| g.zero();
        }

        // 3. Fetch a batch.
        const batch = try loader.next();
        defer loader.release(batch);

        // 4. Forward.
        const logits = try model.forward(tape, batch.x);

        // 5. Fused softmax + CE: writes dlogits in place, returns scalar loss.
        const loss = try model.loss(tape, logits, batch.y);

        // 6. Backward (reverse-index walk over the tape).
        try tape.backward(loss);

        // 7. Optional gradient clipping, then optimizer step.
        if (cfg.grad_clip) |clip| clipGrads(tape, clip);
        opt.stepParams(tape);

        if (step % cfg.log_every == 0) {
            std.debug.print("step {d} loss {d:.6}\n", .{ step, tape.nodes.items[loss].output.data[0] });
        }
    }
}
```

The four things to get right:

**Reset before zero, not after.** `resetActivations()` shrinks the node list, which frees activation gradients along with activation nodes. Parameter nodes survive, so parameter gradients must be explicitly zeroed. Doing these in the wrong order either leaks activations or zeroes nothing.

**Loss is a tape node, not a float.** In the snippet above, `loss` is a `NodeId` and the scalar is read from `tape.nodes.items[loss].output.data[0]`. micrograd-zig's loop does exactly this — it accumulates the loss as a chain of tape `add` nodes and calls `tape.backward(loss)` on the final node. If you return a bare `f32` from your loss function, you've broken the graph.

**Accumulate into parameter gradients, not overwrite.** Every backward kernel from the previous section is an `*Acc` variant for this reason: a parameter can be consumed by multiple ops (weight tying, shared embeddings, residual paths), and each consumer contributes a partial gradient. `n.grad.? += contribution`, never `=`.

**Fused CE means one backward node.** Because `softmaxCEFwd` writes `dlogits` directly, the loss node's backward closure is a no-op that just hands `dlogits` to the logits node's gradient slot. You don't walk a chain of `log_softmax → nll → mean` nodes.

---

## 3. Parameter ownership: the model is a view over the tape

The subtle design choice: **parameters are tape nodes, not separate tensors**. The model holds `NodeId`s, not `*Tensor`.

```zig
pub fn Mlp(comptime M: usize, comptime K: usize, comptime N: usize) type {
    return struct {
        w1: NodeId, b1: NodeId,
        w2: NodeId, b2: NodeId,

        pub fn init(tape: *Tape, rng: std.Random, comptime H: usize) !Self {
            const w1 = try tape.leaf(try Tensor.randn(tape.arena.allocator(), .{ M, H }, rng));
            const b1 = try tape.leaf(try Tensor.zeros(tape.arena.allocator(), .{ H }));
            const w2 = try tape.leaf(try Tensor.randn(tape.arena.allocator(), .{ H, N }, rng));
            const b2 = try tape.leaf(try Tensor.zeros(tape.arena.allocator(), .{ N }));
            tape.freezeParams();   // mark after ALL params are allocated
            return .{ .w1 = w1, .b1 = b1, .w2 = w2, .b2 = b2 };
        }

        pub fn forward(self: Self, tape: *Tape, x: NodeId) !NodeId {
            const h = try tape.matmul(x, self.w1);
            const h2 = try tape.add(h, self.b1);
            const a = try tape.relu(h2);
            const o = try tape.matmul(a, self.w2);
            return tape.add(o, self.b2);
        }

        pub fn params(self: Self) [4]NodeId {
            return .{ self.w1, self.b1, self.w2, self.b2 };
        }
    };
}
```

**`freezeParams()` must be called after every parameter is allocated, and before any activation.** If you forget it, `param_mark` stays 0, `resetActivations()` wipes the entire tape including weights, and you get a segfault or a model that "trains" to zero loss because it has no parameters. Assert `tape.param_mark > 0` in the training loop.

zaneml takes this abstraction one level up: its `TapeMLP` wraps an **arbitrary-depth MLP in the same `Network` interface**, so the training loop doesn't know or care how many layers there are. Worth copying when you add depth — the loop stays identical, only the model type changes.

---

## 4. The data pipeline: dense and ragged are different contracts

The loader is where the Cross-Stack result says your real bug lives — a data-rendering mismatch cost ~500× more held-out loss than any arithmetic fault. So the loader deserves the same care as a kernel.

**Dense vs ragged.** A dense stream stacks into one array per batch (`[B, ...]`); a ragged one (variable-length sequences) comes back as a different shape per sample and needs padding or a length array. The 2026 loader literature treats these as **separate contracts, not one loader with a flag** — a dense store where every record is exactly one row of `item_shape`, and a ragged path that carries lengths explicitly. For embedded-scale models, start dense only; add ragged when you have sequences.

```zig
pub const Batch = struct {
    x: Tensor,        // [B, ...]
    y: Tensor,        // [B] or [B, ...]
    step: u64,        // for resumability
};

pub const DataLoader = struct {
    x_all: Tensor,    // [N, ...]
    y_all: Tensor,    // [N]
    order: []u32,     // permutation
    cursor: usize = 0,
    batch_size: usize,
    rng: std.Random,
    step: u64 = 0,

    /// Pure function of (seed, step) — resumable by seeking, no epoch to track.
    pub fn next(self: *DataLoader) !Batch {
        if (self.cursor + self.batch_size > self.order.len) {
            self.reshuffle();
            self.cursor = 0;
        }
        const idx = self.order[self.cursor .. self.cursor + self.batch_size];
        self.cursor += self.batch_size;
        self.step += 1;
        return .{
            .x = try gather(self.x_all, idx),
            .y = try gather(self.y_all, idx),
            .step = self.step,
        };
    }
};
```

The **step-based, seekable sampler** is the detail worth stealing: every mode is a pure function of `(seed, step)`, so a run **resumes exactly by seeking to a step** — there is no epoch counter to persist, and the shuffle is deterministic given the seed. That matters for your trajectory gate: if a run dies at step 4,317 and you want to reproduce the loss curve, you seek to 4,317 and get the same batches.

**The data-rendering gate** — implement it here, not later. Before the loader returns a batch, dump `(x, y)` for the first 32 samples to a file in both the Zig path and the Python reference, and diff them. If you tokenize or normalize, that code is part of the loader contract. This is the gate the Cross-Stack validation paper says catches the faults arithmetic tests miss.

---

## 5. Gradient accumulation and checkpointing

For embedded-scale models you probably don't need gradient accumulation, but the semantics are worth writing down once because getting them wrong silently changes the effective learning rate.

```zig
/// Accumulate over `accum_steps` micro-batches, then step once.
pub fn trainAccum(
    comptime ACC: usize,
    model: anytype, tape: *Tape, loader: *DataLoader, opt: *AdamW, cfg: TrainConfig,
) !void {
    var step: usize = 0;
    while (step < cfg.steps) : (step += 1) {
        tape.resetActivations();
        zeroParamGrads(tape);

        var micro: usize = 0;
        while (micro < ACC) : (micro += 1) {
            const batch = try loader.next();
            defer loader.release(batch);
            const logits = try model.forward(tape, batch.x);
            const loss = try model.loss(tape, logits, batch.y);
            try tape.backward(loss);
            // Every micro-batch accumulates into the same param grads.
        }
        // Scale by 1/ACC before stepping so effective LR is unchanged.
        scaleParamGrads(tape, 1.0 / @as(f32, @floatFromInt(ACC)));
        opt.stepParams(tape);
    }
}
```

**The bug:** if you reset the tape *between* micro-batches, you discard the accumulated gradients. `resetActivations()` must be called **once per optimizer step**, not once per micro-batch. The micro-batch loop only calls forward and backward.

**Checkpointing** is the mirror image: serialize `(params, optimizer moments m/v, t, loader.step)`. The optimizer state is not optional — resuming with fresh Adam moments resets the bias-correction and produces a visible loss spike. For the embedded target, you don't checkpoint at all; you export.

---

## 6. The export path: model → ONNX → Zant → firmware

This is the integration that makes the whole stack worth building. Zant is ONNX-native and resolves **all graph scheduling, memory planning, and optimization decisions at compile time**, emitting deterministic static Zig/C libraries ready for bare-metal firmware. It supports **30+ operators**, quantization, and memory-efficiency passes, and targets ARM Cortex-M, RISC-V, and x86 with sub-millisecond inference.

So the exporter's job is narrow: **write a valid `.onnx` file whose graph is a straight-line sequence of ops Zant supports, with weights as initializers**.

```zig
pub fn exportOnnx(
    model: anytype,
    tape: *Tape,
    path: []const u8,
    io: std.mem.Allocator,
) !void {
    // Walk the tape from param_mark forward, emitting one ONNX node per non-leaf op.
    // Leaves that are parameters become initializers; leaves that are inputs
    // become graph inputs.
    var graph = OnnxGraph.init(io);

    for (tape.nodes.items[0..tape.param_mark]) |n| {
        if (n.op == .leaf) {
            try graph.addInitializer(n);
        }
    }
    // The model's input node is the one non-parameter leaf; mark it as graph input.
    try graph.addInput(modelInputId);

    var i: usize = tape.param_mark;
    while (i < tape.nodes.items.len) : (i += 1) {
        const n = tape.nodes.items[i];
        if (n.op == .leaf) continue;
        try graph.addNode(n);   // maps Op → ONNX op_type, wires inputs by name
    }

    // Quantization: emit QDQ nodes if the model was QAT-trained, so Zant
    // sees explicit quantize/dequantize and can schedule int8 kernels.
    if (model.quantized) try graph.insertQdqNodes();

    try graph.write(path);
}
```

Three export rules that will save you days:

**One op per tape node, no fusion.** Your `softmaxCEFwd` is a fused kernel with no single ONNX equivalent. Export the *unfused* graph (`Softmax` → `Log` → `Gather` → `Neg` → `ReduceMean`) and let Zant's pattern-based fusion re-fuse it at compile time. Zant explicitly performs **pattern-based fusion and activation scheduling** at compile time, so your exporter should emit the canonical decomposed form.

**QDQ, not operator-oriented quant.** Zant supports both schemes, but the **QDQ (quantize/dequantize) form is the one that composes with fusion** and is the one to emit from a QAT-trained model. If your fake-quant node exported as a single custom op, Zant can't see through it.

**Test the exported ONNX with a reference runtime before touching Zant.** Run it through `onnxruntime` (or the Zig `onnxruntime.zig` wrapper) on the same 32 samples, compare logits to your tape's forward output within 1e-5. Only then run `zant onnx_extract` — Zant's workflow generates a per-node ONNX model and a test for each node, so you can isolate a failing op to a single-node library.

The Zant CLI flow is:

```
zant input_setter --model my_model --shape ...
zant onnx_extract --model my_model          # one ONNX per node + tests
zig build extractor-gen -Dmodel="my_model"
zig build extractor-test -Dmodel="my_model" # per-node correctness
# then the full library + test
```

That per-node extraction is the embedded analogue of your operator gradient check — it validates each op against its ONNX reference in isolation before the whole graph is compiled.

---

## 7. Testing the loop — the trajectory gate

The loop needs one test the kernels don't: the **trajectory gate**. Train the same model for the same number of steps on the same seed in Zig and in PyTorch, and compare the loss curve. The Cross-Stack validation paper ran a LoRA fine-tune under both PyTorch and a Zig stack and found held-out cross-entropy within **0.134% on average across 42 paired evaluations**, with four implementations ending the epoch within 0.15% of each other. That's the bar: not bit-exact loss, but within 0.15% at the end of a real training run.

```zig
test "trajectory gate: 200 steps matches PyTorch reference" {
    const ref = try loadGoldenLosses("testdata/toy_mlp_losses.bin"); // dumped by Python
    var tape = Tape.init(std.testing.allocator);
    defer tape.deinit();
    var model = try Mlp(8, 4, 2).init(&tape, seededRng(42), 16);
    var loader = try DataLoader.fromFile("testdata/toy_x.bin", "testdata/toy_y.bin", 32, seededRng(42));
    var opt = AdamW{};
    try train(8, 4, 2, &model, &tape, &loader, &opt, .{ .steps = 200, .batch_size = 32, .lr = 1e-3 });

    const final = tape.nodes.items[model.lossId.?].output.data[0];
    const ref_final = ref[ref.len - 1];
    const rel = @abs(final - ref_final) / @abs(ref_final);
    try std.testing.expect(rel < 0.0015);  // 0.15%
}
```

The four gates from the earlier research, now with the loop added: operator gradients, kernel parity, **data rendering**, and **trajectory**. The loop is the only place the trajectory gate can run, and it's the only test that catches a wrong `param_mark` or a missing gradient zero — both of which pass every kernel-level test.

---

## Build order from here

1. `Tape` with `leaf` / `freezeParams` / `resetActivations` / `record` / `backward` — test on a 2-op graph where you can hand-compute gradients.
2. `Mlp.forward` + `loss` using the §4 kernels from the previous section — finite-difference check.
3. `train` loop with AdamW — the trajectory gate against PyTorch on a toy dataset. **This is the first end-to-end milestone.**
4. `DataLoader` with the seekable sampler — data-rendering gate.
5. `exportOnnx` — round-trip through `onnxruntime` and diff logits.
6. Zant: `onnx_extract` → `extractor-test` → full library, run on QEMU Cortex-M and diff outputs against the host tape.

Step 3 is the one that tells you the whole stack works. Everything before it is unit tests; everything after it is deployment.

ArXiv has no official "top 50" ranking, so this is my own list of 50 influential papers on how AI models are trained. It covers optimizers, normalization, scaling, fine-tuning, RLHF and reasoning. I picked it from memory of well-known papers and ordered it roughly by importance, not by citation count. I confirmed only a few entries against search results: Kaplan scaling laws (2001.08361), Chinchilla (2203.15556), Adam (1412.6980), LAMB (1904.00962), over-training scaling (2403.08540)  and RL compute scaling (2510.13786). Each entry shows its arXiv ID, so you can open it at arxiv.org/abs/ID. [aclanthology](https://aclanthology.org/2025.findings-emnlp.1373.pdf)

## Core optimization and regularization
1. Adam: A Method for Stochastic Optimization (1412.6980)
2. Batch Normalization (1502.03167)
3. Improving neural networks by preventing co-adaptation of feature detectors, the original dropout paper (1207.0580)
4. Layer Normalization (1607.06450)
5. Decoupled Weight Decay Regularization, AdamW (1711.05101)
6. SGDR: Stochastic Gradient Descent with Warm Restarts (1608.03983)
7. Adafactor (1804.04235)
8. Deep Residual Learning, ResNet (1512.03385)
9. The Lottery Ticket Hypothesis (1803.03635)
10. Deep Double Descent (1912.02292)

## Large-scale and efficient training
11. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (1706.02677)
12. Large Batch Optimization for Deep Learning: Training BERT in 76 minutes, LAMB (1904.00962)
13. Mixed Precision Training (1710.03740)
14. Training Deep Nets with Sublinear Memory Cost (1604.06174)
15. GPipe (1811.06965)
16. Megatron-LM (1909.08053)
17. ZeRO (1910.02054)
18. FlashAttention (2205.14135)
19. Switch Transformers (2101.03961)

## Scaling laws
20. Scaling Laws for Neural Language Models (2001.08361)
21. Training Compute-Optimal Large Language Models, Chinchilla (2203.15556)
22. Language Models Scale Reliably with Over-Training (2403.08540)
23. The Art of Scaling Reinforcement Learning Compute for LLMs (2510.13786)

## Foundation models and pre-training
24. Attention Is All You Need (1706.03762)
25. BERT (1810.04805)
26. RoBERTa (1907.11692)
27. T5, Exploring the Limits of Transfer Learning (1910.10683)
28. GPT-3, Language Models are Few-Shot Learners (2005.14165)
29. LLaMA (2302.13971)
30. Llama 2 (2307.09288)
31. Vision Transformer (2010.11929)
32. CLIP (2103.00020)
33. SimCLR (2002.05709)
34. Generative Adversarial Networks (1406.2661)
35. Denoising Diffusion Probabilistic Models (2006.11239)
36. Distilling the Knowledge in a Neural Network (1503.02531)

## Fine-tuning, alignment and reasoning
37. LoRA (2106.09685)
38. QLoRA (2305.14314)
39. Finetuned Language Models are Zero-Shot Learners, FLAN (2109.01652)
40. Self-Instruct (2212.10560)
41. Deep RL from Human Preferences (1706.03741)
42. Proximal Policy Optimization (1707.06347)
43. Training language models to follow instructions with human feedback, InstructGPT (2203.02155)
44. Constitutional AI (2212.08073)
45. Direct Preference Optimization (2305.18290)
46. Chain-of-Thought Prompting (2201.11903)
47. Training Verifiers to Solve Math Word Problems (2110.14168)
48. Let's Verify Step by Step (2305.20050)
49. DeepSeekMath, which introduced GRPO (2402.03300)
50. DeepSeek-R1, reasoning via reinforcement learning (2501.12948)

I can instead rank by citation count or list only papers from 2026. For either one, tell me which you want.