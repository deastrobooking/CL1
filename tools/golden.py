#!/usr/bin/env python3
"""Writes src/testdata/golden.bin: inputs and reference outputs from NumPy.

    python3 tools/golden.py

The file is committed, so `zig build test` needs no Python. src/golden.zig
reads the records in the order they are written here; change both together.
NumPy is the outside reference: none of the engine's code runs here. Where a
gradient is needed it comes from central differences in float64, not from a
derivation shared with the engine.

Record: u32 kind (0 = float32, 1 = int32), u32 count, then the values,
little-endian.
"""
import math
import pathlib
import struct

import numpy as np

rng = np.random.default_rng(2026)
records = []


def f32(a):
    a = np.asarray(a, dtype="<f4").ravel()
    records.append(struct.pack("<II", 0, a.size) + a.tobytes())


def i32(a):
    a = np.asarray(a, dtype="<i4").ravel()
    records.append(struct.pack("<II", 1, a.size) + a.tobytes())


def normal(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def numeric_grad(fn, x, h=1e-6):
    """Central differences of a scalar function, in float64."""
    x = x.astype(np.float64)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + h
        up = fn(x)
        x[idx] = old - h
        dn = fn(x)
        x[idx] = old
        g[idx] = (up - dn) / (2 * h)
    return g


# 1. Matrix product.
a = normal(5, 7)
b = normal(7, 3)
f32(a), f32(b), f32(a.astype(np.float64) @ b.astype(np.float64))

# 2. Mean softmax cross-entropy and its gradient.
logits = normal(4, 5, scale=2)
targets = np.array([3, 0, 4, 1])


def cross_entropy(z):
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -logp[np.arange(len(targets)), targets].mean()


f32(logits), i32(targets)
f32([cross_entropy(logits.astype(np.float64))])
f32(numeric_grad(cross_entropy, logits))

# 3. Softmax and layer normalization over the last axis, and the gradient of
#    sum(layer_norm(x) * w).
x = normal(3, 6, scale=1.5)
w = normal(3, 6)
eps = 1e-5


def layer_norm(v):
    mu = v.mean(axis=1, keepdims=True)
    var = ((v - mu) ** 2).mean(axis=1, keepdims=True)
    return (v - mu) / np.sqrt(var + eps)


x64 = x.astype(np.float64)
e = np.exp(x64 - x64.max(axis=1, keepdims=True))
f32(x), f32(w)
f32(e / e.sum(axis=1, keepdims=True))
f32(layer_norm(x64))
f32(numeric_grad(lambda v: (layer_norm(v) * w).sum(), x))

# 4. Quantizer: exact. np.round is round-half-to-even on float32.
ties = (np.arange(-600, 601, dtype=np.float32) + np.float32(0.5)) * np.float32(0.25)
xq = np.concatenate([ties, normal(2000, scale=12), np.float32([0, -0.0, 1e30, -1e30])]).astype(np.float32)
f32(xq)
for scale, zero in ((np.float32(0.25), 3), (np.float32(0.0371), -7)):
    q = np.clip(np.round(xq / scale) + np.float32(zero), -128, 127).astype(np.int32)
    f32([scale]), i32([zero]), i32(q)
    f32((q - zero).astype(np.float32) * scale)

# 5. Int8 product and fixed-point rescale: exact, in Python integers.
qa = rng.integers(-128, 128, size=(5, 37))
qb = rng.integers(-128, 128, size=(6, 37))  # transposed: one row per output
acc = qa @ qb.T
i32(qa), i32(qb), i32(acc)
for real in (0.0123, 0.5, 0.74, 3.1e-5):
    frac, exp = math.frexp(real)  # real = frac * 2**exp, frac in [0.5, 1)
    mult = int(math.floor(frac * 2**31 + 0.5))
    shift = 31 - exp
    if mult == 2**31:
        mult //= 2
        shift -= 1
    out = [max(-128, min(127, (int(v) * mult + (1 << (shift - 1))) >> shift)) for v in acc.ravel()]
    f32([real]), i32([mult, shift]), i32(out)

# 6. Convolution, NHWC images and [kh, kw, ci, co] filters, by direct loops.
img = normal(2, 6, 5, 3)
flt = normal(3, 2, 3, 4, scale=0.5)


def conv(xv, wv, stride, pad):
    n, h, wd, ci = xv.shape
    kh, kw, _, co = wv.shape
    xp = np.zeros((n, h + 2 * pad, wd + 2 * pad, ci))
    xp[:, pad : pad + h, pad : pad + wd, :] = xv
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (wd + 2 * pad - kw) // stride + 1
    out = np.zeros((n, oh, ow, co))
    for i in range(oh):
        for j in range(ow):
            patch = xp[:, i * stride : i * stride + kh, j * stride : j * stride + kw, :]
            out[:, i, j, :] = np.tensordot(patch, wv, axes=([1, 2, 3], [0, 1, 2]))
    return out


f32(img), f32(flt)
f32(conv(img.astype(np.float64), flt.astype(np.float64), 1, 0))
f32(conv(img.astype(np.float64), flt.astype(np.float64), 2, 1))

# 7. AdamW as published (decay applied to the weight, not the gradient).
pw = normal(10).astype(np.float64)
f32(pw)
lr, b1, b2, aeps, wd = 0.01, 0.9, 0.999, 1e-8, 0.1
m = np.zeros(10)
v = np.zeros(10)
for t in range(1, 4):
    g = normal(10).astype(np.float64)
    f32(g)
    pw = pw * (1 - lr * wd)
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    pw = pw - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + aeps)
    f32(pw)

# 8. Training trajectory: 4-8-3 ReLU network, full batch, plain SGD, float32.
tx = normal(32, 4)
ty = rng.integers(0, 3, size=32)
w1, c1 = normal(4, 8, scale=0.5), np.zeros(8, np.float32)
w2, c2 = normal(8, 3, scale=0.5), np.zeros(3, np.float32)
f32(tx), i32(ty), f32(w1), f32(w2)
losses = []
rate = np.float32(0.2)
for _ in range(60):
    hid = np.maximum(tx @ w1 + c1, 0)
    z = hid @ w2 + c2
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    losses.append(-np.log(p[np.arange(32), ty]).mean())
    dz = p.copy()
    dz[np.arange(32), ty] -= 1
    dz /= 32
    dh = (dz @ w2.T) * (hid > 0)
    w2 -= rate * (hid.T @ dz)
    c2 -= rate * dz.sum(axis=0)
    w1 -= rate * (tx.T @ dh)
    c1 -= rate * dh.sum(axis=0)
f32(losses)

# 9. Data rendering: an IDX image and label file written here, and the
#    floats a loader should hand to the model (pixel / 255).
pixels = rng.integers(0, 256, size=(6, 3, 4), dtype=np.uint8)
labels = rng.integers(0, 10, size=6, dtype=np.uint8)
image_file = struct.pack(">IIII", 2051, 6, 3, 4) + pixels.tobytes()
label_file = struct.pack(">II", 2049, 6) + labels.tobytes()
i32(list(image_file)), i32(list(label_file))
picked = [4, 1, 5]
i32(picked), i32(labels[picked])
f32(pixels[picked].astype(np.float32) / np.float32(255))

path = pathlib.Path(__file__).resolve().parent.parent / "src" / "testdata" / "golden.bin"
path.write_bytes(b"".join(records))
print(f"{path}: {len(records)} records, {path.stat().st_size} bytes, numpy {np.__version__}")
