//! Batches as a pure function of (seed, step).
//!
//! There is no cursor and no stored permutation: a run resumes by asking for
//! the step it stopped at, and two runs with the same seed see the same
//! batches. Every epoch is a fresh permutation of the samples, computed
//! element by element with a small Feistel network and cycle walking.
const std = @import("std");

pub const Sampler = struct {
    seed: u64,
    /// Number of samples in the dataset.
    count: usize,
    batch: usize,

    /// Full batches per epoch. The `count % batch` samples left over are
    /// skipped in that epoch; a different set is skipped in the next.
    pub fn stepsPerEpoch(s: Sampler) u64 {
        return if (s.batch == 0) 0 else s.count / s.batch;
    }

    pub fn epochOf(s: Sampler, step: u64) u64 {
        return step / s.stepsPerEpoch();
    }

    /// Sample indices of batch `step`. `ids.len` must equal `batch`.
    pub fn fill(s: Sampler, step: u64, ids: []usize) error{Shape}!void {
        const per = s.stepsPerEpoch();
        if (ids.len != s.batch or per == 0) return error.Shape;
        const epoch = step / per;
        const first: usize = @intCast((step % per) * s.batch);
        for (ids, first..) |*id, i| id.* = permute(s.seed, epoch, s.count, i);
    }
};

fn mix(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Position `i` of a permutation of 0..n chosen by (seed, epoch).
pub fn permute(seed: u64, epoch: u64, n: usize, i: usize) usize {
    std.debug.assert(i < n);
    if (n <= 1) return 0;
    // The smallest even-width domain 2^(2 * half) that holds n: under 4n,
    // so cycle walking takes fewer than four tries on average.
    const bits = std.math.log2_int_ceil(usize, n);
    const half: u6 = @intCast((bits + 1) / 2);
    const mask = (@as(u64, 1) << half) - 1;
    const key = mix(seed ^ mix(epoch));
    var x: u64 = i;
    while (true) {
        var l = x >> half;
        var r = x & mask;
        for (0..4) |round| {
            const f = mix(key ^ (r << 8) ^ round) & mask;
            const next = l ^ f;
            l = r;
            r = next;
        }
        x = (l << half) | r;
        if (x < n) return @intCast(x);
    }
}

const T = std.testing;

test "every epoch is a permutation, for awkward sizes too" {
    for ([_]usize{ 1, 2, 3, 5, 16, 17, 100, 1000 }) |n| {
        const seen = try T.allocator.alloc(bool, n);
        defer T.allocator.free(seen);
        for (0..3) |epoch| {
            @memset(seen, false);
            for (0..n) |i| {
                const j = permute(42, epoch, n, i);
                try T.expect(!seen[j]);
                seen[j] = true;
            }
        }
    }
}

test "batches depend only on seed and step" {
    const s = Sampler{ .seed = 7, .count = 103, .batch = 10 };
    try T.expectEqual(@as(u64, 10), s.stepsPerEpoch());
    var a: [10]usize = undefined;
    var b: [10]usize = undefined;
    // Seeking straight to a step equals arriving there in order.
    var all: [25][10]usize = undefined;
    for (&all, 0..) |*row, step| try s.fill(step, row);
    try s.fill(17, &a);
    try T.expectEqualSlices(usize, &all[17], &a);
    // No sample repeats inside an epoch.
    var seen: [103]bool = @splat(false);
    for (all[10..20]) |row| for (row) |id| {
        try T.expect(!seen[id]);
        seen[id] = true;
    };
    // Another epoch and another seed give other batches.
    try T.expect(!std.mem.eql(usize, &all[0], &all[10]));
    try (Sampler{ .seed = 8, .count = 103, .batch = 10 }).fill(17, &b);
    try T.expect(!std.mem.eql(usize, &a, &b));
    try T.expectEqual(@as(u64, 2), s.epochOf(24));
    try T.expectError(error.Shape, s.fill(0, a[0..3]));
    try T.expectError(error.Shape, (Sampler{ .seed = 1, .count = 5, .batch = 10 }).fill(0, &a));
}
