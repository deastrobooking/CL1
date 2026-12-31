//! Fixed-workspace planner: lifetimes in, byte offsets and a proof out.
//!
//! Given storage groups with half-open lifetimes [birth, end), sizes and
//! alignments, assign offsets inside one workspace so that groups alive at
//! the same time never share a byte. Placement is deterministic: groups in
//! (birth, index) order, smallest gap that fits, lowest address on ties.
//!
//! The classical lower bound max_t sum(live sizes) is *not* promised to be
//! achievable: alignment and fragmentation can exceed it. `plan` reports
//! both numbers and fails with WorkspaceTooSmall during preparation rather
//! than at run time (audit sections 4, 8.4; review 4.4).
const std = @import("std");

const A = std.mem.Allocator;

pub const Interval = struct {
    birth: u32,
    /// Exclusive: first step at which the bytes may be reused. Must extend
    /// past the last read, including backward reads and exports.
    end: u32,
    size: usize,
    alignment: usize = 1,
};

pub const Error = error{ InvalidInterval, WorkspaceTooSmall, Overlap, Misaligned, Overflow };

pub const Plan = struct {
    gpa: A,
    offsets: []usize,
    /// Bytes the workspace must provide for this placement.
    peak: usize,
    /// max_t sum of live sizes. peak >= lower_bound always.
    lower_bound: usize,

    pub fn deinit(p: *Plan) void {
        p.gpa.free(p.offsets);
        p.* = undefined;
    }
};

fn alignUp(x: usize, a: usize) Error!usize {
    const y = std.math.add(usize, x, a - 1) catch return error.Overflow;
    return y & ~(a - 1);
}

pub fn lowerBound(items: []const Interval) usize {
    var best: usize = 0;
    for (items) |at| {
        var live: usize = 0;
        for (items) |it| {
            if (it.birth <= at.birth and at.birth < it.end) live += it.size;
        }
        best = @max(best, live);
    }
    return best;
}

/// `capacity` null means "tell me how much I need".
pub fn plan(gpa: A, items: []const Interval, capacity: ?usize) (Error || A.Error)!Plan {
    for (items) |it| {
        if (it.end <= it.birth or it.alignment == 0 or !std.math.isPowerOfTwo(it.alignment)) return error.InvalidInterval;
    }
    const offsets = try gpa.alloc(usize, items.len);
    errdefer gpa.free(offsets);
    const order = try gpa.alloc(u32, items.len);
    defer gpa.free(order);
    const active = try gpa.alloc(u32, items.len); // kept sorted by offset
    defer gpa.free(active);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        items: []const Interval,
        fn less(c: @This(), x: u32, y: u32) bool {
            const bx = c.items[x].birth;
            const by = c.items[y].birth;
            return bx < by or (bx == by and x < y);
        }
    };
    std.mem.sort(u32, order, Ctx{ .items = items }, Ctx.less);

    var live: usize = 0;
    var peak: usize = 0;
    for (order) |idx| {
        const it = items[idx];
        // Retire closed intervals before placing: a shared boundary is reusable.
        var keep: usize = 0;
        for (active[0..live]) |a| {
            if (items[a].end > it.birth) {
                active[keep] = a;
                keep += 1;
            }
        }
        live = keep;
        if (it.size == 0) {
            offsets[idx] = 0;
            continue;
        }
        var cursor: usize = 0;
        var best_at: ?usize = null;
        var best_gap: usize = std.math.maxInt(usize);
        for (active[0..live]) |a| {
            const lo = offsets[a];
            if (lo > cursor) {
                const start = try alignUp(cursor, it.alignment);
                const gap = lo - cursor;
                if (start <= lo and lo - start >= it.size and gap < best_gap) {
                    best_gap = gap;
                    best_at = start;
                }
            }
            cursor = @max(cursor, lo + items[a].size);
        }
        const at = best_at orelse try alignUp(cursor, it.alignment);
        const top = std.math.add(usize, at, it.size) catch return error.Overflow;
        if (capacity) |cap| if (top > cap) return error.WorkspaceTooSmall;
        offsets[idx] = at;
        peak = @max(peak, top);
        var pos = live;
        while (pos > 0 and offsets[active[pos - 1]] > at) : (pos -= 1) active[pos] = active[pos - 1];
        active[pos] = idx;
        live += 1;
    }
    return .{ .gpa = gpa, .offsets = offsets, .peak = peak, .lower_bound = lowerBound(items) };
}

/// Independent check of a placement. Quadratic on purpose: it shares no
/// logic with `plan`, so it can serve as its oracle.
pub fn verify(items: []const Interval, offsets: []const usize, capacity: usize) Error!void {
    for (items, offsets, 0..) |x, ox, i| {
        if (x.size == 0) continue;
        if (ox % x.alignment != 0) return error.Misaligned;
        if (ox + x.size > capacity) return error.WorkspaceTooSmall;
        for (items[0..i], offsets[0..i]) |y, oy| {
            if (y.size == 0) continue;
            const together = x.birth < y.end and y.birth < x.end;
            const bytes = ox < oy + y.size and oy < ox + x.size;
            if (together and bytes) return error.Overlap;
        }
    }
}

const T = std.testing;
const alloc = T.allocator;
const MiB = 1 << 20;

test "guide 6.3 table: four groups fit in 48 MiB instead of 96" {
    const items = [_]Interval{
        .{ .birth = 0, .end = 3, .size = 16 * MiB },
        .{ .birth = 1, .end = 5, .size = 32 * MiB },
        .{ .birth = 3, .end = 6, .size = 16 * MiB },
        .{ .birth = 5, .end = 8, .size = 32 * MiB },
    };
    var p = try plan(alloc, &items, null);
    defer p.deinit();
    try T.expectEqualSlices(usize, &.{ 0, 16 * MiB, 0, 16 * MiB }, p.offsets);
    try T.expectEqual(@as(usize, 48 * MiB), p.peak);
    try T.expectEqual(p.peak, p.lower_bound);
    try verify(&items, p.offsets, p.peak);
}

test "a value saved for backward cannot donate its bytes" {
    // Same graph, but A is read by backward until time 5: C may not reuse it.
    const items = [_]Interval{
        .{ .birth = 0, .end = 5, .size = 16 * MiB },
        .{ .birth = 1, .end = 5, .size = 32 * MiB },
        .{ .birth = 3, .end = 6, .size = 16 * MiB },
        .{ .birth = 5, .end = 8, .size = 32 * MiB },
    };
    var p = try plan(alloc, &items, null);
    defer p.deinit();
    try T.expect(p.offsets[2] != p.offsets[0]);
    try T.expectEqual(@as(usize, 64 * MiB), p.peak);
    try verify(&items, p.offsets, p.peak);
}

test "the lower bound is not always achievable" {
    // Review 4.4: two live one-byte groups, the second 8-aligned.
    const items = [_]Interval{
        .{ .birth = 0, .end = 2, .size = 1, .alignment = 1 },
        .{ .birth = 0, .end = 2, .size = 1, .alignment = 8 },
    };
    var p = try plan(alloc, &items, null);
    defer p.deinit();
    try T.expectEqual(@as(usize, 2), p.lower_bound);
    try T.expectEqual(@as(usize, 9), p.peak);
    try verify(&items, p.offsets, p.peak);
    // Sizing the workspace to the bound fails in preparation, not at run time.
    try T.expectError(error.WorkspaceTooSmall, plan(alloc, &items, p.lower_bound));
    var q = try plan(alloc, &items, 9);
    q.deinit();
}

test "invalid intervals and the verifier's own rejections" {
    try T.expectError(error.InvalidInterval, plan(alloc, &.{.{ .birth = 2, .end = 2, .size = 4 }}, null));
    try T.expectError(error.InvalidInterval, plan(alloc, &.{.{ .birth = 0, .end = 1, .size = 4, .alignment = 3 }}, null));
    const two = [_]Interval{ .{ .birth = 0, .end = 2, .size = 8 }, .{ .birth = 1, .end = 3, .size = 8, .alignment = 4 } };
    try T.expectError(error.Overlap, verify(&two, &.{ 0, 4 }, 64));
    try T.expectError(error.Misaligned, verify(&two, &.{ 0, 10 }, 64));
    try T.expectError(error.WorkspaceTooSmall, verify(&two, &.{ 0, 8 }, 12));
    try verify(&two, &.{ 0, 8 }, 16);
}

test "random lifetimes: every plan verifies, is deterministic, and respects the bound" {
    var prng = std.Random.DefaultPrng.init(0xC11);
    const rng = prng.random();
    for (0..200) |_| {
        var items: [24]Interval = undefined;
        const n = rng.intRangeAtMost(usize, 1, items.len);
        for (items[0..n]) |*it| {
            const birth = rng.intRangeLessThan(u32, 0, 16);
            it.* = .{
                .birth = birth,
                .end = birth + rng.intRangeAtMost(u32, 1, 6),
                .size = rng.intRangeAtMost(usize, 0, 96),
                .alignment = @as(usize, 1) << rng.intRangeAtMost(u6, 0, 6),
            };
        }
        var p = try plan(alloc, items[0..n], null);
        defer p.deinit();
        try verify(items[0..n], p.offsets, p.peak);
        try T.expect(p.peak >= p.lower_bound);
        var again = try plan(alloc, items[0..n], p.peak);
        defer again.deinit();
        try T.expectEqualSlices(usize, p.offsets, again.offsets);
    }
}
