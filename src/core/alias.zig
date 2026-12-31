//! Do two layouts over one allocation share elements, and may one be written
//! element by element? From guide 03 (docs/Zig_Storage_Ownership.md).
//!
//! Both answers are conservative: `.disjoint` and `true` are proofs, while
//! `.unknown` and `false` may only mean the question was too costly to settle.
const std = @import("std");
const layout = @import("layout.zig");

const Layout = layout.Layout;

pub const Relation = enum { disjoint, same_map, overlap, unknown };

/// Ceiling on the pairwise comparisons either question may spend.
pub const max_pairs = 4096;

/// gcd where zero is the identity; `std.math.gcd` asserts on two zeros.
fn divisor(a: usize, b: usize) usize {
    if (a == 0) return b;
    if (b == 0) return a;
    return std.math.gcd(a, b);
}

/// The offsets a nonempty layout can reach: [lo, hi], all congruent modulo
/// `step`.
const Reach = struct {
    lo: usize,
    hi: usize,
    step: usize,

    fn of(l: Layout) Reach {
        var lo = l.origin;
        var hi = lo;
        var g: usize = 0;
        for (0..l.rank) |i| {
            if (l.d[i] <= 1) continue;
            const span = @as(isize, @intCast(l.d[i] - 1)) * l.s[i];
            if (span < 0) lo += span else hi += span;
            g = divisor(g, @abs(l.s[i]));
        }
        return .{ .lo = @intCast(lo), .hi = @intCast(hi), .step = g };
    }
};

fn sameMap(a: Layout, b: Layout) bool {
    if (a.origin != b.origin or a.rank != b.rank) return false;
    for (0..a.rank) |i| {
        if (a.d[i] != b.d[i] or (a.d[i] > 1 and a.s[i] != b.s[i])) return false;
    }
    return true;
}

/// Both layouts are relative to the same allocation of `cap` elements.
pub fn classify(a: Layout, b: Layout, cap: usize) layout.Error!Relation {
    try a.check(cap);
    try b.check(cap);
    const n = try a.count();
    const m = try b.count();
    if (n == 0 or m == 0) return .disjoint;
    if (sameMap(a, b)) return .same_map;
    const x = Reach.of(a);
    const y = Reach.of(b);
    if (x.hi < y.lo or y.hi < x.lo) return .disjoint;
    // Interleaved lattices, e.g. even and odd elements.
    const d = divisor(x.step, y.step);
    if (d != 0 and x.lo % d != y.lo % d) return .disjoint;
    if (x.lo == y.lo or x.hi == y.hi) return .overlap;
    if (n > max_pairs / m) return .unknown;
    for (0..n) |i| for (0..m) |j| {
        if (a.pos(i) == b.pos(j)) return .overlap;
    };
    return .disjoint;
}

/// True proves that no two logical indices name the same element.
pub fn injective(l: Layout, cap: usize) layout.Error!bool {
    try l.check(cap);
    const n = try l.count();
    if (n <= 1) return true;
    // Axes by increasing stride size: each must step past all smaller ones.
    var order: [layout.max_rank]usize = undefined;
    var len: usize = 0;
    for (0..l.rank) |i| {
        if (l.d[i] <= 1) continue;
        if (l.s[i] == 0) return false; // broadcast
        var j = len;
        while (j > 0 and @abs(l.s[order[j - 1]]) > @abs(l.s[i])) : (j -= 1) order[j] = order[j - 1];
        order[j] = i;
        len += 1;
    }
    var width: usize = 0;
    for (order[0..len]) |i| {
        const stride = @abs(l.s[i]);
        if (stride <= width) {
            // Strides interleave: settle it by enumeration, if affordable.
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

const T = std.testing;

fn line(origin: isize, n: usize, stride: isize) !Layout {
    var l = try Layout.dense(&.{n});
    l.origin = origin;
    l.s[0] = stride;
    return l;
}

test "both answers agree with enumeration on every small 1-D pair" {
    const Case = struct { l: Layout, bits: u16 };
    var cases: [512]Case = undefined;
    var count: usize = 0;
    for (0..9) |o| for (0..6) |n| for (0..7) |u| {
        const l = try line(@intCast(o), n, @as(isize, @intCast(u)) - 3);
        l.check(8) catch continue;
        var bits: u16 = 0;
        for (0..n) |j| bits |= @as(u16, 1) << @intCast(l.pos(j));
        try T.expectEqual(@popCount(bits) == n, try injective(l, 8));
        cases[count] = .{ .l = l, .bits = bits };
        count += 1;
    };
    for (cases[0..count]) |a| for (cases[0..count]) |b| {
        const rel = try classify(a.l, b.l, 8);
        try T.expect(rel != .unknown);
        try T.expectEqual(a.bits & b.bits == 0, rel == .disjoint);
    };
}

test "two-dimensional injectivity against an occupancy mask" {
    for (0..7) |i| for (0..7) |j| {
        var l = try Layout.dense(&.{ 3, 3 });
        l.s[0] = @as(isize, @intCast(i)) - 3;
        l.s[1] = @as(isize, @intCast(j)) - 3;
        l.origin = 12;
        var mask: u32 = 0;
        for (0..9) |k| mask |= @as(u32, 1) << @intCast(l.pos(k));
        try T.expectEqual(@popCount(mask) == 9, try injective(l, 25));
    };
}

test "same map, lattices, giving up, and bounds" {
    const a = try line(0, 5, 1);
    try T.expectEqual(Relation.same_map, try classify(a, a, 5));
    try T.expectEqual(Relation.overlap, try classify(a, try line(4, 5, -1), 5));
    try T.expectError(error.Bounds, classify(a, try line(2, 4, -1), 5));
    try T.expectEqual(Relation.disjoint, try classify(try line(1, 100, 2), try line(0, 100, 2), 200));
    try T.expectEqual(Relation.unknown, try classify(try line(0, 100, 2), try line(1, 100, 3), 300));
}
