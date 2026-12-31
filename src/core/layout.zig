//! Signed strided layouts: the map from logical coordinates to element offsets.
//!
//! Ported from docs/ZML_Tensor_Runtime.md sections 1-3. A layout answers
//! "which values do I mean?" and never owns memory. Every view is a pure
//! function Layout -> Layout so it can be tested without storage.
const std = @import("std");

pub const max_rank = 8;
pub const Error = error{ Rank, Overflow, Bounds, Shape };

pub fn plus(x: isize, y: isize) Error!isize {
    return std.math.add(isize, x, y) catch error.Overflow;
}
pub fn times(x: isize, y: isize) Error!isize {
    return std.math.mul(isize, x, y) catch error.Overflow;
}
pub fn signed(x: usize) Error!isize {
    return std.math.cast(isize, x) orelse error.Overflow;
}

pub const Layout = struct {
    rank: usize = 0,
    d: [max_rank]usize = @splat(1),
    s: [max_rank]isize = @splat(0),
    origin: isize = 0,

    pub fn dims(l: *const Layout) []const usize {
        return l.d[0..l.rank];
    }

    /// Row-major layout, last axis fastest, origin 0.
    pub fn dense(shape: []const usize) Error!Layout {
        if (shape.len > max_rank) return error.Rank;
        var l = Layout{ .rank = shape.len };
        var pitch: isize = 1;
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            l.d[i] = shape[i];
            l.s[i] = pitch;
            pitch = try times(pitch, try signed(shape[i]));
        }
        return l;
    }

    pub fn count(l: Layout) Error!usize {
        if (l.rank > max_rank) return error.Rank;
        var n: isize = 1;
        for (l.d[0..l.rank]) |dim| n = try times(n, try signed(dim));
        return @intCast(n);
    }

    /// Proves every logical element lands inside [0, cap). Handles mixed-sign
    /// strides by summing per-axis extremes, not by probing first/last items.
    pub fn check(l: Layout, cap: usize) Error!void {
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

    pub fn contiguous(l: Layout) Error!bool {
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

    pub fn sameShape(a: Layout, b: Layout) bool {
        return std.mem.eql(usize, a.d[0..a.rank], b.d[0..b.rank]);
    }

    /// Reference index map. Only for validated layouts and j < count.
    /// O(rank) divisions per element: the oracle, not the fast path.
    pub fn pos(l: Layout, j: usize) usize {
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

    /// Extent of axis i after right-aligning this layout into rank r.
    pub fn extent(l: Layout, r: usize, i: usize) usize {
        return if (i < r - l.rank) 1 else l.d[i - (r - l.rank)];
    }

    /// Broadcast join. (0,1) -> 0, never max().
    pub fn join(a: Layout, b: Layout) Error!Layout {
        const r = @max(a.rank, b.rank);
        if (r > max_rank) return error.Rank;
        var shape: [max_rank]usize = undefined;
        for (0..r) |i| {
            const x = a.extent(r, i);
            const y = b.extent(r, i);
            shape[i] = if (x == 1) y else if (y == 1 or x == y) x else return error.Shape;
        }
        return dense(shape[0..r]);
    }

    /// View of `l` read at the shape of `out`. `out` supplies only the shape.
    /// Missing and singleton axes get stride zero.
    pub fn expand(l: Layout, out: Layout) Error!Layout {
        if (l.rank > out.rank or out.rank > max_rank) return error.Shape;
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

    pub fn permute2(l: Layout, i: usize, j: usize) Error!Layout {
        var v = l;
        if (i >= l.rank or j >= l.rank) return error.Bounds;
        std.mem.swap(usize, &v.d[i], &v.d[j]);
        std.mem.swap(isize, &v.s[i], &v.s[j]);
        return v;
    }

    /// Bounds are checked against the parent axis, so a slice can never run
    /// into the next row. Negative steps are legal, zero is not.
    pub fn slice(l: Layout, axis: usize, start: usize, len: usize, step: isize) Error!Layout {
        var v = l;
        if (axis >= l.rank or step == 0) return error.Bounds;
        const dim = l.d[axis];
        if (len == 0) {
            if (start > dim) return error.Bounds;
            v.origin = 0;
        } else {
            const last = try plus(try signed(start), try times(try signed(len - 1), step));
            if (start >= dim or last < 0 or last >= try signed(dim)) return error.Bounds;
            if (try l.count() != 0) v.origin = try plus(l.origin, try times(try signed(start), l.s[axis]));
        }
        v.s[axis] = try times(l.s[axis], step);
        v.d[axis] = len;
        return v;
    }

    pub fn reverse(l: Layout, axis: usize) Error!Layout {
        if (axis >= l.rank) return error.Bounds;
        const dim = l.d[axis];
        if (dim == 0) return l;
        return l.slice(axis, dim - 1, dim, -1);
    }

    /// Dense reshape only. A layout whose logical order differs from its
    /// storage order must be copied explicitly first.
    pub fn reshape(l: Layout, shape: []const usize) Error!Layout {
        var v = try dense(shape);
        if (try v.count() != try l.count() or !try l.contiguous()) return error.Shape;
        v.origin = l.origin;
        return v;
    }
};

const T = std.testing;

test "dense strides and worked address" {
    const l = try Layout.dense(&.{ 2, 3, 4 });
    try T.expectEqualSlices(isize, &.{ 12, 4, 1 }, l.s[0..3]);
    try T.expectEqual(@as(usize, 23), l.pos(1 * 12 + 2 * 4 + 3));
}

test "mixed sign bounds use extremes" {
    var l = try Layout.dense(&.{ 2, 3 });
    l.s = .{ 3, -1, 0, 0, 0, 0, 0, 0 };
    l.origin = 2;
    try l.check(6);
    try T.expectError(error.Bounds, l.check(5));
    l.origin = 1;
    try T.expectError(error.Bounds, l.check(6));
}

test "invalid spans and rank" {
    var l = try Layout.dense(&.{3});
    l.s[0] = -1;
    try T.expectError(error.Bounds, l.check(3));
    l.s[0] = std.math.maxInt(isize);
    try T.expectError(error.Overflow, l.check(3));
    try T.expectError(error.Rank, Layout.dense(&.{ 1, 1, 1, 1, 1, 1, 1, 1, 1 }));
}

test "join is exhaustive over small extents" {
    // Audit section 4: exhaust {0,1,2,3}^2 in both orders.
    for (0..4) |a| for (0..4) |b| {
        const x = try Layout.dense(&.{ a, 3 });
        const y = try Layout.dense(&.{ b, 3 });
        const want: ?usize = if (a == 1) b else if (b == 1 or a == b) a else null;
        if (want) |w| {
            try T.expectEqual(w, (try x.join(y)).d[0]);
            try T.expectEqual(w, (try y.join(x)).d[0]);
        } else {
            try T.expectError(error.Shape, x.join(y));
            try T.expectError(error.Shape, y.join(x));
        }
    };
}

test "reverse of reverse is identity, including nonzero origin" {
    const base = try Layout.dense(&.{ 4, 5 });
    const win = try base.slice(1, 1, 3, 1);
    try T.expectEqual(@as(isize, 1), win.origin);
    const back = try (try win.reverse(1)).reverse(1);
    try T.expectEqual(win, back);
    const stepped = try (try base.slice(0, 3, 2, -2)).slice(1, 4, 2, -3);
    for (0..2) |r| for (0..2) |c| {
        try T.expectEqual((3 - 2 * r) * 5 + (4 - 3 * c), stepped.pos(r * 2 + c));
    };
}

test "view chains agree with direct coordinates" {
    for (1..6) |m| for (1..6) |n| {
        const x = try Layout.dense(&.{ m, n });
        const v = try (try x.permute2(0, 1)).reverse(0);
        try v.check(m * n);
        for (0..n) |r| for (0..m) |c| {
            try T.expectEqual(c * n + n - 1 - r, v.pos(r * m + c));
        };
    };
}

test "slice cannot cross a row and zero step is rejected" {
    const x = try Layout.dense(&.{ 2, 3 });
    try T.expectError(error.Bounds, x.slice(1, 2, 2, 1));
    try T.expectError(error.Bounds, x.slice(1, 0, 2, 0));
    try T.expectEqual(@as(usize, 0), try (try x.slice(1, 3, 0, 1)).count());
}

test "transposed layout refuses dense reshape" {
    const x = try Layout.dense(&.{ 2, 3 });
    try T.expectError(error.Shape, (try x.permute2(0, 1)).reshape(&.{6}));
    _ = try x.reshape(&.{ 3, 2 });
}
