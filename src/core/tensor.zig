//! Storage ownership and the Tensor handle.
//!
//! A Tensor is an owning token: copy it with `retain`, hand it off by
//! convention, release it with `deinit`. Zig assignment does not retain.
//! All writes go through checked APIs that bump `Storage.version` in one
//! place (`Storage.bump`), which is what `Saved.verify` relies on.
const std = @import("std");
const layout = @import("layout.zig");
const alias = @import("alias.zig");

pub const Layout = layout.Layout;
pub const A = std.mem.Allocator;
pub const Error = layout.Error || error{ Shared, Modified, NonInjective };

pub const Storage = struct {
    allocator: A,
    data: []f32,
    refs: usize = 1,
    /// 64-bit: cannot wrap in any realistic session (review item 4.8).
    version: u64 = 0,

    /// The only place a version changes. Call after validation, before the write.
    pub fn bump(st: *Storage) Error!void {
        st.version = std.math.add(u64, st.version, 1) catch return error.Overflow;
    }
};

pub const Tensor = struct {
    st: *Storage,
    l: Layout,

    pub fn zeros(a: A, shape: []const usize) !Tensor {
        const l = try Layout.dense(shape);
        const n = try l.count();
        _ = std.math.mul(usize, n, @sizeOf(f32)) catch return error.Overflow;
        const st = try a.create(Storage);
        errdefer a.destroy(st);
        const data = try a.alloc(f32, n);
        @memset(data, 0);
        st.* = .{ .allocator = a, .data = data };
        return .{ .st = st, .l = l };
    }

    pub fn from(a: A, shape: []const usize, x: []const f32) !Tensor {
        var t = try zeros(a, shape);
        errdefer t.deinit();
        if (x.len != t.st.data.len) return error.Shape;
        @memcpy(t.st.data, x);
        return t;
    }

    pub fn deinit(t: *Tensor) void {
        const st = t.st;
        t.* = undefined;
        st.refs -= 1;
        if (st.refs == 0) {
            const a = st.allocator;
            a.free(st.data);
            a.destroy(st);
        }
    }

    pub fn dims(t: *const Tensor) []const usize {
        return t.l.d[0..t.l.rank];
    }

    pub fn count(t: Tensor) Error!usize {
        return t.l.count();
    }

    /// New owner over the same storage with a validated layout.
    pub fn view(t: Tensor, l: Layout) Error!Tensor {
        try l.check(t.st.data.len);
        t.st.refs = std.math.add(usize, t.st.refs, 1) catch return error.Overflow;
        return .{ .st = t.st, .l = l };
    }
    pub fn retain(t: Tensor) Error!Tensor {
        return t.view(t.l);
    }
    pub fn permute2(t: Tensor, i: usize, j: usize) Error!Tensor {
        return t.view(try t.l.permute2(i, j));
    }
    pub fn slice(t: Tensor, axis: usize, start: usize, len: usize, step: isize) Error!Tensor {
        return t.view(try t.l.slice(axis, start, len, step));
    }
    pub fn reverse(t: Tensor, axis: usize) Error!Tensor {
        return t.view(try t.l.reverse(axis));
    }
    pub fn reshape(t: Tensor, shape: []const usize) Error!Tensor {
        return t.view(try t.l.reshape(shape));
    }
    pub fn broadcast(t: Tensor, shape: []const usize) Error!Tensor {
        return t.view(try t.l.expand(try Layout.dense(shape)));
    }

    /// How the elements of two handles relate. Separate storages are
    /// always disjoint.
    pub fn relation(a: Tensor, b: Tensor) Error!alias.Relation {
        if (a.st != b.st) return .disjoint;
        return alias.classify(a.l, b.l, a.st.data.len);
    }

    pub fn get(t: Tensor, j: usize) Error!f32 {
        if (j >= try t.l.count()) return error.Bounds;
        return t.st.data[t.l.pos(j)];
    }

    /// Explicit materialization into fresh dense storage.
    pub fn copy(t: Tensor, a: A) !Tensor {
        const y = try zeros(a, t.dims());
        for (y.st.data, 0..) |*v, j| v.* = t.st.data[t.l.pos(j)];
        return y;
    }

    /// The contiguous logical span, or null when the layout is strided.
    pub fn span(t: Tensor) Error!?[]f32 {
        if (!try t.l.contiguous()) return null;
        const n = try t.l.count();
        if (n == 0) return t.st.data[0..0];
        return t.st.data[@intCast(t.l.origin)..][0..n];
    }

    /// Validates a write and returns the destination. Only a unique,
    /// contiguous owner may mutate; the version is bumped exactly once.
    pub fn writable(t: Tensor) Error![]f32 {
        if (t.st.refs != 1) return error.Shared;
        const dst = (try t.span()) orelse return error.Shared;
        try t.st.bump();
        return dst;
    }

    /// One element. Unlike `writable`, a strided view is fine as long as
    /// no two logical indices name the same element.
    pub fn set(t: Tensor, j: usize, x: f32) Error!void {
        if (t.st.refs != 1) return error.Shared;
        if (!try t.l.contiguous() and !try alias.injective(t.l, t.st.data.len)) return error.NonInjective;
        if (j >= try t.l.count()) return error.Bounds;
        try t.st.bump();
        t.st.data[t.l.pos(j)] = x;
    }

    pub fn fill(t: Tensor, x: f32) Error!void {
        @memset(try t.writable(), x);
    }

    /// t += alpha * x, the optimizer's write path. `x` is a dense logical buffer.
    pub fn axpy(t: Tensor, alpha: f32, x: []const f32) Error!void {
        if (x.len != try t.l.count()) return error.Shape;
        const dst = try t.writable();
        for (dst, x) |*d, v| d.* += alpha * v;
    }
};

/// A retained operand plus the version it was read at.
pub const Saved = struct {
    t: Tensor,
    version: u64,

    pub fn save(t: Tensor) Error!Saved {
        return .{ .t = try t.retain(), .version = t.st.version };
    }
    pub fn verify(s: Saved) Error!void {
        if (s.t.st.version != s.version) return error.Modified;
    }
    pub fn deinit(s: *Saved) void {
        s.t.deinit();
    }
};

const T = std.testing;
const alloc = T.allocator;

test "reverse slice survives parent release" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    var v = x.slice(1, 2, 3, -1) catch |e| {
        x.deinit();
        return e;
    };
    x.deinit();
    defer v.deinit();
    try T.expectEqual(@as(f32, 3), try v.get(0));
    // Strided, so there is no dense span to hand out.
    try T.expectError(error.Shared, v.writable());
    var y = try v.copy(alloc);
    defer y.deinit();
    try T.expectEqualSlices(f32, &.{ 3, 2, 1, 6, 5, 4 }, y.st.data);
}

test "transpose and reshape share storage" {
    var x = try Tensor.from(alloc, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer x.deinit();
    var y = try x.permute2(0, 1);
    defer y.deinit();
    try T.expectError(error.Shape, y.reshape(&.{6}));
    try T.expectEqual(@as(f32, 4), try y.get(1));
    var flat = try x.reshape(&.{6});
    defer flat.deinit();
    try T.expect(flat.st == x.st);
}

test "saved lifetime and mutation check" {
    var x = try Tensor.zeros(alloc, &.{1});
    defer x.deinit();
    try x.set(0, 1);
    var s = try Saved.save(x);
    defer s.deinit();
    try T.expectError(error.Shared, x.set(0, 2));
    try s.verify();
    try x.st.bump(); // a sanctioned external write barrier
    try T.expectError(error.Modified, s.verify());
}

test "saved view detects a write to its parent through a second handle" {
    // Review item 4.6: the saved operand is a view; the write goes to the base.
    var base = try Tensor.from(alloc, &.{4}, &.{ 1, 2, 3, 4 });
    defer base.deinit();
    var v = try base.slice(0, 1, 2, 1);
    defer v.deinit();
    var s = try Saved.save(v);
    try T.expectError(error.Shared, base.set(0, 9)); // blocked while the save lives
    try s.verify();
    try base.st.bump(); // stands in for a sanctioned write to the parent
    try T.expectError(error.Modified, s.verify());
    s.deinit();
    v.deinit();
    v = try base.retain();
    try T.expectEqual(@as(usize, 2), base.st.refs);
}

test "same tensor saved twice releases twice" {
    // Review item 4.6: add(v, v) saves one tensor in two slots.
    var x = try Tensor.zeros(alloc, &.{2});
    defer x.deinit();
    var a = try Saved.save(x);
    var b = try Saved.save(x);
    try T.expectEqual(@as(usize, 3), x.st.refs);
    a.deinit();
    try T.expectEqual(@as(usize, 2), x.st.refs);
    b.deinit();
    try T.expectEqual(@as(usize, 1), x.st.refs);
    try x.set(0, 1);
}

test "axpy is a versioned unique write" {
    var w = try Tensor.from(alloc, &.{2}, &.{ 1, 2 });
    defer w.deinit();
    try w.axpy(-0.5, &.{ 2, 4 });
    try T.expectEqualSlices(f32, &.{ 0, 0 }, w.st.data);
    try T.expectEqual(@as(u64, 1), w.st.version);
    var r = try w.retain();
    defer r.deinit();
    try T.expectError(error.Shared, w.axpy(1, &.{ 1, 1 }));
    try T.expectError(error.Shape, w.axpy(1, &.{1}));
}

test "empty and scalar tensors" {
    var e = try Tensor.zeros(alloc, &.{ 0, 3 });
    defer e.deinit();
    try T.expectEqual(@as(usize, 0), try e.count());
    try T.expectError(error.Bounds, e.get(0));
    var s = try Tensor.from(alloc, &.{}, &.{2});
    defer s.deinit();
    try T.expectEqual(@as(usize, 1), try s.count());
    var big = try s.broadcast(&.{ 2, 3 });
    defer big.deinit();
    try T.expectEqual(@as(f32, 2), try big.get(5));
    try T.expectError(error.Shared, big.set(1, 7));
    try T.expectError(error.Shape, e.broadcast(&.{ 1, 3 }));
}

test "a unique strided view is writable per element, a broadcast one is not" {
    var x = try Tensor.from(alloc, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    var t = x.permute2(0, 1) catch |e| {
        x.deinit();
        return e;
    };
    try T.expectError(error.Shared, t.set(1, 9)); // two owners
    x.deinit();
    defer t.deinit();
    try t.set(1, 9);
    try T.expectEqualSlices(f32, &.{ 1, 2, 9, 4 }, t.st.data);

    var one = try Tensor.from(alloc, &.{1}, &.{5});
    var wide = one.broadcast(&.{3}) catch |e| {
        one.deinit();
        return e;
    };
    one.deinit();
    defer wide.deinit();
    try T.expectError(error.NonInjective, wide.set(0, 1));
}
