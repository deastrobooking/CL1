//! Verbatim source of docs/Zig_Training_Engine.md (engineering guide 06),
//! kept in-tree as a tested reference implementation. Unmodified: passes on Zig 0.17.1 as written.
//! The unified engine in src/ borrows from this file; see docs/ROADMAP.md.
const std = @import("std");
const A = std.mem.Allocator;
const R = 8;
const E = error{ Rank, Overflow, Bounds, Shape, Shared, Modified, UnknownOp };
fn plus(x: isize, y: isize) E!isize {
    return std.math.add(isize, x, y) catch error.Overflow;
}
fn times(x: isize, y: isize) E!isize {
    return std.math.mul(isize, x, y) catch error.Overflow;
}
fn signed(x: usize) E!isize {
    return std.math.cast(isize, x) orelse error.Overflow;
}

pub const Layout = struct {
    rank: usize = 0,
    d: [R]usize = @splat(1),
    s: [R]isize = @splat(0),
    origin: isize = 0,

    pub fn dense(dims: []const usize) E!Layout {
        if (dims.len > R) return error.Rank;
        var l = Layout{ .rank = dims.len };
        var pitch: isize = 1;
        var i = dims.len;
        while (i > 0) {
            i -= 1;
            l.d[i] = dims[i];
            l.s[i] = pitch;
            pitch = try times(pitch, try signed(dims[i]));
        }
        return l;
    }
    pub fn count(l: Layout) E!usize {
        if (l.rank > R) return error.Rank;
        var n: isize = 1;
        for (l.d[0..l.rank]) |dim| n = try times(n, try signed(dim));
        return @intCast(n);
    }
    pub fn check(l: Layout, cap: usize) E!void {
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
    pub fn contiguous(l: Layout) E!bool {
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
    // Only for validated layouts and j < count.
    fn pos(l: Layout, j: usize) usize {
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
    fn extent(l: Layout, r: usize, i: usize) usize {
        return if (i < r - l.rank) 1 else l.d[i - (r - l.rank)];
    }
    pub fn join(a: Layout, b: Layout) E!Layout {
        const r = @max(a.rank, b.rank);
        if (r > R) return error.Rank;
        var dims: [R]usize = undefined;
        for (0..r) |i| {
            const x = a.extent(r, i);
            const y = b.extent(r, i);
            dims[i] = if (x == 1) y else if (y == 1 or x == y) x else return error.Shape;
        }
        return dense(dims[0..r]);
    }
    // out supplies only the target shape.
    fn expand(l: Layout, out: Layout) E!Layout {
        if (l.rank > out.rank or out.rank > R) return error.Shape;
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
};

const Storage = struct {
    allocator: A,
    data: []f32,
    refs: usize = 1,
    version: u64 = 0,
};

// An owning token. Copy by retain(), transfer by convention.
pub const Tensor = struct {
    st: *Storage,
    l: Layout,

    pub fn zeros(a: A, dims: []const usize) !Tensor {
        const l = try Layout.dense(dims);
        const n = try l.count();
        _ = try std.math.mul(usize, n, @sizeOf(f32));
        const st = try a.create(Storage);
        errdefer a.destroy(st);
        const data = try a.alloc(f32, n);
        @memset(data, 0);
        st.* = .{ .allocator = a, .data = data };
        return .{ .st = st, .l = l };
    }
    pub fn from(a: A, dims: []const usize, x: []const f32) !Tensor {
        var t = try zeros(a, dims);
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
    fn view(t: Tensor, l: Layout) E!Tensor {
        try l.check(t.st.data.len);
        t.st.refs = try std.math.add(usize, t.st.refs, 1);
        return .{ .st = t.st, .l = l };
    }
    pub fn retain(t: Tensor) E!Tensor {
        return t.view(t.l);
    }
    pub fn permute2(t: Tensor, i: usize, j: usize) E!Tensor {
        var l = t.l;
        if (i >= l.rank or j >= l.rank) return error.Bounds;
        std.mem.swap(usize, &l.d[i], &l.d[j]);
        std.mem.swap(isize, &l.s[i], &l.s[j]);
        return t.view(l);
    }
    pub fn slice(t: Tensor, axis: usize, start: usize, len: usize, step: isize) E!Tensor {
        var l = t.l;
        if (axis >= l.rank or step == 0) return error.Bounds;
        const dim = l.d[axis];
        if (len == 0) {
            if (start > dim) return error.Bounds;
            l.origin = 0;
        } else {
            const last = try plus(try signed(start), try times(try signed(len - 1), step));
            if (start >= dim or last < 0 or last >= try signed(dim)) return error.Bounds;
            if (try l.count() != 0) l.origin = try plus(l.origin, try times(try signed(start), l.s[axis]));
        }
        l.s[axis] = try times(l.s[axis], step);
        l.d[axis] = len;
        return t.view(l);
    }
    pub fn reshape(t: Tensor, dims: []const usize) E!Tensor {
        var l = try Layout.dense(dims);
        if (try l.count() != try t.l.count() or !try t.l.contiguous()) return error.Shape;
        l.origin = t.l.origin;
        return t.view(l);
    }
    pub fn broadcast(t: Tensor, dims: []const usize) E!Tensor {
        return t.view(try t.l.expand(try Layout.dense(dims)));
    }
    pub fn get(t: Tensor, j: usize) E!f32 {
        if (j >= try t.l.count()) return error.Bounds;
        return t.st.data[t.l.pos(j)];
    }
    pub fn copy(t: Tensor, a: A) !Tensor {
        const y = try zeros(a, t.l.d[0..t.l.rank]);
        for (y.st.data, 0..) |*v, j| v.* = t.st.data[t.l.pos(j)];
        return y;
    }
    // Only a unique, contiguous owner may mutate.
    pub fn set(t: Tensor, j: usize, x: f32) E!void {
        if (t.st.refs != 1 or !try t.l.contiguous()) return error.Shared;
        if (j >= try t.l.count()) return error.Bounds;
        t.st.version = try std.math.add(u64, t.st.version, 1);
        t.st.data[t.l.pos(j)] = x;
    }
};

pub const Saved = struct {
    t: Tensor,
    version: u64,
    pub fn save(t: Tensor) !Saved {
        return .{ .t = try t.retain(), .version = t.st.version };
    }
    pub fn verify(s: Saved) !void {
        if (s.t.st.version != s.version) return error.Modified;
    }
    pub fn deinit(s: *Saved) void {
        s.t.deinit();
    }
};

const T = std.testing;
const alloc = T.allocator;
const Shape = struct {
    d: [R]usize,
    r: usize,
    fn of(l: Layout) Shape {
        return .{ .d = l.d, .r = l.rank };
    }
    fn slice(s: *const Shape) []const usize {
        return s.d[0..s.r];
    }
    fn dense(s: *const Shape) !Layout {
        return Layout.dense(s.slice());
    }
    fn matches(s: *const Shape, l: Layout) bool {
        return std.mem.eql(usize, s.slice(), l.d[0..l.rank]);
    }
};

pub const Id = struct { tape: *const Tape, epoch: u64, i: u32 };
pub const Mode = enum { replace, accumulate };
pub const Bin = enum { add, mul };
const Op = enum { leaf, add, mul, sum, view, mm, tanh_act };
const Node = struct {
    op: Op,
    a: u32 = 0,
    b: u32 = 0,
    map: u32 = 0,
    // bit zero requests input a, bit one requests b.
    fn needs(n: Node, edges: u2) u2 {
        return switch (n.op) {
            .mul, .mm => ((edges & 1) << 1) | ((edges & 2) >> 1),
            else => 0,
        };
    }
    fn arity(n: Node) u2 {
        return switch (n.op) {
            .leaf => 0,
            .add, .mul, .mm => 2,
            else => 1,
        };
    }
};
const Value = struct {
    shape: Shape,
    tracked: bool,
    keep: bool = false,
    primal: ?Saved,
    grad: ?Tensor = null,
    fn dropPrimal(v: *Value) void {
        if (v.primal) |*p| p.deinit();
        v.primal = null;
    }
    fn clear(v: *Value) void {
        if (v.grad) |*g| g.deinit();
        v.grad = null;
    }
};
const SliceSpec = struct { axis: usize, start: usize, len: usize, step: isize };
pub const View = union(enum) {
    slice: SliceSpec,
    swap: [2]usize,
    expand: []const usize,
    reshape: []const usize,
    fn apply(v: View, t: Tensor) !Tensor {
        return switch (v) {
            .slice => |s| t.slice(s.axis, s.start, s.len, s.step),
            .swap => |p| t.permute2(p[0], p[1]),
            .expand => |d| t.broadcast(d),
            .reshape => |d| t.reshape(d),
        };
    }
    // Index into a dense logical parent, independent of its backing address.
    fn logical(v: View, parent: Layout, out: Layout) !Layout {
        var m = parent;
        switch (v) {
            .slice => |s| {
                m.d[s.axis] = s.len;
                if (try m.count() != 0) m.origin = try times(try signed(s.start), parent.s[s.axis]);
                m.s[s.axis] = try times(parent.s[s.axis], s.step);
            },
            .swap => |p| {
                std.mem.swap(usize, &m.d[p[0]], &m.d[p[1]]);
                std.mem.swap(isize, &m.s[p[0]], &m.s[p[1]]);
            },
            .expand => m = try parent.expand(out),
            .reshape => m = out,
        }
        try m.check(try parent.count());
        return m;
    }
};
const Slot = struct {
    selected: bool = false,
    path: bool = false,
    active: bool = false,
    g: ?Tensor = null,
    fn free(s: *Slot) void {
        if (s.g) |*g| g.deinit();
        s.g = null;
    }
};

pub const Tape = struct {
    a: A,
    epoch: u64 = 1,
    sealed: bool = false,
    nodes: std.ArrayList(Node) = .empty,
    values: std.ArrayList(Value) = .empty,
    maps: std.ArrayList(Layout) = .empty,

    pub fn init(a: A) Tape {
        return .{ .a = a };
    }
    fn release(t: *Tape) void {
        for (t.values.items) |*v| {
            v.dropPrimal();
            v.clear();
        }
        t.values.clearRetainingCapacity();
        t.nodes.clearRetainingCapacity();
        t.maps.clearRetainingCapacity();
    }
    pub fn reset(t: *Tape) !void {
        t.epoch = try std.math.add(u64, t.epoch, 1);
        t.release();
        t.sealed = false;
    }
    pub fn deinit(t: *Tape) void {
        t.release();
        t.nodes.deinit(t.a);
        t.values.deinit(t.a);
        t.maps.deinit(t.a);
        t.* = undefined;
    }
    fn index(t: *const Tape, id: Id) !u32 {
        if (id.tape != t or id.epoch != t.epoch or id.i >= t.values.items.len) return error.InvalidId;
        return id.i;
    }
    fn read(t: *const Tape, id: Id) !Tensor {
        if (t.sealed) return error.Sealed;
        const s = t.values.items[try t.index(id)].primal.?;
        try s.verify();
        return s.t;
    }
    pub fn exportValue(t: *const Tape, id: Id) !Tensor {
        return (try t.read(id)).retain();
    }
    pub fn gradient(t: *const Tape, id: Id) !Tensor {
        const g = t.values.items[try t.index(id)].grad orelse return error.NoGradient;
        return g.retain();
    }
    pub fn zeroGrad(t: *Tape) void {
        for (t.values.items) |*v| v.clear();
    }
    fn publish(t: *Tape, n: Node, x: Tensor, track: bool, map: ?Layout) !Id {
        if (t.sealed) return error.Sealed;
        const i = std.math.cast(u32, t.nodes.items.len) orelse return error.Overflow;
        try t.nodes.ensureUnusedCapacity(t.a, 1);
        try t.values.ensureUnusedCapacity(t.a, 1);
        if (map != null) try t.maps.ensureUnusedCapacity(t.a, 1);
        var node = n;
        node.map = std.math.cast(u32, t.maps.items.len) orelse return error.Overflow;
        const pin = try Saved.save(x);
        if (map) |m| t.maps.appendAssumeCapacity(m);
        t.nodes.appendAssumeCapacity(node);
        t.values.appendAssumeCapacity(.{ .shape = Shape.of(x.l), .tracked = track, .primal = pin, .keep = track and n.op == .tanh_act });
        const need = n.needs(t.edgeFlags(n));
        if (need & 1 != 0) t.values.items[n.a].keep = true;
        if (need & 2 != 0) t.values.items[n.b].keep = true;
        return .{ .i = i, .tape = t, .epoch = t.epoch };
    }
    fn edgeFlags(t: *const Tape, n: Node) u2 {
        var bits: u2 = 0;
        if (n.arity() >= 1 and t.values.items[n.a].tracked) bits |= 1;
        if (n.arity() == 2 and t.values.items[n.b].tracked) bits |= 2;
        return bits;
    }
    pub fn leaf(t: *Tape, x: Tensor, track: bool) !Id {
        return t.publish(.{ .op = .leaf }, x, track, null);
    }
    pub fn view(t: *Tape, id: Id, v: View) !Id {
        const x = try t.read(id);
        var z = try v.apply(x);
        defer z.deinit();
        const shape = Shape.of(z.l);
        const m = try v.logical(try t.values.items[id.i].shape.dense(), try shape.dense());
        return t.publish(.{ .op = .view, .a = id.i }, z, t.values.items[id.i].tracked, m);
    }
    pub fn binary(t: *Tape, op: Bin, a: Id, b: Id) !Id {
        const x = try t.read(a);
        const y = try t.read(b);
        const o = try Layout.join(x.l, y.l);
        const u = try x.l.expand(o);
        const v = try y.l.expand(o);
        var z = try Tensor.zeros(t.a, o.d[0..o.rank]);
        defer z.deinit();
        for (z.st.data, 0..) |*dst, j| {
            const l = x.st.data[u.pos(j)];
            const r = y.st.data[v.pos(j)];
            dst.* = switch (op) {
                .add => l + r,
                .mul => l * r,
            };
        }
        const n = Node{ .op = if (op == .add) .add else .mul, .a = a.i, .b = b.i };
        return t.publish(n, z, t.edgeFlags(n) != 0, null);
    }
    pub fn sum(t: *Tape, id: Id) !Id {
        const x = try t.read(id);
        var z = try Tensor.zeros(t.a, &.{});
        defer z.deinit();
        for (0..try x.l.count()) |j| z.st.data[0] += x.st.data[x.l.pos(j)];
        return t.publish(.{ .op = .sum, .a = id.i }, z, t.values.items[id.i].tracked, null);
    }
    pub fn tanhAct(t: *Tape, id: Id) !Id {
        const x = try t.read(id);
        var z = try Tensor.zeros(t.a, x.l.d[0..x.l.rank]);
        defer z.deinit();
        for (z.st.data, 0..) |*dst, j| dst.* = std.math.tanh(x.st.data[x.l.pos(j)]);
        return t.publish(.{ .op = .tanh_act, .a = id.i }, z, t.values.items[id.i].tracked, null);
    }
    pub fn mm(t: *Tape, a: Id, b: Id) !Id {
        const x = try t.read(a);
        const y = try t.read(b);
        if (x.l.rank != 2 or y.l.rank != 2 or x.l.d[1] != y.l.d[0]) return error.Shape;
        const m = x.l.d[0];
        const k = x.l.d[1];
        const n = y.l.d[1];
        var z = try Tensor.zeros(t.a, &.{ m, n });
        defer z.deinit();
        if (z.st.data.len != 0) for (0..m) |i| for (0..n) |j| for (0..k) |h| {
            z.st.data[i * n + j] += x.st.data[x.l.pos(i * k + h)] * y.st.data[y.l.pos(h * n + j)];
        };
        const node = Node{ .op = .mm, .a = a.i, .b = b.i };
        return t.publish(node, z, t.edgeFlags(node) != 0, null);
    }
    pub fn seal(t: *Tape) void {
        for (t.values.items) |*v| if (!v.keep) {
            v.dropPrimal();
        };
        t.sealed = true;
    }
    fn saved(t: *const Tape, i: usize) !Tensor {
        const s = t.values.items[i].primal orelse return error.MissingSave;
        try s.verify();
        return s.t;
    }
    fn flags(n: Node, w: []Slot) u2 {
        var e: u2 = 0;
        if (n.arity() >= 1 and w[n.a].path) e |= 1;
        if (n.arity() == 2 and w[n.b].path) e |= 2;
        return e;
    }
    fn prepare(t: *const Tape, w: []Slot, root: usize, targets: []const Id) !void {
        if (targets.len == 0) return error.NoTargets;
        for (targets) |id| {
            const i = try t.index(id);
            if (!t.values.items[i].tracked) return error.Frozen;
            if (w[i].selected) return error.Duplicate;
            w[i].selected = true;
        }
        for (t.nodes.items, 0..) |n, i| w[i].path = w[i].selected or flags(n, w) != 0;
        w[root].active = w[root].path;
        var j = root + 1;
        while (j > 0) {
            j -= 1;
            if (!w[j].active) continue;
            const n = t.nodes.items[j];
            const e = flags(n, w);
            if (e & 1 != 0) w[n.a].active = true;
            if (e & 2 != 0) w[n.b].active = true;
            const need = n.needs(e);
            if (need & 1 != 0) _ = try t.saved(n.a);
            if (need & 2 != 0) _ = try t.saved(n.b);
            if (n.op == .tanh_act and e != 0) _ = try t.saved(j);
        }
        for (w) |s| if (s.selected and !s.active) return error.Disconnected;
    }
    fn dest(t: *const Tape, w: []Slot, i: usize) !Tensor {
        if (w[i].g == null) w[i].g = try Tensor.zeros(t.a, t.values.items[i].shape.slice());
        return w[i].g.?;
    }
    fn pull(t: *const Tape, w: []Slot, i: usize) !void {
        const n = t.nodes.items[i];
        const e = flags(n, w);
        if (e == 0) return;
        const g = w[i].g.?;
        const a = if (e & 1 != 0) try t.dest(w, n.a) else null;
        const b = if (e & 2 != 0) try t.dest(w, n.b) else null;
        switch (n.op) {
            .leaf => unreachable,
            .sum => for (a.?.st.data) |*d| {
                d.* += g.st.data[0];
            },
            .view => {
                const m = t.maps.items[n.map];
                for (g.st.data, 0..) |v, j| a.?.st.data[m.pos(j)] += v;
            },
            .tanh_act => {
                const z = try t.saved(i);
                for (g.st.data, 0..) |v, j| {
                    const y = z.st.data[j];
                    a.?.st.data[j] += v * (1 - y * y);
                }
            },
            .add, .mul => {
                const x = if (n.op == .mul and b != null) try t.saved(n.a) else null;
                const y = if (n.op == .mul and a != null) try t.saved(n.b) else null;
                const u = if (x) |s| try s.l.expand(g.l) else null;
                const v = if (y) |s| try s.l.expand(g.l) else null;
                const dx = if (a) |s| try s.l.expand(g.l) else null;
                const dy = if (b) |s| try s.l.expand(g.l) else null;
                for (g.st.data, 0..) |q, j| {
                    if (a) |s| s.st.data[dx.?.pos(j)] += if (y) |p| q * p.st.data[v.?.pos(j)] else q;
                    if (b) |s| s.st.data[dy.?.pos(j)] += if (x) |p| q * p.st.data[u.?.pos(j)] else q;
                }
            },
            .mm => {
                const x = if (b != null) try t.saved(n.a) else null;
                const y = if (a != null) try t.saved(n.b) else null;
                const k = t.values.items[n.a].shape.d[1];
                const cols = g.l.d[1];
                for (g.st.data, 0..) |q, j| {
                    const r = j / cols;
                    const c = j % cols;
                    for (0..k) |h| {
                        if (a) |s| s.st.data[r * k + h] += q * y.?.st.data[y.?.l.pos(h * cols + c)];
                        if (b) |s| s.st.data[h * cols + c] += q * x.?.st.data[x.?.l.pos(r * k + h)];
                    }
                }
            },
        }
    }
    pub fn backward(t: *Tape, root: Id, seed: ?Tensor, targets: []const Id, mode: Mode) !void {
        if (!t.sealed) return error.NotSealed;
        const ri: usize = try t.index(root);
        const shape = &t.values.items[ri].shape;
        if (seed) |s| {
            if (!shape.matches(s.l)) return error.Shape;
        } else if (shape.r != 0) return error.SeedRequired;
        const w = try t.a.alloc(Slot, t.nodes.items.len);
        defer t.a.free(w);
        @memset(w, Slot{});
        defer for (w) |*s| s.free();
        try t.prepare(w, ri, targets);
        const init_g = try t.dest(w, ri);
        if (seed) |s| {
            for (init_g.st.data, 0..) |*d, j| d.* = s.st.data[s.l.pos(j)];
        } else init_g.st.data[0] = 1;
        var i = ri + 1;
        while (i > 0) {
            i -= 1;
            if (!w[i].active) continue;
            try t.pull(w, i);
            if (!w[i].selected) w[i].free();
        }
        // No failing calls after this point. Commit only selected destinations.
        for (w, t.values.items) |*s, *v| {
            if (!s.selected) continue;
            if (mode == .accumulate) if (v.grad) |old| {
                for (s.g.?.st.data, old.st.data) |*d, q| d.* += q;
            };
            v.clear();
            v.grad = s.g;
            s.g = null;
        }
    }
};
fn input(t: *Tape, d: []const usize, x: []const f32, track: bool) !Id {
    var v = try Tensor.from(t.a, d, x);
    defer v.deinit();
    return t.leaf(v, track);
}
const groups = 64;
const quantum = 16; // elements, 64 bytes
fn addSize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b);
}
fn aligned(n: usize) !usize {
    return (try addSize(n, quantum - 1)) & ~@as(usize, quantum - 1);
}
pub const Req = struct {
    count: usize,
    birth: u32,
    end: u32,
    pub fn through(r: *Req, step: u32) !void {
        if (step < r.birth) return error.BeforeBirth;
        r.end = @max(r.end, try std.math.add(u32, step, 1));
    }
    fn valid(r: Req) !void {
        if (r.birth >= r.end) return error.BadInterval;
        _ = try signed(r.count);
        _ = try std.math.mul(usize, r.count, @sizeOf(f32));
    }
    fn live(r: Req, b: Req) bool {
        return r.birth < b.end and b.birth < r.end;
    }
};
pub const Placement = struct {
    n: usize = 0,
    req: [groups]Req = @splat(.{ .count = 0, .birth = 0, .end = 0 }),
    offset: [groups]usize = @splat(0),
    peak: usize = 0,
    pub fn build(rs: []const Req) !Placement {
        if (rs.len > groups) return error.TooManyGroups;
        var p = Placement{ .n = rs.len };
        @memcpy(p.req[0..rs.len], rs);
        var order: [groups]usize = undefined;
        for (rs, 0..) |r, i| {
            try r.valid();
            var j = i;
            while (j > 0 and rs[order[j - 1]].birth > r.birth) : (j -= 1)
                order[j] = order[j - 1];
            order[j] = i;
        }
        for (order[0..rs.len], 0..) |i, k| {
            const r = rs[i];
            if (r.count == 0) continue;
            var at: usize = 0;
            while (true) {
                const stop = try addSize(at, r.count);
                var next = at;
                for (order[0..k]) |j| {
                    if (rs[j].count == 0 or !r.live(rs[j])) continue;
                    const hi = try addSize(p.offset[j], rs[j].count);
                    if (at < hi and p.offset[j] < stop) next = @max(next, try aligned(hi));
                }
                if (next == at) break;
                at = next;
            }
            p.offset[i] = at;
            p.peak = @max(p.peak, try addSize(at, r.count));
        }
        try p.verify(rs, p.peak);
        return p;
    }
    // Reference requirements must be derived independently of cached offsets.
    pub fn verify(p: *const Placement, rs: []const Req, capacity: usize) !void {
        if (p.n > groups or p.n != rs.len) return error.PlanMismatch;
        if (p.peak > capacity) return error.WorkspaceTooSmall;
        _ = try std.math.mul(usize, p.peak, @sizeOf(f32));
        var high: usize = 0;
        for (rs, 0..) |r, i| {
            try r.valid();
            if (!std.meta.eql(r, p.req[i])) return error.PlanMismatch;
            const lo = p.offset[i];
            if (lo % quantum != 0) return error.Alignment;
            if (r.count == 0) {
                if (lo != 0) return error.PlanMismatch;
                continue;
            }
            const hi = try addSize(lo, r.count);
            if (hi > p.peak) return error.PlanMismatch;
            high = @max(high, hi);
            for (rs[0..i], 0..) |q, j| {
                if (q.count == 0 or !q.live(r)) continue;
                if (p.offset[j] < hi and lo < try addSize(p.offset[j], q.count)) return error.Collision;
            }
        }
        if (high != p.peak) return error.PlanMismatch;
    }
    pub fn lowerBound(p: *const Placement) !usize {
        if (p.n > groups) return error.PlanMismatch;
        var best: usize = 0;
        for (p.req[0..p.n]) |r| {
            var total: usize = 0;
            for (p.req[0..p.n]) |q| if (q.birth <= r.birth and r.birth < q.end) {
                total = try addSize(total, q.count);
            };
            best = @max(best, total);
        }
        return best;
    }
};
const cpu = struct {
    pub const GemmShape = struct { m: usize, k: usize, n: usize };
    pub const Options = struct {
        accumulate: bool = false,
        bias: ?[]const f32 = null,
        relu: bool = false,
    };
    fn count(x: usize, y: usize) !usize {
        const n = try std.math.mul(usize, x, y);
        _ = try std.math.mul(usize, n, @sizeOf(f32));
        return n;
    }
    fn overlap(a: []const f32, b: []const f32) bool {
        if (a.len == 0 or b.len == 0) return false;
        const x = @intFromPtr(a.ptr);
        const y = @intFromPtr(b.ptr);
        return if (x <= y) y - x < a.len * 4 else x - y < b.len * 4;
    }
    fn ceiling(n: usize, d: usize) usize {
        return n / d + @as(usize, @intFromBool(n % d != 0));
    }
    pub const Job = struct {
        s: GemmShape,
        a: []const f32,
        p: []const f32,
        c: []f32,
        opts: Options,
        runRange: *const fn (*const Job, usize, usize) void,
        pub fn run(j: *const Job) void {
            j.runRange(j, 0, j.s.m);
        }
    };
    pub fn Engine(comptime lanes: usize, comptime mr: usize, comptime mc: usize, comptime kc: usize, comptime nc: usize) type {
        const nr = 2 * lanes;
        if ((lanes != 4 and lanes != 8 and lanes != 16) or mr == 0 or mc == 0 or kc == 0 or nc == 0 or mc % mr != 0 or nc % nr != 0)
            @compileError("invalid tiling");
        return struct {
            const V = @Vector(lanes, f32);
            pub const Packed = struct { data: []f32, k: usize, n: usize, revision: u64 };
            pub fn packedLen(k: usize, n: usize) !usize {
                return count(try count(ceiling(n, nr), k), nr);
            }
            pub fn pack(dst: []f32, b: []const f32, k: usize, n: usize, revision: u64) !Packed {
                if (b.len != try count(k, n) or dst.len != try packedLen(k, n)) return error.Size;
                if (overlap(dst, b)) return error.Alias;
                if (dst.len != 0) for (0..ceiling(n, nr)) |panel| {
                    const col = panel * nr;
                    const width = @min(nr, n - col);
                    for (0..k) |h| {
                        const off = (panel * k + h) * nr;
                        @memcpy(dst[off..][0..width], b[h * n + col ..][0..width]);
                        @memset(dst[off + width .. off + nr], 0);
                    }
                };
                return .{ .data = dst, .k = k, .n = n, .revision = revision };
            }
            pub fn bind(s: GemmShape, a: []const f32, w: Packed, revision: u64, c: []f32, o: Options) !Job {
                if (w.revision != revision) return error.Stale;
                if (w.k != s.k or w.n != s.n or w.data.len != try packedLen(s.k, s.n) or a.len != try count(s.m, s.k) or c.len != try count(s.m, s.n)) return error.Size;
                if (overlap(c, a) or overlap(c, w.data)) return error.Alias;
                if (o.bias) |b| {
                    if (b.len != s.n) return error.Size;
                    if (overlap(c, b)) return error.Alias;
                }
                return .{ .s = s, .a = a, .p = w.data, .c = c, .opts = o, .runRange = blocked };
            }
            fn load(ptr: [*]const f32) V {
                return ptr[0..lanes].*;
            }
            fn partial(x: []const f32, width: usize) V {
                var buf: [lanes]f32 = @splat(0);
                @memcpy(buf[0..width], x[0..width]);
                return buf;
            }
            fn tile(comptime rows: usize, comptime full: bool, j: *const Job, i: usize, col: usize, start: usize, stop: usize) void {
                const n = j.s.n;
                const k = j.s.k;
                const read_old = start != 0 or j.opts.accumulate;
                const last = stop == k;
                var acc: [rows][2]V = undefined;
                inline for (0..rows) |r| inline for (0..2) |q| {
                    const off = col + q * lanes;
                    acc[r][q] = @splat(0);
                    if (read_old and (full or off < n)) {
                        const src = j.c[(i + r) * n + off ..];
                        acc[r][q] = if (full) load(src.ptr) else partial(src, @min(lanes, n - off));
                    }
                };
                const base = (col / nr * k + start) * nr;
                var h = start;
                while (h < stop) : (h += 1) {
                    const w = j.p.ptr + base + (h - start) * nr;
                    const b0 = load(w);
                    const b1 = load(w + lanes);
                    inline for (0..rows) |r| {
                        const x: V = @splat(j.a[(i + r) * k + h]);
                        acc[r][0] = @mulAdd(V, x, b0, acc[r][0]);
                        acc[r][1] = @mulAdd(V, x, b1, acc[r][1]);
                    }
                }
                inline for (0..rows) |r| inline for (0..2) |q| {
                    const off = col + q * lanes;
                    if (full or off < n) {
                        const width = if (full) lanes else @min(lanes, n - off);
                        var v = acc[r][q];
                        if (last) {
                            if (j.opts.bias) |b| v += if (full) load(b.ptr + off) else partial(b[off..], width);
                            if (j.opts.relu) {
                                const z: V = @splat(0);
                                v = @select(f32, v > z, v, z);
                            }
                        }
                        const dst = j.c[(i + r) * n + off ..];
                        if (full) dst[0..lanes].* = v else {
                            const buf: [lanes]f32 = v;
                            @memcpy(dst[0..width], buf[0..width]);
                        }
                    }
                };
            }
            fn blocked(j: *const Job, lo: usize, hi: usize) void {
                if (j.c.len == 0 or lo == hi) return;
                const n = j.s.n;
                const k = j.s.k;
                var jc: usize = 0;
                while (jc < n) {
                    const je = jc + @min(nc, n - jc);
                    var pc: usize = 0;
                    while (true) {
                        const pe = pc + @min(kc, k - pc);
                        var ic = lo;
                        while (ic < hi) {
                            const ie = ic + @min(mc, hi - ic);
                            var col = jc;
                            while (col < je) : (col += nr) {
                                var i = ic;
                                if (je - col >= nr) {
                                    while (ie - i >= mr) : (i += mr) tile(mr, true, j, i, col, pc, pe);
                                    while (i < ie) : (i += 1) tile(1, true, j, i, col, pc, pe);
                                } else {
                                    while (i < ie) : (i += 1) tile(1, false, j, i, col, pc, pe);
                                }
                            }
                            ic = ie;
                        }
                        if (pe == k) break;
                        pc = pe;
                    }
                    jc = je;
                }
            }
        };
    }
    pub const Narrow = Engine(4, 4, 64, 128, 128);
    pub const Mid = Engine(8, 6, 60, 128, 128);
};

// Compiler. V+i is the adjoint of primal i.
const Vmax = 32;
const Slots = 2 * Vmax;
const Kernel = cpu.Mid;
const Phase = enum { eval, seed, left, right };
const Inst = struct {
    phase: Phase,
    id: usize,
    dst: usize,
    src: [2]usize = .{ 0, 0 },
    argc: usize = 0,
    accum: bool = false,
    gemm: cpu.GemmShape = .{ .m = 0, .k = 0, .n = 0 },
    trans: usize = 0,
    pack_len: usize = 0,
};
const Meta = struct {
    n: Node,
    l: Layout,
    size: usize,
    x: Layout = .{},
    y: Layout = .{},
};
const Buffers = [Slots][]f32;
pub const Plan = struct {
    len: usize,
    root: usize,
    live: [Vmax]bool = @splat(false),
    trainable: [Vmax]bool = @splat(false),
    meta: [Vmax]Meta = undefined,
    code: [3 * Vmax + 1]Inst = undefined,
    pc: u32 = 0,
    group: [Slots]?usize = @splat(null),
    mem: Placement = .{},
    scratch: usize = 0,
    base: usize = 0,
    floats: usize = 0,

    fn readAt(p: *Plan, slot: usize) !void {
        if (p.group[slot]) |g| return p.mem.req[g].through(p.pc);
        if (slot >= Vmax or !p.live[slot] or p.meta[slot].n.op != .leaf) return error.Uninitialized;
    }
    fn emit(p: *Plan, ins: Inst) !void {
        var u = ins;
        for (u.src[0..u.argc]) |s| try p.readAt(s);
        if (p.group[u.dst]) |g| {
            if (u.dst < Vmax) return error.DoubleDefinition;
            u.accum = true;
            try p.mem.req[g].through(p.pc);
        } else {
            const g = p.mem.n;
            p.group[u.dst] = g;
            p.mem.req[g] = .{ .count = p.meta[u.dst % Vmax].size, .birth = p.pc, .end = p.pc + 1 };
            p.mem.n += 1;
        }
        const n = p.meta[u.id].n;
        if (n.op == .mm and u.phase != .seed) {
            const m = p.meta[n.a].l.d[0];
            const k = p.meta[n.a].l.d[1];
            const cols = p.meta[n.b].l.d[1];
            u.gemm = switch (u.phase) {
                .eval => .{ .m = m, .k = k, .n = cols },
                .left => .{ .m = m, .k = cols, .n = k },
                .right => .{ .m = k, .k = m, .n = cols },
                .seed => unreachable,
            };
            if (u.gemm.m != 0 and u.gemm.n != 0) {
                if (u.phase != .eval) u.trans = try aligned(p.meta[u.src[1]].size);
                u.pack_len = try Kernel.packedLen(u.gemm.k, u.gemm.n);
                p.scratch = @max(p.scratch, try addSize(u.trans, u.pack_len));
            }
        }
        p.code[p.pc] = u;
        p.pc += 1;
    }
    pub fn lower(t: *const Tape, loss: Id, params: []const Id) !Plan {
        const len = t.nodes.items.len;
        if (len > Vmax) return error.GraphTooLarge;
        const root = try t.index(loss);
        if (t.values.items[root].shape.r != 0) return error.ScalarRequired;
        if (params.len == 0) return error.NoTargets;
        var p = Plan{ .len = len, .root = root };
        p.live[root] = true;
        var i = len;
        while (i > 0) {
            i -= 1;
            if (!p.live[i]) continue;
            const n = t.nodes.items[i];
            for (([_]usize{ n.a, n.b })[0..n.arity()]) |s| {
                if (s >= i) return error.BadOrder;
                p.live[s] = true;
            }
        }
        for (params) |id| {
            const k = try t.index(id);
            if (!p.live[k] or !t.values.items[k].tracked or t.nodes.items[k].op != .leaf) return error.BadTarget;
            if (p.trainable[k]) return error.Duplicate;
            p.trainable[k] = true;
        }
        var path = p.trainable;
        for (t.nodes.items, 0..) |n, j| {
            if (!p.live[j]) continue;
            const l = try t.values.items[j].shape.dense();
            const h = &p.meta[j];
            h.* = .{ .n = n, .l = l, .size = try l.count() };
            if (n.op == .leaf) continue;
            if (n.op == .view) {
                h.x = t.maps.items[n.map];
                try h.x.check(p.meta[n.a].size);
            }
            if (n.op == .add or n.op == .mul) {
                h.x = try p.meta[n.a].l.expand(l);
                h.y = try p.meta[n.b].l.expand(l);
            }
            path[j] = path[n.a] or (n.arity() == 2 and path[n.b]);
            try p.emit(.{ .phase = .eval, .id = j, .dst = j, .src = .{ n.a, n.b }, .argc = n.arity() });
        }
        try p.emit(.{ .phase = .seed, .id = root, .dst = Vmax + root });
        i = len;
        while (i > 0) {
            i -= 1;
            if (!p.live[i] or !path[i]) continue;
            const n = p.meta[i].n;
            for (([_]usize{ n.a, n.b })[0..n.arity()], 0..) |s, e| {
                if (!path[s]) continue;
                var u = Inst{ .phase = if (e == 0) .left else .right, .id = i, .dst = Vmax + s, .src = .{ Vmax + i, 0 }, .argc = 1 };
                switch (n.op) {
                    .mul, .mm => {
                        u.src[1] = if (e == 0) n.b else n.a;
                        u.argc = 2;
                    },
                    .tanh_act => {
                        u.src[1] = i;
                        u.argc = 2;
                    },
                    else => {},
                }
                try p.emit(u);
            }
        }
        try p.readAt(root);
        for (params) |id| try p.readAt(Vmax + id.i);
        p.mem = try Placement.build(p.mem.req[0..p.mem.n]);
        p.base = try aligned(p.mem.peak);
        p.floats = try addSize(p.base, p.scratch);
        _ = try std.math.mul(usize, p.floats, 4);
        return p;
    }
};

fn transpose(d: []f32, x: []const f32, rows: usize, cols: usize) void {
    if (x.len == 0) return;
    for (0..rows) |i| for (0..cols) |j| {
        d[j * rows + i] = x[i * cols + j];
    };
}
fn execute(p: *const Plan, u: Inst, b: *const Buffers, temp: []f32) !void {
    const d = b[u.dst];
    if (u.phase == .seed) {
        d[0] = 1;
        return;
    }
    const h = &p.meta[u.id];
    const a = b[u.src[0]];
    const other: []const f32 = if (u.argc == 2) b[u.src[1]] else &.{};
    if (h.n.op == .mm) {
        if (d.len == 0) return;
        const s = u.gemm;
        var lhs: []const f32 = a;
        var rhs = other;
        if (u.phase != .eval) {
            const tr = temp[0..other.len];
            if (u.phase == .left) {
                transpose(tr, other, s.n, s.k);
                rhs = tr;
            } else {
                transpose(tr, other, s.k, s.m);
                lhs = tr;
                rhs = a;
            }
        }
        const w = try Kernel.pack(temp[u.trans..][0..u.pack_len], rhs, s.k, s.n, 0);
        const job = try Kernel.bind(s, lhs, w, 0, d, .{ .accumulate = u.accum });
        job.run();
        return;
    }
    if (u.phase == .eval) {
        switch (h.n.op) {
            .add, .mul => for (d, 0..) |*v, j| {
                const x = a[h.x.pos(j)];
                const y = other[h.y.pos(j)];
                v.* = if (h.n.op == .add) x + y else x * y;
            },
            .tanh_act => for (d, a) |*v, x| {
                v.* = std.math.tanh(x);
            },
            .sum => {
                d[0] = 0;
                for (a) |x| d[0] += x;
            },
            .view => for (d, 0..) |*v, j| {
                v.* = a[h.x.pos(j)];
            },
            else => unreachable,
        }
        return;
    }
    if (!u.accum) @memset(d, 0);
    switch (h.n.op) {
        .add, .mul => {
            const to = if (u.phase == .left) h.x else h.y;
            const from = if (u.phase == .left) h.y else h.x;
            for (a, 0..) |v, j| d[to.pos(j)] += if (h.n.op == .add) v else v * other[from.pos(j)];
        },
        .view => for (a, 0..) |v, j| {
            d[h.x.pos(j)] += v;
        },
        .sum => for (d) |*v| {
            v.* += a[0];
        },
        .tanh_act => for (d, a, other) |*v, g, y| {
            v.* += g * (1 - y * y);
        },
        else => unreachable,
    }
}

pub const Port = struct { slot: usize, dims: []const usize, data: []f32 };
pub const Result = struct {
    owner: *const Session,
    epoch: u64,
    loss: f32,
    pub fn grad(r: Result, slot: usize) ![]const f32 {
        const s = r.owner;
        if (s.epoch != r.epoch) return error.Expired;
        if (slot >= s.p.len or !s.p.trainable[slot]) return error.BadTarget;
        return s.b[Vmax + slot];
    }
};
pub const Session = struct {
    p: *const Plan,
    b: Buffers = undefined,
    temp: []f32,
    epoch: u64 = 0,
    pub fn bind(p: *const Plan, ports: []const Port, work: []f32) !Session {
        if (work.len < p.floats) return error.WorkspaceTooSmall;
        if (@intFromPtr(work.ptr) % 64 != 0) return error.Alignment;
        var s = Session{ .p = p, .temp = work[p.base..p.floats] };
        var seen: [Vmax]bool = @splat(false);
        for (ports, 0..) |port, j| {
            const i = port.slot;
            if (i >= p.len or !p.live[i] or p.meta[i].n.op != .leaf) return error.BadPort;
            if (seen[i]) return error.Duplicate;
            const h = &p.meta[i];
            if (port.data.len != h.size or !std.mem.eql(usize, port.dims, h.l.d[0..h.l.rank])) return error.Shape;
            if (cpu.overlap(work, port.data)) return error.Alias;
            for (ports[0..j]) |q| if ((p.trainable[i] or p.trainable[q.slot]) and cpu.overlap(q.data, port.data)) return error.Alias;
            s.b[i] = port.data;
            seen[i] = true;
        }
        for (0..p.len) |i| if (p.live[i] and p.meta[i].n.op == .leaf and !seen[i]) return error.Missing;
        for (p.group, 0..) |g, i| if (g) |k| {
            s.b[i] = work[p.mem.offset[k]..][0..p.mem.req[k].count];
        };
        return s;
    }
    pub fn run(s: *Session, rate: ?f32) !Result {
        s.epoch = try std.math.add(u64, s.epoch, 1);
        if (rate) |eta| if (!std.math.isFinite(eta) or eta < 0) return error.BadRate;
        const p = s.p;
        for (p.code[0..p.pc]) |u| try execute(p, u, &s.b, s.temp);
        const loss = s.b[p.root][0];
        if (!std.math.isFinite(loss)) return error.NonFinite;
        for (0..p.len) |i| if (p.trainable[i]) {
            for (s.b[i], s.b[Vmax + i]) |x, g| {
                if (!std.math.isFinite(x) or !std.math.isFinite(g)) return error.NonFinite;
                if (rate) |eta| if (!std.math.isFinite(x - eta * g)) return error.NonFinite;
            }
        };
        if (rate) |eta| {
            for (0..p.len) |i| if (p.trainable[i]) {
                for (s.b[i], s.b[Vmax + i]) |*x, g| x.* -= eta * g;
            };
        }
        return .{ .owner = s, .epoch = s.epoch, .loss = loss };
    }
};

test "negative stride, repeated edge, broadcast reduction, detached replay" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var b = [_]f32{ 10, 20, 30 };
    const a = try input(&t, &.{ 2, 3 }, &x, true);
    const bias = try input(&t, &.{3}, &b, true);
    const rev = try t.view(a, .{ .slice = .{ .axis = 1, .start = 2, .len = 3, .step = -1 } });
    const v = try t.binary(.mul, rev, bias);
    const loss = try t.sum(try t.binary(.add, v, v));
    const dead = try input(&t, &.{}, &.{1}, true);
    try T.expectError(error.BadTarget, Plan.lower(&t, loss, &.{dead}));
    try T.expectError(error.Duplicate, Plan.lower(&t, loss, &.{ a, a }));
    try T.expectError(error.ScalarRequired, Plan.lower(&t, v, &.{a}));
    const p = try Plan.lower(&t, loss, &.{ a, bias });
    const partial = try Plan.lower(&t, loss, &.{a});
    try T.expect(partial.group[Vmax + bias.i] == null and partial.pc + 1 == p.pc);
    try t.reset();
    try T.expectError(error.InvalidId, Plan.lower(&t, loss, &.{a}));
    var buf: [512]f32 align(64) = undefined;
    const ports = [_]Port{ .{ .slot = a.i, .dims = &.{ 2, 3 }, .data = &x }, .{ .slot = bias.i, .dims = &.{3}, .data = &b } };
    var s = try Session.bind(&p, &ports, buf[0..p.floats]);
    @memset(&buf, std.math.nan(f32));
    const r = try s.run(null);
    try T.expectEqual(@as(f32, 760), r.loss);
    try T.expectEqualSlices(f32, &.{ 60, 40, 20, 60, 40, 20 }, try r.grad(a.i));
    try T.expectEqualSlices(f32, &.{ 18, 14, 10 }, try r.grad(bias.i));
    _ = try s.run(null);
    try T.expectError(error.Expired, r.grad(a.i));
    var q = try Session.bind(&partial, &ports, &buf);
    const only = try q.run(null);
    try T.expectEqualSlices(f32, &.{ 60, 40, 20, 60, 40, 20 }, try only.grad(a.i));
    try T.expectError(error.BadTarget, only.grad(bias.i));
}

test "both GEMM pullbacks, eager parity and numerical derivatives" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = [_]f32{ 0.25, -0.5, 1, 0.125, 0.75, -0.25 };
    var w = [_]f32{ 0.5, -0.25, 0.125, 0.25, -0.25, 0.5 };
    var b = [_]f32{ 0.125, -0.125 };
    const a = try input(&t, &.{ 2, 3 }, &x, true);
    const weight = try input(&t, &.{ 3, 2 }, &w, true);
    const bias = try input(&t, &.{2}, &b, true);
    const y = try t.tanhAct(try t.binary(.add, try t.mm(a, weight), bias));
    const loss = try t.sum(try t.binary(.mul, y, y));
    const expected = try (try t.read(loss)).get(0);
    const targets = [_]Id{ a, weight, bias };
    t.seal();
    try t.backward(loss, null, &targets, .replace);
    const p = try Plan.lower(&t, loss, &targets);
    const ports = [_]Port{ .{ .slot = a.i, .dims = &.{ 2, 3 }, .data = &x }, .{ .slot = weight.i, .dims = &.{ 3, 2 }, .data = &w }, .{ .slot = bias.i, .dims = &.{2}, .data = &b } };
    const work = try alloc.alignedAlloc(f32, .@"64", p.floats);
    defer alloc.free(work);
    var s = try Session.bind(&p, &ports, work);
    var worst: f32 = 0;
    for (targets, ports) |id, port| {
        var ref = try t.gradient(id);
        defer ref.deinit();
        for (port.data, 0..) |*v, j| {
            @memset(work, std.math.nan(f32));
            const r = try s.run(null);
            try T.expectApproxEqAbs(expected, r.loss, 1e-6);
            const g = (try r.grad(id.i))[j];
            try T.expectApproxEqAbs(ref.st.data[j], g, 2e-6);
            const old = v.*;
            const h: f32 = 1.0 / 512.0;
            v.* = old + h;
            const hi = (try s.run(null)).loss;
            v.* = old - h;
            const lo = (try s.run(null)).loss;
            v.* = old;
            const diff = @abs(g - (hi - lo) / (2 * h));
            worst = @max(worst, diff);
            try T.expect(diff < 0.0002);
        }
    }
    std.debug.print("\nparity: max FD error {d:.8}, ops {d}, live {d}, peak {d}, scratch {d}, total {d}\n", .{ worst, p.pc, try p.mem.lowerBound(), p.mem.peak, p.scratch, p.floats });
}

test "one trace trains a regression after tape destruction" {
    var x = [_]f32{ -1, 0, 1 };
    var w = [_]f32{0};
    var b = [_]f32{0};
    var neg_y = [_]f32{ 1, -1, -3 };
    var scale = [_]f32{1.0 / 3.0};
    var ports = [_]Port{
        .{ .slot = 0, .dims = &.{ 3, 1 }, .data = &x },
        .{ .slot = 1, .dims = &.{ 1, 1 }, .data = &w },
        .{ .slot = 2, .dims = &.{1}, .data = &b },
        .{ .slot = 3, .dims = &.{ 3, 1 }, .data = &neg_y },
        .{ .slot = 4, .dims = &.{}, .data = &scale },
    };
    const p = build: {
        var t = Tape.init(alloc);
        defer t.deinit();
        var ids: [5]Id = undefined;
        for (ports, 0..) |port, i| ids[i] = try input(&t, port.dims, port.data, i == 1 or i == 2);
        const pred = try t.binary(.add, try t.mm(ids[0], ids[1]), ids[2]);
        const err = try t.binary(.add, pred, ids[3]);
        const loss = try t.binary(.mul, try t.sum(try t.binary(.mul, err, err)), ids[4]);
        try T.expectError(error.BadTarget, Plan.lower(&t, loss, &.{ids[0]}));
        break :build try Plan.lower(&t, loss, &.{ ids[1], ids[2] });
    };
    var work: [512]f32 align(64) = undefined;
    try T.expectError(error.WorkspaceTooSmall, Session.bind(&p, &ports, work[0 .. p.floats - 1]));
    try T.expectError(error.Alignment, Session.bind(&p, &ports, work[1..]));
    try T.expectError(error.Missing, Session.bind(&p, ports[0..4], &work));
    ports[2].data = &w;
    try T.expectError(error.Alias, Session.bind(&p, &ports, &work));
    ports[2].data = work[0..1];
    try T.expectError(error.Alias, Session.bind(&p, &ports, &work));
    ports[2].data = &b;
    ports[0].dims = &.{ 1, 3 };
    try T.expectError(error.Shape, Session.bind(&p, &ports, &work));
    ports[0].dims = &.{ 3, 1 };
    var s = try Session.bind(&p, &ports, work[0..p.floats]);
    const initial = try s.run(null);
    try T.expectApproxEqAbs(@as(f32, -8.0 / 3.0), (try initial.grad(1))[0], 1e-6);
    try T.expectApproxEqAbs(@as(f32, -2), (try initial.grad(2))[0], 1e-6);
    try T.expectError(error.BadRate, s.run(-1));
    try T.expectError(error.Expired, initial.grad(1));
    neg_y = .{ -2, -2, -1.5 }; // first update is finite, second would overflow
    try T.expectError(error.NonFinite, s.run(std.math.floatMax(f32)));
    try T.expect(w[0] == 0 and b[0] == 0);
    neg_y = .{ 1, -1, -3 };
    for (0..40) |_| {
        @memset(&work, std.math.nan(f32));
        _ = try s.run(0.2);
    }
    const final = try s.run(null);
    try T.expect(final.loss < 1e-9);
    try T.expectApproxEqAbs(@as(f32, 2), w[0], 1e-5);
    try T.expectApproxEqAbs(@as(f32, 1), b[0], 1e-5);
    std.debug.print("\nregression: {d:.7} -> {e}, w={d:.8} b={d:.8}, pc={d}, live={d} peak={d} scratch={d} floats={d}\n", .{ initial.loss, final.loss, w[0], b[0], p.pc, try p.mem.lowerBound(), p.mem.peak, p.scratch, p.floats });
    for (p.group, 0..) |opt, i| if (opt) |g| {
        const req = p.mem.req[g];
        std.debug.print("slot {d} [{d},{d}) at {d} size {d}\n", .{ i, req.birth, req.end, p.mem.offset[g], req.count });
    };
}
test "tied matrix, full SIMD tiles, column fringe and multiple K panels" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const n = 129;
    const x = try alloc.alloc(f32, n * n);
    defer alloc.free(x);
    for (x, 0..) |*v, j| v.* = @as(f32, @floatFromInt(j % 7)) / 16;
    const id = try input(&t, &.{ n, n }, x, true);
    const loss = try t.sum(try t.mm(id, id));
    const p = try Plan.lower(&t, loss, &.{id});
    const work = try alloc.alignedAlloc(f32, .@"64", p.floats);
    defer alloc.free(work);
    @memset(work, std.math.nan(f32));
    var s = try Session.bind(&p, &.{.{ .slot = 0, .dims = &.{ n, n }, .data = x }}, work);
    const r = try s.run(null);
    const g = try r.grad(0);
    var rows: [n]f32 = @splat(0);
    var cols: [n]f32 = @splat(0);
    for (x, 0..) |v, j| {
        rows[j / n] += v;
        cols[j % n] += v;
    }
    for (g, 0..) |v, j| try T.expectEqual(rows[j % n] + cols[j / n], v);
}
test "nested expand and swap, empty view, and scalar root" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var work: [512]f32 align(64) = undefined;
    var x = [_]f32{ 3, 7 };
    const a = try input(&t, &.{ 2, 1 }, &x, true);
    const v = try t.view(a, .{ .expand = &.{ 2, 4 } });
    const z = try t.view(v, .{ .swap = .{ 0, 1 } });
    const empty = try t.view(z, .{ .slice = .{ .axis = 0, .start = 0, .len = 0, .step = 1 } });
    const loss = try t.binary(.add, try t.sum(z), try t.sum(empty));
    const p = try Plan.lower(&t, loss, &.{a});
    var s = try Session.bind(&p, &.{.{ .slot = 0, .dims = &.{ 2, 1 }, .data = &x }}, &work);
    const r = try s.run(null);
    try T.expectEqual(@as(f32, 40), r.loss);
    try T.expectEqualSlices(f32, &.{ 4, 4 }, try r.grad(0));
    try t.reset();
    const leaf = try input(&t, &.{}, x[0..1], true);
    const q = try Plan.lower(&t, leaf, &.{leaf});
    var single = try Session.bind(&q, &.{.{ .slot = 0, .dims = &.{}, .data = x[0..1] }}, &work);
    const res = try single.run(0.5);
    try T.expect(res.loss == 3 and x[0] == 2.5 and (try res.grad(0))[0] == 1);
}

test "four trainable leaves in a two-layer XOR network" {
    var x = [_]f32{ -1, -1, -1, 1, 1, -1, 1, 1 };
    var w1 = [_]f32{ 0.5, -0.7, 0.1, 0.8, 0.4, 0.2, -0.6, 0.3 };
    var b1 = [_]f32{ 0.3, -0.1, 0.4, -0.2 };
    var w2 = [_]f32{ 0.3, -0.2, 0.6, 0.1 };
    var b2 = [_]f32{0};
    var neg_y = [_]f32{ 1, -1, -1, 1 };
    var scale = [_]f32{0.25};
    const ports = [_]Port{
        .{ .slot = 0, .dims = &.{ 4, 2 }, .data = &x },
        .{ .slot = 1, .dims = &.{ 2, 4 }, .data = &w1 },
        .{ .slot = 2, .dims = &.{4}, .data = &b1 },
        .{ .slot = 3, .dims = &.{ 4, 1 }, .data = &w2 },
        .{ .slot = 4, .dims = &.{1}, .data = &b2 },
        .{ .slot = 5, .dims = &.{ 4, 1 }, .data = &neg_y },
        .{ .slot = 6, .dims = &.{}, .data = &scale },
    };
    const p = build: {
        var t = Tape.init(alloc);
        defer t.deinit();
        var ids: [ports.len]Id = undefined;
        for (ports, 0..) |port, i| ids[i] = try input(&t, port.dims, port.data, i >= 1 and i <= 4);
        const h = try t.tanhAct(try t.binary(.add, try t.mm(ids[0], ids[1]), ids[2]));
        const y = try t.binary(.add, try t.mm(h, ids[3]), ids[4]);
        const e = try t.binary(.add, y, ids[5]);
        const loss = try t.binary(.mul, try t.sum(try t.binary(.mul, e, e)), ids[6]);
        break :build try Plan.lower(&t, loss, ids[1..5]);
    };
    const buf = try alloc.alignedAlloc(f32, .@"64", p.floats);
    defer alloc.free(buf);
    var s = try Session.bind(&p, &ports, buf);
    const first = (try s.run(null)).loss;
    for (0..300) |_| _ = try s.run(0.1);
    const last = (try s.run(null)).loss;
    std.debug.print("\nXOR: {d:.7} -> {e}, pc={d}, floats={d}\n", .{ first, last, p.pc, p.floats });
    try T.expect(last < 0.0001);
}
