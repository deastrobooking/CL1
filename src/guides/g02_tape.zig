//! Verbatim source of docs/Zig_Autograd_Tape.md (engineering guide 02),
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

fn expectGrad(t: *Tape, id: Id, expected: []const f32) !void {
    var g = try t.gradient(id);
    defer g.deinit();
    try T.expectEqualSlices(f32, expected, g.st.data);
}
fn input(t: *Tape, d: []const usize, x: []const f32, track: bool) !Id {
    var v = try Tensor.from(t.a, d, x);
    defer v.deinit();
    return t.leaf(v, track);
}
test "audit trace, shared producer, partial targets and snapshot" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{ 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 }, true);
    const b = try input(&t, &.{3}, &.{ 10, 20, 30 }, true);
    const v = try t.view(x, .{ .slice = .{ .axis = 1, .start = 2, .len = 3, .step = -1 } });
    const p = try t.binary(.mul, v, b);
    const q = try t.binary(.add, p, p);
    const loss = try t.sum(q);
    var f = try t.exportValue(loss);
    defer f.deinit();
    try T.expectEqual(@as(f32, 760), try f.get(0));
    t.seal();
    try t.backward(loss, null, &.{ x, b, v, p }, .replace);
    try expectGrad(&t, p, &.{ 2, 2, 2, 2, 2, 2 });
    try expectGrad(&t, v, &.{ 20, 40, 60, 20, 40, 60 });
    try expectGrad(&t, x, &.{ 60, 40, 20, 60, 40, 20 });
    try expectGrad(&t, b, &.{ 18, 14, 10 });
    var old = try t.gradient(b);
    defer old.deinit();
    try t.backward(loss, null, &.{b}, .accumulate);
    try expectGrad(&t, b, &.{ 36, 28, 20 });
    try T.expectEqual(@as(f32, 18), try old.get(0));
    try expectGrad(&t, x, &.{ 60, 40, 20, 60, 40, 20 });
    try t.backward(loss, null, &.{b}, .replace);
    try expectGrad(&t, b, &.{ 18, 14, 10 });
    t.zeroGrad();
    try T.expectError(error.NoGradient, t.gradient(b));
}
test "diamond and repeated square" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{}, &.{3}, true);
    const p = try t.binary(.mul, x, x);
    const a = try t.binary(.mul, p, x);
    const b = try t.binary(.add, p, x);
    const l = try t.binary(.add, a, b);
    t.seal();
    try t.backward(l, null, &.{ x, p }, .replace);
    try expectGrad(&t, x, &.{34});
    try expectGrad(&t, p, &.{4});
}
test "frozen coefficient, release, stale read and atomic result" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    var y = try Tensor.from(alloc, &.{}, &.{3});
    defer y.deinit();
    const a = try t.leaf(x, true);
    const b = try t.leaf(y, false);
    const l = try t.binary(.mul, a, b);
    t.seal();
    try x.set(0, 7);
    try T.expectError(error.Shared, y.set(0, 7));
    try T.expectError(error.Frozen, t.backward(l, null, &.{b}, .replace));
    try t.backward(l, null, &.{a}, .replace);
    try expectGrad(&t, a, &.{3});
    y.st.version += 1;
    try T.expectError(error.Modified, t.backward(l, null, &.{a}, .accumulate));
    try expectGrad(&t, a, &.{3});
    try t.reset();
    try y.set(0, 5);
}
test "explicit seed through swap, reshape and expand" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const a = try input(&t, &.{2}, &.{ 1, 2 }, true);
    const col = try t.view(a, .{ .reshape = &.{ 2, 1 } });
    const m = try t.view(col, .{ .expand = &.{ 2, 3 } });
    const y = try t.view(m, .{ .swap = .{ 0, 1 } });
    t.seal();
    try T.expectError(error.SeedRequired, t.backward(y, null, &.{a}, .replace));
    var src = try Tensor.from(alloc, &.{ 3, 2 }, &.{ 1, 2, 3, 4, 5, 6 });
    defer src.deinit();
    var seed = try src.slice(1, 1, 2, -1);
    defer seed.deinit();
    try t.backward(y, seed, &.{ a, m }, .replace);
    try expectGrad(&t, m, &.{ 2, 4, 6, 1, 3, 5 });
    try expectGrad(&t, a, &.{ 12, 9 });
}
test "overlapping branches scatter once" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{4}, &.{ 1, 2, 3, 4 }, true);
    const a = try t.view(x, .{ .slice = .{ .axis = 0, .start = 0, .len = 3, .step = 1 } });
    const b = try t.view(x, .{ .slice = .{ .axis = 0, .start = 1, .len = 3, .step = 1 } });
    const z = try t.sum(try t.binary(.add, a, b));
    t.seal();
    try t.backward(z, null, &.{x}, .replace);
    try expectGrad(&t, x, &.{ 1, 2, 2, 1 });
}
test "empty join reduces into a zero scalar" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{ 0, 3 }, &.{}, true);
    const b = try input(&t, &.{}, &.{2}, true);
    const z = try t.sum(try t.binary(.mul, x, b));
    t.seal();
    try t.backward(z, null, &.{ x, b }, .replace);
    try expectGrad(&t, x, &.{});
    try expectGrad(&t, b, &.{0});
}
test "invalid requests and stale ids" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var other = Tape.init(alloc);
    defer other.deinit();
    const x = try input(&t, &.{}, &.{3}, true);
    const z = try input(&t, &.{}, &.{2}, true);
    try T.expectError(error.InvalidId, other.sum(x));
    try T.expectError(error.NotSealed, t.backward(x, null, &.{x}, .replace));
    t.seal();
    try T.expectError(error.Sealed, t.sum(x));
    try T.expectError(error.Disconnected, t.backward(x, null, &.{z}, .replace));
    try T.expectError(error.Duplicate, t.backward(x, null, &.{ x, x }, .replace));
    try T.expectError(error.NoTargets, t.backward(x, null, &.{}, .replace));
    var seed = try Tensor.from(alloc, &.{1}, &.{1});
    defer seed.deinit();
    try T.expectError(error.Shape, t.backward(x, seed, &.{x}, .replace));
    try t.backward(x, null, &.{x}, .replace);
    try t.reset();
    _ = try input(&t, &.{}, &.{1}, true);
    try T.expectError(error.InvalidId, t.exportValue(x));
}
test "tiny target uses logical bytes and prunes parent" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var base = try Tensor.zeros(alloc, &.{1048576});
    defer base.deinit();
    const x = try t.leaf(base, true);
    const v = try t.view(x, .{ .slice = .{ .axis = 0, .start = 2, .len = 2, .step = 1 } });
    const l = try t.sum(try t.binary(.add, v, v));
    t.seal();
    try T.expectEqual(@as(usize, 1), base.st.refs);
    try t.backward(l, null, &.{v}, .replace);
    try expectGrad(&t, v, &.{ 2, 2 });
    try T.expectError(error.NoGradient, t.gradient(x));
}
test "same storage separate logical leaves" {
    var t = Tape.init(alloc);
    defer t.deinit();
    var x = try Tensor.from(alloc, &.{}, &.{2});
    defer x.deinit();
    const a = try t.leaf(x, true);
    const b = try t.leaf(x, true);
    const z = try t.binary(.add, try t.binary(.mul, a, a), b);
    t.seal();
    try t.backward(z, null, &.{ a, b }, .replace);
    try expectGrad(&t, a, &.{4});
    try expectGrad(&t, b, &.{1});
}

// Independent scalar f64 objective. Parameters are X (2x3), W (2x3), bias (2).
fn objective(p: [14]f64) f64 {
    var total: f64 = 0;
    for (0..2) |r| for (0..2) |c| {
        var s = p[12 + c];
        for (0..3) |k| s += p[r * 3 + k] * p[6 + c * 3 + k];
        const z = std.math.tanh(s);
        total += z * z;
    };
    return total;
}
test "14 coordinates against independent double precision finite differences" {
    const p = [_]f32{ 0.2, -0.3, 0.4, 0.6, 0.5, -0.2, -0.7, 0.2, 0.3, 0.4, -0.2, 0.5, 0.1, -0.15 };
    var ref: [14]f64 = undefined;
    for (p, 0..) |v, i| ref[i] = v;
    var t = Tape.init(alloc);
    defer t.deinit();
    const x = try input(&t, &.{ 2, 3 }, p[0..6], true);
    const w = try input(&t, &.{ 2, 3 }, p[6..12], true);
    const b = try input(&t, &.{2}, p[12..], true);
    const wt = try t.view(w, .{ .swap = .{ 0, 1 } });
    const h = try t.tanhAct(try t.binary(.add, try t.mm(x, wt), b));
    const l = try t.sum(try t.binary(.mul, h, h));
    var f = try t.exportValue(l);
    defer f.deinit();
    try T.expectApproxEqAbs(objective(ref), @as(f64, try f.get(0)), 2e-6);
    t.seal();
    try t.backward(l, null, &.{ x, w, b }, .replace);
    var i: usize = 0;
    for ([_]Id{ x, w, b }) |id| {
        var g = try t.gradient(id);
        defer g.deinit();
        for (g.st.data) |v| {
            const old = ref[i];
            const eps = 1e-5;
            ref[i] = old + eps;
            const hi = objective(ref);
            ref[i] = old - eps;
            const lo = objective(ref);
            ref[i] = old;
            try T.expectApproxEqAbs((hi - lo) / (2 * eps), @as(f64, v), 2e-6);
            i += 1;
        }
    }
    try T.expectEqual(@as(usize, 14), i);
}
test "unrolled scalar recurrence" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const a = try input(&t, &.{}, &.{0.5}, true);
    const u = try input(&t, &.{}, &.{1}, false);
    var h = try input(&t, &.{}, &.{0}, false);
    for (0..3) |_| h = try t.binary(.add, try t.binary(.mul, h, a), u);
    t.seal();
    try t.backward(h, null, &.{a}, .replace);
    try expectGrad(&t, a, &.{2});
}
test "SGD with state surviving reset" {
    var w = try Tensor.from(alloc, &.{}, &.{0});
    defer w.deinit();
    var t = Tape.init(alloc);
    defer t.deinit();
    for (0..12) |_| {
        const id = try t.leaf(w, true);
        const offset = try input(&t, &.{}, &.{-3}, false);
        const e = try t.binary(.add, id, offset);
        const l = try t.binary(.mul, e, e);
        t.seal();
        try t.backward(l, null, &.{id}, .replace);
        var g = try t.gradient(id);
        defer g.deinit();
        try t.reset();
        try w.set(0, try w.get(0) - 0.25 * try g.get(0));
    }
    try T.expectApproxEqAbs(@as(f32, 3), try w.get(0), 0.001);
}
fn exercise(a: A) !void {
    var t = Tape.init(a);
    defer t.deinit();
    const x = try input(&t, &.{2}, &.{ 1, 2 }, true);
    const v = try t.view(x, .{ .swap = .{ 0, 0 } });
    const l = try t.sum(try t.binary(.mul, v, v));
    t.seal();
    try t.backward(l, null, &.{x}, .replace);
    t.backward(l, null, &.{ x, v }, .accumulate) catch |err| {
        try expectGrad(&t, x, &.{ 2, 4 });
        try T.expectError(error.NoGradient, t.gradient(v));
        return err;
    };
    try expectGrad(&t, x, &.{ 4, 8 });
    try expectGrad(&t, v, &.{ 2, 4 });
}
test "allocation failures unwind and preserve committed gradients" {
    try T.checkAllAllocationFailures(alloc, exercise, .{});
}
test "scoped arena over a fixed budget" {
    var bytes: [65536]u8 = undefined;
    var f = std.heap.FixedBufferAllocator.init(&bytes);
    var arena = std.heap.ArenaAllocator.init(f.allocator());
    defer arena.deinit();
    for (0..32) |_| {
        try exercise(arena.allocator());
        try T.expect(arena.reset(.retain_capacity));
    }
}
test "unused modified branch does not block a valid VJP" {
    var t = Tape.init(alloc);
    defer t.deinit();
    const a = try input(&t, &.{}, &.{2}, true);
    const b = try input(&t, &.{}, &.{4}, true);
    const z = try t.binary(.mul, a, b);
    t.seal();
    t.values.items[a.i].primal.?.t.st.version += 1;
    try t.backward(z, null, &.{a}, .replace);
    try expectGrad(&t, a, &.{4});
    try T.expectError(error.Modified, t.backward(z, null, &.{b}, .replace));
}
