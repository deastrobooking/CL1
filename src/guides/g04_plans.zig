//! Verbatim source of docs/Zig_Immutable_Execution_Plans.md (engineering guide 04),
//! kept in-tree as a tested reference implementation. Tests unmodified; the benchmark `main` (0.15 timer API) is removed.
//! The unified engine in src/ borrows from this file; see docs/ROADMAP.md.
const std = @import("std");
const T = std.testing;
fn signed(x: usize) !isize {
    return std.math.cast(isize, x) orelse error.Overflow;
}
const groups = 32;
const pad = 16; // elements, 64 bytes
fn addSize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b);
}
fn aligned(n: usize) !usize {
    return (try addSize(n, pad - 1)) & ~@as(usize, pad - 1);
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
            if (lo % pad != 0) return error.Alignment;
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
pub const Id = u8;
const limit = groups;
pub const Shape = struct {
    rows: usize,
    cols: usize,
    pub fn len(s: Shape) !usize {
        const n = try std.math.mul(usize, s.rows, s.cols);
        _ = try std.math.mul(usize, n, 4);
        return n;
    }
    fn axis(x: usize, y: usize) !usize {
        if (x == 1) return y;
        if (y == 1 or x == y) return x;
        return error.ShapeMismatch;
    }
    fn join(a: Shape, b: Shape) !Shape {
        return sh(try axis(a.rows, b.rows), try axis(a.cols, b.cols));
    }
};
pub fn sh(r: usize, c: usize) Shape {
    return .{ .rows = r, .cols = c };
}
pub const Op = enum { input, add, mul, mm, relu, sum };
pub const Node = struct {
    op: Op,
    a: Id = 0,
    b: Id = 0,
    shape: Shape = sh(0, 0), // input only
    fn arity(n: Node) usize {
        return switch (n.op) {
            .input => 0,
            .relu, .sum => 1,
            else => 2,
        };
    }
    fn arg(n: Node, i: usize) Id {
        return if (i == 0) n.a else n.b;
    }
};
pub const Graph = struct {
    n: usize = 0,
    nodes: [limit]Node = @splat(.{ .op = .input }),
    outputs: [limit]bool = @splat(false),
    pub fn push(g: *Graph, node: Node) !Id {
        if (g.n >= limit) return error.GraphFull;
        const i: Id = @intCast(g.n);
        g.nodes[i] = node;
        g.n += 1;
        return i;
    }
    pub fn input(g: *Graph, r: usize, c: usize) !Id {
        return g.push(.{ .op = .input, .shape = sh(r, c) });
    }
    pub fn emit(g: *Graph, op: Op, a: Id, b: Id) !Id {
        if (op == .input) return error.UseInput;
        return g.push(.{ .op = op, .a = a, .b = b });
    }
    pub fn expose(g: *Graph, id: Id) !void {
        if (id >= g.n or id >= limit) return error.BadId;
        g.outputs[id] = true;
    }
};
pub const Policy = struct { fusion: bool = true, simd: bool = true };
pub const Kernel = enum { add, mul, relu, sum, mm, mul_add, mm_bias, mm_bias_relu };
const Step = struct {
    op: Kernel = .add,
    dst: Id = 0,
    args: [3]Id = @splat(0),
    argc: usize = 0,
    vector: bool = false,
};
const Decision = enum { dead, input, standalone, exported, fanout, folded, combined };
pub const Plan = struct {
    policy: Policy,
    n: usize,
    shapes: [limit]Shape = @splat(sh(0, 0)),
    live: [limit]bool = @splat(false),
    outputs: [limit]bool = @splat(false),
    order: [limit]Id = @splat(0),
    uses: [limit]usize = @splat(0),
    decision: [limit]Decision = @splat(.dead),
    steps: [limit]Step = @splat(.{}),
    count: usize = 0,
    group: [limit]?usize = @splat(null),
    placement: Placement = .{},
    pub fn compile(g: *const Graph, policy: Policy) !Plan {
        if (g.n > limit) return error.GraphFull;
        var p = Plan{ .policy = policy, .n = g.n };
        var pending: [limit]usize = @splat(0);
        var done: [limit]bool = @splat(false);
        var roots: usize = 0;
        for (g.nodes[0..g.n], 0..) |node, i| {
            pending[i] = node.arity();
            for (0..node.arity()) |j| if (node.arg(j) >= g.n) return error.BadId;
            if (g.outputs[i]) {
                roots += 1;
                p.outputs[i] = true;
                p.live[i] = true;
            }
        }
        if (roots == 0) return error.NoOutput;
        // Kahn's algorithm with a lowest-ID ready tie break.
        for (0..g.n) |k| {
            const id: Id = for (0..g.n) |i| {
                if (!done[i] and pending[i] == 0) break @intCast(i);
            } else return error.Cycle;
            done[id] = true;
            p.order[k] = id;
            const n = g.nodes[id];
            const a = if (n.arity() > 0) p.shapes[n.a] else sh(0, 0);
            const b = if (n.arity() > 1) p.shapes[n.b] else sh(0, 0);
            p.shapes[id] = switch (n.op) {
                .input => n.shape,
                .relu => a,
                .sum => sh(1, 1),
                .add, .mul => try a.join(b),
                .mm => if (a.cols == b.rows) sh(a.rows, b.cols) else return error.ShapeMismatch,
            };
            _ = try p.shapes[id].len();
            for (g.nodes[0..g.n], 0..) |consumer, i| for (0..consumer.arity()) |j| {
                if (consumer.arg(j) == id) pending[i] -= 1;
            };
        }
        var k = g.n;
        while (k != 0) {
            k -= 1;
            const i = p.order[k];
            if (!p.live[i]) continue;
            const n = g.nodes[i];
            for (0..n.arity()) |j| {
                const a = n.arg(j);
                p.live[a] = true;
                p.uses[a] += 1;
            }
        }
        // Match from sinks toward producers. Emit at the sink's original position.
        var chosen: [limit]?Step = @splat(null);
        k = g.n;
        while (k != 0) {
            k -= 1;
            const i = p.order[k];
            if (!p.live[i] or p.decision[i] == .folded) continue;
            const n = g.nodes[i];
            if (n.op == .input) {
                p.decision[i] = .input;
                continue;
            }
            p.decision[i] = if (p.outputs[i]) .exported else if (p.uses[i] > 1) .fanout else .standalone;
            var step = Step{ .op = switch (n.op) {
                .input => unreachable,
                .add => .add,
                .mul => .mul,
                .mm => .mm,
                .sum => .sum,
                .relu => .relu,
            }, .dst = i, .argc = n.arity() };
            for (0..n.arity()) |j| step.args[j] = n.arg(j);
            if (policy.fusion) {
                const tail = n.op == .relu;
                const add_id = if (tail) n.a else i;
                const add_node = g.nodes[add_id];
                if (add_node.op == .add and (!tail or p.canFold(add_id))) {
                    // Keep original operand order even for addition.
                    const first = add_node.a;
                    const producer = g.nodes[first];
                    const bias = p.shapes[add_node.b];
                    const out = p.shapes[i];
                    const linear = producer.op == .mm and bias.rows == 1 and bias.cols == out.cols;
                    const affine = producer.op == .mul and !tail;
                    if ((linear or affine) and p.canFold(first) and std.meta.eql(p.shapes[first], out)) {
                        step.op = if (affine) .mul_add else if (tail) .mm_bias_relu else .mm_bias;
                        step.args = .{ producer.a, producer.b, add_node.b };
                        step.argc = 3;
                        p.decision[first] = .folded;
                        if (tail) p.decision[add_id] = .folded;
                        p.decision[i] = .combined;
                    }
                }
            }
            step.vector = policy.simd and step.op != .sum and p.shapes[i].cols >= 8;
            chosen[i] = step;
        }
        for (p.order[0..p.n]) |i| if (chosen[i]) |step| {
            p.steps[p.count] = step;
            p.count += 1;
        };
        var rs: [limit]Req = undefined;
        var total: usize = 0;
        var ready: [limit]bool = @splat(false);
        for (0..p.n) |i| ready[i] = p.decision[i] == .input;
        for (p.steps[0..p.count], 0..) |step, j| {
            const time: u32 = @intCast(j);
            for (step.args[0..step.argc]) |a| {
                if (!ready[a]) return error.MissingProducer;
                if (p.group[a]) |m| try rs[m].through(time);
            }
            const id = step.dst;
            if (!p.outputs[id]) {
                p.group[id] = total;
                rs[total] = .{ .count = try p.shapes[id].len(), .birth = time, .end = time + 1 };
                total += 1;
            }
            ready[id] = true;
        }
        for (0..p.n) |i| if (p.outputs[i] and !ready[i]) return error.MissingProducer;
        p.placement = try Placement.build(rs[0..total]);
        return p;
    }
    fn canFold(p: *const Plan, i: Id) bool {
        return p.uses[i] == 1 and !p.outputs[i];
    }
    // Optional setup audit for a trusted, well-typed in-memory plan.
    pub fn verify(p: *const Plan, g: *const Graph, policy: Policy) !void {
        const fresh = try compile(g, policy);
        if (!std.meta.eql(p.*, fresh)) return error.PlanMismatch;
    }
};

pub const Ports = struct {
    inputs: [limit]?[]const f32 = @splat(null),
    outputs: [limit]?[]f32 = @splat(null),
};
fn intersects(a: []const f32, b: []const f32) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len * 4 else x - y < b.len * 4;
}
const Read = struct {
    data: []const f32 = &.{},
    row: usize = 0,
    col: usize = 0,
    fn at(r: Read, i: usize, j: usize) f32 {
        return r.data[i * r.row + j * r.col];
    }
    fn lane(r: Read, i: usize, j: usize) V {
        const b = i * r.row + j * r.col;
        if (r.col == 0) return @splat(r.data[b]);
        return r.data[b..][0..8].*;
    }
};
const V = @Vector(8, f32);
const Call = struct {
    fnptr: *const fn (*const Call) void,
    a: Read,
    b: Read,
    c: Read,
    out: []f32,
    shape: Shape,
    inner: usize,
};
fn relu(comptime F: type, x: F) F {
    if (F == f32) return if (x > 0) x else 0;
    const zero: V = @splat(0);
    return @select(f32, x > zero, x, zero);
}
fn eval(comptime op: Kernel, comptime F: type, call: *const Call, i: usize, j: usize) F {
    const get = if (F == f32) Read.at else Read.lane;
    const a = call.a;
    const b = call.b;
    const c = call.c;
    switch (op) {
        .add => return get(a, i, j) + get(b, i, j),
        .mul => return get(a, i, j) * get(b, i, j),
        .relu => return relu(F, get(a, i, j)),
        .mul_add => return get(a, i, j) * get(b, i, j) + get(c, i, j),
        .mm, .mm_bias, .mm_bias_relu => {
            var acc: F = if (F == f32) 0 else @splat(0);
            for (0..call.inner) |k| {
                const x: F = if (F == f32) a.at(i, k) else @splat(a.at(i, k));
                acc += x * get(b, k, j);
            }
            if (op != .mm) acc += get(c, i, j);
            return if (op == .mm_bias_relu) relu(F, acc) else acc;
        },
        .sum => unreachable,
    }
}
fn kernel(comptime op: Kernel, comptime vector: bool) *const fn (*const Call) void {
    return struct {
        fn invoke(c: *const Call) void {
            if (op == .sum) {
                var sum: f32 = 0;
                for (c.a.data) |v| sum += v;
                c.out[0] = sum;
                return;
            }
            if (c.out.len == 0) return;
            for (0..c.shape.rows) |i| {
                var j: usize = 0;
                const row = i * c.shape.cols;
                if (vector) while (c.shape.cols - j >= 8) : (j += 8) {
                    c.out[row + j ..][0..8].* = eval(op, V, c, i, j);
                };
                while (j < c.shape.cols) : (j += 1) c.out[row + j] = eval(op, f32, c, i, j);
            }
        }
    }.invoke;
}
fn select(op: Kernel, vector: bool) *const fn (*const Call) void {
    return switch (op) {
        inline else => |tag| if (vector) kernel(tag, true) else kernel(tag, false),
    };
}
pub const Runner = struct {
    count: usize = 0,
    calls: [limit]Call = undefined,
    pub fn bind(p: *const Plan, ports: *const Ports, workspace: []align(64) f32) !Runner {
        if (workspace.len < p.placement.peak) return error.WorkspaceTooSmall;
        const work = workspace[0..p.placement.peak];
        var data: [limit][]const f32 = @splat(&.{});
        var dst: [limit]?[]f32 = @splat(null);
        for (0..limit) |i| {
            const input = p.decision[i] == .input;
            const output = p.outputs[i] and !input;
            if (input != (ports.inputs[i] != null) or output != (ports.outputs[i] != null)) return error.PortMismatch;
            if (!p.live[i]) continue;
            const n = try p.shapes[i].len();
            if (ports.inputs[i]) |s| {
                if (s.len != n) return error.WrongSize;
                if (intersects(s, work)) return error.Aliased;
                data[i] = s;
            }
            if (ports.outputs[i]) |s| {
                if (s.len != n) return error.WrongSize;
                if (intersects(s, work)) return error.Aliased;
                for (ports.inputs) |opt| if (opt) |x| {
                    if (intersects(s, x)) return error.Aliased;
                };
                for (ports.outputs[0..i]) |opt| if (opt) |x| {
                    if (intersects(s, x)) return error.Aliased;
                };
                dst[i] = s;
                data[i] = s;
            }
            if (p.group[i]) |m| {
                const s = work[p.placement.offset[m]..][0..n];
                dst[i] = s;
                data[i] = s;
            }
        }
        var r = Runner{};
        for (p.steps[0..p.count], 0..) |s, i| {
            var ins = [_]Read{ .{}, .{}, .{} };
            for (s.args[0..s.argc], 0..) |id, q| {
                const shape = p.shapes[id];
                ins[q] = .{ .data = data[id], .row = if (shape.rows == 1) 0 else shape.cols, .col = if (shape.cols == 1) 0 else 1 };
            }
            r.calls[i] = .{ .fnptr = select(s.op, s.vector), .a = ins[0], .b = ins[1], .c = ins[2], .out = dst[s.dst].?, .shape = p.shapes[s.dst], .inner = p.shapes[s.args[0]].cols };
        }
        r.count = p.count;
        return r;
    }
    pub fn run(r: *const Runner) void {
        for (r.calls[0..r.count]) |*call| call.fnptr(call);
    }
};

fn makeLinear(m: usize, k: usize, n: usize) !Graph {
    var g = Graph{};
    const x = try g.input(m, k);
    const w = try g.input(k, n);
    const b = try g.input(1, n);
    const y = try g.emit(.mm, x, w);
    const z = try g.emit(.add, y, b);
    const o = try g.emit(.relu, z, 0);
    try g.expose(o);
    return g;
}
test "out of order nodes, duplicated edge and dead input" {
    var g = Graph{};
    _ = try g.emit(.add, 2, 2);
    _ = try g.input(1, 3);
    _ = try g.emit(.mul, 1, 1);
    _ = try g.input(8, 8);
    try g.expose(0);
    const p = try Plan.compile(&g, .{});
    try T.expectEqualSlices(Id, &.{ 1, 2, 0, 3 }, p.order[0..4]);
    try T.expect(p.uses[2] == 2 and p.count == 2 and !p.live[3]);
    var work: [3]f32 align(64) = undefined;
    var out: [3]f32 = undefined;
    var io = Ports{};
    io.inputs[1] = &.{ 1, 2, 3 };
    io.outputs[0] = &out;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expectEqualSlices(f32, &.{ 2, 8, 18 }, &out);
}
test "reject malformed graphs including dead cycles" {
    var g = Graph{};
    _ = try g.input(2, 3);
    try T.expectError(error.NoOutput, Plan.compile(&g, .{}));
    try g.expose(0);
    _ = try g.emit(.relu, 2, 0);
    try T.expectError(error.BadId, Plan.compile(&g, .{}));
    _ = try g.emit(.relu, 1, 0);
    try T.expectError(error.Cycle, Plan.compile(&g, .{}));
    g.nodes[1] = .{ .op = .mm, .a = 0, .b = 0 };
    try T.expectError(error.ShapeMismatch, Plan.compile(&g, .{}));
    g.nodes[1] = .{ .op = .input, .shape = sh(std.math.maxInt(usize), 2) };
    try T.expectError(error.Overflow, Plan.compile(&g, .{}));
}
test "four execution policies against f64 linear bias relu" {
    for ([_]usize{ 1, 7, 8, 9, 15, 16, 17, 31, 32, 33 }) |n| {
        const g = try makeLinear(3, 5, n);
        var x: [15]f32 = undefined;
        var w: [165]f32 = undefined;
        var b: [33]f32 = undefined;
        for (&x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 7)) - 3) / 4;
        for (&w, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 11)) - 5) / 8;
        for (&b, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 5)) - 2) / 2;
        var ref: [99]f32 = undefined;
        for (0..3) |i| for (0..n) |j| {
            var a: f64 = b[j];
            for (0..5) |k| a += @as(f64, x[5 * i + k]) * w[k * n + j];
            ref[i * n + j] = @floatCast(@max(a, 0));
        };
        for ([_]bool{ true, false }) |fusion| for ([_]bool{ true, false }) |simd| {
            const p = try Plan.compile(&g, .{ .fusion = fusion, .simd = simd });
            try T.expect(p.count == if (fusion) @as(usize, 1) else 3);
            try T.expect(p.steps[0].vector == (simd and n >= 8));
            if (fusion) try T.expect(p.placement.peak == 0);
            var out: [100]f32 = @splat(-999);
            var work: [224]f32 align(64) = @splat(std.math.nan(f32));
            var io = Ports{};
            io.inputs[0] = &x;
            io.inputs[1] = w[0 .. 5 * n];
            io.inputs[2] = b[0..n];
            io.outputs[5] = out[0 .. 3 * n];
            const r = try Runner.bind(&p, &io, &work);
            r.run();
            try T.expectEqualSlices(f32, ref[0 .. 3 * n], out[0 .. 3 * n]);
            try T.expect(out[3 * n] == -999);
        };
    }
}
test "exposed matrix and exposed bias sum block erasure" {
    var g = try makeLinear(1, 2, 2);
    try g.expose(3);
    try g.expose(4);
    const p = try Plan.compile(&g, .{});
    try T.expect(p.count == 3 and p.placement.peak == 0);
    var work: [1]f32 align(64) = undefined;
    var a: [2]f32 = undefined;
    var b: [2]f32 = undefined;
    var c: [2]f32 = undefined;
    var io = Ports{};
    io.inputs[0] = &.{ 1, 2 };
    io.inputs[1] = &.{ 2, -1, 3, -2 };
    io.inputs[2] = &.{ 1, 1 };
    io.outputs[3] = &a;
    io.outputs[4] = &b;
    io.outputs[5] = &c;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expectEqualSlices(f32, &.{ 8, -5 }, &a);
    try T.expectEqualSlices(f32, &.{ 9, -4 }, &b);
    try T.expectEqualSlices(f32, &.{ 9, 0 }, &c);
    io.outputs[4] = &a;
    try T.expectError(error.Aliased, Runner.bind(&p, &io, &work));
}
test "input port constraints reject before any writes" {
    const g = try makeLinear(1, 2, 2);
    const p = try Plan.compile(&g, .{ .fusion = false });
    var work: [18]f32 align(64) = @splat(123);
    var overlap: [3]f32 = @splat(55);
    var io = Ports{};
    io.inputs[0] = overlap[0..2];
    io.inputs[1] = &.{ 1, 2, 3, 4 };
    io.inputs[2] = &.{ 0, 0 };
    try T.expectError(error.WorkspaceTooSmall, Runner.bind(&p, &io, work[0..17]));
    try T.expectError(error.PortMismatch, Runner.bind(&p, &io, &work));
    io.outputs[5] = overlap[1..3];
    try T.expectError(error.Aliased, Runner.bind(&p, &io, &work));
    io.outputs[5] = work[0..2];
    try T.expectError(error.Aliased, Runner.bind(&p, &io, &work));
    io.outputs[5] = overlap[0..1];
    try T.expectError(error.WrongSize, Runner.bind(&p, &io, &work));
    try T.expect(work[0] == 123 and overlap[1] == 55);
}
test "row column scalar broadcasts and live terminal reduction" {
    var g = Graph{};
    const a = try g.input(2, 1);
    const b = try g.input(1, 9);
    const c = try g.input(1, 1);
    const m = try g.emit(.mul, a, b);
    const z = try g.emit(.add, m, c);
    const sum = try g.emit(.sum, z, 0);
    try g.expose(sum);
    const p = try Plan.compile(&g, .{});
    try T.expect(p.steps[0].op == .mul_add and p.count == 2);
    var work: [18]f32 align(64) = undefined;
    var dst: [1]f32 = undefined;
    var io = Ports{};
    io.inputs[a] = &.{ 1, 2 };
    io.inputs[b] = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    io.inputs[c] = &.{1};
    io.outputs[sum] = &dst;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expect(dst[0] == 153);
}
test "shared product with two live consumers and one dead consumer" {
    var g = Graph{};
    const x = try g.input(1, 8);
    const p = try g.emit(.mul, x, x);
    const a = try g.emit(.add, p, x);
    const b = try g.emit(.relu, p, 0);
    _ = try g.emit(.sum, p, 0);
    try g.expose(a);
    try g.expose(b);
    const plan = try Plan.compile(&g, .{});
    try T.expect(plan.uses[p] == 2 and plan.count == 3 and plan.decision[p] == .fanout);
    g.outputs[b] = false;
    const smaller = try Plan.compile(&g, .{});
    try T.expect(smaller.count == 1 and smaller.steps[0].op == .mul_add);
}
test "changed policy and altered instruction detected" {
    const g = try makeLinear(2, 3, 8);
    var p = try Plan.compile(&g, .{});
    try p.verify(&g, .{});
    try T.expectError(error.PlanMismatch, p.verify(&g, .{ .simd = false }));
    p.steps[0].args[0] = 1;
    try T.expectError(error.PlanMismatch, p.verify(&g, .{}));
}
test "empty inner dimension and empty scalar reduction" {
    const g = try makeLinear(1, 0, 9);
    const p = try Plan.compile(&g, .{});
    var work: [1]f32 align(64) = undefined;
    var out: [9]f32 = undefined;
    var io = Ports{};
    io.inputs[0] = &.{};
    io.inputs[1] = &.{};
    io.inputs[2] = &.{ 1, -1, 2, -2, 3, -3, 4, -4, 5 };
    io.outputs[5] = &out;
    const r = try Runner.bind(&p, &io, &work);
    r.run();
    try T.expectEqualSlices(f32, &.{ 1, 0, 2, 0, 3, 0, 4, 0, 5 }, &out);
    var h = Graph{};
    const x = try h.input(0, 3);
    const b = try h.input(1, 3);
    const a = try h.emit(.add, x, b);
    const y = try h.emit(.sum, a, 0);
    try h.expose(y);
    const q = try Plan.compile(&h, .{});
    var io2 = Ports{};
    io2.inputs[x] = &.{};
    io2.inputs[b] = &.{ 1, 2, 3 };
    io2.outputs[y] = out[0..1];
    const r2 = try Runner.bind(&q, &io2, &work);
    r2.run();
    try T.expect(out[0] == 0);
}
test "4096 replays on exhausted fixed memory, ping pong and frozen bindings" {
    var g = Graph{};
    const x = try g.input(1, 16);
    var id = x;
    for (0..4) |_| id = try g.emit(.relu, id, 0);
    try g.expose(id);
    const p = try Plan.compile(&g, .{});
    try T.expectEqualSlices(usize, &.{ 0, 16, 0 }, p.placement.offset[0..3]);
    try T.expect(p.placement.peak == 32 and try p.placement.lowerBound() == 32);
    var backing: [128]u8 align(64) = undefined;
    var f = std.heap.FixedBufferAllocator.init(&backing);
    const mem = try f.allocator().alloc(f32, 32);
    try T.expectError(error.OutOfMemory, f.allocator().alloc(u8, 1));
    var src: [16]f32 = undefined;
    var dst: [16]f32 = undefined;
    var io = Ports{};
    io.inputs[x] = &src;
    io.outputs[id] = &dst;
    const runner = try Runner.bind(&p, &io, @alignCast(mem));
    io = .{};
    g = .{};
    for (0..4096) |j| {
        const v = @as(f32, @floatFromInt(j)) - 100;
        @memset(&src, v);
        @memset(mem, std.math.nan(f32));
        runner.run();
        for (dst) |d| try T.expect(d == @max(v, 0));
    }
    try T.expectEqual(@as(usize, 128), f.end_index);
}
test "one plan, isolated runners, unfused tail and pinned intermediate" {
    var g = try makeLinear(1, 1, 8);
    try g.expose(4);
    const p = try Plan.compile(&g, .{});
    try T.expect(p.steps[0].op == .mm_bias and p.steps[1].op == .relu);
    var work: [1]f32 align(64) = undefined;
    var x = [_]f32{2};
    var y = [_]f32{-2};
    var ao: [8]f32 = undefined;
    var bo: [8]f32 = undefined;
    var at: [8]f32 = undefined;
    var bt: [8]f32 = undefined;
    var ports = Ports{};
    ports.inputs[0] = &x;
    ports.inputs[1] = &.{ 1, 1, 1, 1, 1, 1, 1, 1 };
    ports.inputs[2] = &.{ 1, 1, 1, 1, 1, 1, 1, 1 };
    ports.outputs[4] = &at;
    ports.outputs[5] = &ao;
    const a = try Runner.bind(&p, &ports, &work);
    ports.inputs[0] = &y;
    ports.outputs[4] = &bt;
    ports.outputs[5] = &bo;
    const b = try Runner.bind(&p, &ports, &work);
    a.run();
    b.run();
    try T.expect(at[0] == 3 and bt[0] == -1 and ao[0] == 3 and bo[0] == 0);
}
test "randomized branched graphs match unfused scalar replay" {
    var rand = std.Random.DefaultPrng.init(42);
    const rng = rand.random();
    for (0..128) |_| {
        var g = Graph{};
        _ = try g.input(2, 13);
        _ = try g.input(2, 13);
        for (0..15) |_| {
            const last: Id = @intCast(g.n - 1);
            const a: Id = if (rng.boolean()) last else rng.uintLessThan(Id, last + 1);
            const b = rng.uintLessThan(Id, last + 1);
            const op = ([_]Op{ .add, .mul, .relu })[rng.uintLessThan(u8, 3)];
            _ = try g.emit(op, a, b);
        }
        try g.expose(16);
        try g.expose(10);
        const slow = try Plan.compile(&g, .{ .simd = false, .fusion = false });
        const fast = try Plan.compile(&g, .{});
        var x: [26]f32 = undefined;
        var y: [26]f32 = undefined;
        for (&x, &y) |*a, *b| {
            a.* = rng.float(f32) - 0.5;
            b.* = rng.float(f32) - 0.5;
        }
        var ref: [52]f32 = undefined;
        var dst: [52]f32 = undefined;
        var io = Ports{};
        if (slow.live[0]) io.inputs[0] = &x;
        if (slow.live[1]) io.inputs[1] = &y;
        io.outputs[10] = ref[0..26];
        io.outputs[16] = ref[26..];
        var work: [512]f32 align(64) = undefined;
        const r = try Runner.bind(&slow, &io, &work);
        r.run();
        io.outputs[10] = dst[0..26];
        io.outputs[16] = dst[26..];
        const q = try Runner.bind(&fast, &io, &work);
        @memset(&work, std.math.nan(f32));
        q.run();
        try T.expectEqualSlices(f32, &ref, &dst);
    }
}
test "strict separate rounding and ReLU exceptional values" {
    var g = Graph{};
    const x = try g.input(1, 9);
    const y = try g.input(1, 1);
    const z = try g.input(1, 1);
    const a = try g.emit(.mul, x, y);
    const b = try g.emit(.add, a, z);
    const c = try g.emit(.relu, b, 0);
    try g.expose(b);
    try g.expose(c);
    var work: [16]f32 align(64) = undefined;
    const eps = 0x1p-13;
    var io = Ports{};
    io.inputs[x] = &.{ 1 + eps, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 0, 1, 2, 3, 1 + eps };
    io.inputs[y] = &.{1 - eps};
    io.inputs[z] = &.{-1};
    var raw: [9]f32 = undefined;
    var out: [9]f32 = undefined;
    io.outputs[b] = &raw;
    io.outputs[c] = &out;
    for ([_]bool{ true, false }) |on| {
        const p = try Plan.compile(&g, .{ .fusion = on, .simd = on });
        const r = try Runner.bind(&p, &io, &work);
        r.run();
        try T.expect(raw[0] == 0 and raw[8] == 0 and std.math.isNan(raw[1]));
        try T.expect(out[1] == 0 and std.math.isPositiveInf(out[2]) and out[3] == 0);
    }
}

// Optional host-side microbenchmark. Timer and reporting stay outside Runner.run.
