//! Verbatim source of docs/Zig_Storage_Ownership.md (engineering guide 03),
//! kept in-tree as a tested reference implementation. Unmodified: passes on Zig 0.17.1 as written.
//! The unified engine in src/ borrows from this file; see docs/ROADMAP.md.
const std = @import("std");
const R = 8;
const E = error{ Rank, Overflow, Bounds, Shape };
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
};
const T = std.testing;
fn magnitude(x: isize) usize {
    return @abs(x);
}
fn gcd(x: usize, y: usize) usize {
    var a = x;
    var b = y;
    while (b != 0) {
        const c = a % b;
        a = b;
        b = c;
    }
    return a;
}
const Proof = struct {
    lo: usize,
    hi: usize,
    step: usize,
    // Precondition: checked and nonempty.
    fn of(l: Layout) Proof {
        var lo: isize = l.origin;
        var hi = lo;
        var g: usize = 0;
        for (0..l.rank) |i| {
            if (l.d[i] <= 1) continue;
            const span = @as(isize, @intCast(l.d[i] - 1)) * l.s[i];
            if (span < 0) lo += span else hi += span;
            g = gcd(g, magnitude(l.s[i]));
        }
        return .{ .lo = @intCast(lo), .hi = @intCast(hi), .step = g };
    }
};
pub const Relation = enum { disjoint, same_map, overlap, unknown };
const max_pairs = 4096;
fn same(a: Layout, b: Layout) bool {
    if (a.origin != b.origin or a.rank != b.rank) return false;
    for (0..a.rank) |i| if (a.d[i] != b.d[i] or
        (a.d[i] > 1 and a.s[i] != b.s[i])) return false;
    return true;
}
// Both layouts are relative to the same allocation, in f32 elements.
pub fn classify(a: Layout, b: Layout, cap: usize) !Relation {
    try a.check(cap);
    try b.check(cap);
    const n = try a.count();
    const m = try b.count();
    if (n == 0 or m == 0) return .disjoint;
    if (same(a, b)) return .same_map;
    const x = Proof.of(a);
    const y = Proof.of(b);
    if (x.hi < y.lo or y.hi < x.lo) return .disjoint;
    const d = gcd(x.step, y.step);
    if (d != 0 and x.lo % d != y.lo % d) return .disjoint;
    if (x.lo == y.lo or x.hi == y.hi) return .overlap;
    if (n > max_pairs / m) return .unknown;
    for (0..n) |i| for (0..m) |j| {
        if (a.pos(i) == b.pos(j)) return .overlap;
    };
    return .disjoint;
}
// True is a proof. False may reflect a conservative rejection.
pub fn writable(l: Layout, cap: usize) !bool {
    try l.check(cap);
    const n = try l.count();
    if (n <= 1) return true;
    var order: [R]usize = undefined;
    var len: usize = 0;
    for (0..l.rank) |i| {
        if (l.d[i] <= 1) continue;
        if (l.s[i] == 0) return false;
        var j = len;
        while (j > 0 and magnitude(l.s[order[j - 1]]) > magnitude(l.s[i])) : (j -= 1)
            order[j] = order[j - 1];
        order[j] = i;
        len += 1;
    }
    var width: usize = 0;
    for (order[0..len]) |i| {
        const stride = magnitude(l.s[i]);
        if (stride <= width) {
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
const groups = 32;
const tickets = 64;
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
pub const Plan = struct {
    n: usize = 0,
    req: [groups]Req = @splat(.{ .count = 0, .birth = 0, .end = 0 }),
    offset: [groups]usize = @splat(0),
    peak: usize = 0,
    pub fn build(rs: []const Req) !Plan {
        if (rs.len > groups) return error.TooManyGroups;
        var p = Plan{ .n = rs.len };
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
    pub fn verify(p: *const Plan, rs: []const Req, capacity: usize) !void {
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
    pub fn lowerBound(p: *const Plan) !usize {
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
pub const Handle = struct { domain: u64, slot: u8, generation: u64 };
const Kind = enum { root, view, saved, flight };
const Ticket = struct {
    generation: u64 = 1,
    active: bool = false,
    retired: bool = false,
    group: usize = 0,
    kind: Kind = .root,
    version: u64 = 0,
    layout: Layout = .{},
};
pub const Session = struct {
    domain: u64,
    plan: Plan,
    mem: []align(64) f32,
    now: u32 = 0,
    opened: [groups]bool = @splat(false),
    versions: [groups]u64 = @splat(0),
    table: [tickets]Ticket = @splat(.{}),

    pub fn init(domain: u64, p: *const Plan, rs: []const Req, mem: []align(64) f32) !Session {
        if (domain == 0) return error.BadDomain;
        try p.verify(rs, mem.len);
        return .{ .domain = domain, .plan = p.*, .mem = mem };
    }
    fn resolve(s: *const Session, h: Handle) !*const Ticket {
        if (h.domain != s.domain or h.slot >= tickets) return error.InvalidHandle;
        const t = &s.table[h.slot];
        if (!t.active or t.generation != h.generation) return error.InvalidHandle;
        return t;
    }
    fn issue(s: *Session, id: usize, k: Kind, l: Layout) !Handle {
        for (&s.table, 0..) |*t, i| {
            if (t.active or t.retired) continue;
            t.* = .{ .active = true, .generation = t.generation, .group = id, .kind = k, .layout = l, .version = s.versions[id] };
            return .{ .domain = s.domain, .slot = @intCast(i), .generation = t.generation };
        }
        return error.TableFull;
    }
    fn data(s: *const Session, g: usize) []f32 {
        return s.mem[s.plan.offset[g]..][0..s.plan.req[g].count];
    }
    pub fn open(s: *Session, g: usize) !Handle {
        if (g >= s.plan.n) return error.BadGroup;
        const r = s.plan.req[g];
        if (s.now != r.birth) return error.WrongStep;
        if (s.opened[g]) return error.AlreadyOpened;
        const h = try s.issue(g, .root, try Layout.dense(&.{r.count}));
        s.opened[g] = true;
        @memset(s.data(g), 0);
        return h;
    }
    // A view is created from a full-storage root only.
    pub fn view(s: *Session, h: Handle, l: Layout) !Handle {
        const t = try s.resolve(h);
        if (t.kind != .root) return error.NotRoot;
        try l.check(s.plan.req[t.group].count);
        return s.issue(t.group, .view, l);
    }
    pub fn retain(s: *Session, h: Handle) !Handle {
        const t = try s.resolve(h);
        if (t.kind != .root and t.kind != .view) return error.WrongKind;
        return s.issue(t.group, t.kind, t.layout);
    }
    fn pin(s: *Session, h: Handle, k: Kind) !Handle {
        const t = try s.resolve(h);
        if (t.kind != .root and t.kind != .view) return error.WrongKind;
        return s.issue(t.group, k, t.layout);
    }
    pub fn save(s: *Session, h: Handle) !Handle {
        return s.pin(h, .saved);
    }
    pub fn submitRead(s: *Session, h: Handle) !Handle {
        return s.pin(h, .flight);
    }
    fn close(s: *Session, h: Handle, flight: bool) !void {
        const t = try s.resolve(h);
        if ((t.kind == .flight) != flight) return error.WrongKind;
        const p = &s.table[h.slot];
        p.active = false;
        if (p.generation == std.math.maxInt(u64)) p.retired = true else p.generation += 1;
    }
    pub fn release(s: *Session, h: Handle) !void {
        try s.close(h, false);
    }
    // Called only by the trusted event adapter after actual completion.
    pub fn complete(s: *Session, h: Handle) !void {
        try s.close(h, true);
    }
    pub fn advance(s: *Session, step: u32) !void {
        if (step < s.now) return error.TimeReversal;
        for (&s.table) |*t| if (t.active and s.plan.req[t.group].end <= step) return error.StillLive;
        s.now = step;
    }
    pub fn rewind(s: *Session) !void {
        for (&s.table) |*t| if (t.active) return error.StillLive;
        s.now = 0;
        s.opened = @splat(false);
        s.versions = @splat(0);
    }
    pub fn read(s: *const Session, h: Handle, j: usize) !f32 {
        const t = try s.resolve(h);
        if (t.kind == .flight) return error.WrongKind;
        if (t.kind == .saved and t.version != s.versions[t.group]) return error.Modified;
        if (j >= try t.layout.count()) return error.Bounds;
        return s.data(t.group)[t.layout.pos(j)];
    }
    fn writeCheck(s: *Session, h: Handle) !*const Ticket {
        const t = try s.resolve(h);
        if (t.kind != .root and t.kind != .view) return error.WrongKind;
        const cap = s.plan.req[t.group].count;
        if (!try writable(t.layout, cap)) return error.NonInjective;
        for (&s.table, 0..) |*other, i| {
            if (!other.active or i == h.slot or other.group != t.group) continue;
            if (other.kind == .saved or other.kind == .flight) return error.Pinned;
            if (try classify(t.layout, other.layout, cap) != .disjoint) return error.Aliased;
        }
        return t;
    }
    pub fn write(s: *Session, h: Handle, j: usize, v: f32) !void {
        const t = try s.writeCheck(h);
        if (j >= try t.layout.count()) return error.Bounds;
        s.versions[t.group] = try std.math.add(u64, s.versions[t.group], 1);
        s.data(t.group)[t.layout.pos(j)] = v;
    }
    pub fn scale(s: *Session, h: Handle, alpha: f32) !void {
        const t = try s.writeCheck(h);
        const n = try t.layout.count();
        if (n == 0) return;
        s.versions[t.group] = try std.math.add(u64, s.versions[t.group], 1);
        const d = s.data(t.group);
        for (0..n) |j| d[t.layout.pos(j)] *= alpha;
    }
};
fn line(origin: isize, n: usize, stride: isize) !Layout {
    var l = try Layout.dense(&.{n});
    l.origin = origin;
    l.s[0] = stride;
    return l;
}
fn req(n: usize, b: u32, e: u32) Req {
    return .{ .count = n, .birth = b, .end = e };
}
fn one(mem: []align(64) f32, domain: u64) !Session {
    const rs = [_]Req{req(mem.len, 0, 1)};
    const p = try Plan.build(&rs);
    return Session.init(domain, &p, &rs, mem);
}
test "copy is one ticket, retain is another, stale and foreign handles" {
    var mem: [16]f32 align(64) = undefined;
    var mem2: [16]f32 align(64) = undefined;
    var s = try one(&mem, 1);
    var other = try one(&mem2, 2);
    const a = try s.open(0);
    const copy = a;
    const b = try s.retain(a);
    try T.expectError(error.InvalidHandle, other.read(a, 0));
    try T.expectError(error.Aliased, s.write(a, 0, 3));
    try s.release(a);
    const c = try s.retain(b);
    try T.expect(c.slot == a.slot and c.generation != a.generation);
    try T.expectError(error.InvalidHandle, s.release(copy));
    try s.release(c);
    try s.write(b, 0, 3);
    try T.expectEqual(@as(f32, 3), try s.read(b, 0));
    try s.release(b);
    try s.rewind();
    const d = try s.open(0);
    try T.expectError(error.InvalidHandle, s.read(b, 0));
    try T.expectEqual(@as(f32, 0), try s.read(d, 0));
    try s.release(d);
}
test "retire on generation overflow and reject version wrap" {
    var mem: [1]f32 align(64) = undefined;
    var s = try one(&mem, 3);
    s.table[0].generation = std.math.maxInt(u64);
    const a = try s.open(0);
    s.versions[0] = std.math.maxInt(u64);
    try T.expectError(error.Overflow, s.write(a, 0, 7));
    try T.expectEqual(@as(f32, 0), try s.read(a, 0));
    try s.release(a);
    try s.rewind();
    const b = try s.open(0);
    try T.expect(b.slot == 1 and s.table[0].retired);
    try s.release(b);
}
test "exhaustion never consumes another owner" {
    var mem: [4]f32 align(64) = undefined;
    var s = try one(&mem, 4);
    var hs: [tickets]Handle = undefined;
    hs[0] = try s.open(0);
    for (1..tickets) |i| hs[i] = try s.retain(hs[0]);
    try T.expectError(error.TableFull, s.save(hs[0]));
    for (hs) |h| try s.release(h);
    try s.rewind();
}
test "saved tensor keeps view alive, blocks writing and validates version" {
    var mem: [6]f32 align(64) = undefined;
    var s = try one(&mem, 5);
    const a = try s.open(0);
    try s.write(a, 5, 19);
    const v = try s.view(a, try line(5, 3, -1));
    const saved = try s.save(v);
    try s.release(v);
    try T.expectError(error.Pinned, s.scale(a, 2));
    try s.release(a);
    try T.expectEqual(@as(f32, 19), try s.read(saved, 0));
    try T.expectError(error.StillLive, s.advance(1));
    s.versions[0] += 1; // simulate a foreign write barrier
    try T.expectError(error.Modified, s.read(saved, 0));
    try s.release(saved);
    try s.advance(1);
}
test "late device read delays reuse without advancing time" {
    const rs = [_]Req{ req(16, 0, 2), req(16, 2, 3) };
    const p = try Plan.build(&rs);
    var mem: [16]f32 align(64) = undefined;
    var s = try Session.init(6, &p, &rs, &mem);
    const a = try s.open(0);
    try s.write(a, 0, 88);
    const f = try s.submitRead(a);
    try T.expectError(error.Pinned, s.write(a, 0, 77));
    try s.release(a);
    try s.advance(1);
    try T.expectError(error.WrongKind, s.release(f));
    try T.expectError(error.StillLive, s.advance(2));
    try T.expect(s.now == 1 and mem[0] == 88);
    try T.expectError(error.WrongStep, s.open(1));
    try s.complete(f);
    try T.expectError(error.InvalidHandle, s.complete(f));
    try s.advance(2);
    const b = try s.open(1);
    try T.expectEqual(@as(f32, 0), try s.read(b, 0));
    try s.release(b);
}
test "strided disjoint views can write after full owner release" {
    var mem: [12]f32 align(64) = undefined;
    var s = try one(&mem, 7);
    const root = try s.open(0);
    const even = try s.view(root, try line(0, 6, 2));
    const odd = try s.view(root, try line(11, 6, -2));
    try T.expectError(error.Aliased, s.write(even, 0, 5));
    try s.release(root);
    try s.write(even, 2, 7);
    try s.write(odd, 0, 3);
    try s.scale(odd, 2);
    try T.expect(mem[4] == 7 and mem[11] == 6);
    try s.release(even);
    try s.release(odd);
}
test "same, overlap, bounds, unknown and zero-stride" {
    const a = try line(0, 5, 1);
    try T.expectEqual(Relation.same_map, try classify(a, a, 5));
    try T.expectEqual(Relation.overlap, try classify(a, try line(4, 5, -1), 5));
    try T.expectError(error.Bounds, classify(a, try line(2, 4, -1), 5));
    try T.expectEqual(Relation.unknown, try classify(try line(0, 100, 2), try line(1, 100, 3), 300));
    try T.expectEqual(Relation.disjoint, try classify(try line(1, 100, 2), try line(0, 100, 2), 200));
    var m = try Layout.dense(&.{ 2, 2 });
    m.s[0] = 1;
    try T.expect(!try writable(m, 4));
    var mem: [4]f32 align(64) = undefined;
    var s = try one(&mem, 8);
    const x = try s.open(0);
    const y = try s.view(x, try line(1, 4, 0));
    try s.release(x);
    try T.expectError(error.NonInjective, s.scale(y, 2));
    try s.release(y);
}
test "enumerate all bounded small 1D pairs independently" {
    const Case = struct { l: Layout, bits: u16 };
    var cases: [512]Case = undefined;
    var count: usize = 0;
    for (0..9) |o| for (0..6) |n| for (0..7) |u| {
        const stride = @as(isize, @intCast(u)) - 3;
        const start: isize = @intCast(o);
        var bits: u16 = 0;
        var valid = true;
        for (0..n) |j| {
            const p = start + stride * @as(isize, @intCast(j));
            if (p < 0 or p >= 8) {
                valid = false;
                break;
            }
            bits |= @as(u16, 1) << @intCast(p);
        }
        const l = try line(start, n, stride);
        if (!valid) {
            try T.expectError(error.Bounds, l.check(8));
            continue;
        }
        try T.expectEqual(@popCount(bits) == n, try writable(l, 8));
        cases[count] = .{ .l = l, .bits = bits };
        count += 1;
    };
    for (cases[0..count]) |a| for (cases[0..count]) |b| {
        const rel = try classify(a.l, b.l, 8);
        try T.expect(rel != .unknown);
        try T.expectEqual(a.bits & b.bits == 0, rel == .disjoint);
    };
}
test "planning with saved uses, partial capacity and corrupted offsets" {
    var rs = [_]Req{ req(16, 0, 2), req(32, 1, 4), req(16, 2, 4) };
    const base = try Plan.build(&rs);
    try T.expect(base.peak == 48 and base.offset[2] == 0);
    try rs[0].through(3);
    try T.expectError(error.PlanMismatch, base.verify(&rs, 64));
    var p = try Plan.build(&rs);
    try T.expect(p.peak == 64 and try p.lowerBound() == 64);
    try T.expectError(error.WorkspaceTooSmall, p.verify(&rs, 63));
    p.offset[2] = 1;
    try T.expectError(error.Alignment, p.verify(&rs, 64));
    p.offset[2] = 0;
    try T.expectError(error.Collision, p.verify(&rs, 64));
    try T.expectError(error.Overflow, rs[0].through(std.math.maxInt(u32)));
}
test "empty groups, gaps, unsorted inputs, step boundaries" {
    const rs = [_]Req{ req(3, 1, 2), req(1, 0, 2), req(0, 0, 1), req(8, 2, 3) };
    const p = try Plan.build(&rs);
    try T.expectEqualSlices(usize, &.{ 16, 0, 0, 0 }, p.offset[0..4]);
    try T.expect(p.peak == 19 and try p.lowerBound() == 8);
    var mem: [19]f32 align(64) = undefined;
    var s = try Session.init(9, &p, &rs, &mem);
    const h = try s.open(2);
    try T.expectError(error.Bounds, s.read(h, 0));
    try T.expectError(error.AlreadyOpened, s.open(2));
    try s.release(h);
    try s.advance(1);
    try T.expectError(error.TimeReversal, s.advance(0));
    try T.expectError(error.BadInterval, Plan.build(&.{req(1, 2, 2)}));
}
test "generated plans versus independent time by address occupancy" {
    var rng = std.Random.DefaultPrng.init(2026);
    const random = rng.random();
    for (0..256) |_| {
        var rs: [12]Req = undefined;
        for (&rs) |*r| {
            const b = random.uintLessThan(u32, 8);
            r.* = req(random.uintLessThan(usize, 33), b, b + 1 + random.uintLessThan(u32, 5));
        }
        const p = try Plan.build(&rs);
        const q = try Plan.build(&rs);
        try T.expectEqualDeep(p, q);
        try T.expect(p.peak <= 576 and p.peak >= try p.lowerBound());
        for (0..13) |step| {
            var busy: [576]bool = @splat(false);
            for (rs, 0..) |r, i| {
                if (step < r.birth or step >= r.end) continue;
                for (p.offset[i]..p.offset[i] + r.count) |j| {
                    try T.expect(!busy[j]);
                    busy[j] = true;
                }
            }
        }
    }
}

// A single serial producer per group. A save or export includes its final
// consumer as a use. Views are normalized to root group IDs before entry.
const LifeEvent = union(enum) {
    define: struct { group: usize, count: usize },
    use: usize,
};
pub const Event = struct { step: u32, what: LifeEvent };
pub fn derive(events: []const Event, out: []Req) !void {
    if (out.len > groups) return error.TooManyGroups;
    var work: [groups]Req = undefined;
    var seen: [groups]bool = @splat(false);
    var last: u32 = 0;
    for (events) |e| {
        if (e.step < last) return error.TimeReversal;
        last = e.step;
        switch (e.what) {
            .define => |v| {
                if (v.group >= out.len) return error.BadGroup;
                if (seen[v.group]) return error.Duplicate;
                const r = req(v.count, e.step, try std.math.add(u32, e.step, 1));
                try r.valid();
                work[v.group] = r;
                seen[v.group] = true;
            },
            .use => |g| {
                if (g >= out.len) return error.BadGroup;
                if (!seen[g]) return error.BeforeBirth;
                try work[g].through(e.step);
            },
        }
    }
    for (seen[0..out.len]) |ok| if (!ok) return error.Missing;
    @memcpy(out, work[0..out.len]);
}
fn def(t: u32, i: usize, n: usize) Event {
    return .{ .step = t, .what = .{ .define = .{ .group = i, .count = n } } };
}
fn useAt(t: u32, i: usize) Event {
    return .{ .step = t, .what = .{ .use = i } };
}
test "reject invalid schedules before publication" {
    var rs = [_]Req{req(7, 1, 2)};
    try T.expectError(error.BeforeBirth, derive(&.{useAt(0, 0)}, &rs));
    try T.expectError(error.Duplicate, derive(&.{ def(0, 0, 3), def(1, 0, 4) }, &rs));
    try T.expectError(error.Missing, derive(&.{}, &rs));
    try T.expectError(error.TimeReversal, derive(&.{ def(2, 0, 1), useAt(1, 0) }, &rs));
    try T.expect(rs[0].count == 7);
}
test "autograd trace, 256 deterministic forward and backward replays" {
    const events = [_]Event{
        def(0, 0, 6), def(0, 1, 3),
        useAt(1, 0),  useAt(1, 1),
        def(1, 2, 6), useAt(2, 2),
        useAt(2, 2),  def(2, 3, 6),
        useAt(3, 3),  useAt(4, 0),
        useAt(4, 1),  def(4, 4, 6),
        def(4, 5, 3), useAt(5, 4),
        useAt(5, 5),
    };
    var rs: [6]Req = undefined;
    try derive(&events, &rs);
    const p = try Plan.build(&rs);
    try T.expectEqualSlices(usize, &.{ 0, 16, 32, 48, 32, 48 }, p.offset[0..6]);
    try T.expect(p.peak == 54 and try p.lowerBound() == 21);
    var mem: [54]f32 align(64) = undefined;
    var s = try Session.init(10, &p, &rs, &mem);
    var reversed = try Layout.dense(&.{ 2, 3 });
    reversed.origin = 2;
    reversed.s[1] = -1;
    for (0..256) |_| {
        const x = try s.open(0);
        const b = try s.open(1);
        for (0..6) |i| try s.write(x, i, @floatFromInt(i + 1));
        for (0..3) |i| try s.write(b, i, @floatFromInt(10 * (i + 1)));
        const v = try s.view(x, reversed);
        try s.release(x);
        try s.advance(1);
        const product = try s.open(2);
        for (0..6) |i| try s.write(product, i, (try s.read(v, i)) * (try s.read(b, i % 3)));
        const sv = try s.save(v);
        const sb = try s.save(b);
        try s.release(v);
        try s.release(b);
        try s.advance(2);
        const q = try s.open(3);
        for (0..6) |i| try s.write(q, i, 2 * try s.read(product, i));
        try s.release(product);
        try s.advance(3);
        var loss: f32 = 0;
        for (0..6) |i| loss += try s.read(q, i);
        try T.expectEqual(@as(f32, 760), loss);
        try s.release(q);
        try s.advance(4);
        const dx = try s.open(4);
        const db = try s.open(5);
        for (0..6) |i| {
            const c = i % 3;
            try s.write(dx, reversed.pos(i), 2 * try s.read(sb, c));
            try s.write(db, c, try s.read(db, c) + 2 * try s.read(sv, i));
        }
        try s.release(sv);
        try s.release(sb);
        try s.advance(5);
        for ([_]f32{ 60, 40, 20, 60, 40, 20 }, 0..) |a, i| try T.expectEqual(a, try s.read(dx, i));
        for ([_]f32{ 18, 14, 10 }, 0..) |a, i| try T.expectEqual(a, try s.read(db, i));
        try s.release(dx);
        try s.release(db);
        try s.rewind();
    }
}
test "bounded two-dimensional injectivity and large uncertainty" {
    for (0..7) |i| for (0..7) |j| {
        var l = try Layout.dense(&.{ 3, 3 });
        l.s[0] = @as(isize, @intCast(i)) - 3;
        l.s[1] = @as(isize, @intCast(j)) - 3;
        l.origin = 12;
        var mask: u32 = 0;
        for (0..3) |r| for (0..3) |c| {
            const pos = 12 + @as(isize, @intCast(r)) * l.s[0] + @as(isize, @intCast(c)) * l.s[1];
            mask |= @as(u32, 1) << @intCast(pos);
        };
        try T.expectEqual(@popCount(mask) == 9, try writable(l, 25));
    };
    var mem: [300]f32 align(64) = undefined;
    var s = try one(&mem, 11);
    const h = try s.open(0);
    const a = try s.view(h, try line(0, 100, 2));
    const b = try s.view(h, try line(1, 100, 3));
    try s.release(h);
    try T.expectError(error.Aliased, s.scale(a, 2));
    try s.release(a);
    try s.release(b);
}
