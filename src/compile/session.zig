//! Runs a lowered Program on real tensors. `bind` does all the allocating;
//! `run`, `train` and `input` never touch the heap.
//!
//! Ownership (guide 03): the session retains every bound tensor, so no
//! other handle can write to it while the session lives. Every handle on a
//! trainable storage must be one of the ports, which means the recording
//! tape has to be gone, and the ports on it must be provably disjoint, e.g.
//! separate slices of one flat parameter buffer. Results carry an epoch and
//! expire at the next run.
const std = @import("std");
const core = @import("../core/tensor.zig");
const cpu = @import("../ops/cpu.zig");
const gemm = @import("../ops/gemm.zig");
const spatial = @import("../ops/spatial.zig");
const optim = @import("../nn/optim.zig");
const autograd = @import("../autograd/tape.zig");
const training = @import("../train/optimizer.zig");
const rules = @import("../autograd/rules.zig");
const program = @import("program.zig");

const A = std.mem.Allocator;
const Tensor = core.Tensor;
const Program = program.Program;
const ValueId = autograd.ValueId;

pub const Error = error{ BadPort, Duplicate, Missing, Shape, NotContiguous, Shared, Aliased, BadTarget, NotReadable, Expired, Modified, NonFinite, NothingAccumulated };

/// Supplies the tensor for one leaf of the recorded tape.
pub const Port = struct { id: ValueId, t: Tensor };

pub const Update = union(enum) {
    sgd: optim.Sgd,
    /// Slot i of the optimizer is target i of the program.
    adam: *optim.Adam,
};

/// The packed form of a matmul's right operand, kept between runs.
const Cache = struct {
    buf: []f32,
    packed_form: ?gemm.Packed = null,
};

pub const Result = struct {
    session: *const Session,
    epoch: u64,
    /// NaN for a forward-only program.
    loss: f32,
    /// False after `forward`, which computes no gradients.
    graded: bool,

    /// Dense gradient of a target, valid until the next run.
    pub fn grad(r: Result, id: ValueId) (Error || error{InvalidId})![]const f32 {
        const s = r.session;
        if (s.epoch != r.epoch) return error.Expired;
        const k = try s.p.index(id);
        if (!s.p.values[k].target) return error.BadTarget;
        if (!r.graded) return error.NotReadable;
        return s.gradOf(k).?;
    }

    /// Dense value of a declared output (or the loss), valid until the next run.
    pub fn value(r: Result, id: ValueId) (Error || error{InvalidId})![]const f32 {
        const s = r.session;
        if (s.epoch != r.epoch) return error.Expired;
        const k = try s.p.index(id);
        if (!s.p.values[k].output or s.p.values[k].kind == .view) return error.NotReadable;
        return s.stores[k].data;
    }
};

pub const Session = struct {
    arena: std.heap.ArenaAllocator,
    p: *const Program,
    work: []align(program.alignment) f32,
    /// One borrowed storage header per value, so kernels can read tensors.
    stores: []core.Storage,
    pins: []?core.Saved,
    ops: []rules.Op,
    /// Per node: set for a packed matmul whose right operand is a port or a
    /// constant, so its bytes change only through this session.
    caches: []?Cache,
    /// Times a cached operand was packed: once, then once per change.
    packs: u64 = 0,
    /// One running sum per target, for micro-batch accumulation.
    sums: [][]f32,
    /// Passes accumulated since the last `apply` or `zeroGrad`.
    accumulated: usize = 0,
    /// One slice per optimizer group, filled for each call that needs them.
    slots: [][]f32,
    epoch: u64 = 0,
    /// Set after `bind` to run large matmuls on workers. Results do not change.
    team: ?*gemm.Team = null,
    /// Debugging aid: fill each buffer with NaN as soon as its derived
    /// lifetime ends, so a read past it cannot pass unnoticed.
    poison_dead: bool = false,

    /// `p` must outlive the session.
    pub fn bind(gpa: A, p: *const Program, ports: []const Port) !Session {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const n = p.values.len;
        const given = try a.alloc(?Tensor, n);
        @memset(given, null);
        for (ports) |port| {
            const k = try p.index(port.id);
            if (p.values[k].kind != .leaf) return error.BadPort;
            if (given[k] != null) return error.Duplicate;
            const l = try core.Layout.dense(port.t.dims());
            if (!l.sameShape(p.values[k].l)) return error.Shape;
            if (!try port.t.l.contiguous()) return error.NotContiguous;
            given[k] = port.t;
        }
        for (p.values, given, 0..) |v, g, k| {
            if (v.kind == .leaf and g == null) return error.Missing;
            if (!v.target) continue;
            var handles: usize = 0;
            for (given, 0..) |other, j| if (other) |o| {
                if (o.st != g.?.st) continue;
                handles += 1;
                if (j != k and try g.?.relation(o) != .disjoint) return error.Aliased;
            };
            // A handle outside the ports could still read or write.
            if (g.?.st.refs != handles) return error.Shared;
        }

        const work = try a.alignedAlloc(f32, .fromByteUnits(program.alignment), p.workspace_len);
        @memset(work, 0);
        const stores = try a.alloc(core.Storage, n);
        const pins = try a.alloc(?core.Saved, n);
        @memset(pins, null);
        const ops = try a.alloc(rules.Op, p.nodes.len);
        for (ops, p.nodes) |*op, node| {
            op.* = node.op;
            if (node.op == .softmax_ce) op.* = .{ .softmax_ce = try a.dupe(u32, node.op.softmax_ce) };
        }
        errdefer for (pins) |*pin| if (pin.*) |*s| s.deinit();
        for (p.values, stores, 0..) |v, *st, k| {
            var data: []f32 = &.{};
            switch (v.kind) {
                .leaf => {
                    pins[k] = try core.Saved.save(given[k].?);
                    data = (try given[k].?.span()).?;
                },
                .constant => data = try a.dupe(f32, v.data),
                .computed => if (v.primal_at) |at| {
                    data = work[at..][0..v.count];
                },
                .dead, .view, .elided => {},
            }
            st.* = .{ .allocator = a, .data = data };
        }
        const caches = try a.alloc(?Cache, p.nodes.len);
        @memset(caches, null);
        if (p.policy == .fma_allowed) for (p.code) |instr| {
            const j = switch (instr) {
                .eval => |j| j,
                .fused => |f| f.node,
                else => continue,
            };
            if (p.nodes[j].op != .matmul) continue;
            const y = p.values[p.nodes[j].in[1]];
            const kind = p.values[y.root].kind;
            if (kind != .leaf and kind != .constant) continue;
            caches[j] = .{ .buf = try a.alloc(f32, try gemm.packedLen(y.l.d[0], y.l.d[1])) };
        };
        const sums = try a.alloc([]f32, p.targets.len);
        for (sums, p.targets) |*sum, k| {
            sum.* = try a.alloc(f32, p.values[k].count);
            @memset(sum.*, 0);
        }
        const slots = try a.alloc([]f32, p.targets.len);
        return .{ .arena = arena, .p = p, .work = work, .stores = stores, .pins = pins, .ops = ops, .caches = caches, .sums = sums, .slots = slots };
    }

    /// Releases the bound tensors: parameters are uniquely owned again.
    pub fn deinit(s: *Session) void {
        for (s.pins) |*pin| if (pin.*) |*x| x.deinit();
        s.arena.deinit();
        s.* = undefined;
    }

    fn tensor(s: *const Session, k: u32) Tensor {
        const v = s.p.values[k];
        return .{ .st = &s.stores[v.root], .l = v.l };
    }

    fn gradOf(s: *const Session, k: u32) ?[]f32 {
        const v = s.p.values[k];
        return if (v.grad_at) |at| s.work[at..][0..v.count] else null;
    }

    /// Write access to a non-trainable leaf, e.g. to load the next batch.
    /// Write before the next run and call again for every later write: the
    /// call is what tells the session to repack a cached operand.
    pub fn input(s: *Session, id: ValueId) ![]f32 {
        const k = try s.p.index(id);
        if (s.p.values[k].kind != .leaf or s.p.values[k].target) return error.BadPort;
        const pin = &s.pins[k].?;
        if (pin.t.st.version != pin.version) return error.Modified;
        try s.bump(pin.t.st);
        return s.stores[k].data;
    }

    /// The class targets of a cross-entropy node, for the next batch.
    pub fn labels(s: *Session, loss: ValueId) ![]u32 {
        const k = try s.p.index(loss);
        for (s.p.nodes, s.ops) |node, op| {
            if (node.out == k and op == .softmax_ce) return op.softmax_ce;
        }
        return error.BadPort;
    }

    /// Versioned write to a bound storage; every pin on it stays current.
    fn bump(s: *Session, st: *core.Storage) !void {
        try st.bump();
        for (s.pins) |*pin| if (pin.*) |*x| {
            if (x.t.st == st) x.version = st.version;
        };
    }

    /// Forward, then backward if the program has targets.
    pub fn run(s: *Session) !Result {
        return s.pass(true);
    }

    /// The forward instructions only: the loss and outputs, no gradients.
    /// For validation and inference on a program built for training.
    pub fn forward(s: *Session) !Result {
        return s.pass(false);
    }

    fn pass(s: *Session, backward: bool) !Result {
        for (s.pins) |pin| if (pin) |x| try x.verify();
        s.epoch = try std.math.add(u64, s.epoch, 1);
        const scratch = std.mem.sliceAsBytes(s.work[s.p.scratch_at..]);
        var fba = std.heap.FixedBufferAllocator.init(scratch);
        const end = if (backward) s.p.code.len else s.p.forward;
        for (s.p.code[0..end], 1..) |instr, at| {
            fba.reset();
            try s.execute(fba.allocator(), instr);
            if (s.poison_dead) s.poison(at);
        }
        var loss = std.math.nan(f32);
        if (s.p.loss) |l| {
            loss = s.stores[s.p.values[l].root].data[@intCast(s.p.values[l].l.origin)];
            if (!std.math.isFinite(loss)) return error.NonFinite;
        }
        const graded = backward and s.p.forward != s.p.code.len;
        return .{ .session = s, .epoch = s.epoch, .loss = loss, .graded = graded };
    }

    /// One optimization step from a single pass. Nothing is written unless
    /// the loss and every gradient are finite. Ignores anything accumulated.
    pub fn train(s: *Session, update: Update) !Result {
        const r = try s.run();
        try s.finiteGrads();
        try s.check(update);
        try s.commit(update, .latest);
        return r;
    }

    /// Runs one micro-batch and adds its gradients to the running sums.
    /// A pass that fails leaves the sums as they were.
    pub fn accumulate(s: *Session) !Result {
        const r = try s.run();
        try s.finiteGrads();
        for (s.sums, s.p.targets) |sum, k| {
            for (sum, s.gradOf(k).?) |*d, g| d.* += g;
        }
        s.accumulated += 1;
        return r;
    }

    /// The accumulated sum for a target.
    pub fn summed(s: *const Session, id: ValueId) ![]const f32 {
        const k = try s.p.index(id);
        for (s.p.targets, s.sums) |t, sum| if (t == k) return sum;
        return error.BadTarget;
    }

    pub fn zeroGrad(s: *Session) void {
        for (s.sums) |sum| @memset(sum, 0);
        s.accumulated = 0;
    }

    /// Steps on the accumulated sum, then clears it. The sum is not divided
    /// by the number of passes: scale the rate for a mean over micro-batches.
    pub fn apply(s: *Session, update: Update) !void {
        if (s.accumulated == 0) return error.NothingAccumulated;
        for (s.sums) |sum| {
            for (sum) |g| if (!std.math.isFinite(g)) return error.NonFinite;
        }
        try s.check(update);
        try s.commit(update, .summed);
        s.zeroGrad();
    }

    /// The bound parameters named by `ids`, one per optimizer group.
    fn parameters(s: *Session, ids: []const ValueId) ![][]f32 {
        if (ids.len > s.slots.len) return error.Shape;
        for (ids, 0..) |id, j| {
            const k = try s.p.index(id);
            if (!s.p.values[k].target) return error.BadTarget;
            for (ids[0..j]) |prev| if (std.meta.eql(prev, id)) return error.Duplicate;
            const pin = &s.pins[k].?;
            if (pin.t.st.version != pin.version) return error.Modified;
            s.slots[j] = s.stores[k].data;
        }
        return s.slots[0..ids.len];
    }

    /// Marks every listed parameter as written, so packed copies are redone.
    fn touch(s: *Session, ids: []const ValueId) !void {
        for (ids) |id| try s.bump(s.pins[try s.p.index(id)].?.t.st);
    }

    /// One optimizer update of the parameters `ids`, in group order, from
    /// whatever `opt.add` has accumulated. All or nothing.
    pub fn step(s: *Session, opt: *training.Optimizer, ids: []const ValueId) !training.Report {
        const params = try s.parameters(ids);
        try s.touch(ids);
        return opt.step(params);
    }

    /// Checkpoints the optimizer together with the parameters it trains.
    pub fn save(s: *Session, opt: *training.Optimizer, ids: []const ValueId, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
        try opt.save(io, dir, path, try s.parameters(ids));
    }

    /// Restores a checkpoint into the optimizer and the bound parameters.
    /// A file that is rejected changes neither.
    pub fn load(s: *Session, opt: *training.Optimizer, ids: []const ValueId, io: std.Io, dir: std.Io.Dir, path: []const u8) !void {
        const params = try s.parameters(ids);
        try s.touch(ids);
        try opt.load(io, dir, path, params);
    }

    fn finiteGrads(s: *const Session) Error!void {
        for (s.p.targets) |k| {
            for (s.gradOf(k).?) |g| if (!std.math.isFinite(g)) return error.NonFinite;
        }
    }

    fn check(s: *const Session, update: Update) Error!void {
        switch (update) {
            .sgd => {},
            .adam => |opt| {
                if (opt.m.len < s.p.targets.len) return error.Shape;
                for (s.p.targets, 0..) |k, slot| if (opt.m[slot].len != s.p.values[k].count) return error.Shape;
            },
        }
    }

    fn commit(s: *Session, update: Update, from: enum { latest, summed }) !void {
        if (update == .adam) update.adam.begin();
        for (s.p.targets, s.sums, 0..) |k, sum, slot| {
            try s.bump(s.pins[k].?.t.st);
            const dst = s.stores[k].data;
            const g: []const f32 = if (from == .latest) s.gradOf(k).? else sum;
            switch (update) {
                .sgd => |o| for (dst, g) |*w, gi| {
                    w.* += -o.lr * gi;
                },
                .adam => |opt| opt.apply(slot, dst, g),
            }
        }
    }

    /// The packed matmul of node `j`, repacking its right operand only if
    /// the storage behind it has a new version.
    fn cachedMatmul(s: *Session, scratch: A, j: u32, bias: ?u32, relu: bool, out: u32) !void {
        const node = s.p.nodes[j];
        const x = s.tensor(node.in[0]);
        const y = s.tensor(node.in[1]);
        const sh = try cpu.matmulShape(x, y);
        // Constants never change and have no pin.
        const revision: u64 = if (s.pins[s.p.values[node.in[1]].root]) |pin| pin.t.st.version else 0;
        const cache = &s.caches[j].?;
        if (cache.packed_form == null or cache.packed_form.?.revision != revision) {
            const b = try cpu.Dense.of(scratch, y);
            defer b.deinit(scratch);
            cache.packed_form = try gemm.pack(cache.buf, b.data, sh.k, sh.n, revision);
            s.packs += 1;
        }
        const a = try cpu.Dense.of(scratch, x);
        const row: ?[]const f32 = if (bias) |k| (try cpu.Dense.of(scratch, s.tensor(k))).data else null;
        try gemm.mulPacked(s.team, .{ .m = sh.m, .k = sh.k, .n = sh.n }, a.data, cache.packed_form.?, revision, row, relu, s.stores[out].data);
    }

    /// The byte-per-element winner buffer of the fused convolution `node`.
    fn winners(s: *Session, node: u32) ![]u8 {
        const c = try spatial.Conv.init(s.p.values[s.p.nodes[node].in[0]].l, s.p.values[s.p.nodes[node].in[1]].l, s.p.nodes[node].op.conv2d);
        const bytes = std.mem.sliceAsBytes(s.work[s.p.winners_at[node].?..]);
        return bytes[0..spatial.ConvPool.init(c).?.outputs()];
    }

    fn poison(s: *Session, at: usize) void {
        for (s.p.lifetimes) |l| {
            if (l.end != at) continue;
            if (l.winners) {
                // As bytes, an impossible winner: a stale read finds no tap.
                @memset(s.winners(l.value) catch unreachable, 0xff);
                continue;
            }
            const v = s.p.values[l.value];
            const base = if (l.grad) v.grad_at.? else v.primal_at.?;
            @memset(s.work[base..][0..v.count], std.math.nan(f32));
        }
    }

    fn execute(s: *Session, scratch: A, instr: program.Instr) !void {
        const cx = rules.Context{ .scratch = scratch, .policy = s.p.policy, .team = s.team };
        switch (instr) {
            .eval => |j| {
                const node = s.p.nodes[j];
                if (s.caches[j] != null) return s.cachedMatmul(scratch, j, null, false, node.out);
                try rules.eval(cx, s.ops[j], s.tensor(node.in[0]), s.tensor(node.in[1]), s.stores[node.out].data);
            },
            .fused => |f| {
                const node = s.p.nodes[f.node];
                if (s.p.policy == .strict) {
                    const bias = try cpu.Dense.of(scratch, s.tensor(f.bias));
                    return cpu.matmulEpilogue(s.tensor(node.in[0]), s.tensor(node.in[1]), bias.data, f.relu, s.stores[f.out].data);
                }
                if (s.caches[f.node] != null) return s.cachedMatmul(scratch, f.node, f.bias, f.relu, f.out);
                const x = s.tensor(node.in[0]);
                const y = s.tensor(node.in[1]);
                const sh = try cpu.matmulShape(x, y);
                const a = try cpu.Dense.of(scratch, x);
                const b = try cpu.Dense.of(scratch, y);
                const bias = try cpu.Dense.of(scratch, s.tensor(f.bias));
                try gemm.mulFused(scratch, s.team, .{ .m = sh.m, .k = sh.k, .n = sh.n }, a.data, b.data, bias.data, f.relu, s.stores[f.out].data);
            },
            .mul_add => |f| {
                const node = s.p.nodes[f.node];
                try cpu.mulAdd(s.tensor(node.in[0]), s.tensor(node.in[1]), s.tensor(f.addend), s.stores[f.out].data);
            },
            .conv_pool => |op| {
                const node = s.p.nodes[op.node];
                const kernel = try s.p.convPool(op);
                const x = try cpu.Dense.of(scratch, s.tensor(node.in[0]));
                const w = try cpu.Dense.of(scratch, s.tensor(node.in[1]));
                const bias = try cpu.Dense.of(scratch, s.tensor(op.bias));
                const tile = try scratch.alloc(f32, kernel.tileLen());
                const ids = if (s.p.winners_at[op.node] != null) try s.winners(op.node) else null;
                const out = s.stores[op.out].data;
                if (s.p.policy == .strict) {
                    kernel.forward(false, x.data, w.data, bias.data, out, ids, tile);
                } else kernel.forward(true, x.data, w.data, bias.data, out, ids, tile);
            },
            .conv_pool_pull => |op| {
                const node = s.p.nodes[op.node];
                const kernel = try s.p.convPool(op);
                const x = try cpu.Dense.of(scratch, s.tensor(node.in[0]));
                const tile = try scratch.alloc(f32, kernel.tileLen());
                const grad = try scratch.alloc(f32, kernel.gradLen());
                const ids = try s.winners(op.node);
                const out = s.stores[op.out].data;
                const dp = s.gradOf(op.out).?;
                const dw = s.gradOf(node.in[1]);
                const db = s.gradOf(op.bias);
                if (s.p.policy == .strict) {
                    kernel.backward(false, x.data, out, ids, dp, dw, db, tile, grad);
                } else kernel.backward(true, x.data, out, ids, dp, dw, db, tile, grad);
            },
            .zero => |k| @memset(s.gradOf(k).?, 0),
            .seed => |k| s.gradOf(k).?[0] = 1,
            .pull => |j| {
                const node = s.p.nodes[j];
                const dy = if (s.ops[j].isBinary()) s.gradOf(node.in[1]) else null;
                try rules.pull(cx, s.ops[j], s.tensor(node.in[0]), s.tensor(node.in[1]), s.tensor(node.out), s.gradOf(node.out).?, s.gradOf(node.in[0]), dy);
            },
        }
    }
};

test {
    _ = @import("tests.zig");
}
