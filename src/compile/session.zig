//! Runs a lowered Program on real tensors. `bind` does all the allocating;
//! `run`, `train` and `input` never touch the heap.
//!
//! Ownership (guide 03, at whole-buffer granularity): the session retains
//! every bound tensor, so no other handle can write to it while the session
//! lives. A trainable tensor must be uniquely owned at `bind`, which means
//! the recording tape has to be gone. Results carry an epoch and expire at
//! the next run.
const std = @import("std");
const core = @import("../core/tensor.zig");
const cpu = @import("../ops/cpu.zig");
const gemm = @import("../ops/gemm.zig");
const optim = @import("../nn/optim.zig");
const autograd = @import("../autograd/tape.zig");
const rules = @import("../autograd/rules.zig");
const program = @import("program.zig");

const A = std.mem.Allocator;
const Tensor = core.Tensor;
const Program = program.Program;
const ValueId = autograd.ValueId;

pub const Error = error{ BadPort, Duplicate, Missing, Shape, NotContiguous, Shared, Aliased, BadTarget, NotReadable, Expired, Modified, NonFinite };

/// Supplies the tensor for one leaf of the recorded tape.
pub const Port = struct { id: ValueId, t: Tensor };

pub const Update = union(enum) {
    sgd: optim.Sgd,
    /// Slot i of the optimizer is target i of the program.
    adam: *optim.Adam,
};

pub const Result = struct {
    session: *const Session,
    epoch: u64,
    /// NaN for a forward-only program.
    loss: f32,

    /// Dense gradient of a target, valid until the next run.
    pub fn grad(r: Result, id: ValueId) Error![]const f32 {
        const s = r.session;
        if (s.epoch != r.epoch) return error.Expired;
        const k = @backingInt(id);
        if (k >= s.p.values.len or !s.p.values[k].target) return error.BadTarget;
        return s.gradOf(k).?;
    }

    /// Dense value of a declared output (or the loss), valid until the next run.
    pub fn value(r: Result, id: ValueId) Error![]const f32 {
        const s = r.session;
        if (s.epoch != r.epoch) return error.Expired;
        const k = @backingInt(id);
        if (k >= s.p.values.len or !s.p.values[k].output or s.p.values[k].kind == .view) return error.NotReadable;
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
    epoch: u64 = 0,
    /// Set after `bind` to run large matmuls on workers. Results do not change.
    team: ?*gemm.Team = null,

    /// `p` must outlive the session.
    pub fn bind(gpa: A, p: *const Program, ports: []const Port) !Session {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const n = p.values.len;
        const given = try a.alloc(?Tensor, n);
        @memset(given, null);
        for (ports) |port| {
            const k = @backingInt(port.id);
            if (k >= n or p.values[k].kind != .leaf) return error.BadPort;
            if (given[k] != null) return error.Duplicate;
            const l = try core.Layout.dense(port.t.dims());
            if (!l.sameShape(p.values[k].l)) return error.Shape;
            if (!try port.t.l.contiguous()) return error.NotContiguous;
            given[k] = port.t;
        }
        for (p.values, given, 0..) |v, g, k| {
            if (v.kind == .leaf and g == null) return error.Missing;
            if (!v.target) continue;
            for (given, 0..) |other, j| if (other) |o| {
                if (j != k and o.st == g.?.st) return error.Aliased;
            };
            if (g.?.st.refs != 1) return error.Shared;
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
        return .{ .arena = arena, .p = p, .work = work, .stores = stores, .pins = pins, .ops = ops };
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
    pub fn input(s: *Session, id: ValueId) ![]f32 {
        const k = @backingInt(id);
        if (k >= s.p.values.len or s.p.values[k].kind != .leaf or s.p.values[k].target) return error.BadPort;
        const pin = &s.pins[k].?;
        if (pin.t.st.version != pin.version) return error.Modified;
        try s.bump(pin.t.st);
        return s.stores[k].data;
    }

    /// The class targets of a cross-entropy node, for the next batch.
    pub fn labels(s: *Session, loss: ValueId) ![]u32 {
        for (s.p.nodes, s.ops) |node, op| {
            if (node.out == @backingInt(loss) and op == .softmax_ce) return op.softmax_ce;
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
        for (s.pins) |pin| if (pin) |x| try x.verify();
        s.epoch = try std.math.add(u64, s.epoch, 1);
        const scratch = std.mem.sliceAsBytes(s.work[s.p.scratch_at..]);
        var fba = std.heap.FixedBufferAllocator.init(scratch);
        for (s.p.code) |instr| {
            fba.reset();
            try s.execute(fba.allocator(), instr);
        }
        var loss = std.math.nan(f32);
        if (s.p.loss) |l| {
            loss = s.stores[s.p.values[l].root].data[@intCast(s.p.values[l].l.origin)];
            if (!std.math.isFinite(loss)) return error.NonFinite;
        }
        return .{ .session = s, .epoch = s.epoch, .loss = loss };
    }

    /// One optimization step. Nothing is written unless the loss and every
    /// gradient are finite.
    pub fn train(s: *Session, update: Update) !Result {
        const r = try s.run();
        for (s.p.targets) |k| {
            for (s.gradOf(k).?) |g| if (!std.math.isFinite(g)) return error.NonFinite;
        }
        switch (update) {
            .sgd => {},
            .adam => |opt| {
                if (opt.m.len < s.p.targets.len) return error.Shape;
                for (s.p.targets, 0..) |k, slot| if (opt.m[slot].len != s.p.values[k].count) return error.Shape;
                opt.begin();
            },
        }
        for (s.p.targets, 0..) |k, slot| {
            try s.bump(s.pins[k].?.t.st);
            const dst = s.stores[k].data;
            const g = s.gradOf(k).?;
            switch (update) {
                .sgd => |o| for (dst, g) |*w, gi| {
                    w.* += -o.lr * gi;
                },
                .adam => |opt| opt.apply(slot, dst, g),
            }
        }
        return r;
    }

    fn execute(s: *Session, scratch: A, instr: program.Instr) !void {
        const cx = rules.Context{ .scratch = scratch, .policy = s.p.policy, .team = s.team };
        switch (instr) {
            .eval => |j| {
                const node = s.p.nodes[j];
                try rules.eval(cx, s.ops[j], s.tensor(node.in[0]), s.tensor(node.in[1]), s.stores[node.out].data);
            },
            .fused => |f| {
                const node = s.p.nodes[f.node];
                const x = s.tensor(node.in[0]);
                const y = s.tensor(node.in[1]);
                const sh = try cpu.matmulShape(x, y);
                const a = try cpu.Dense.of(scratch, x);
                const b = try cpu.Dense.of(scratch, y);
                const bias = try cpu.Dense.of(scratch, s.tensor(f.bias));
                try gemm.mulFused(scratch, s.team, .{ .m = sh.m, .k = sh.k, .n = sh.n }, a.data, b.data, bias.data, f.relu, s.stores[f.out].data);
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
