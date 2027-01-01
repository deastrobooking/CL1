//! Train only on generated abstract note events. No DAW dependency.
const std = @import("std");
const music = @import("cl1").music;
const net = music.net;
const m = music.phrase;
const rows = 768;
const steps = 900;
fn graph(n: usize, g: *net.Graph) anyerror!?net.ValueId {
    const x = try g.input(&.{ n, 8 });
    const h = try g.tape.tanh(try g.dense(x, 8, m.hidden, .{ .he = 8 }));
    const y = try g.dense(h, m.hidden, 6, .{ .small = m.hidden });
    try g.output(y);
    if (n == 1) return null;
    const e = try g.tape.sub(y, try g.input(&.{ n, 6 }));
    return try g.tape.mean(try g.tape.mul(e, e));
}

fn fixture(seed: usize) !m.Input {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    var notes: [16]m.Note = undefined;
    const count = r.intRangeAtMost(usize, 2, 16);
    const offset = r.uintLessThan(u32, 8);
    for (notes[0..count], 0..) |*note, i| {
        const start = offset + @as(u32, @intCast(i * 56 / count));
        note.* = .{ .start = start, .length = r.intRangeAtMost(u32, 1, 12), .pitch = r.intRangeAtMost(u7, 48, 72), .velocity = r.intRangeAtMost(u7, 24, 127) };
    }
    return m.features(notes[0..count], 64);
}

fn teacher(x: m.Input) m.Output {
    const rise = x[4] * 0.62 + x[5] * 0.8;
    const tail = x[3] - x[2];
    return .{ 0.14 + rise, -rise, 0.75 * tail + 0.45 * x[7] - 0.06, std.math.clamp(1.3 * @abs(rise) + 0.7 * x[3] - 0.86, -1, 1), x[2] + x[3] - x[0] - x[1] + 0.16 * x[7], 0.94 - x[6] - 0.25 * tail };
}

fn curve(r: music.gesture.Request) music.gesture.Curve {
    return music.gesture.propose(64, 1, 0.5, r) catch unreachable;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.OutputRequired;
    const a = init.gpa;
    var w = net.Weights.init(a, 92);
    defer w.deinit();
    {
        var run = try net.Runner.init(a, &w, null, @as(usize, rows), graph);
        defer run.deinit();
        var opt = try run.optimizer(&w, 0.012, steps);
        defer opt.deinit();
        const x = try run.input(0);
        const y = try run.input(1);
        for (0..rows) |i| {
            const v = try fixture(i);
            @memcpy(x[8 * i ..][0..8], &v);
            const t = teacher(v);
            @memcpy(y[6 * i ..][0..6], &t);
        }
        for (0..steps) |_| _ = try run.step(&opt, rows);
    }
    var weights: m.Weights = undefined;
    var k: usize = 0;
    for (w.tensors.items) |t| for (t.st.data) |v| {
        weights[k] = @floatCast(v);
        k += 1;
    };
    if (k != weights.len) return error.BadExport;
    var run = try net.Runner.init(a, &w, null, @as(usize, 1), graph);
    defer run.deinit();
    // Fit a constant baseline on the training split without seeing evaluation labels.
    var counts: [36]usize = @splat(0);
    var mode = music.gesture.Request{};
    var best: usize = 0;
    for (0..rows) |i| {
        var r = (try m.rank(teacher(try fixture(i)), 64, 1, 0.5)).choices[0];
        r.depth = @min(r.depth, 50);
        const key = @as(usize, @backingInt(r.shape)) * 12 + (r.depth / 25 - 1) * 4 + @as(usize, @intFromBool(r.late)) * 2 + @intFromBool(r.return_early);
        counts[key] += 1;
        if (counts[key] > best) {
            mode = r;
            best = counts[key];
        }
    }
    var audible: [4]usize = @splat(0);
    var wins: [4]usize = @splat(0);
    for (0..256) |i| {
        const x = try fixture(10000 + i);
        const input = try run.input(0);
        for (x, input) |v, *p| p.* = v;
        const graph_y = try (try run.session.forward()).value(run.outputs[0]);
        const y = m.predict(&weights, x);
        for (y, graph_y) |v, t| if (!(@abs(v - t) < 0.00001)) return error.Mismatch;
        const target = (try m.rank(teacher(x), 64, 1, 0.5)).choices[0];
        const picks = try m.rank(y, 64, 1, 0.5);
        const fixed = music.gesture.Request{};
        const wanted = curve(target);
        audible[0] += @intFromBool(std.meta.eql(curve(fixed), wanted));
        audible[1] += @intFromBool(std.meta.eql(curve(mode), wanted));
        audible[2] += @intFromBool(std.meta.eql(curve(picks.choices[0]), wanted));
        for (picks.choices[0..picks.count]) |r| audible[3] += @intFromBool(std.meta.eql(curve(r), wanted));
        wins[0] += @intFromBool(std.meta.eql(fixed, target));
        wins[1] += @intFromBool(std.meta.eql(picks.choices[0], target));
        for (picks.choices[0..picks.count]) |r| wins[2] += @intFromBool(std.meta.eql(r, target));
        wins[3] += @intFromBool(picks.choices[0].shape == target.shape);
    }
    std.debug.print("256 synthetic probes. Fixed exact {d}, A2 exact {d}, top three {d}, shape {d}\n", .{ wins[0], wins[1], wins[2], wins[3] });
    std.debug.print("Exact five-point curve matches. Fixed {d}, training mode {d}, A2 {d}, top three {d}\n", .{ audible[0], audible[1], audible[2], audible[3] });
    if (audible[2] <= audible[1]) return error.Regression;
    if (wins[1] <= wins[0] or wins[3] < 200) return error.Regression;
    var out = std.Io.Writer.Allocating.init(a);
    defer out.deinit();
    try out.writer.print("// Generated by docs/symbiosis/A2.zig\npub const values = [{d}]f32{{\n", .{k});
    for (weights) |v| try out.writer.print("    {e},\n", .{v});
    try out.writer.writeAll("};\n");
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[1], .data = out.written() });
}
