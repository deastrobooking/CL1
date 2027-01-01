//! CPU render timing. Diagnostic note events only. No audio or MIDI I/O.
const std = @import("std");
const cl1 = @import("cl1");
const studio = cl1.studio;
const s5 = cl1.flagship;
const clock = std.Io.Clock;
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const color = args.len == 3 and std.mem.eql(u8, args[2], "--color");
    const expanded = color or (args.len == 3 and std.mem.eql(u8, args[2], "--workstation"));
    if (!expanded and args.len != 2) return error.WeightsRequired;
    var edits: cl1.workstation.Values = undefined;
    for (&edits, cl1.workstation.specs) |*x, spec| x.* = @floatFromInt(spec.initial);
    for (0..64) |i| edits[i] = @as(f32, @floatFromInt(i % 17)) - 10;
    for (0..4) |i| edits[66 + 3 * i] = 15;
    if (color) edits[cl1.workstation.color..].* = .{ 75, 31, 50, -30, 53, 22, 65, 35, 19, 45, 30, 75, 48, -20, 56, 24 };
    const weights = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(1024 * 1024));
    const e = try a.create(s5.Engine);
    for ([_]usize{ 1, 6 }) |voices| {
        try e.init(weights, 48000);
        var v = studio.defaults();
        v[studio.index("PULSE")] = 35;
        v[studio.index("BRIGHT")] = 64;
        v[studio.index("PWM")] = 30;
        v[studio.index("SUB")] = 24;
        v[studio.index("NOISE")] = 10;
        v[studio.index("B ORBIT")] = 20;
        for (0..voices) |i| e.rack.key(@intCast(45 + i), 0.65);
        var times: [1500]u64 = undefined;
        var l: [128]f32 = undefined;
        var r: [128]f32 = undefined;
        var peak: f32 = 0;
        var sum: u64 = 0;
        for (0..times.len + 50) |i| {
            const t = 0.5 + 0.5 * @sin(@as(f32, @floatFromInt(i)) * 0.011);
            const start = clock.now(.awake, init.io);
            const scene = studio.blend(s5.scenes[0], s5.scenes[2], t, &v);
            studio.apply(e, scene, .{ 0.3, 0.25, 0.1, 0.1 }, 0.35, 25, &v);
            if (expanded) cl1.workstation.apply(e, &edits);
            e.render(&l, &r, 120);
            const elapsed: u64 = @intCast(start.durationTo(clock.now(.awake, init.io)).nanoseconds);
            for (l, r) |x, y| {
                if (!std.math.isFinite(x) or !std.math.isFinite(y)) return error.Unstable;
                peak = @max(peak, @abs(x), @abs(y));
            }
            if (i >= 50) {
                times[i - 50] = elapsed;
                sum += elapsed;
            }
        }
        if (peak < 0.001) return error.Silent;
        std.mem.sort(u64, &times, {}, std.sort.asc(u64));
        std.debug.print("{d} voices, 128 frames at 48 kHz, budget 2667 us, mean {d} us, p99 {d} us, max {d} us, peak {d:.3}\n", .{ voices, sum / times.len / 1000, times[1484] / 1000, times[1499] / 1000, peak });
    }
}
