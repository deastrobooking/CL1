const std = @import("std");
const pro = @import("protein");
const P = pro.Program;
const Run = pro.Run;
const T = std.testing;
test "L1 Soft Focus stereo trial, dry identity, automated wet ramp and isolation" {
    const a = T.allocator;
    const bytes = @embedFile("L1.protein");
    var fault: P.Fault = .{};
    for ([_]f32{ 44100, 48000, 96000 }) |rate| {
        const program = P.compile(a, bytes, &fault) catch |err| {
            std.debug.print("Compiler fault {d}:{d} {s}", .{ fault.line, fault.column, fault.text() });
            return err;
        };
        const r = try Run.create(a, program, rate, 1);
        defer r.destroy();
        try T.expectEqual(.effect, r.program.sort);
        try T.expectEqual(2, r.program.knob_count);
        try T.expectEqualStrings("cutoff", r.program.knobs[0].name.text());
        try T.expectEqualStrings("wet", r.program.knobs[1].name.text());
        try T.expectEqual(.log, r.program.knobs[0].way);
        const trial = try pro.Trial.hold(a, bytes, rate, null);
        std.debug.print(" {d}Hz {t} ways={d} peak={d:.3} rms={d:.3}\n", .{ rate, trial.finding, trial.ways, trial.peak, trial.rms });
        try T.expectEqual(.fine, trial.finding);
        try T.expectEqual(8, trial.ways);
        var knobs: [P.most_knobs]f32 = @splat(0);
        knobs[0] = 4200;
        const n = Run.block;
        var random = std.Random.DefaultPrng.init(123);
        var input: [n]Run.Pair = undefined;
        for (0..32) |_| {
            for (&input) |*p| p.* = .{ random.random().float(f32) * 1.8 - 0.9, random.random().float(f32) * 1.8 - 0.9 };
            @memcpy(r.input(0), &input);
            r.turn(&knobs, n);
            try T.expect(r.go(0, &.{}, 0, n));
            try T.expectEqualSlices(u8, std.mem.asBytes(&input), std.mem.asBytes(r.output()));
        }
        r.clear(0);
        knobs[0] = 80;
        knobs[1] = 1;
        for (&input, 0..) |*p, i| p.* = .{ if (i % 2 == 0) @as(f32, 0.5) else -0.5, 0 };
        for (0..3) |_| {
            @memcpy(r.input(0), &input);
            r.turn(&knobs, n);
            try T.expect(r.go(0, &.{}, 0, n));
            for (r.output()) |pair| try T.expectEqual(@as(f32, 0), pair[1]);
        }
        for (r.output()) |pair| try T.expect(@abs(pair[0]) < 0.02);
        knobs[1] = 0;
        for (0..2) |_| {
            @memcpy(r.input(0), &input);
            r.turn(&knobs, n);
            try T.expect(r.go(0, &.{}, 0, n));
        }
        try T.expectEqualSlices(u8, std.mem.asBytes(&input), std.mem.asBytes(r.output()));
    }
}
