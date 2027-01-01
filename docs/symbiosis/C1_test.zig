const std = @import("std");
const pro = @import("protein");
const P = pro.Program;
const Run = pro.Run;
const T = std.testing;

test "C1 Warm Cell dry identity, finite wet response and stereo isolation" {
    const a = T.allocator;
    const source = @embedFile("C1.protein");
    for ([_]f32{ 44100, 48000, 96000 }) |rate| {
        var fault: P.Fault = .{};
        const program = P.compile(a, source, &fault) catch |err| {
            std.debug.print("{d} {s}\n", .{ fault.line, fault.text() });
            return err;
        };
        const r = try Run.create(a, program, rate, 1);
        defer r.destroy();
        const trial = try pro.Trial.hold(a, source, rate, null);
        try T.expectEqual(.fine, trial.finding);
        try T.expectEqual(6, r.program.knob_count);
        var knobs: [P.most_knobs]f32 = @splat(0);
        knobs[0..6].* = .{ 0, 6, 4200, 0.125, 0.01, 0.2 };
        const n = Run.block;
        var input: [n]Run.Pair = undefined;
        for (&input, 0..) |*pair, i| pair.* = .{ if (i % 2 == 0) @as(f32, 0.5) else -0.5, 0 };
        for (0..5) |block| {
            if (block == 1) knobs[0] = 1;
            @memcpy(r.input(0), &input);
            r.turn(&knobs, n);
            try T.expect(r.go(0, &.{}, 0, n));
            for (r.output(), input) |pair, dry| {
                try T.expectEqual(@as(f32, 0), pair[1]);
                try T.expect(std.math.isFinite(pair[0]));
                if (block == 0) try T.expectEqual(dry[0], pair[0]);
                if (block == 4) try T.expect(@abs(pair[0]) < 0.4);
            }
        }
    }
}
