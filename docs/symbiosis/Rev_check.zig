const std = @import("std");
const space = @import("cl1").music.rev;
const reference = @import("Rev.zig").reference;
pub fn main() !void {
    for ([_][3]f32{ .{ 4, 5, 2.7 }, .{ 9, 16, 6 }, .{ 4, 38, 3 } }) |dims| {
        var baseline: f64 = 0;
        var learned: f64 = 0;
        var peak: f64 = 0;
        var n: f64 = 0;
        for (0..space.materials.len) |wall| for (0..space.materials.len) |floor| for (floor..space.materials.len) |ceiling| {
            const r = space.Room{ .metres = dims, .wall = wall, .floor = floor, .ceiling = ceiling };
            for (0..3) |band| {
                const a = r.rates(band);
                const sum = a[0] + a[1] + a[2];
                const target = reference(@min(a[0], a[1], a[2]) / sum, @max(a[0], a[1], a[2]) / sum);
                baseline += @abs(1 / target - 1);
                const err = @abs(space.correction(a) / target - 1);
                learned += err;
                peak = @max(peak, err);
                n += 1;
            }
        };
        std.debug.print("{any} {d} bands, standard {d:.3}% neural {d:.3}% worst neural {d:.3}%\n", .{ dims, n, 100 * baseline / n, 100 * learned / n, 100 * peak });
        if (!(learned < baseline and peak < 0.1)) return error.PoorFit;
    }
}
