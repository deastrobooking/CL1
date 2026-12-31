//! Latent refinement control policy.
//! Stage: research reference. Needs the loop primitive (roadmap 4.5).
//!
//! A bounded loop with an acceptance rule: a candidate replaces the state
//! only if it strictly lowers the energy |target - z| (guide section 12.1).
const std = @import("std");

pub const Result = struct { z: f32, accepted: usize };

pub fn refine(z0: f32, target: f32, max_steps: usize) Result {
    var z = z0;
    var accepted: usize = 0;
    for (0..max_steps) |_| {
        const candidate = z + 0.5 * (target - z);
        if (!std.math.isFinite(candidate)) break;
        if (@abs(target - candidate) >= @abs(target - z)) break;
        z = candidate;
        accepted += 1;
    }
    return .{ .z = z, .accepted = accepted };
}

const T = std.testing;

test "residual halves per accepted step" {
    try T.expectEqual(Result{ .z = 7, .accepted = 3 }, refine(0, 8, 3));
    try T.expectEqual(Result{ .z = 0, .accepted = 0 }, refine(0, 8, 0));
}

test "a rejected candidate leaves the state untouched" {
    try T.expectEqual(Result{ .z = 8, .accepted = 0 }, refine(8, 8, 5)); // no improvement possible
    const nan = refine(1, std.math.nan(f32), 5);
    try T.expectEqual(@as(f32, 1), nan.z);
    try T.expectEqual(@as(usize, 0), nan.accepted);
}
