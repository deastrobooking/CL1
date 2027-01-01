//! Minimal host interface for the unchanged Symbiosis repeat engines.
//! This module replaces only the rack's parameter and transport types in CL1.
const std = @import("std");
pub const Pair = @Vector(2, f32);
pub fn both(v: f32) Pair {
    return @splat(v);
}

pub const Clock = struct {
    rate: f32,
    tempo: f32 = 120,
    playing: bool = false,
    position: f64 = 0,
    step: f64 = 0,
    frames: usize = 1,
};
pub const Param = struct {
    name: []const u8,
    min: i32 = 0,
    max: i32 = 100,
    initial: i32,
    labels: ?[]const []const u8 = null,
};
pub const Info = struct {
    name: []const u8,
    what: []const u8,
    words: []const u8,
    cv: []const u8,
    whole: bool,
    params: []const Param,
};
pub fn knob(name: []const u8, initial: i32) Param {
    return .{ .name = name, .initial = initial };
}
pub fn range(name: []const u8, min: i32, max: i32, initial: i32) Param {
    return .{ .name = name, .min = min, .max = max, .initial = initial };
}
pub fn choice(name: []const u8, labels: []const []const u8, initial: i32) Param {
    return .{ .name = name, .max = @intCast(labels.len - 1), .initial = initial, .labels = labels };
}
pub fn Reader(comptime params: []const Param) type {
    return struct {
        v: *const [params.len]f32,
        fn get(r: *const @This(), comptime name: []const u8) f32 {
            inline for (params, 0..) |param, i| {
                if (comptime std.mem.eql(u8, name, param.name)) {
                    const x = r.v[i];
                    if (!std.math.isFinite(x)) return @floatFromInt(param.initial);
                    return std.math.clamp(x, @as(f32, @floatFromInt(param.min)), @as(f32, @floatFromInt(param.max)));
                }
            }
            @compileError("Unknown control " ++ name);
        }
        pub fn pick(r: *const @This(), comptime name: []const u8) usize {
            return @intFromFloat(@round(r.get(name)));
        }
        pub fn part(r: *const @This(), comptime name: []const u8) f32 {
            return r.get(name) * 0.01;
        }
    };
}
