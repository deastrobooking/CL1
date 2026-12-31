//! The CIFAR-10 binary format: records of one label byte followed by the red,
//! green and blue planes of a square image. The bytes are untrusted, so the
//! length and every label are checked before anything is read through them.
const std = @import("std");
const cpu = @import("../ops/cpu.zig");
const A = std.mem.Allocator;

pub const classes = 10;
/// Per-channel mean and standard deviation of the CIFAR-10 training pixels.
const mean = [3]f32{ 0.4914, 0.4822, 0.4465 };
const deviation = [3]f32{ 0.2470, 0.2435, 0.2616 };

/// Images are `side` x `side`; 32 for CIFAR-10. Borrows nothing.
pub const Split = struct {
    side: usize,
    bytes: []u8,

    pub fn record(side: usize) usize {
        return 1 + 3 * side * side;
    }
    pub fn count(s: Split) usize {
        return s.bytes.len / record(s.side);
    }

    pub fn check(s: Split) !void {
        const size = record(s.side);
        if (s.side == 0 or s.bytes.len == 0 or s.bytes.len % size != 0) return error.Payload;
        var at: usize = 0;
        while (at < s.bytes.len) : (at += size) if (s.bytes[at] >= classes) return error.Label;
    }

    /// Reads `names` in order, each holding exactly `each` records.
    pub fn open(gpa: A, io: std.Io, dir: std.Io.Dir, names: []const []const u8, each: usize, side: usize) !Split {
        const size = try std.math.mul(usize, each, record(side));
        const bytes = try gpa.alloc(u8, try std.math.mul(usize, size, names.len));
        errdefer gpa.free(bytes);
        for (names, 0..) |name, i| {
            // One byte of room shows a file that is too long.
            const part = try dir.readFileAlloc(io, name, gpa, .limited(size + 2));
            defer gpa.free(part);
            if (part.len != size) return error.Payload;
            @memcpy(bytes[i * size ..][0..size], part);
        }
        const split = Split{ .side = side, .bytes = bytes };
        try split.check();
        return split;
    }

    pub fn close(s: *Split, gpa: A) void {
        gpa.free(s.bytes);
        s.* = undefined;
    }

    /// Fills a fixed-size NHWC batch with the normalized images `ids`. With
    /// `augment`, each is shifted by up to `side / 8` pixels and mirrored
    /// half the time; uncovered pixels are zero, i.e. the mean colour. A
    /// short batch is padded with zero images whose label is ignored.
    pub fn gather(s: Split, ids: []const usize, x: []f32, y: []u32, augment: ?std.Random) !void {
        const side = s.side;
        const width = 3 * side * side;
        if (ids.len == 0 or ids.len > y.len or x.len != y.len * width) return error.BatchSize;
        for (ids) |id| if (id >= s.count()) return error.Sample;
        const reach: isize = @intCast(side / 8);
        for (ids, 0..) |id, i| {
            const source = s.bytes[id * record(side) ..][0..record(side)];
            y[i] = source[0];
            var down: isize = 0;
            var right: isize = 0;
            var mirror = false;
            if (augment) |r| {
                down = r.intRangeAtMost(isize, -reach, reach);
                right = r.intRangeAtMost(isize, -reach, reach);
                mirror = r.boolean();
            }
            const out = x[i * width ..][0..width];
            for (0..side) |row| {
                for (0..side) |col| {
                    const at = out[(row * side + col) * 3 ..][0..3];
                    const from_row = @as(isize, @intCast(row)) + down;
                    const from_col = @as(isize, @intCast(if (mirror) side - 1 - col else col)) + right;
                    if (from_row < 0 or from_col < 0 or from_row >= side or from_col >= side) {
                        at.* = .{ 0, 0, 0 };
                        continue;
                    }
                    const pixel = @as(usize, @intCast(from_row)) * side + @as(usize, @intCast(from_col));
                    for (at, 0..) |*v, c| v.* = (@as(f32, @floatFromInt(source[1 + c * side * side + pixel])) / 255 - mean[c]) / deviation[c];
                }
            }
        }
        @memset(x[ids.len * width ..], 0);
        @memset(y[ids.len..], cpu.ignore_label);
    }
};

const T = std.testing;

test "planes become NHWC pixels, short batches are padded, damage is refused" {
    // One 2x2 image: red 0..3, green 4..7, blue 8..11, label 7.
    var bytes = [_]u8{ 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    const s = Split{ .side = 2, .bytes = &bytes };
    try s.check();
    var x: [24]f32 = @splat(9);
    var y: [2]u32 = undefined;
    try s.gather(&.{0}, &x, &y, null);
    try T.expectEqualSlices(u32, &.{ 7, cpu.ignore_label }, &y);
    try T.expectApproxEqAbs((@as(f32, 4.0 / 255.0) - mean[1]) / deviation[1], x[1], 1e-6);
    try T.expectApproxEqAbs((@as(f32, 9.0 / 255.0) - mean[2]) / deviation[2], x[5], 1e-6);
    try T.expect(x[12] == 0 and x[23] == 0);
    try T.expectError(error.Sample, s.gather(&.{1}, &x, &y, null));
    try T.expectError(error.Payload, (Split{ .side = 2, .bytes = bytes[0..12] }).check());
    bytes[0] = 10;
    try T.expectError(error.Label, s.check());
}

test "augmentation shifts and mirrors whole pixels, reproducibly" {
    const side = 8;
    var bytes: [Split.record(side)]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(i % 251);
    bytes[0] = 1;
    const s = Split{ .side = side, .bytes = &bytes };
    var plain: [3 * side * side]f32 = undefined;
    var first: [plain.len]f32 = undefined;
    var again: [plain.len]f32 = undefined;
    var y: [1]u32 = undefined;
    try s.gather(&.{0}, &plain, &y, null);
    var changed: usize = 0;
    for (0..20) |seed| {
        var a = std.Random.DefaultPrng.init(seed);
        var b = std.Random.DefaultPrng.init(seed);
        try s.gather(&.{0}, &first, &y, a.random());
        try s.gather(&.{0}, &again, &y, b.random());
        try T.expectEqualSlices(f32, &first, &again);
        // Every output pixel is zero or some whole pixel of the source.
        var at: usize = 0;
        while (at < first.len) : (at += 3) {
            const px = first[at..][0..3];
            var found = px[0] == 0 and px[1] == 0 and px[2] == 0;
            var from: usize = 0;
            while (!found and from < plain.len) : (from += 3) found = std.mem.eql(f32, px, plain[from..][0..3]);
            try T.expect(found);
        }
        changed += @intFromBool(!std.mem.eql(f32, &plain, &first));
    }
    try T.expect(changed > 15);
}

test "augmentation uses both mirrorings and the whole shift range" {
    const side = 8;
    var bytes: [Split.record(side)]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(i % 251);
    bytes[0] = 1;
    const s = Split{ .side = side, .bytes = &bytes };
    var plain: [3 * side * side]f32 = undefined;
    var moved: [plain.len]f32 = undefined;
    var y: [1]u32 = undefined;
    try s.gather(&.{0}, &plain, &y, null);
    var prng = std.Random.DefaultPrng.init(3);
    var seen: [2][3]bool = @splat(@splat(false));
    for (0..100) |_| {
        try s.gather(&.{0}, &moved, &y, prng.random());
        // The centre pixel is always covered; find where it came from.
        const centre = moved[(4 * side + 4) * 3 ..][0..3];
        var from: usize = 0;
        while (!std.mem.eql(f32, centre, plain[from * 3 ..][0..3])) from += 1;
        const next = moved[(4 * side + 5) * 3 ..][0..3];
        const mirrored = !std.mem.eql(f32, next, plain[(from + 1) * 3 ..][0..3]);
        const unmoved: isize = if (mirrored) side - 1 - 4 else 4;
        const right = @as(isize, @intCast(from % side)) - unmoved;
        try T.expect(@abs(right) <= 1);
        seen[@intFromBool(mirrored)][@intCast(right + 1)] = true;
    }
    for (seen) |row| for (row) |hit| try T.expect(hit);
}
