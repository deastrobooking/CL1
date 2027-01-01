//! Labels of real takes, in the samples of the exported file: a reviewed
//! contour as CSV and edited notes as JSON. Both become the same `Take` the
//! synthesized fixtures give, at 16 kHz.
const std = @import("std");
const fixtures = @import("fixtures.zig");
const wav = @import("../audio/wav.zig");
const resample = @import("../audio/resample.zig");

const A = std.mem.Allocator;

const Note = struct { start: u64, end: u64, pitch: u7 };

fn frameOf(sample: u64, rate: u32) usize {
    return @intCast((sample * 100 + rate / 2) / rate);
}

/// Missing and uncertain frames carry no training target.
fn contourFrom(text: []const u8, rate: u32, contour: []f32, known: []bool) !void {
    var lines = std.mem.tokenizeAny(u8, text, "\r\n");
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "sample")) continue;
        var field = std.mem.splitScalar(u8, line, ',');
        const sample = try std.fmt.parseInt(u64, std.mem.trim(u8, field.next() orelse return error.Contour, " "), 10);
        const hz = try std.fmt.parseFloat(f64, std.mem.trim(u8, field.next() orelse return error.Contour, " "));
        const voiced = std.mem.trim(u8, field.next() orelse return error.Contour, " ");
        const status = std.mem.trim(u8, field.next() orelse "", " ");
        const m = frameOf(sample, rate);
        if (m >= contour.len or std.mem.eql(u8, status, "uncertain") or std.mem.eql(u8, status, "unknown")) continue;
        if (known[m]) return error.DuplicateFrame;
        known[m] = true;
        if (std.mem.eql(u8, voiced, "0")) continue;
        if (!std.mem.eql(u8, voiced, "1")) return error.Contour;
        if (!(hz > 0 and hz < 20000)) return error.Contour;
        contour[m] = @floatCast(69 + 12 * std.math.log2(hz / 440));
    }
}

/// One take from `audio` (first channel) with `contour` CSV and `notes` JSON,
/// either of which may be absent.
pub fn load(gpa: A, io: std.Io, dir: std.Io.Dir, audio: []const u8, contour_path: ?[]const u8, notes_path: ?[]const u8) !fixtures.Take {
    var sound = try wav.load(gpa, io, dir, audio);
    defer sound.deinit(gpa);
    const mono = try gpa.alloc(f32, sound.frames());
    defer gpa.free(mono);
    sound.channel(0, mono);
    const slow = try resample.resample(gpa, mono, sound.rate, fixtures.rate);
    errdefer gpa.free(slow);
    const frames = slow.len / fixtures.hop;
    const contour = try gpa.alloc(f32, frames);
    errdefer gpa.free(contour);
    @memset(contour, 0);
    const known = try gpa.alloc(bool, frames);
    errdefer gpa.free(known);
    @memset(known, false);
    if (contour_path) |path| {
        const text = try dir.readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        try contourFrom(text, sound.rate, contour, known);
    }
    var notes: std.ArrayList(fixtures.Note) = .empty;
    errdefer notes.deinit(gpa);
    if (notes_path) |path| {
        const text = try dir.readFileAlloc(io, path, gpa, .limited(16 << 20));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice([]const Note, gpa, text, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        for (parsed.value) |n| {
            if (n.end <= n.start) return error.Notes;
            const start = frameOf(n.start, sound.rate);
            if (start >= frames) continue;
            try notes.append(gpa, .{ .start = start, .end = @min(frames, @max(start + 1, frameOf(n.end, sound.rate))), .pitch = n.pitch });
        }
    }
    const kept = try notes.toOwnedSlice(gpa);
    return .{ .audio = slow, .contour = contour, .known = known, .notes = kept };
}

const T = std.testing;

test "a take loads with its contour and notes on the 10 ms grid" {
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    const data = try T.allocator.alloc(f32, 48000);
    defer T.allocator.free(data);
    @memset(data, 0.1);
    try wav.save(T.allocator, T.io, tmp.dir, "t.wav", .{ .rate = 48000, .channels = 1, .data = data });
    try tmp.dir.writeFile(T.io, .{ .sub_path = "c.csv", .data = "sample,hz,voiced,status\n4800,440,1,reviewed\n5280,0,0,reviewed\n5760,880,1,uncertain\n" });
    try tmp.dir.writeFile(T.io, .{ .sub_path = "n.json", .data = "[{\"start\":4800,\"end\":9600,\"pitch\":69,\"velocity\":90}]" });
    var take = try load(T.allocator, T.io, tmp.dir, "t.wav", "c.csv", "n.json");
    defer take.deinit(T.allocator);
    try T.expectEqual(@as(usize, 100), take.contour.len);
    try T.expectApproxEqAbs(@as(f32, 69), take.contour[10], 1e-3);
    try T.expect(take.contour[11] == 0 and take.contour[12] == 0);
    const pitch = @import("pitch_model.zig");
    var dataSet = try pitch.Data.fromTakes(T.allocator, &.{take});
    defer dataSet.deinit(T.allocator);
    try T.expectEqualSlices(u32, &.{ pitch.classOf(69), pitch.unvoiced }, dataSet.y);
    @memset(take.known.?, false);
    try T.expectError(error.NoData, pitch.Data.fromTakes(T.allocator, &.{take}));
    try T.expectEqual(fixtures.Note{ .start = 10, .end = 20, .pitch = 69 }, take.notes[0]);
}
