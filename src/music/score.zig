//! The plan's acceptance measures for pitch tracks and note lists.
const std = @import("std");
const A = std.mem.Allocator;

pub const PitchScore = struct {
    /// Median absolute error in cents over frames both call voiced.
    median_cents: f64,
    /// Voiced frames found, and unpitched frames wrongly called voiced.
    recall: f64,
    false_voicing: f64,
    /// Jointly voiced frames off by about an octave or more.
    octave: f64,
};

/// `truth` and `found` are MIDI pitches per frame, zero where unvoiced.
pub fn pitches(gpa: A, truth: []const f32, found: []const f32) !PitchScore {
    std.debug.assert(truth.len == found.len);
    var errors: std.ArrayList(f64) = .empty;
    defer errors.deinit(gpa);
    var voiced: usize = 0;
    var unvoiced: usize = 0;
    var spurious: usize = 0;
    var octave: usize = 0;
    for (truth, found) |t, f| {
        if (t > 0) {
            voiced += 1;
            if (f > 0) {
                const cents = 100 * @abs(@as(f64, f - t));
                try errors.append(gpa, cents);
                octave += @intFromBool(cents > 1100);
            }
        } else {
            unvoiced += 1;
            spurious += @intFromBool(f > 0);
        }
    }
    std.mem.sort(f64, errors.items, {}, std.sort.asc(f64));
    const n = errors.items.len;
    const share = struct {
        fn f(a: usize, b: usize) f64 {
            return if (b == 0) 0 else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
        }
    }.f;
    return .{
        .median_cents = if (n == 0) std.math.inf(f64) else errors.items[n / 2],
        .recall = share(n, voiced),
        .false_voicing = share(spurious, unvoiced),
        .octave = share(octave, n),
    };
}

/// Frames [start, end) and a pitch.
pub const Event = struct { start: usize, end: usize, pitch: u7 };

pub const NoteScore = struct {
    matched: usize,
    missed: usize,
    extra: usize,
    f1: f64,
    /// Missed plus extra notes per minute of audio: the edits a producer
    /// would make.
    edits_per_minute: f64,
};

/// One-to-one matching: onset within 50 ms and the same note. Times are 10 ms
/// frames, and `frames` is the length scored.
pub fn notes(gpa: A, truth: []const Event, found: []const Event, frames: usize) !NoteScore {
    const used = try gpa.alloc(bool, found.len);
    defer gpa.free(used);
    @memset(used, false);
    var matched: usize = 0;
    for (truth) |t| {
        var best: ?usize = null;
        var near: usize = 6;
        for (found, used, 0..) |f, taken, i| {
            const d = if (f.start > t.start) f.start - t.start else t.start - f.start;
            if (!taken and f.pitch == t.pitch and d < near) {
                best = i;
                near = d;
            }
        }
        if (best) |i| {
            used[i] = true;
            matched += 1;
        }
    }
    const missed = truth.len - matched;
    const extra = found.len - matched;
    const total = truth.len + found.len;
    return .{
        .matched = matched,
        .missed = missed,
        .extra = extra,
        .f1 = if (total == 0) 1 else 2 * @as(f64, @floatFromInt(matched)) / @as(f64, @floatFromInt(total)),
        .edits_per_minute = if (frames == 0) 0 else @as(f64, @floatFromInt(missed + extra)) * 6000 / @as(f64, @floatFromInt(frames)),
    };
}

const T = std.testing;

test "pitch and note scores count what they say" {
    const s = try pitches(T.allocator, &.{ 60, 60, 60, 0, 0 }, &.{ 60.1, 72, 0, 50, 0 });
    try T.expectApproxEqAbs(1200.0, s.median_cents, 1e-3);
    try T.expectApproxEqAbs(2.0 / 3.0, s.recall, 1e-12);
    try T.expectEqual(@as(f64, 0.5), s.false_voicing);
    try T.expectEqual(@as(f64, 0.5), s.octave);
    const n = try notes(T.allocator, &.{ .{ .start = 0, .end = 9, .pitch = 60 }, .{ .start = 20, .end = 29, .pitch = 62 } }, &.{
        .{ .start = 4, .end = 9, .pitch = 60 },
        .{ .start = 5, .end = 9, .pitch = 60 },
        .{ .start = 26, .end = 29, .pitch = 62 },
    }, 6000);
    try T.expectEqual(@as(usize, 1), n.matched);
    try T.expectEqual(@as(f64, 3), n.edits_per_minute);
    try T.expectApproxEqAbs(0.4, n.f1, 1e-12);
}
