//! The first stage of the music model plan, with no trained model in it.
//!
//!   zig build audio -- midi in.wav out.mid [--bpm N] [--left | --right]
//!   zig build audio -- oracle session-directory [output-directory]
//!
//! `midi` turns a solo bass or lead into notes and pitch bends with the
//! correlation baseline. `oracle` checks a session's exports and scores the
//! baselines and the oracle mask a drum separator is to be measured against.
//! Neither replaces an existing file.
const std = @import("std");
const cl1 = @import("cl1");
const audio = cl1.audio;
const A = std.mem.Allocator;

const Channel = enum { mix, left, right };

/// The MIDI file of a sound, and how many notes it holds.
fn transcribe(gpa: A, sound: audio.wav.Sound, pick: Channel, tempo: f64) !struct { file: []u8, notes: usize, clipped: usize } {
    const mono = try gpa.alloc(f32, sound.frames());
    defer gpa.free(mono);
    const right = try gpa.alloc(f32, sound.frames());
    defer gpa.free(right);
    sound.channel(if (pick == .right) sound.channels - 1 else 0, mono);
    if (pick == .mix and sound.channels == 2) {
        sound.channel(1, right);
        for (mono, right) |*m, r| m.* = (m.* + r) / 2;
    }
    const slow = try audio.resample.resample(gpa, mono, sound.rate, audio.pitch.rate);
    defer gpa.free(slow);
    const frames = try audio.pitch.track(gpa, slow, .{});
    defer gpa.free(frames);
    const spans = try audio.notes.segment(gpa, frames, .{});
    defer gpa.free(spans);
    var played = try audio.notes.perform(gpa, frames, spans, sound.rate, sound.frames(), .{});
    defer played.deinit(gpa);
    const file = try audio.midi.write(gpa, .{
        .rate = sound.rate,
        .tempo = &.{try .bpm(0, tempo)},
        .notes = played.notes,
        .bends = played.bends,
    });
    return .{ .file = file, .notes = played.notes.len, .clipped = played.clipped };
}

fn show(label: []const u8, value: ?f64) void {
    if (value) |v| std.debug.print("{s} {d:>7.2} dB", .{ label, v }) else std.debug.print("{s}  silent", .{label});
}

/// Scores one estimate of the drums and the remainder it leaves.
fn report(gpa: A, name: []const u8, s: audio.stems.Session, estimate: audio.wav.Sound) !void {
    var rest = try audio.stems.remainder(gpa, s.mix, estimate);
    defer rest.deinit(gpa);
    std.debug.print("{s:<12}", .{name});
    show("drums", audio.stems.score(s.drums.data, estimate.data));
    show("   rest", audio.stems.score(s.rest.data, rest.data));
    std.debug.print("\n", .{});
}

fn separate(gpa: A, io: std.Io, path: []const u8, out_path: ?[]const u8) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    var s = try audio.stems.Session.open(gpa, io, dir);
    defer s.deinit(gpa);
    if (s.null_check) |n| std.debug.print("premaster - (drums + rest): peak {d:.6}, {d:.1} dB\n", .{ n.peak, n.relative });
    var half = try audio.wav.Sound.scaled(gpa, s.mix, 0.5);
    defer half.deinit(gpa);
    try report(gpa, "passthrough", s, s.mix);
    try report(gpa, "half gain", s, half);
    var best = try audio.stems.oracle(gpa, s.mix, s.drums);
    defer best.deinit(gpa);
    try report(gpa, "oracle mask", s, best);
    const to = out_path orelse return;
    var out = try std.Io.Dir.cwd().openDir(io, to, .{});
    defer out.close(io);
    var rest = try audio.stems.remainder(gpa, s.mix, best);
    defer rest.deinit(gpa);
    try audio.wav.save(gpa, io, out, "oracle-drums.wav", best);
    try audio.wav.save(gpa, io, out, "oracle-rest.wav", rest);
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const gpa = init.gpa;
    const io = init.io;
    const usage = "usage: midi in.wav out.mid [--bpm N] [--left | --right]\n       oracle session-directory [output-directory]\n";
    if (args.len >= 4 and std.mem.eql(u8, args[1], "midi")) {
        var tempo: f64 = 120;
        var pick: Channel = .mix;
        var i: usize = 4;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--left")) {
                pick = .left;
            } else if (std.mem.eql(u8, args[i], "--right")) {
                pick = .right;
            } else if (std.mem.eql(u8, args[i], "--bpm") and i + 1 < args.len) {
                i += 1;
                tempo = try std.fmt.parseFloat(f64, args[i]);
            } else return error.BadArgument;
        }
        const cwd = std.Io.Dir.cwd();
        var sound = try audio.wav.load(gpa, io, cwd, args[2]);
        defer sound.deinit(gpa);
        const out = try transcribe(gpa, sound, pick, tempo);
        defer gpa.free(out.file);
        try cwd.writeFile(io, .{ .sub_path = args[3], .data = out.file, .flags = .{ .exclusive = true } });
        std.debug.print("{d} notes, {d} bend frames clipped, written to {s}\n", .{ out.notes, out.clipped, args[3] });
    } else if ((args.len == 3 or args.len == 4) and std.mem.eql(u8, args[1], "oracle")) {
        try separate(gpa, io, args[2], if (args.len == 4) args[3] else null);
    } else {
        std.debug.print(usage, .{});
        return error.BadArgument;
    }
}

const T = std.testing;

test "a synthesized phrase comes out as its notes, on time" {
    // A2 for 0.4 s, rest, E3 twice with a gap, at 48 kHz stereo.
    const rate = 48000;
    const phrase = [_]struct { at: usize, len: usize, pitch: u7 }{
        .{ .at = 4800, .len = 19200, .pitch = 45 },
        .{ .at = 33600, .len = 14400, .pitch = 52 },
        .{ .at = 57600, .len = 14400, .pitch = 52 },
    };
    const data = try T.allocator.alloc(f32, 2 * 76800);
    defer T.allocator.free(data);
    @memset(data, 0);
    for (phrase) |note| {
        const hz = 440 * std.math.pow(f64, 2, (@as(f64, @floatFromInt(note.pitch)) - 69) / 12);
        for (0..note.len) |i| {
            const fade = @min(1, @as(f64, @floatFromInt(@min(i, note.len - 1 - i))) / 240);
            const v: f32 = @floatCast(0.4 * fade * @sin(2 * std.math.pi * hz * @as(f64, @floatFromInt(i)) / rate));
            data[2 * (note.at + i)] = v;
            data[2 * (note.at + i) + 1] = v;
        }
    }
    const mono = try T.allocator.alloc(f32, 76800);
    defer T.allocator.free(mono);
    const sound = audio.wav.Sound{ .rate = rate, .channels = 2, .data = data };
    sound.channel(0, mono);
    const slow = try audio.resample.resample(T.allocator, mono, rate, audio.pitch.rate);
    defer T.allocator.free(slow);
    const frames = try audio.pitch.track(T.allocator, slow, .{});
    defer T.allocator.free(frames);
    const spans = try audio.notes.segment(T.allocator, frames, .{});
    defer T.allocator.free(spans);
    try T.expectEqual(phrase.len, spans.len);
    var played = try audio.notes.perform(T.allocator, frames, spans, rate, 76800, .{});
    defer played.deinit(T.allocator);
    for (phrase, played.notes) |want, got| {
        try T.expectEqual(want.pitch, got.pitch);
        // Within 30 ms at both ends.
        try T.expect(@abs(@as(i64, @intCast(got.start)) - @as(i64, @intCast(want.at))) <= 1440);
        try T.expect(@abs(@as(i64, @intCast(got.end)) - @as(i64, @intCast(want.at + want.len))) <= 1440);
    }
    const out = try transcribe(T.allocator, sound, .mix, 120);
    defer T.allocator.free(out.file);
    try T.expectEqual(phrase.len, out.notes);
    try T.expectEqualSlices(u8, "MThd", out.file[0..4]);
}
