//! Synthesized performances and sessions with exact labels. They exist to
//! prove the pipelines and catch mistakes; they say nothing about how any
//! model does on real recordings.
const std = @import("std");
const A = std.mem.Allocator;

pub const rate = 16000;
pub const hop = rate / 100;

fn hertz(midi: f64) f64 {
    return 440 * std.math.pow(f64, 2, (midi - 69) / 12.0);
}

/// A note as intended: frames [start, end) and the pitch aimed for.
pub const Note = struct { start: usize, end: usize, pitch: u7 };

/// A monophonic take at 16 kHz with its per-frame truth.
pub const Take = struct {
    audio: []f32,
    /// Measured pitch of each frame in MIDI units; zero where unpitched.
    contour: []f32,
    /// Generated takes are fully labeled. Imported gaps are unknown, not rests.
    known: ?[]bool = null,
    notes: []Note,

    pub fn deinit(t: *Take, gpa: A) void {
        gpa.free(t.audio);
        gpa.free(t.contour);
        if (t.known) |k| gpa.free(k);
        gpa.free(t.notes);
    }
};

pub const Style = enum {
    /// Steady notes and rests, as a synth bass or lead plays them.
    instrument,
    /// Scoops, vibrato, repeated notes without a gap, and breaths.
    voice,
};

/// Harmonic amplitudes. `held_out` recipes never appear in training.
fn timbre(r: std.Random, held_out: bool, out: *[6]f32) void {
    for (out, 1..) |*a, h| {
        const roll: f32 = 1 / @as(f32, @floatFromInt(h));
        a.* = if (held_out)
            // Odd-heavy tones, unlike the training mix.
            (if (h % 2 == 1) roll else 0.1 * roll) * (0.6 + 0.4 * r.float(f32))
        else
            roll * r.float(f32);
    }
    if (!held_out and r.uintLessThan(u8, 5) == 0) out[0] = 0; // missing fundamental
    if (out[0] == 0) out[1] = @max(out[1], 0.4);
}

pub fn take(gpa: A, seed: u64, style: Style, frames: usize, held_out: bool) !Take {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const audio = try gpa.alloc(f32, frames * hop);
    errdefer gpa.free(audio);
    const contour = try gpa.alloc(f32, frames);
    errdefer gpa.free(contour);
    var notes: std.ArrayList(Note) = .empty;
    errdefer notes.deinit(gpa);
    const floor: f32 = 0.0005 + 0.002 * r.float(f32);
    for (audio) |*v| v.* = floor * (2 * r.float(f32) - 1);
    @memset(contour, 0);
    var harmonics: [6]f32 = undefined;
    timbre(r, held_out, &harmonics);
    const low: u7 = if (style == .voice) 45 else 28;
    const span: u7 = if (style == .voice) 24 else 48;
    var at: usize = r.intRangeAtMost(usize, 5, 25);
    var previous: u7 = low + r.uintLessThan(u7, span);
    var phase: f64 = 0;
    while (at + 15 < frames) {
        const len = @min(frames - at, r.intRangeAtMost(usize, 15, 60));
        const repeat = style == .voice and r.uintLessThan(u8, 4) == 0 and notes.items.len > 0 and notes.items[notes.items.len - 1].end == at;
        const pitch: u7 = if (repeat) previous else low + r.uintLessThan(u7, span);
        previous = pitch;
        const gain: f32 = 0.08 + 0.3 * r.float(f32);
        const detune: f64 = (r.float(f64) - 0.5) * 0.3;
        const scoop: f64 = if (style == .voice and r.boolean()) -(0.5 + 2 * r.float(f64)) else 0;
        const depth: f64 = if (style == .voice and len > 30) 0.5 * r.float(f64) else 0;
        const vibrato = 4.5 + 2 * r.float(f64);
        const samples = len * hop;
        for (0..samples) |i| {
            const t = @as(f64, @floatFromInt(i)) / rate;
            const bend = detune + scoop * @max(0, 1 - t / 0.09) + depth * @sin(2 * std.math.pi * vibrato * t) * @min(1, t / 0.2);
            const midi = @as(f64, @floatFromInt(pitch)) + bend;
            phase += 2 * std.math.pi * hertz(midi) / rate;
            var sum: f32 = 0;
            for (harmonics, 1..) |amp, h| {
                if (hertz(midi) * @as(f64, @floatFromInt(h)) < 0.45 * rate) sum += amp * @as(f32, @floatCast(@sin(phase * @as(f64, @floatFromInt(h)))));
            }
            const attack = @min(1, @as(f32, @floatFromInt(i)) / 160);
            const release = @min(1, @as(f32, @floatFromInt(samples - 1 - i)) / 240);
            audio[at * hop + i] += gain * attack * release * sum / 1.5;
            if (i % hop == 0) contour[at + i / hop] = @floatCast(midi);
        }
        try notes.append(gpa, .{ .start = at, .end = at + len, .pitch = pitch });
        at += len;
        // Legato about half the time; otherwise a rest, sometimes breathed.
        if (r.boolean()) continue;
        const gap = @min(frames - at, r.intRangeAtMost(usize, 6, 30));
        if (style == .voice and r.uintLessThan(u8, 3) == 0) {
            var smooth: f32 = 0;
            for (audio[at * hop ..][0 .. gap * hop], 0..) |*v, i| {
                smooth = 0.5 * smooth + 0.5 * (2 * r.float(f32) - 1);
                const x = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(gap * hop));
                v.* += 0.08 * smooth * @sin(std.math.pi * x);
            }
        }
        at += gap;
    }
    const kept = try notes.toOwnedSlice(gpa);
    return .{ .audio = audio, .contour = contour, .notes = kept };
}

/// Interleaved stereo stems of one short session.
pub const Session = struct {
    rate: u32,
    kick: []f32,
    /// Everything in the drum bus, kick included.
    drums: []f32,
    rest: []f32,

    pub fn deinit(s: *Session, gpa: A) void {
        gpa.free(s.kick);
        gpa.free(s.drums);
        gpa.free(s.rest);
    }
};

pub fn session(gpa: A, seed: u64, samples: usize, sample_rate: u32) !Session {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const kick = try gpa.alloc(f32, 2 * samples);
    errdefer gpa.free(kick);
    const drums = try gpa.alloc(f32, 2 * samples);
    errdefer gpa.free(drums);
    const rest = try gpa.alloc(f32, 2 * samples);
    errdefer gpa.free(rest);
    @memset(kick, 0);
    @memset(drums, 0);
    @memset(rest, 0);
    const fs: f32 = @floatFromInt(sample_rate);
    const beat: usize = @intFromFloat(fs * (0.4 + 0.2 * r.float(f32)) / 2);
    const tune = 45 + 20 * r.float(f32);
    const drive = 60 + 60 * r.float(f32);
    var step: usize = 0;
    var at: usize = r.uintLessThan(usize, beat);
    while (at < samples) : ({
        at += beat;
        step += 1;
    }) {
        const level = 0.3 + 0.4 * r.float(f32);
        // Kick on most even steps, snare on some, a hat nearly everywhere.
        if (step % 2 == 0 and r.uintLessThan(u8, 5) != 0) {
            var phase: f32 = 0;
            for (0..@min(samples - at, sample_rate / 4)) |i| {
                const t = @as(f32, @floatFromInt(i)) / fs;
                phase += 2 * std.math.pi * (tune + drive * @exp(-t / 0.02)) / fs;
                const v = level * @exp(-t / 0.08) * @min(1, @as(f32, @floatFromInt(i)) / 48) * @sin(phase);
                for (0..2) |c| {
                    kick[2 * (at + i) + c] += v;
                    drums[2 * (at + i) + c] += v;
                }
            }
        }
        const snare = step % 4 == 2 and r.boolean();
        var low: f32 = 0;
        const decay: f32 = if (snare) 0.07 else 0.015;
        const pan = 0.3 + 0.4 * r.float(f32);
        const hat = 0.08 + 0.15 * r.float(f32);
        for (0..@min(samples - at, sample_rate / 5)) |i| {
            const t = @as(f32, @floatFromInt(i)) / fs;
            const noise = 2 * r.float(f32) - 1;
            low += (if (snare) @as(f32, 0.5) else 0.08) * (noise - low);
            const v = (if (snare) 0.8 * low + 0.3 * @sin(2 * std.math.pi * 185 * t) else noise - low) * (if (snare) level else hat) * @exp(-t / decay);
            drums[2 * (at + i)] += v * (1 - pan) * 2;
            drums[2 * (at + i) + 1] += v * pan * 2;
        }
    }
    // A bass line and a two-voice pad.
    var bass: f32 = 0;
    var from: usize = 0;
    while (from < samples) {
        const len = @min(samples - from, beat * (2 + r.uintLessThan(usize, 4)));
        const note: f32 = @floatCast(hertz(@floatFromInt(28 + r.uintLessThan(u8, 24))));
        const chord: f32 = @floatCast(hertz(@floatFromInt(57 + r.uintLessThan(u8, 20))));
        const gain = 0.15 + 0.2 * r.float(f32);
        const pad = 0.03 + 0.08 * r.float(f32);
        for (0..len) |i| {
            const t = @as(f32, @floatFromInt(i)) / fs;
            const env = @min(1, @as(f32, @floatFromInt(@min(i, len - 1 - i))) / 480);
            bass = @sin(2 * std.math.pi * note * t) + 0.4 * @sin(4 * std.math.pi * note * t) + 0.2 * @sin(6 * std.math.pi * note * t);
            const left = @sin(2 * std.math.pi * chord * t) + @sin(2 * std.math.pi * chord * 1.5 * t);
            const right = @sin(2 * std.math.pi * chord * 1.003 * t) + @sin(2 * std.math.pi * chord * 1.26 * t);
            rest[2 * (from + i)] += env * (gain * bass + pad * left);
            rest[2 * (from + i) + 1] += env * (gain * bass + pad * right);
        }
        from += len;
    }
    return .{ .rate = sample_rate, .kick = kick, .drums = drums, .rest = rest };
}

const T = std.testing;

test "takes and sessions are reproducible and labeled consistently" {
    var a = try take(T.allocator, 5, .voice, 400, false);
    defer a.deinit(T.allocator);
    var b = try take(T.allocator, 5, .voice, 400, false);
    defer b.deinit(T.allocator);
    try T.expectEqualSlices(f32, a.audio, b.audio);
    try T.expect(a.notes.len > 3);
    for (a.notes) |n| {
        try T.expect(n.end <= 400 and n.start < n.end);
        for (a.contour[n.start..n.end]) |p| try T.expect(@abs(p - @as(f32, @floatFromInt(n.pitch))) < 3);
    }
    var s = try session(T.allocator, 1, 48000, 48000);
    defer s.deinit(T.allocator);
    var kick: f64 = 0;
    var drums: f64 = 0;
    for (s.kick, s.drums) |k, d| {
        kick += @as(f64, k) * k;
        drums += @as(f64, d) * d;
    }
    try T.expect(kick > 0 and drums > kick);
}
