//! The prototypes of the music model plan, end to end.
//!
//!   zig build music -- all DIR                 train and score everything
//!   zig build music -- pitch DIR [--take wav contour.csv]...
//!   zig build music -- voice DIR [--take wav contour.csv notes.json]...
//!   zig build music -- drums DIR [--session DIR]... [--mix-fixtures]
//!   zig build music -- kick DIR
//!   zig build music -- synth DIR
//!   zig build music -- synth4 DIR
//!   zig build music -- morph-probe DIR
//!   zig build music -- motion-probe DIR
//!   zig build music -- poly-probe DIR
//!   zig build music -- duo-probe DIR
//!   zig build music -- midi DIR in.wav out.mid [--voice] [--refine] [--bpm N]
//!   zig build music -- split DIR mix.wav OUTDIR [--kick]
//!   zig build music -- play DIR out.wav
//!
//! `DIR` holds the checkpoints and scorecard.txt. `--scale N` multiplies the
//! training steps. Without `--take` or `--session` training and scoring use
//! synthesized fixtures, whose numbers say that a pipeline works and nothing
//! about quality on recordings.
const std = @import("std");
const cl1 = @import("cl1");

const A = std.mem.Allocator;
const audio = cl1.audio;
const music = cl1.music;
const wav = audio.wav;

const Context = struct {
    gpa: A,
    io: std.Io,
    dir: std.Io.Dir,
    team: *cl1.gemm.Team,
    scale: f64 = 1,
    mix_fixtures: bool = false,
    log: std.ArrayList(u8) = .empty,

    fn say(c: *Context, comptime format: []const u8, args: anytype) !void {
        const line = try std.fmt.allocPrint(c.gpa, format ++ "\n", args);
        defer c.gpa.free(line);
        std.debug.print("{s}", .{line});
        try c.log.appendSlice(c.gpa, line);
    }
    fn steps(c: Context, n: u64) u64 {
        return @max(1, @as(u64, @intFromFloat(@round(@as(f64, @floatFromInt(n)) * c.scale))));
    }
    fn since(c: Context, began: std.Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(began.durationTo(std.Io.Clock.now(.awake, c.io)).nanoseconds)) / 1e9;
    }
    fn now(c: Context) std.Io.Timestamp {
        return std.Io.Clock.now(.awake, c.io);
    }
    fn weights(c: *Context, path: []const u8, architecture: u32) !music.net.Weights {
        var w = music.net.Weights.init(c.gpa, 1);
        errdefer w.deinit();
        w.load(c.io, c.dir, path, architecture) catch |err| {
            std.debug.print("cannot read {s} ({t}); train it first\n", .{ path, err });
            return err;
        };
        return w;
    }
};

const Takes = struct {
    list: std.ArrayList(music.fixtures.Take) = .empty,

    fn synthesize(gpa: A, style: music.fixtures.Style, seed: u64, count: usize, frames: usize, held_out: bool) !Takes {
        var t = Takes{};
        errdefer t.deinit(gpa);
        for (0..count) |i| try t.list.append(gpa, try music.fixtures.take(gpa, seed + i, style, frames, held_out));
        return t;
    }
    fn deinit(t: *Takes, gpa: A) void {
        for (t.list.items) |*take| take.deinit(gpa);
        t.list.deinit(gpa);
    }
};

// ---------------------------------------------------------------- Pitch

fn trainPitch(c: *Context, real: []const music.fixtures.Take) !void {
    var synthetic = try Takes.synthesize(c.gpa, .instrument, 1000, 60, 600, false);
    defer synthetic.deinit(c.gpa);
    var sung = try Takes.synthesize(c.gpa, .voice, 2000, 60, 600, false);
    defer sung.deinit(c.gpa);
    var all: std.ArrayList(music.fixtures.Take) = .empty;
    defer all.deinit(c.gpa);
    try all.appendSlice(c.gpa, synthetic.list.items);
    try all.appendSlice(c.gpa, sung.list.items);
    try all.appendSlice(c.gpa, real);

    const began = c.now();
    var data = try music.pitch.Data.fromTakes(c.gpa, all.items);
    defer data.deinit(c.gpa);
    var w = music.net.Weights.init(c.gpa, 101);
    defer w.deinit();
    const set = music.pitch.Train{ .steps = c.steps(1500) };
    const loss = try music.pitch.fit(c.gpa, &w, data, set, c.team);
    try w.save(c.io, c.dir, "pitch.cl1m", music.pitch.architecture);
    try c.say("Pitch: {d} parameters, {d} frames ({d} from recordings), {d} steps, loss {d:.4}, {d:.1}s", .{ w.count(), data.y.len, countFrames(real), set.steps, loss, c.since(began) });
    try scorePitch(c, &w);
}

fn countFrames(takes: []const music.fixtures.Take) usize {
    var n: usize = 0;
    for (takes) |t| n += music.pitch.Data.labeled(t);
    return n;
}

/// Learned pitch against the correlation baseline, on timbres never trained.
fn scorePitch(c: *Context, w: *music.net.Weights) !void {
    var held = try Takes.synthesize(c.gpa, .instrument, 9000, 12, 600, true);
    defer held.deinit(c.gpa);
    var truth: std.ArrayList(f32) = .empty;
    defer truth.deinit(c.gpa);
    var learned: std.ArrayList(f32) = .empty;
    defer learned.deinit(c.gpa);
    var refined: std.ArrayList(f32) = .empty;
    defer refined.deinit(c.gpa);
    var baseline: std.ArrayList(f32) = .empty;
    defer baseline.deinit(c.gpa);
    for (held.list.items) |t| {
        const found = try music.pitch.track(c.gpa, w, t.audio, c.team);
        defer c.gpa.free(found);
        const plain = try audio.pitch.track(c.gpa, t.audio, .{});
        defer c.gpa.free(plain);
        for (t.contour, found[0..t.contour.len], plain[0..t.contour.len]) |want, a, b| {
            try truth.append(c.gpa, want);
            try learned.append(c.gpa, a.pitch);
            try refined.append(c.gpa, music.pitch.refine(a.pitch, b));
            try baseline.append(c.gpa, b.pitch);
        }
    }
    for ([_]struct { name: []const u8, found: []const f32 }{ .{ .name = "learned ", .found = learned.items }, .{ .name = "refined ", .found = refined.items }, .{ .name = "baseline", .found = baseline.items } }) |row| {
        const s = try music.score.pitches(c.gpa, truth.items, row.found);
        try c.say("  held-out timbres, {s}: median {d:>5.1} cents, recall {d:>5.1}%, false voicing {d:>4.1}%, octave errors {d:.2}%", .{ row.name, s.median_cents, 100 * s.recall, 100 * s.false_voicing, 100 * s.octave });
    }
}

// ---------------------------------------------------------------- Voice

fn trainVoice(c: *Context, real: []const music.fixtures.Take) !void {
    var pw = try c.weights("pitch.cl1m", music.pitch.architecture);
    defer pw.deinit();
    // Takes Pitch never trained on, so its errors look as they will later.
    var takes = try Takes.synthesize(c.gpa, .voice, 3000, 48, 600, false);
    defer takes.deinit(c.gpa);
    var examples: std.ArrayList(music.voice.Example) = .empty;
    defer {
        for (examples.items) |*e| e.deinit(c.gpa);
        examples.deinit(c.gpa);
    }
    const began = c.now();
    for ([_][]const music.fixtures.Take{ takes.list.items, real }) |group| for (group) |t| {
        const found = try music.pitch.track(c.gpa, &pw, t.audio, c.team);
        defer c.gpa.free(found);
        try examples.append(c.gpa, try music.voice.Example.init(c.gpa, t, found[0..t.contour.len]));
    };
    var w = music.net.Weights.init(c.gpa, 202);
    defer w.deinit();
    const set = music.voice.Train{ .steps = c.steps(500) };
    const loss = try music.voice.fit(c.gpa, &w, examples.items, set, c.team);
    try w.save(c.io, c.dir, "voice.cl1m", music.voice.architecture);
    try c.say("Voice: {d} parameters, {d} takes, {d} steps, loss {d:.4}, {d:.1}s", .{ w.count(), examples.items.len, set.steps, loss, c.since(began) });
    try scoreVoice(c, &pw, &w);
}

/// Appends a take's spans as events at `offset` frames.
fn collect(gpa: A, out: *std.ArrayList(music.score.Event), spans: []const audio.notes.Span, offset: usize) !void {
    for (spans) |s| try out.append(gpa, .{ .start = offset + s.first, .end = offset + s.end, .pitch = s.note });
}

/// Plain rounding of the pitch curve: a note wherever the rounded pitch holds.
fn rounding(gpa: A, frames: []const audio.pitch.Frame) ![]audio.notes.Span {
    var out: std.ArrayList(audio.notes.Span) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < frames.len) {
        const p = @round(frames[i].pitch);
        var end = i + 1;
        while (end < frames.len and @round(frames[end].pitch) == p) end += 1;
        if (p > 0 and end - i >= 3) try out.append(gpa, .{ .first = i, .end = end, .note = @intFromFloat(p) });
        i = end;
    }
    return out.toOwnedSlice(gpa);
}

/// Voice against plain rounding and the instrument rules, on the same pitch.
fn scoreVoice(c: *Context, pw: *music.net.Weights, vw: *music.net.Weights) !void {
    var held = try Takes.synthesize(c.gpa, .voice, 9500, 12, 600, false);
    defer held.deinit(c.gpa);
    var lists: [4]std.ArrayList(music.score.Event) = @splat(.empty);
    defer for (&lists) |*l| l.deinit(c.gpa);
    var offset: usize = 0;
    var duration: usize = 0;
    for (held.list.items) |t| {
        const estimates = try music.pitch.track(c.gpa, pw, t.audio, c.team);
        defer c.gpa.free(estimates);
        const track = estimates[0..t.contour.len];
        const frames = try c.gpa.alloc(audio.pitch.Frame, track.len);
        defer c.gpa.free(frames);
        for (frames, track) |*f, e| f.* = e.frame();
        for (t.notes) |n| try lists[0].append(c.gpa, .{ .start = offset + n.start, .end = offset + n.end, .pitch = n.pitch });
        const plain = try rounding(c.gpa, frames);
        defer c.gpa.free(plain);
        try collect(c.gpa, &lists[1], plain, offset);
        const ruled = try audio.notes.segment(c.gpa, frames, .{});
        defer c.gpa.free(ruled);
        try collect(c.gpa, &lists[2], ruled, offset);
        const spans = try voiceSpans(c, vw, t.audio, track);
        defer c.gpa.free(spans);
        try collect(c.gpa, &lists[3], spans, offset);
        duration += track.len;
        offset += track.len + 100;
    }
    for ([_][]const u8{ "plain rounding  ", "instrument rules", "Voice           " }, lists[1..]) |name, list| {
        const s = try music.score.notes(c.gpa, lists[0].items, list.items, duration);
        try c.say("  held-out takes, {s}: note F1 {d:.3}, {d:>5.1} unmatched events/min ({d} missed, {d} extra of {d})", .{ name, s.f1, s.edits_per_minute, s.missed, s.extra, lists[0].items.len });
    }
}

fn voiceSpans(c: *Context, vw: *music.net.Weights, x: []const f32, track: []const music.pitch.Estimate) ![]audio.notes.Span {
    const features = try music.voice.describe(c.gpa, x[0..@min(x.len, track.len * audio.pitch.hop)], track);
    defer c.gpa.free(features);
    var events = try music.voice.infer(c.gpa, vw, features, c.team);
    defer events.deinit(c.gpa);
    return music.voice.decode(c.gpa, events, track);
}

// ---------------------------------------------------------------- Drums

const Pairs = struct {
    clips: std.ArrayList(music.drums.Clip) = .empty,

    fn deinit(p: *Pairs, gpa: A) void {
        for (p.clips.items) |*clip| {
            clip.mix.deinit(gpa);
            clip.target.deinit(gpa);
        }
        p.clips.deinit(gpa);
    }

    fn add(p: *Pairs, gpa: A, mix: []const f32, target: []const f32, rate: u32) !void {
        const a = try gpa.dupe(f32, mix);
        errdefer gpa.free(a);
        const b = try gpa.dupe(f32, target);
        errdefer gpa.free(b);
        try p.clips.append(gpa, .{ .mix = .{ .rate = rate, .channels = 2, .data = a }, .target = .{ .rate = rate, .channels = 2, .data = b } });
    }
};

const Route = enum { drums_from_mix, kick_from_drums, kick_from_mix };

const clip_samples = 96_000;

fn fixturePairs(gpa: A, route: Route, seed: u64, count: usize) !Pairs {
    var p = Pairs{};
    errdefer p.deinit(gpa);
    for (0..count) |i| {
        var s = try music.fixtures.session(gpa, seed + i, clip_samples, 48000);
        defer s.deinit(gpa);
        const mix = try gpa.alloc(f32, s.drums.len);
        defer gpa.free(mix);
        for (mix, s.drums, s.rest) |*m, d, r| m.* = d + r;
        switch (route) {
            .drums_from_mix => try p.add(gpa, mix, s.drums, s.rate),
            .kick_from_drums => try p.add(gpa, s.drums, s.kick, s.rate),
            .kick_from_mix => try p.add(gpa, mix, s.kick, s.rate),
        }
    }
    return p;
}

const Mean = struct {
    sum: f64 = 0,
    n: f64 = 0,

    fn add(m: *Mean, v: ?f64) void {
        if (v) |x| {
            m.sum += x;
            m.n += 1;
        }
    }
    fn value(m: Mean) f64 {
        return if (m.n == 0) 0 else m.sum / m.n;
    }
};

/// Signal-to-error of the target and of the remainder, averaged per clip.
fn both(gpa: A, clip: music.drums.Clip, estimate: wav.Sound, target: *Mean, rest: *Mean) !void {
    var r = try audio.stems.remainder(gpa, clip.mix, estimate);
    defer r.deinit(gpa);
    var want = try audio.stems.remainder(gpa, clip.mix, clip.target);
    defer want.deinit(gpa);
    target.add(audio.stems.score(clip.target.data, estimate.data));
    rest.add(audio.stems.score(want.data, r.data));
}

const Estimator = union(enum) {
    passthrough,
    half,
    oracle,
    model: struct { weights: *music.net.Weights, head: music.drums.Head },

    fn run(e: Estimator, c: *Context, clip: music.drums.Clip) !wav.Sound {
        return switch (e) {
            .passthrough => wav.Sound.scaled(c.gpa, clip.mix, 1),
            .half => wav.Sound.scaled(c.gpa, clip.mix, 0.5),
            .oracle => audio.stems.oracle(c.gpa, clip.mix, clip.target),
            .model => |m| music.drums.separate(c.gpa, m.weights, m.head, clip.mix, 64, c.team),
        };
    }
};

fn scoreSeparation(c: *Context, name: []const u8, e: Estimator, held: []const music.drums.Clip) !void {
    var target = Mean{};
    var rest = Mean{};
    for (held) |clip| {
        var estimate = try e.run(c, clip);
        defer estimate.deinit(c.gpa);
        try both(c.gpa, clip, estimate, &target, &rest);
    }
    try c.say("  held-out clips, {s}: target {d:>6.2} dB, remainder {d:>6.2} dB", .{ name, target.value(), rest.value() });
}

/// Trains one separator on `clips` and saves it.
fn separator(c: *Context, path: []const u8, head: music.drums.Head, clips: []const music.drums.Clip, steps: u64, label: []const u8) !void {
    var w = music.net.Weights.init(c.gpa, 303);
    defer w.deinit();
    const began = c.now();
    const loss = try music.drums.fit(c.gpa, &w, head, clips, .{ .steps = c.steps(steps), .generated = if (c.mix_fixtures) fixture_count else 0 }, c.team);
    try c.say("{s}: {d} parameters, {d} clips, {d} steps, spectral error {d:.4}, {d:.1}s", .{ label, w.count(), clips.len, c.steps(steps), loss, c.since(began) });
    try w.save(c.io, c.dir, path, if (head == .real) music.drums.architecture_real else music.drums.architecture_complex);
}

const fixture_count = 32;

fn trainDrums(c: *Context, sessions: []const []const u8) !void {
    var train = try fixturePairs(c.gpa, .drums_from_mix, 4000, if (sessions.len == 0 or c.mix_fixtures) fixture_count else 0);
    defer train.deinit(c.gpa);
    for (sessions) |path| {
        var dir = try std.Io.Dir.cwd().openDir(c.io, path, .{});
        defer dir.close(c.io);
        var s = try audio.stems.Session.open(c.gpa, c.io, dir);
        defer s.deinit(c.gpa);
        try s.checkTraining();
        if (s.mix.frames() < 32768) return error.ShortTake;
        try train.add(c.gpa, s.mix.data, s.drums.data, s.rate);
    }
    if (c.mix_fixtures) try c.say("Alternating generated clips ({d}) and supplied sessions ({d})", .{ fixture_count, sessions.len });
    var held = try fixturePairs(c.gpa, .drums_from_mix, 9700, 4);
    defer held.deinit(c.gpa);
    // The two heads get the same data, steps and loss.
    try separator(c, "drums-spectral.cl1m", .real, train.clips.items, 400, "Drums (real head)");
    try separator(c, "drums-complex.cl1m", .complex, train.clips.items, 400, "Drums (complex head)");
    {
        var w = try c.weights("drums-spectral.cl1m", music.drums.architecture_real);
        defer w.deinit();
        const began = c.now();
        const steps = c.steps(60);
        const t = try music.drums.fineTune(c.gpa, &w, .real, train.clips.items, 32768, .{ .steps = steps, .rate = 2e-4, .generated = if (c.mix_fixtures) fixture_count else 0 }, c.team);
        try c.say("  waveform fine-tune of the real head, {d} steps: loss {d:.4} -> {d:.4}, {d:.1}s", .{ steps, t.first, t.last, c.since(began) });
        try w.save(c.io, c.dir, "drums.cl1m", music.drums.architecture_real);
    }
    var spectral = try c.weights("drums-spectral.cl1m", music.drums.architecture_real);
    defer spectral.deinit();
    var real = try c.weights("drums.cl1m", music.drums.architecture_real);
    defer real.deinit();
    var complex = try c.weights("drums-complex.cl1m", music.drums.architecture_complex);
    defer complex.deinit();
    try scoreSeparation(c, "mix passthrough ", .passthrough, held.clips.items);
    try scoreSeparation(c, "half gain       ", .half, held.clips.items);
    try scoreSeparation(c, "real head       ", .{ .model = .{ .weights = &spectral, .head = .real } }, held.clips.items);
    try scoreSeparation(c, "complex head    ", .{ .model = .{ .weights = &complex, .head = .complex } }, held.clips.items);
    try scoreSeparation(c, "real, fine-tuned", .{ .model = .{ .weights = &real, .head = .real } }, held.clips.items);
    try scoreSeparation(c, "oracle real mask", .oracle, held.clips.items);
}

// ---------------------------------------------------------------- Kick

/// RMS of the estimate where the true kick is silent, against the mix.
fn leakage(clip: music.drums.Clip, estimate: wav.Sound) ?f64 {
    const block = 2 * 480;
    var leaked: f64 = 0;
    var total: f64 = 0;
    var at: usize = 0;
    while (at + block <= estimate.data.len) : (at += block) {
        var present: f32 = 0;
        for (clip.target.data[at..][0..block]) |v| present = @max(present, @abs(v));
        if (present > 1e-3) continue;
        for (estimate.data[at..][0..block], clip.mix.data[at..][0..block]) |e, m| {
            leaked += @as(f64, e) * e;
            total += @as(f64, m) * m;
        }
    }
    return if (total == 0) null else 10 * std.math.log10((leaked + 1e-12) / total);
}

/// The plan's routing experiment, K1 to K4, on the same held-out clips.
fn kickExperiment(c: *Context) !void {
    var drums = try c.weights("drums.cl1m", music.drums.architecture_real);
    defer drums.deinit();
    var bus = try fixturePairs(c.gpa, .kick_from_drums, 5000, 32);
    defer bus.deinit(c.gpa);
    var mix = try fixturePairs(c.gpa, .kick_from_mix, 5000, 32);
    defer mix.deinit(c.gpa);
    try separator(c, "kick-bus.cl1m", .real, bus.clips.items, 300, "Kick K1 (true drum bus -> kick)");
    try separator(c, "kick.cl1m", .real, mix.clips.items, 300, "Kick K3 (mix -> kick)");

    // K4 learns from estimates of clips the drum model never saw.
    var fresh = try fixturePairs(c.gpa, .kick_from_mix, 6000, 24);
    defer fresh.deinit(c.gpa);
    var estimated = Pairs{};
    defer estimated.deinit(c.gpa);
    for (fresh.clips.items) |clip| {
        var d = try music.drums.separate(c.gpa, &drums, .real, clip.mix, 64, c.team);
        defer d.deinit(c.gpa);
        try estimated.add(c.gpa, d.data, clip.target.data, d.rate);
    }
    {
        var w = try c.weights("kick-bus.cl1m", music.drums.architecture_real);
        defer w.deinit();
        // Loading is lazy: build once so that training starts from K1.
        var warm = try music.drums.separate(c.gpa, &w, .real, fresh.clips.items[0].mix, 64, c.team);
        warm.deinit(c.gpa);
        _ = try music.drums.fit(c.gpa, &w, .real, estimated.clips.items, .{ .steps = c.steps(150), .rate = 5e-4 }, c.team);
        try w.save(c.io, c.dir, "kick-adapted.cl1m", music.drums.architecture_real);
    }

    var k1 = try c.weights("kick-bus.cl1m", music.drums.architecture_real);
    defer k1.deinit();
    var k3 = try c.weights("kick.cl1m", music.drums.architecture_real);
    defer k3.deinit();
    var k4 = try c.weights("kick-adapted.cl1m", music.drums.architecture_real);
    defer k4.deinit();
    var held_mix = try fixturePairs(c.gpa, .kick_from_mix, 9800, 4);
    defer held_mix.deinit(c.gpa);
    var held_bus = try fixturePairs(c.gpa, .kick_from_drums, 9800, 4);
    defer held_bus.deinit(c.gpa);
    const Row = struct { name: []const u8, weights: *music.net.Weights, input: enum { bus, estimate, mix } };
    for ([_]Row{
        .{ .name = "K1 true bus      ", .weights = &k1, .input = .bus },
        .{ .name = "K2 estimated bus ", .weights = &k1, .input = .estimate },
        .{ .name = "K3 direct        ", .weights = &k3, .input = .mix },
        .{ .name = "K4 adapted       ", .weights = &k4, .input = .estimate },
    }) |row| {
        var sdr = Mean{};
        var leak = Mean{};
        for (held_mix.clips.items, held_bus.clips.items) |m, b| {
            var input = switch (row.input) {
                .bus => try wav.Sound.scaled(c.gpa, b.mix, 1),
                .mix => try wav.Sound.scaled(c.gpa, m.mix, 1),
                .estimate => try music.drums.separate(c.gpa, &drums, .real, m.mix, 64, c.team),
            };
            defer input.deinit(c.gpa);
            var kick = try music.drums.separate(c.gpa, row.weights, .real, input, 64, c.team);
            defer kick.deinit(c.gpa);
            sdr.add(audio.stems.score(m.target.data, kick.data));
            // A replacement prints mix - kick, so leakage is against the mix.
            leak.add(leakage(m, kick));
        }
        try c.say("  {s}: kick {d:>6.2} dB, leakage in kick-free spans {d:>6.1} dB of the mix", .{ row.name, sdr.value(), leak.value() });
    }
}

// ---------------------------------------------------------------- Synth

fn trainSynth(c: *Context) !void {
    var w = music.net.Weights.init(c.gpa, 404);
    defer w.deinit();
    const began = c.now();
    const set = music.synth.Train{ .steps = c.steps(4000) };
    const loss = try music.synth.fit(c.gpa, &w, set, c.team);
    try w.save(c.io, c.dir, "synth.cl1m", music.synth.architecture);
    try c.say("Synth: {d} parameters, {d} steps, loss {d:.4}, {d:.1}s", .{ w.count(), set.steps, loss, c.since(began) });
    const controller = try music.synth.Controller.init(c.gpa, &w);
    var table = try music.synth.Table.init(c.gpa);
    defer table.deinit(c.gpa);
    const err = music.synth.heldError(&controller, table);
    try c.say("  log-domain RMS error on unseen controls: network {d:.3} ({d} numbers), lookup table {d:.3} ({d} numbers)", .{ err.network, w.count(), err.table, music.synth.Table.entries * music.synth.outputs });
    for ([_]usize{ 1, 4, 8 }) |voices| {
        const t = try music.synth.timing(c.io, c.gpa, &controller, voices, 20_000);
        try c.say("  {d} voice(s), 64-sample blocks: p99.9 {d:.1} us, worst {d:.1} us, budget {d:.0} us (render cost only, no audio callback)", .{ voices, t.p999_us, t.worst_us, t.budget_us });
    }
    try play(c, "synth-demo.wav", true);
}

/// A short phrase through the controller, as a float WAV.
fn play(c: *Context, path: []const u8, replace: bool) !void {
    var w = try c.weights("synth.cl1m", music.synth.architecture);
    defer w.deinit();
    const controller = try music.synth.Controller.init(c.gpa, &w);
    const rate = music.synth.sample_rate;
    var events: std.ArrayList(music.synth.Event) = .empty;
    defer events.deinit(c.gpa);
    for ([_]f32{ 33, 33, 40, 36, 31, 33 }, 0..) |pitch, i| {
        const at = i * rate / 3 + 37;
        try events.append(c.gpa, .{ .at = at, .kind = .{ .wheel = @as(f32, @floatFromInt(i)) / 6 } });
        try events.append(c.gpa, .{ .at = at, .kind = .{ .on = .{ .pitch = pitch, .velocity = if (i % 2 == 0) 0.95 else 0.6 } } });
        try events.append(c.gpa, .{ .at = at + rate / 4, .kind = .off });
    }
    const out = try c.gpa.alloc(f32, rate * 5 / 2);
    defer c.gpa.free(out);
    var voice = music.synth.Voice{ .controller = &controller };
    var queue: []const music.synth.Event = events.items;
    var at: usize = 0;
    while (at < out.len) : (at += 64) voice.render(out[at..@min(out.len, at + 64)], &queue);
    if (replace) c.dir.deleteFile(c.io, path) catch |err| if (err != error.FileNotFound) return err;
    try wav.save(c.gpa, c.io, c.dir, path, .{ .rate = rate, .channels = 1, .data = out });
}

// ---------------------------------------------------------------- Use

fn transcribe(c: *Context, in: []const u8, out: []const u8, use_voice: bool, bpm: f64, refine: bool) !void {
    var pw = try c.weights("pitch.cl1m", music.pitch.architecture);
    defer pw.deinit();
    const cwd = std.Io.Dir.cwd();
    var sound = try wav.load(c.gpa, c.io, cwd, in);
    defer sound.deinit(c.gpa);
    const mono = try c.gpa.alloc(f32, sound.frames());
    defer c.gpa.free(mono);
    sound.channel(0, mono);
    const x = try audio.resample.resample(c.gpa, mono, sound.rate, audio.pitch.rate);
    defer c.gpa.free(x);
    const track = try music.pitch.track(c.gpa, &pw, x, c.team);
    defer c.gpa.free(track);
    const frames = try c.gpa.alloc(audio.pitch.Frame, track.len);
    defer c.gpa.free(frames);
    for (frames, track) |*f, e| f.* = e.frame();
    // Keep Voice features consistent with the checkpoint it trained on.
    if (refine) for (frames, 0..) |*frame, m| {
        if (frame.pitch > 0) frame.pitch = music.pitch.refine(frame.pitch, audio.pitch.analyze(x, m * audio.pitch.hop, .{}));
    };
    const spans = if (use_voice) spans: {
        var vw = try c.weights("voice.cl1m", music.voice.architecture);
        defer vw.deinit();
        break :spans try voiceSpans(c, &vw, x, track);
    } else try audio.notes.segment(c.gpa, frames, .{});
    defer c.gpa.free(spans);
    var played = try audio.notes.perform(c.gpa, frames, spans, sound.rate, sound.frames(), .{});
    defer played.deinit(c.gpa);
    const file = try audio.midi.write(c.gpa, .{ .rate = sound.rate, .tempo = &.{try .bpm(0, bpm)}, .notes = played.notes, .bends = played.bends });
    defer c.gpa.free(file);
    try cwd.writeFile(c.io, .{ .sub_path = out, .data = file, .flags = .{ .exclusive = true } });
    try c.say("{d} notes, {d} bend frames clipped, written to {s}", .{ played.notes.len, played.clipped, out });
}

fn split(c: *Context, in: []const u8, out_path: []const u8, kick: bool) !void {
    var w = try c.weights(if (kick) "kick.cl1m" else "drums.cl1m", music.drums.architecture_real);
    defer w.deinit();
    const cwd = std.Io.Dir.cwd();
    var mix = try wav.load(c.gpa, c.io, cwd, in);
    defer mix.deinit(c.gpa);
    if (mix.rate != 48000) return error.SampleRate;
    var estimate = try music.drums.separate(c.gpa, &w, .real, mix, 64, c.team);
    defer estimate.deinit(c.gpa);
    var rest = try audio.stems.remainder(c.gpa, mix, estimate);
    defer rest.deinit(c.gpa);
    var out = try cwd.openDir(c.io, out_path, .{});
    defer out.close(c.io);
    try wav.save(c.gpa, c.io, out, if (kick) "kick.wav" else "drums.wav", estimate);
    try wav.save(c.gpa, c.io, out, "rest.wav", rest);
    try c.say("written to {s}", .{out_path});
}

// ---------------------------------------------------------------- Main

const usage =
    \\usage: all|pitch|voice|drums|kick|synth|synth2|patch-fixture|synth3|synth4 DIR [--scale N] [--take ...] [--session DIR] [--mix-fixtures]
    \\       midi DIR in.wav out.mid [--voice] [--refine] [--bpm N]
    \\       split DIR mix.wav OUTDIR [--kick]
    \\       score-pitch DIR
    \\       play DIR out.wav
    \\       morph-probe|motion-probe|poly-probe|duo-probe DIR
    \\
;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const gpa = init.gpa;
    const io = init.io;
    if (args.len < 3) {
        std.debug.print(usage, .{});
        return error.BadArgument;
    }
    const command = args[1];
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, args[2]);
    var dir = try cwd.openDir(io, args[2], .{});
    defer dir.close(io);
    var team: cl1.gemm.Team = undefined;
    try team.start(io, @min(8, std.Thread.getCpuCount() catch 1));
    defer team.deinit();
    var c = Context{ .gpa = gpa, .io = io, .dir = dir, .team = &team };
    defer c.log.deinit(gpa);

    var rest: std.ArrayList([]const u8) = .empty;
    defer rest.deinit(gpa);
    var sessions: std.ArrayList([]const u8) = .empty;
    defer sessions.deinit(gpa);
    var takes = Takes{};
    defer takes.deinit(gpa);
    var use_voice = false;
    var kick = false;
    var refine = false;
    var bpm: f64 = 120;
    var i: usize = 3;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const left = args.len - i - 1;
        if (std.mem.eql(u8, a, "--voice")) {
            use_voice = true;
        } else if (std.mem.eql(u8, a, "--refine")) {
            refine = true;
        } else if (std.mem.eql(u8, a, "--kick")) {
            kick = true;
        } else if (std.mem.eql(u8, a, "--bpm") and left >= 1) {
            i += 1;
            bpm = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, a, "--scale") and left >= 1) {
            i += 1;
            c.scale = try std.fmt.parseFloat(f64, args[i]);
            if (!(c.scale > 0 and c.scale <= 1000)) return error.BadArgument;
        } else if (std.mem.eql(u8, a, "--mix-fixtures")) {
            c.mix_fixtures = true;
        } else if (std.mem.eql(u8, a, "--session") and left >= 1) {
            i += 1;
            try sessions.append(gpa, args[i]);
        } else if (std.mem.eql(u8, a, "--take") and left >= 2) {
            const needs_notes = std.mem.eql(u8, command, "voice") or std.mem.eql(u8, command, "all");
            if (needs_notes and (left < 3 or std.mem.startsWith(u8, args[i + 3], "--"))) return error.MissingNotes;
            const notes: ?[]const u8 = if (needs_notes) args[i + 3] else null;
            try takes.list.append(gpa, try music.labels.load(gpa, io, cwd, args[i + 1], args[i + 2], notes));
            i += if (notes != null) 3 else 2;
        } else if (std.mem.startsWith(u8, a, "--")) {
            std.debug.print(usage, .{});
            return error.BadArgument;
        } else try rest.append(gpa, a);
    }
    const all = std.mem.eql(u8, command, "all");
    if (refine and !std.mem.eql(u8, command, "midi")) return error.BadArgument;
    if (c.mix_fixtures and (!std.mem.eql(u8, command, "drums") or sessions.items.len == 0)) return error.BadArgument;
    var ran = false;
    if (all or std.mem.eql(u8, command, "pitch")) {
        try trainPitch(&c, takes.list.items);
        ran = true;
    }
    if (all or std.mem.eql(u8, command, "voice")) {
        try trainVoice(&c, takes.list.items);
        ran = true;
    }
    if (all or std.mem.eql(u8, command, "drums")) {
        try trainDrums(&c, sessions.items);
        ran = true;
    }
    if (all or std.mem.eql(u8, command, "kick")) {
        try kickExperiment(&c);
        ran = true;
    }
    if (all or std.mem.eql(u8, command, "synth")) {
        try trainSynth(&c);
        ran = true;
    }
    if (std.mem.eql(u8, command, "synth2")) {
        try trainS2(&c);
        ran = true;
    }
    if (std.mem.eql(u8, command, "patch-fixture")) return music.synth.instrument.fixture(gpa, io, dir);
    if (std.mem.eql(u8, command, "synth3")) {
        try trainS3(&c);
        ran = true;
    }
    if (std.mem.eql(u8, command, "synth4")) {
        try trainS4(&c);
        ran = true;
    }
    if (std.mem.eql(u8, command, "duo-probe")) return probeDuo(&c);
    if (std.mem.eql(u8, command, "poly-probe")) return probePoly(&c);
    if (std.mem.eql(u8, command, "motion-probe")) return probeMotion(&c);
    if (std.mem.eql(u8, command, "morph-probe")) return probeMorph(&c);
    if (ran) {
        const name = if (all) "scorecard.txt" else try std.fmt.allocPrint(init.arena.allocator(), "scorecard-{s}.txt", .{command});
        try dir.writeFile(io, .{ .sub_path = name, .data = c.log.items });
    } else if (std.mem.eql(u8, command, "score-pitch") and rest.items.len == 0) {
        var pw = try c.weights("pitch.cl1m", music.pitch.architecture);
        defer pw.deinit();
        try scorePitch(&c, &pw);
    } else if (std.mem.eql(u8, command, "midi") and rest.items.len == 2) {
        try transcribe(&c, rest.items[0], rest.items[1], use_voice, bpm, refine);
    } else if (std.mem.eql(u8, command, "split") and rest.items.len == 2) {
        try split(&c, rest.items[0], rest.items[1], kick);
    } else if (std.mem.eql(u8, command, "play") and rest.items.len == 1) {
        try play(&c, rest.items[0], false);
    } else {
        std.debug.print(usage, .{});
        return error.BadArgument;
    }
}

fn trainS2(c: *Context) !void {
    const synth = music.synth;
    const s2 = synth.temporal;
    var base = try c.weights("synth.cl1m", synth.architecture);
    defer base.deinit();
    if (base.pending.len != 2466) return error.Architecture;
    const controller = try synth.Controller.init(c.gpa, &base);
    var w = music.net.Weights.init(c.gpa, 405);
    defer w.deinit();
    const steps = c.steps(3000);
    const start = c.now();
    try s2.fit(c.gpa, &w, &controller, steps, c.team);
    try w.save(c.io, c.dir, "synth2.cl1m", s2.architecture);
    try c.say("S2, 2466 frozen + {d} learned parameters, {d} steps, {d:.1}s", .{ w.count(), steps, c.since(start) });
    var loaded = try c.weights("synth2.cl1m", s2.architecture);
    defer loaded.deinit();
    const m = try s2.Model.decode(&loaded);
    for (s2.score(&m)) |row| try c.say("{s} sequence log RMS, S1 {d:.5}, S2 {d:.5}, S2 reset each step {d:.5}", .{ row.name, row.s1, row.s2, row.reset });
    for ([_]usize{ 1, 4, 8 }) |n| {
        const t = try synth.timeModel(c.io, c.gpa, &m.base, &m, n, 20000);
        try c.say("{d} voices, 64 frames, p99.9 {d:.1} us, worst {d:.1} us, budget {d:.1} us", .{ n, t.p999_us, t.worst_us, t.budget_us });
    }
}

fn trainS3(c: *Context) !void {
    const s3 = music.synth.instrument;
    var data = try s3.Dataset.load(c.gpa, c.io, c.dir);
    defer data.deinit(c.gpa);
    var w = music.net.Weights.init(c.gpa, 406);
    defer w.deinit();
    const steps = c.steps(4000);
    try s3.fit(c.gpa, &w, data, steps, c.team);
    try w.save(c.io, c.dir, "synth3.cl1m", s3.architecture);
    var loaded = try c.weights("synth3.cl1m", s3.architecture);
    defer loaded.deinit();
    const m = try music.synth.Controller.init(c.gpa, &loaded);
    try c.say("S3 {d} weights, {d} steps, {d} training frames", .{ w.count(), steps, data.train.items.len });
    for ([_]bool{ true, false }) |known| {
        const r = try s3.score(c.gpa, data, &m, known);
        if (r.notes == 0) continue;
        try c.say("{d} held-out notes with {s} velocity, absolute amplitude RMSE, lookup {d:.7}, controller {d:.7}, reanalyzed playback {d:.7}", .{ r.notes, if (known) "seen" else "unseen", r.lookup, r.controller, r.playback });
    }
}

fn trainS4(c: *Context) !void {
    const m = music.morph;
    var w = music.net.Weights.init(c.gpa, 407);
    defer w.deinit();
    const steps = c.steps(6000);
    const start = c.now();
    try music.morph_train.fit(c.gpa, &w, steps, c.team);
    try w.save(c.io, c.dir, "synth4.cl1m", m.architecture);
    var loaded = try c.weights("synth4.cl1m", m.architecture);
    defer loaded.deinit();
    const model = try m.Model.decode(loaded.pending);
    try c.say("S4, {d} parameters, {d} steps, {d:.2}s", .{ w.count(), steps, c.since(start) });
    const scores = music.morph_train.score(&model);
    const names = [_][]const u8{ "VA", "WT", "FM", "VA+WT", "VA+FM", "WT+FM", "triple", "interior", "linear oracle vs hybrid target" };
    for (names, scores.snr) |name, value| try c.say("{s} signed Fourier SNR {d:.2} dB", .{ name, value });
    try c.say("Largest L2 step over 4096 color increments {d:.6}", .{scores.worst_step});
}

// One constant A3 test tone. Only the oscillator controls move.
fn probeMorph(c: *Context) !void {
    const m = music.morph;
    var loaded = try c.weights("synth4.cl1m", m.architecture);
    defer loaded.deinit();
    if (loaded.extra.len != 0) return error.Architecture;
    const model = try m.Model.decode(loaded.pending);
    const rate = 48000;
    const segment = 2 * rate;
    const anchors = [_][4]f32{
        .{ 1, 0, 0, 0.25 },             .{ 0, 1, 0, 0.70 },             .{ 0, 0, 1, 0.52 }, .{ 1, 0, 0, 0.8 },
        .{ 0.333, 0.333, 0.334, 0.25 }, .{ 0.333, 0.333, 0.334, 0.95 },
    };
    const stop = (anchors.len - 1) * segment;
    const data = try c.gpa.alloc(f32, stop + rate / 4);
    defer c.gpa.free(data);
    var v = try m.Voice.init(&model, rate, 0);
    v.apply(.{ .at = 0, .kind = .{ .on = .{ .pitch = 57, .velocity = 0.7 } } });
    var none: []const m.Event = &.{};
    var j: usize = 0;
    while (j < stop) : (j += m.period) {
        const i = j / segment;
        const t = @as(f32, @floatFromInt(j % segment)) / segment;
        const u = t * t * (3 - 2 * t);
        var p: [4]f32 = undefined;
        for (&p, anchors[i], anchors[i + 1]) |*o, x, y| o.* = x + (y - x) * u;
        v.apply(.{ .at = j, .kind = .{ .patch = .{ .analog = p[0], .table = p[1], .fm = p[2], .color = p[3] } } });
        v.render(data[j..][0..m.period], &none);
    }
    v.apply(.{ .at = stop, .kind = .off });
    v.render(data[stop..], &none);
    for (data) |x| if (!std.math.isFinite(x) or @abs(x) > 0.66) return error.BadRender;
    try wav.save(c.gpa, c.io, c.dir, "S4-sweep.wav", .{ .rate = rate, .channels = 1, .data = data });
}

// Compare the same sustained A3 through four two-second path cycles.
fn probeMotion(c: *Context) !void {
    const m = music.morph;
    var loaded = try c.weights("synth4.cl1m", m.architecture);
    defer loaded.deinit();
    if (loaded.extra.len != 0) return error.Architecture;
    const model = try m.Model.decode(loaded.pending);
    var path = music.motion.Path{};
    for ([_]music.motion.Point{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } }) |point| try path.append(point);
    const rate = 48000;
    const cycle = 2 * rate;
    const stop = 4 * cycle;
    const data = try c.gpa.alloc(f32, stop + rate / 4);
    defer c.gpa.free(data);
    var voice = try m.Voice.init(&model, rate, 0);
    var tr = music.motion.Transport{};
    try tr.tempo(120, 4);
    voice.apply(.{ .at = 0, .kind = .{ .on = .{ .pitch = 57, .velocity = 0.7 } } });
    var none: []const m.Event = &.{};
    var at: usize = 0;
    while (at < stop) {
        const section = at / cycle;
        const len = @min(tr.available(), stop - at);
        const point = path.at(tr.cycles, if (section == 3) .bounce else .loop, section == 1);
        _ = tr.tick(len, rate);
        voice.apply(.{ .at = at, .kind = .{ .patch = .{
            .analog = point[0],
            .table = point[1],
            .fm = point[2],
            .brightness = 0.46,
            .resonance = if (section == 0) 0 else 0.9,
            .fm_mix = if (section >= 2) 0.47 else 0,
            .fm_ratio = if (section == 3) 5 else 3,
            .fm_index = 3.4,
        } } });
        voice.render(data[at..][0..len], &none);
        at += len;
    }
    voice.apply(.{ .at = stop, .kind = .off });
    voice.render(data[stop..], &none);
    for (data) |x| if (!std.math.isFinite(x) or @abs(x) > 0.66) return error.BadRender;
    try wav.save(c.gpa, c.io, c.dir, "S4.1-motion.wav", .{ .rate = rate, .channels = 1, .data = data });
}

// A sustained four-note voicing comparing locked motion, spread, then MPE.
fn probePoly(c: *Context) !void {
    const m = music.morph;
    var loaded = try c.weights("synth4.cl1m", m.architecture);
    defer loaded.deinit();
    if (loaded.extra.len != 0) return error.Architecture;
    const model = try m.Model.decode(loaded.pending);
    const cache = try c.gpa.create(m.Cache);
    defer c.gpa.destroy(cache);
    cache.build(&model);
    const sr = 48000;
    var rack = try music.poly.Rack.init(&model, cache, sr);
    for ([_]music.motion.Point{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } }) |pt| try rack.path.append(pt);
    rack.patch(.{ .color = 0.42, .brightness = 0.8, .resonance = 0.23 });
    rack.expression(false, 0);
    try rack.play(.loop, false, 120, 4, true);
    const pitches = [_]u8{ 48, 55, 63, 70 };
    for (pitches, 0..) |note, i| rack.midi(@intCast(145 + i), note, @intCast(64 + i * 17));
    const stop = sr * 8;
    const data = try c.gpa.alloc(f32, stop + sr / 4);
    defer c.gpa.free(data);
    var j: usize = 0;
    while (j < stop) : (j += 64) {
        if (j == sr * 2) rack.expression(true, 0.85);
        if (j >= sr * 4) {
            const t = @as(f64, @floatFromInt(j - sr * 4)) / sr;
            const u = 0.5 - 0.5 * @cos(t * std.math.pi);
            const wheel: u16 = @intFromFloat(8192 + 341 * u);
            rack.midi(0xe4, @intCast(wheel & 127), @intCast(wheel >> 7));
            rack.midi(0xd2, @intFromFloat(127 * u), 0);
            rack.midi(0xb3, 74, @intFromFloat(64 + 63 * @sin(t * std.math.pi)));
        }
        rack.render(data[j..][0..64]);
    }
    for (pitches, 0..) |note, i| rack.midi(@intCast(129 + i), note, 0);
    rack.render(data[stop..]);
    for (data) |v| if (!std.math.isFinite(v) or @abs(v) >= 0.98) return error.BadRender;
    try wav.save(c.gpa, c.io, c.dir, "S4.2-expression.wav", .{ .rate = sr, .channels = 1, .data = data });
}

// Four isolated A3 comparisons with the same pitch, velocity and duration.
fn probeDuo(c: *Context) !void {
    const m = music.morph;
    var loaded = try c.weights("synth4.cl1m", m.architecture);
    defer loaded.deinit();
    if (loaded.extra.len != 0) return error.Architecture;
    const model = try m.Model.decode(loaded.pending);
    const cache = try c.gpa.create(m.Cache);
    defer c.gpa.destroy(cache);
    cache.build(&model);
    const fx = try c.gpa.create(music.space.Space);
    defer c.gpa.destroy(fx);
    fx.* = .{};
    const sr = 48000;
    const duration = 3 * sr;
    const examples = [_]struct { a: m.Patch, b: m.duo.Patch, width: f32, echo: f32 }{
        .{ .a = .{ .analog = 0.4, .table = 0.45, .fm = 0.15, .color = 0.32, .interaction = 0.93, .brightness = 0.78 }, .b = .{ .b = .{ .analog = 0, .table = 0.92, .fm = 0.08, .color = 0.65 }, .balance = 0.43, .tune = 0.09, .orbit = 0.78, .speed = 0.17, .attack = 0.08, .decay = 0.72, .sustain = 0.78, .release = 0.86 }, .width = 0.62, .echo = 0.23 },
        .{ .a = .{ .analog = 0.76, .table = 0.15, .fm = 0.09, .color = 0.58, .interaction = 0.85, .brightness = 0.92 }, .b = .{ .b = .{ .analog = 0.69, .table = 0.31, .color = 0.74 }, .balance = 0.76, .tune = 16.35, .sync = true, .orbit = 0.57, .speed = 0.66, .fold = 0.2, .attack = 0.007, .decay = 0.46, .sustain = 0.56, .release = 0.21 }, .width = 0.18, .echo = 0.21 },
        .{ .a = .{ .analog = 0.68, .table = 0.22, .fm = 0.1, .color = 0.34, .interaction = 0.88, .brightness = 0.79 }, .b = .{ .b = .{ .analog = 0.58, .table = 0.42, .color = 0.45 }, .balance = 0.18, .tune = -12, .speed = 0.83, .pulse = 0.76, .width = 0.46, .pwm = 0.79, .attack = 0.01, .decay = 0.3, .sustain = 0.7, .release = 0.44 }, .width = 0.64, .echo = 0.25 },
        .{ .a = .{ .analog = 0.08, .table = 0.7, .fm = 0.22, .color = 0.56, .interaction = 0.84, .brightness = 0.9 }, .b = .{ .b = .{ .analog = 0, .table = 0.76, .fm = 0.24, .color = 0.28 }, .balance = 0.2, .tune = 12.04, .orbit = 0.21, .speed = 0.34, .metal = 0.64, .ratio = 1.414, .index = 2.7, .attack = 0.003, .decay = 1.65, .sustain = 0.08, .release = 1.35 }, .width = 0.15, .echo = 0.3 },
    };
    const data = try c.gpa.alloc(f32, 2 * duration * examples.len);
    defer c.gpa.free(data);
    var left: [128]f32 = undefined;
    var right: [128]f32 = undefined;
    for (examples, 0..) |e, i| {
        var rack = try music.poly.Rack.init(&model, cache, sr);
        rack.patch(e.a);
        rack.layer(e.b);
        rack.key(57, 0.85);
        fx.reset();
        fx.set(e.width, e.echo);
        var j: usize = 0;
        while (j < duration) : (j += 128) {
            if (j == sr * 2) rack.key(57, 0);
            rack.render(&left);
            fx.process(&left, &right, sr, 120);
            for (left, right, 0..) |l, r, k| {
                const a = 2 * (i * duration + j + k);
                const fade = @min(1, @as(f32, @floatFromInt(duration - 1 - j - k)) / 2400);
                data[a] = l * fade;
                data[a + 1] = r * fade;
            }
        }
    }
    for (data) |x| if (!std.math.isFinite(x) or @abs(x) >= 0.98) return error.BadRender;
    try wav.save(c.gpa, c.io, c.dir, "S4.3-stereo.wav", .{ .rate = sr, .channels = 2, .data = data });
}
