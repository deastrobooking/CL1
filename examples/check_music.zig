//! Developer release smoke test. Read only the selected local models.
const std = @import("std");
const api = @import("cl1_inference");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 3 and std.mem.eql(u8, args[2], "--synth2")) return checkSynth(init, args[1], api.Synth);
    if (args.len == 3 and std.mem.eql(u8, args[2], "--synth3")) return checkSynth(init, args[1], api.Instrument);
    if (args.len == 3 and std.mem.eql(u8, args[2], "--synth5")) return checkFlagship(init, args[1]);
    if (args.len == 3 and std.mem.eql(u8, args[2], "--synth4")) return checkMorph(init, args[1]);
    if (args.len != 2) return error.ExpectedModelDirectory;
    const a = init.gpa;
    var folder = try std.Io.Dir.cwd().openDir(init.io, args[1], .{});
    defer folder.close(init.io);
    const p = try folder.readFileAlloc(init.io, "pitch.cl1m", a, .limited(64 << 20));
    defer a.free(p);
    const v = try folder.readFileAlloc(init.io, "voice.cl1m", a, .limited(64 << 20));
    defer a.free(v);
    const d = try folder.readFileAlloc(init.io, "drums.cl1m", a, .limited(64 << 20));
    defer a.free(d);

    const tone = try a.alloc(f32, 48000);
    defer a.free(tone);
    @memset(tone, 0);
    for (4800..43200) |i| tone[i] = 0.3 * @sin(@as(f32, @floatFromInt(i)) * (2 * std.math.pi * 220 / 48000.0));
    for ([_]?[]const u8{ null, v }) |voice| {
        var result = try api.transcribe(a, tone, 48000, .{ .pitch_model = p, .voice_model = voice, .refine = true });
        defer result.deinit(a);
        if (result.notes.len == 0) return error.MissedTone;
        for (result.notes) |note| {
            if (note.pitch != 57 or note.start >= note.end or note.end > tone.len) return error.BadNote;
        }
        std.debug.print("{s} passed, {d} notes at MIDI 57\n", .{ if (voice == null) "Pitch" else "Voice", result.notes.len });
    }
    const stereo = try a.alloc(f32, 2 * 36013);
    defer a.free(stereo);
    for (0..stereo.len / 2) |i| {
        stereo[2 * i] = tone[i];
        stereo[2 * i + 1] = if (i % 3001 == 0) 0.7 else 0;
    }
    var pair = try api.separate(a, stereo, 48000, d);
    defer pair.deinit(a);
    var peak: f32 = 0;
    var energy: f64 = 0;
    for (stereo, pair.target, pair.rest) |x, y, r| {
        peak = @max(peak, @abs(x - (y + r)));
        energy += y * y;
    }
    if (peak > 1e-5 or energy == 0) return error.BadPrint;
    std.debug.print("Drums passed, {d} stereo frames, peak residual {e}\n", .{ stereo.len / 2, peak });
}

fn checkSynth(init: std.process.Init, path: []const u8, comptime Model: type) !void {
    const patch = Model == api.Instrument;
    var folder = try std.Io.Dir.cwd().openDir(init.io, path, .{});
    defer folder.close(init.io);
    const instrument = blk: {
        const bytes = try folder.readFileAlloc(init.io, if (patch) "synth3.cl1m" else "synth2.cl1m", init.gpa, .limited(1 << 20));
        defer init.gpa.free(bytes);
        const m = try Model.init(init.gpa, bytes, 48000);
        try std.testing.expectError(error.SampleRate, Model.init(init.gpa, bytes, 44100));
        bytes[20] ^= 1;
        try std.testing.expectError(error.Checksum, Model.init(init.gpa, bytes, 48000));
        break :blk m;
    };
    const events = [_]api.SynthEvent{
        .{ .at = 63, .kind = .{ .on = .{ .pitch = 45, .velocity = 0.9 } } },
        .{ .at = 63, .kind = .{ .pressure = 0.7 } },
        .{ .at = 256, .kind = .{ .wheel = 1 } },
        .{ .at = 341, .kind = .{ .on = .{ .pitch = 47, .velocity = 0.6 } } },
        .{ .at = 518, .kind = .{ .timbre = 0.9 } },
        .{ .at = 1001, .kind = .off },
        .{ .at = 30000, .kind = .off },
    };
    var v = instrument.voice(0);
    var q: []const api.SynthEvent = &events;
    var whole: [if (patch) 26000 else 5500]f32 = undefined;
    v.render(&whole, &q);
    if (q.len != 1 or whole[64] == 0) return error.BadEvents;
    for (whole, 0..) |x, i| {
        if (!std.math.isFinite(x) or ((i < 63 or i > (if (patch) 25001 else 5000)) and x != 0)) return error.BadRender;
    }
    for ([_]usize{ 1, 37, 64, 257 }) |size| {
        v.reset(0);
        q = &events;
        var pieces: [whole.len]f32 = undefined;
        var at: usize = 0;
        while (at < pieces.len) : (at += size) v.render(pieces[at..@min(at + size, pieces.len)], &q);
        try std.testing.expectEqualSlices(f32, &whole, &pieces);
    }
    std.debug.print("{s} passed, sample events, release, reset, block sizes 1/37/64/257 and model validation\n", .{if (patch) "S3" else "S2"});
}

fn checkMorph(init: std.process.Init, path: []const u8) !void {
    const io = init.io;
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    const m = blk: {
        const bytes = try dir.readFileAlloc(io, "synth4.cl1m", init.gpa, .limited(1 << 20));
        defer init.gpa.free(bytes);
        const model = try api.Morph.init(init.gpa, bytes);
        bytes[128] ^= 1;
        try std.testing.expectError(error.Checksum, api.Morph.init(init.gpa, bytes));
        break :blk model;
    };
    try std.testing.expectError(error.SampleRate, m.voice(0, 0));
    const e = [_]api.MorphEvent{
        .{ .at = 37, .kind = .{ .on = .{ .pitch = 48, .velocity = 1 } } },
        .{ .at = 37, .kind = .{ .patch = .{ .analog = 0, .table = 1 } } },
        .{ .at = 231, .kind = .{ .patch = .{ .analog = 0, .fm = 1, .color = 0.87 } } },
        .{ .at = 412, .kind = .{ .pressure = 1 } },
        .{ .at = 551, .kind = .{ .bend = 7.5 } },
        .{ .at = 997, .kind = .{ .patch = .{ .analog = 0.2, .table = 0.3, .fm = 0.5 } } },
        .{ .at = 1536, .kind = .off },
        .{ .at = 22000, .kind = .off },
    };
    var whole: [21000]f32 = undefined;
    var pieces: [21000]f32 = undefined;
    for ([_]u32{ 44100, 48000, 96000 }) |sr| {
        var v = try m.voice(sr, 0);
        var q: []const api.MorphEvent = &e;
        v.render(&whole, &q);
        if (q.len != 1 or whole[50] == 0) return error.Events;
        for (whole, 0..) |x, i| if (!std.math.isFinite(x) or @abs(x) > 0.941 or ((i < 37 or i >= 20000) and x != 0)) return error.BadRender;
        for ([_]usize{ 1, 37, 64, 257 }) |size| {
            v.reset(0);
            q = &e;
            var j: usize = 0;
            while (j < whole.len) : (j += size) v.render(pieces[j..@min(whole.len, j + size)], &q);
            try std.testing.expectEqualSlices(f32, &whole, &pieces);
        }
    }
    // A440 is exactly periodic over 1200 samples at 48 kHz. MIDI 105
    // is 3520 Hz, leaving just six legal harmonics. Measure energy left
    // after removing their sine/cosine projections from the settled audio.
    var high = try m.voice(48000, 0);
    var worst: f64 = 0;
    for (0..21) |i| {
        high.reset(0);
        var q: []const api.MorphEvent = &.{
            .{ .at = 0, .kind = .{ .patch = .{ .analog = 0.2, .table = 0.3, .fm = 0.5, .color = @as(f32, @floatFromInt(i)) / 20 } } },
            .{ .at = 0, .kind = .{ .on = .{ .pitch = 105, .velocity = 1 } } },
        };
        high.render(whole[0..2400], &q);
        const block = whole[1200..2400];
        var power: f64 = 0;
        for (block) |x| power += @as(f64, x) * x;
        if (power < 1e-5) return error.Silent;
        var captured: f64 = 0;
        for (1..7) |k| {
            var re: f64 = 0;
            var im: f64 = 0;
            for (block, 0..) |x, j| {
                const theta = 2 * std.math.pi * 88 * @as(f64, @floatFromInt(k * j)) / 1200;
                re += x * @cos(theta);
                im += x * @sin(theta);
            }
            captured += 2 * (re * re + im * im) / 1200;
        }
        worst = @max(worst, 1 - captured / power);
    }
    std.debug.print("S4 events, CRC, reset, partition and release passed at 44.1/48/96 kHz. High-note out-of-harmonic power {d:.1} dB\n", .{10 * @log10(@max(1e-15, worst))});
    if (worst > 1e-6) return error.SpuriousEnergy;
    const cache = try init.gpa.create(api.MorphCache);
    defer init.gpa.destroy(cache);
    cache.build(&m.model);
    var power: f64 = 0;
    var err: f64 = 0;
    for (0..4097) |k| {
        const color = @as(f32, @floatFromInt(k)) / 4096;
        for (m.model.eval(color), cache.eval(color)) |x, y| {
            power += x * x;
            err += (x - y) * (x - y);
        }
    }
    const snr = 10 * @log10(power / err);
    std.debug.print("Color cache vs direct prediction {d:.2} dB over 4097 positions\n", .{snr});
    if (!(snr > 60)) return error.CacheQuality;
    var voices: [8]api.MorphVoice = undefined;
    for (&voices, 0..) |*v, i| {
        v.* = try m.voice(48000, 0);
        v.apply(.{ .at = 0, .kind = .{ .on = .{ .pitch = @floatFromInt(40 + 3 * i), .velocity = 0.7 } } });
    }
    var times: [10000]u64 = undefined;
    var none: []const api.MorphEvent = &.{};
    var sink: f32 = 0;
    for ([_][]const u8{ "held", "direct automation", "cached automation" }, 0..) |label, mode| {
        const moving = mode != 0;
        if (mode == 2) for (&voices) |*v| {
            v.cache = cache;
        };
        for (&times, 0..) |*ns, j| {
            const start = std.Io.Clock.now(.awake, io);
            for (&voices, 0..) |*v, i| {
                if (moving) v.apply(.{ .at = v.clock, .kind = .{ .patch = .{ .fm = 0.6, .table = 0.4, .color = @as(f32, @floatFromInt((j + i) % 500)) / 500 } } });
                v.render(whole[0..64], &none);
                sink += whole[63];
            }
            ns.* = @intCast(start.durationTo(std.Io.Clock.now(.awake, io)).nanoseconds);
        }
        std.mem.sort(u64, &times, {}, std.sort.asc(u64));
        std.debug.print("8 voices, 64 frames, {s}, p99.9 {d:.2} us, max {d:.2} us\n", .{ label, @as(f64, @floatFromInt(times[9989])) / 1000, @as(f64, @floatFromInt(times[9999])) / 1000 });
    }
    // Full S4.3 rack under independent motion, including the stereo bus.
    var rack = try api.MorphRack.init(&m.model, cache, 48000);
    const space = try init.gpa.create(api.MorphSpace);
    defer init.gpa.destroy(space);
    space.* = .{};
    space.set(0.5, 0.32);
    for ([_][3]f32{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } }) |pt| try rack.path.append(pt);
    try rack.play(.loop, false, 120, 4, true);
    rack.layer(.{ .balance = 0.43, .orbit = 0.86, .speed = 0.8, .sync = true, .tune = 7.3, .fold = 0.6, .metal = 0.27, .index = 3.7, .pulse = 0.28, .pwm = 0.6 });
    for ([_]u8{ 36, 45, 57, 68, 83, 105 }) |k| rack.key(k, 0.7);
    var right: [64]f32 = undefined;
    for (&times) |*ns| {
        const start = std.Io.Clock.now(.awake, io);
        rack.render(whole[0..64]);
        space.process(whole[0..64], &right, 48000, 120);
        sink += whole[63] + right[63];
        ns.* = @intCast(start.durationTo(std.Io.Clock.now(.awake, io)).nanoseconds);
        for (whole[0..64], right) |l, r| if (!std.math.isFinite(l) or !std.math.isFinite(r) or @abs(l) >= 0.98 or @abs(r) >= 0.98) return error.BadRender;
    }
    std.mem.sort(u64, &times, {}, std.sort.asc(u64));
    std.debug.print("S4.3 dual, 6 voices with FX, 64 frames, median {d:.2} us, p99.9 {d:.2} us, max {d:.2} us\n", .{ @as(f64, @floatFromInt(times[4999])) / 1000, @as(f64, @floatFromInt(times[9989])) / 1000, @as(f64, @floatFromInt(times[9999])) / 1000 });
    std.mem.doNotOptimizeAway(sink);
}

fn checkFlagship(init: std.process.Init, path: []const u8) !void {
    const s = api.flagship;
    const io = init.io;
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    const bytes = try dir.readFileAlloc(io, "synth4.cl1m", init.gpa, .limited(1 << 20));
    defer init.gpa.free(bytes);
    const e = try init.gpa.create(s.Engine);
    defer init.gpa.destroy(e);
    try e.init(bytes, 48000);
    bytes[128] ^= 1;
    try std.testing.expectError(error.Checksum, e.init(bytes, 48000));
    for (0..6) |i| e.rack.key(@intCast(44 + i * 4), 0.8);
    var l: [64]f32 = undefined;
    var r: [64]f32 = undefined;
    var ns: [10000]u64 = undefined;
    var peak: f32 = 0;
    var misses: usize = 0;
    for (&ns, 0..) |*elapsed, i| {
        const start = std.Io.Clock.now(.awake, io);
        const t = 0.5 + 0.5 * @sin(@as(f32, @floatFromInt(i)) * 0.002);
        e.apply(s.scenes[0].blend(s.scenes[2], t), @splat(t));
        e.render(&l, &r, 120);
        elapsed.* = @intCast(start.durationTo(std.Io.Clock.now(.awake, io)).nanoseconds);
        if (elapsed.* > 1333333) misses += 1;
        for (l, r) |a, b| {
            if (!std.math.isFinite(a + b)) return error.Unstable;
            peak = @max(peak, @abs(a), @abs(b));
        }
    }
    try std.testing.expect(peak > 0.01 and peak <= 0.98);
    std.mem.sort(u64, &ns, {}, std.sort.asc(u64));
    std.debug.print("S5, 6 voices, stereo, scene + 4 macros swept every block, 48 kHz / 64, 10000 blocks. median {d} ns, p99.9 {d} ns, max {d} ns, missed {d}, peak {d:.4}, engine {d} bytes\n", .{ ns[4999], ns[9989], ns[9999], misses, peak, @sizeOf(s.Engine) });
}
