//! Offline, in-memory entry points for hosts. No I/O, catalog, or training
//! interface. Jobs allocate, so run on a worker. Caller owns each result.
const std = @import("std");
pub const gesture = @import("music/gesture.zig");
pub const phrase = @import("music/phrase.zig");
pub const ensemble = @import("music/ensemble.zig");
pub const room_send = @import("music/room_send.zig");
pub const c3 = @import("music/c3.zig");
pub const saturation = @import("music/saturation.zig");
pub const circuit = @import("music/circuit.zig");
pub const rev = @import("music/rev.zig");
pub const rev_fit = @import("music/rev_fit.zig");
const net = @import("music/net.zig");
const pitch = @import("audio/pitch.zig");
const tracker = @import("music/pitch_model.zig");
const voice = @import("music/voice_model.zig");
const drums = @import("music/drum_model.zig");
const notes = @import("audio/notes.zig");
const resample = @import("audio/resample.zig");
const A = std.mem.Allocator;

pub const Performance = notes.Performance;
pub const Transcription = struct {
    pitch_model: []const u8,
    voice_model: ?[]const u8 = null,
    refine: bool = false,
};

fn load(a: A, bytes: []const u8, id: u32, count: usize, extra: usize) !net.Weights {
    var w = net.Weights.init(a, 0);
    errdefer w.deinit();
    try w.loadBytes(bytes, id);
    if (w.pending.len != count or w.extra.len != extra) return error.Architecture;
    return w;
}

fn check(samples: []const f32) !void {
    if (samples.len == 0) return error.NoData;
    for (samples) |v| if (!std.math.isFinite(v)) return error.NonFinite;
}

/// One mono region. Note and bend positions are relative to the input in
/// source sample frames. Voice uses the original neural track for phrasing.
pub fn transcribe(a: A, mono: []const f32, rate: u32, options: Transcription) !Performance {
    try check(mono);
    var pw = try load(a, options.pitch_model, tracker.architecture, 73922, 2 * tracker.features);
    defer pw.deinit();
    const x = try resample.resample(a, mono, rate, pitch.rate);
    defer a.free(x);
    const track = try tracker.track(a, &pw, x, null);
    defer a.free(track);
    const frames = try a.alloc(pitch.Frame, track.len);
    defer a.free(frames);
    for (frames, track, 0..) |*f, e, i| {
        f.* = e.frame();
        if (options.refine and f.pitch > 0) f.pitch = tracker.refine(f.pitch, pitch.analyze(x, i * pitch.hop, .{}));
    }
    const spans = if (options.voice_model) |bytes| blk: {
        var vw = try load(a, bytes, voice.architecture, 35718, 2 * voice.features);
        defer vw.deinit();
        const features = try voice.describe(a, x, track);
        defer a.free(features);
        var events = try voice.infer(a, &vw, features, null);
        defer events.deinit(a);
        break :blk try voice.decode(a, events, track);
    } else try notes.segment(a, frames, .{});
    defer a.free(spans);
    return notes.perform(a, frames, spans, rate, mono.len, .{});
}

pub const Pair = struct {
    target: []f32,
    rest: []f32,

    pub fn deinit(pair: *Pair, a: A) void {
        a.free(pair.target);
        a.free(pair.rest);
        pair.* = undefined;
    }
};

/// Interleaved stereo in and out. The host must pin the checkpoint by task
/// and digest because Drums and Kick share the same architecture.
pub fn separate(a: A, stereo: []const f32, rate: u32, model: []const u8) !Pair {
    if (rate != 48000) return error.SampleRate;
    if (stereo.len % 2 != 0) return error.Channels;
    try check(stereo);
    var w = try load(a, model, drums.architecture_real, 236513, 0);
    defer w.deinit();
    const copy = try a.dupe(f32, stereo);
    defer a.free(copy);
    var print = try drums.separate(a, &w, .real, .{ .rate = rate, .channels = 2, .data = copy }, 64, null);
    errdefer print.deinit(a);
    const rest = try a.alloc(f32, stereo.len);
    errdefer a.free(rest);
    for (stereo, print.data, rest) |x, d, *r| r.* = x - d;
    try check(print.data);
    try check(rest);
    return .{ .target = print.data, .rest = rest };
}

const synth = @import("music/synth_model.zig");
pub const SynthEvent = synth.Event;

/// Prepare once on a worker. Keep the instrument at a stable address until
/// all its voices are retired. The original checkpoint bytes may be freed.
pub const Synth = struct {
    model: synth.temporal.Model,

    pub fn init(a: A, bytes: []const u8, rate: u32) !Synth {
        if (rate != synth.sample_rate) return error.SampleRate;
        const s2 = synth.temporal;
        var w = try load(a, bytes, s2.architecture, s2.count, s2.extra);
        defer w.deinit();
        return .{ .model = try s2.Model.decode(&w) };
    }

    pub fn voice(self: *const Synth, start_sample: u64) SynthVoice {
        return .{ .state = .{ .controller = &self.model.base, .residual = &self.model, .clock = start_sample } };
    }
};

/// S3 has its own checkpoint ID and a learned release envelope.
pub const Instrument = struct {
    controller: synth.Controller,

    pub fn init(a: A, bytes: []const u8, rate: u32) !Instrument {
        if (rate != synth.sample_rate) return error.SampleRate;
        var w = try load(a, bytes, synth.instrument.architecture, 2466, 2 * synth.outputs);
        defer w.deinit();
        return .{ .controller = try synth.Controller.init(a, &w) };
    }

    pub fn voice(self: *const Instrument, start_sample: u64) SynthVoice {
        return .{ .state = .{ .controller = &self.controller, .sampled_patch = true, .clock = start_sample } };
    }
};

pub const SynthVoice = struct {
    state: synth.Voice,

    /// Mono output. Pass a sorted queue of absolute sample events per voice.
    /// Consumed events are removed from the front of the borrowed slice.
    pub fn render(self: *SynthVoice, mono: []f32, events: *[]const SynthEvent) void {
        self.state.render(mono, events);
    }

    pub fn reset(self: *SynthVoice, start_sample: u64) void {
        self.state = .{ .controller = self.state.controller, .sampled_patch = self.state.sampled_patch, .residual = self.state.residual, .clock = start_sample };
    }
};

const morph = @import("music/morph.zig");
pub const MorphRack = @import("music/poly.zig").Rack;
pub const MorphPath = @import("music/motion.zig").Path;
pub const MorphTransport = @import("music/motion.zig").Transport;
pub const MorphSpace = @import("music/space.zig").Space;
pub const MorphLayer = morph.duo.Patch;
pub const MorphPatch = morph.Patch;
pub const MorphEvent = morph.Event;
pub const MorphVoice = morph.Voice;
pub const MorphCache = morph.Cache;

/// S4. Load on a worker and keep at a stable address while voices are live.
pub const Morph = struct {
    model: morph.Model,

    pub fn init(a: A, bytes: []const u8) !Morph {
        var w = try load(a, bytes, morph.architecture, morph.count, 0);
        defer w.deinit();
        return .{ .model = try morph.Model.decode(w.pending) };
    }
    pub fn voice(self: *const Morph, rate: u32, start: u64) !MorphVoice {
        return morph.Voice.init(&self.model, rate, start);
    }
};

pub const flagship = @import("music/flagship.zig");
pub const studio = @import("music/studio.zig");
pub const workstation = @import("music/workstation.zig");
pub const synth_stack = @import("music/stack.zig");
pub const pads = @import("music/pads.zig");
pub const repeat = @import("music/repeat.zig");
