//! R1 and R2 in-process stereo effects. Allocate before entering the audio thread.
const std = @import("std");
const dsp = @import("repeat/dsp.zig");
pub const Pair = dsp.Pair;
pub const Repeat = Processor(@import("repeat/cl1_repeat.zig"));
pub const Memory = Processor(@import("repeat/cl1_memory.zig"));
pub const Transport = struct {
    bpm: f32 = 120,
    playing: bool = false,
    /// Absolute song position in quarter notes. Null continues the local clock.
    beat: ?f64 = null,
    hold: bool = false,
};

fn Processor(comptime Engine: type) type {
    return struct {
        const Self = @This();
        pub const params = Engine.info.params;
        pub const Settings = [params.len]f32;
        pub const defaults: Settings = blk: {
            var values: Settings = undefined;
            for (params, 0..) |p, i| values[i] = @floatFromInt(p.initial);
            break :blk values;
        };
        settings: Settings = defaults,
        engine: Engine,
        rate: f32,
        beat: f64 = 0,

        pub fn init(a: std.mem.Allocator, rate: u32) !Self {
            if (rate < 8000 or rate > 192000) return error.SampleRate;
            const hz: f32 = @floatFromInt(rate);
            return .{ .rate = hz, .engine = try Engine.init(a, hz) };
        }
        pub fn deinit(s: *Self, a: std.mem.Allocator) void {
            s.engine.deinit(a);
        }
        pub fn reset(s: *Self) void {
            s.engine.reset();
            s.beat = 0;
        }
        pub fn set(s: *Self, comptime name: []const u8, value: f32) void {
            inline for (params, 0..) |p, i| {
                if (comptime std.mem.eql(u8, p.name, name)) {
                    s.settings[i] = value;
                    return;
                }
            }
            @compileError("Unknown control " ++ name);
        }
        /// Render a single transport interval in place. Split at automation events.
        pub fn process(s: *Self, frames: []Pair, t: Transport) void {
            if (frames.len == 0) return;
            const bpm = if (std.math.isFinite(t.bpm)) std.math.clamp(t.bpm, 30, 300) else 120;
            const step = @as(f64, bpm) / (60 * @as(f64, s.rate));
            if (t.beat) |b| {
                if (std.math.isFinite(b)) s.beat = b;
            }
            s.engine.begin(.{ .v = &s.settings }, &.{ .rate = s.rate, .tempo = bpm, .playing = t.playing, .position = s.beat, .step = step, .frames = frames.len });
            for (frames) |*x| x.* = s.engine.tick(x.*, dsp.both(0), if (t.hold) 1 else 0);
            if (t.playing) s.beat += step * @as(f64, @floatFromInt(frames.len));
        }
    };
}

test "R1 and R2 standalone transport, capture, reset and invalid controls" {
    const a = std.testing.allocator;
    inline for (.{ Repeat, Memory }) |Effect| {
        try std.testing.expectError(error.SampleRate, Effect.init(a, 0));
        var fx = try Effect.init(a, 48000);
        defer fx.deinit(a);
        fx.set("MIX", std.math.nan(f32));
        var audio: [120]Pair = undefined;
        for (0..201) |_| {
            @memset(&audio, dsp.both(0.25));
            fx.process(&audio, .{ .playing = true });
            try std.testing.expectEqual(dsp.both(0.25), audio[119]);
        }
        fx.set("MODE", 2);
        @memset(&audio, dsp.both(0));
        fx.process(&audio, .{ .playing = true });
        try std.testing.expect(audio[119][0] > 0.04);
        fx.reset();
        for (0..210) |_| {
            @memset(&audio, dsp.both(0));
            fx.process(&audio, .{ .playing = true });
            for (audio) |x| try std.testing.expectEqual(dsp.both(0), x);
        }
    }
}
