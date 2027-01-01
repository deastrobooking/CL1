//! Developer release smoke test. Only reads the three named local models.
const std = @import("std");
const api = @import("cl1_inference");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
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
