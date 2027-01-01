//! One explicit pitched WAV to one editable Morph preset. No host connection.
const std = @import("std");
const cl1 = @import("cl1");
const studio = cl1.studio;
const wav = cl1.audio.wav;
const tau = std.math.tau;

fn number(n: anytype) f64 {
    return @floatFromInt(n);
}
const Profile = [8]i32;
/// Hann-windowed complex projections. Combine stereo powers to preserve
/// opposite-phase sources. Compare to a 1/h reference at the measured root.
fn analyze(sound: wav.Sound, hz: f64, offset: f64) !Profile {
    if (!(hz >= 32 and hz <= 2000 and hz * 4 < @as(f64, @floatFromInt(sound.rate)))) return error.InvalidFundamental;
    const rate = number(sound.rate);
    if (!(offset >= 0 and offset * rate < number(sound.frames()))) return error.InvalidOffset;
    const start: usize = @intFromFloat(offset * rate);
    const n = @min(sound.frames() - start, sound.rate / 4);
    if (number(n) * hz < 8 * rate) return error.ShortNote;
    var power: [8]f64 = @splat(0);
    var count: [8]usize = @splat(0);
    var total: f64 = 0;
    for (1..33) |h| {
        const freq = hz * number(h);
        if (freq > rate * 0.45) break;
        const step = tau * freq / rate;
        var real: [2]f64 = @splat(0);
        var imag: [2]f64 = @splat(0);
        for (0..n) |i| {
            const win = 0.5 - 0.5 * @cos(tau * number(i) / number(n - 1));
            const ph = step * number(i);
            for (0..sound.channels) |c| {
                const x = win * sound.data[(start + i) * sound.channels + c];
                real[c] += x * @cos(ph);
                imag[c] += x * @sin(ph);
                if (h == 1) total += x * x;
            }
        }
        const k = studio.band(h);
        for (real, imag) |x, y| power[k] += (x * x + y * y) * number(h * h);
        count[k] += 1;
    }
    if (total < 1e-10 or power[0] < 0.003 * total * number(n)) return error.WeakFundamental;
    var out: Profile = @splat(0);
    for (&out, power, count) |*v, p, c| {
        if (c == 0) continue;
        const relative = p / (power[0] * number(c));
        v.* = @intFromFloat(@round(std.math.clamp(10 * @log10(@max(relative, 1e-12)), -18, 18)));
    }
    return out;
}
fn preset(w: *std.Io.Writer, eq: Profile) !void {
    try w.writeAll(
        \\{"symbiosis_preset":1,"device":{"id":0,"kind":"cl1_morph","row":0,"track":0,"settings":[
    );
    const names = [_][]const u8{ "SCENE A", "SCENE B", "MORPH", "OPEN", "DRIVE", "BODY", "STRING", "LEVEL", "WAVE", "FM DEPTH", "WIDTH", "ROOM SEND" };
    for (names, [_]i32{ 0, 1, 0, 0, 0, 0, 0, 75, 0, 0, 50, 0 }) |name, v|
        try w.print("{{\"name\":\"{s}\",\"value\":{d}}},\n", .{ name, v });
    var values = studio.defaults();
    values[studio.index("B MIX")] = -100;
    values[studio.index("CUTOFF")] = 60;
    values[studio.index("UNISON")] = -100;
    values[studio.index("FOLD")] = -100;
    values[studio.index("ECHO")] = -100;
    for (eq, 0..) |v, i| values[studio.index("H1") + i] = @floatFromInt(v);
    for (studio.specs, values, 0..) |spec, v, i| {
        if (i != 0) try w.writeAll(",\n");
        try w.print("{{\"name\":\"{s}\",\"value\":{d}}}", .{ spec.name, @as(i32, @intFromFloat(v)) });
    }
    try w.writeAll(
        \\],"off":false,"pads":[],"plugin":null,"sample":null,"protein":null,"device":""}}
        \\
    );
}
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 5 or !std.mem.endsWith(u8, args[4], ".symbiosis-preset")) return error.ExpectedWavHzStartSecondsAndNewPreset;
    var sound = try wav.load(init.gpa, init.io, .cwd(), args[1]);
    defer sound.deinit(init.gpa);
    const eq = try analyze(sound, try std.fmt.parseFloat(f64, args[2]), try std.fmt.parseFloat(f64, args[3]));
    var data = std.Io.Writer.Allocating.init(init.gpa);
    defer data.deinit();
    try preset(&data.writer, eq);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[4], .data = data.written(), .flags = .{ .exclusive = true } });
    std.debug.print("Harmonic trims in dB {any}\n", .{eq});
}

test "S5 Source measures opposite stereo phases and refuses silence and wrong roots" {
    var data: [24000]f32 = @splat(0);
    const s = wav.Sound{ .rate = 48000, .channels = 2, .data = &data };
    const t = std.testing;
    try t.expectError(error.WeakFundamental, analyze(s, 220, 0));
    try t.expectError(error.InvalidOffset, analyze(s, 220, -1));
    for (0..12000) |i| {
        const ph = tau * 220 * number(i) / 48000;
        data[2 * i] = @floatCast(0.4 * (@sin(ph) + @sin(2 * ph)));
        data[2 * i + 1] = -data[2 * i];
    }
    const p = try analyze(s, 220, 0);
    try t.expectEqual(@as(i32, 6), p[1]);
    try t.expectEqual(@as(i32, -18), p[2]);
    try t.expectError(error.WeakFundamental, analyze(s, 330, 0));
}
