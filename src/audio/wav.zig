//! RIFF/WAVE: PCM16, PCM24 and float32, mono or stereo, plain or extensible
//! headers. The bytes are untrusted: every length is checked against the file
//! before it is used, and a sample that is not finite is refused. Gain above
//! unity is preserved. Output is always float32.
const std = @import("std");
const A = std.mem.Allocator;

/// The most a single file may hold.
pub const limit = 512 << 20;

/// Interleaved samples.
pub const Sound = struct {
    rate: u32,
    channels: u16,
    data: []f32,

    pub fn scaled(gpa: A, s: Sound, gain: f32) !Sound {
        const data = try gpa.alloc(f32, s.data.len);
        for (data, s.data) |*v, x| v.* = gain * x;
        return .{ .rate = s.rate, .channels = s.channels, .data = data };
    }
    pub fn frames(s: Sound) usize {
        return s.data.len / s.channels;
    }
    pub fn deinit(s: *Sound, gpa: A) void {
        gpa.free(s.data);
        s.* = undefined;
    }
    /// One channel's samples into `out`, which holds `frames()` of them.
    pub fn channel(s: Sound, c: usize, out: []f32) void {
        std.debug.assert(c < s.channels and out.len == s.frames());
        for (out, 0..) |*v, i| v.* = s.data[i * s.channels + c];
    }
};

fn half(b: []const u8) u16 {
    return std.mem.readInt(u16, b[0..2], .little);
}
fn word(b: []const u8) u32 {
    return std.mem.readInt(u32, b[0..4], .little);
}

pub fn decode(gpa: A, b: []const u8) !Sound {
    if (b.len < 12 or !std.mem.eql(u8, b[0..4], "RIFF") or !std.mem.eql(u8, b[8..12], "WAVE") or word(b[4..]) != b.len - 8) return error.Wav;
    var format: ?[]const u8 = null;
    var body: ?[]const u8 = null;
    var at: usize = 12;
    while (at < b.len) {
        if (b.len - at < 8) return error.Wav;
        const id = b[at..][0..4];
        const len: usize = word(b[at + 4 ..]);
        at += 8;
        if (len > b.len - at) return error.Wav;
        const slot: ?*?[]const u8 = if (std.mem.eql(u8, id, "fmt ")) &format else if (std.mem.eql(u8, id, "data")) &body else null;
        if (slot) |s| {
            if (s.* != null) return error.Wav;
            s.* = b[at..][0..len];
        }
        // Chunks are padded to an even length.
        at += @min(len + len % 2, b.len - at);
    }
    const fmt = format orelse return error.Wav;
    const pcm = body orelse return error.Wav;
    if (fmt.len < 16) return error.Wav;
    var tag = half(fmt);
    if (tag == 0xfffe) {
        // The real format is the head of the subformat identifier.
        if (fmt.len < 40) return error.Wav;
        tag = half(fmt[24..]);
    }
    const channels = half(fmt[2..]);
    const rate = word(fmt[4..]);
    const bits = half(fmt[14..]);
    if (channels != 1 and channels != 2) return error.Channels;
    if (rate < 8000 or rate > 192000) return error.SampleRate;
    if (!(tag == 1 and (bits == 16 or bits == 24)) and !(tag == 3 and bits == 32)) return error.Encoding;
    const width: usize = bits / 8;
    if (half(fmt[12..]) != channels * width or pcm.len % (channels * width) != 0) return error.Alignment;
    const data = try gpa.alloc(f32, pcm.len / width);
    errdefer gpa.free(data);
    for (data, 0..) |*v, i| {
        const p = pcm[i * width ..];
        v.* = switch (bits) {
            16 => @as(f32, @floatFromInt(std.mem.readInt(i16, p[0..2], .little))) / 32768,
            24 => @as(f32, @floatFromInt(std.mem.readInt(i24, p[0..3], .little))) / 8388608,
            else => @bitCast(word(p)),
        };
        if (!std.math.isFinite(v.*)) return error.NonFinite;
    }
    return .{ .rate = rate, .channels = channels, .data = data };
}

const header = 58;

pub fn encode(gpa: A, s: Sound) ![]u8 {
    if ((s.channels != 1 and s.channels != 2) or s.data.len % s.channels != 0 or s.data.len > (limit - header) / 4) return error.Shape;
    for (s.data) |v| if (!std.math.isFinite(v)) return error.NonFinite;
    const b = try gpa.alloc(u8, header + 4 * s.data.len);
    const put16 = struct {
        fn f(out: []u8, v: u16) void {
            std.mem.writeInt(u16, out[0..2], v, .little);
        }
    }.f;
    const put32 = struct {
        fn f(out: []u8, v: u32) void {
            std.mem.writeInt(u32, out[0..4], v, .little);
        }
    }.f;
    @memcpy(b[0..4], "RIFF");
    put32(b[4..], @intCast(b.len - 8));
    @memcpy(b[8..16], "WAVEfmt ");
    put32(b[16..], 18);
    put16(b[20..], 3);
    put16(b[22..], s.channels);
    put32(b[24..], s.rate);
    put32(b[28..], s.rate * s.channels * 4);
    put16(b[32..], s.channels * 4);
    put16(b[34..], 32);
    put16(b[36..], 0);
    @memcpy(b[38..42], "fact");
    put32(b[42..], 4);
    put32(b[46..], @intCast(s.frames()));
    @memcpy(b[50..54], "data");
    put32(b[54..], @intCast(4 * s.data.len));
    for (s.data, 0..) |v, i| put32(b[header + 4 * i ..], @bitCast(v));
    return b;
}

pub fn load(gpa: A, io: std.Io, dir: std.Io.Dir, path: []const u8) !Sound {
    const bytes = try dir.readFileAlloc(io, path, gpa, .limited(limit));
    defer gpa.free(bytes);
    return decode(gpa, bytes);
}

/// Refuses to replace a file: a print must not destroy a source.
pub fn save(gpa: A, io: std.Io, dir: std.Io.Dir, path: []const u8, s: Sound) !void {
    const bytes = try encode(gpa, s);
    defer gpa.free(bytes);
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes, .flags = .{ .exclusive = true } });
}

const T = std.testing;

test "float32 round trip keeps every sample, including gain above unity" {
    var data = [_]f32{ 0, 1, -1, 2.5, 1e-7, -0.25 };
    const bytes = try encode(T.allocator, .{ .rate = 48000, .channels = 2, .data = &data });
    defer T.allocator.free(bytes);
    var s = try decode(T.allocator, bytes);
    defer s.deinit(T.allocator);
    try T.expectEqual(@as(usize, 3), s.frames());
    try T.expectEqualSlices(f32, &data, s.data);
    var right: [3]f32 = undefined;
    s.channel(1, &right);
    try T.expectEqualSlices(f32, &.{ 1, 2.5, -0.25 }, &right);
}

fn pcmFile(comptime n: usize, extensible: bool, bits: u16, samples: [n]u8) [68 + n]u8 {
    var b: [68 + n]u8 = @splat(0);
    @memcpy(b[0..4], "RIFF");
    std.mem.writeInt(u32, b[4..8], b.len - 8, .little);
    @memcpy(b[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, b[16..20], 40, .little);
    std.mem.writeInt(u16, b[20..22], if (extensible) 0xfffe else 1, .little);
    b[22] = 1;
    std.mem.writeInt(u32, b[24..28], 44100, .little);
    std.mem.writeInt(u16, b[32..34], bits / 8, .little);
    std.mem.writeInt(u16, b[34..36], bits, .little);
    b[44] = 1; // subformat: PCM
    @memcpy(b[60..64], "data");
    std.mem.writeInt(u32, b[64..68], n, .little);
    @memcpy(b[68..], &samples);
    return b;
}

test "PCM16 and PCM24, plain and extensible" {
    inline for (.{ false, true }) |extensible| {
        var a = try decode(T.allocator, &pcmFile(4, extensible, 16, .{ 0, 0x40, 0, 0x80 }));
        defer a.deinit(T.allocator);
        try T.expectEqualSlices(f32, &.{ 0.5, -1 }, a.data);
        var b = try decode(T.allocator, &pcmFile(6, extensible, 24, .{ 0, 0, 0x40, 0, 0, 0xc0 }));
        defer b.deinit(T.allocator);
        try T.expectEqualSlices(f32, &.{ 0.5, -0.5 }, b.data);
    }
}

test "damaged and unsupported files are refused" {
    var data = [_]f32{ 0, 0 };
    const good = try encode(T.allocator, .{ .rate = 48000, .channels = 2, .data = &data });
    defer T.allocator.free(good);
    var bad: [header + 8]u8 = undefined;
    try T.expectError(error.Wav, decode(T.allocator, good[0 .. good.len - 1]));
    try T.expectError(error.Wav, decode(T.allocator, "RIFF"));
    for ([_]struct { at: usize, value: u8, want: anyerror }{
        .{ .at = 22, .value = 3, .want = error.Channels },
        .{ .at = 34, .value = 8, .want = error.Encoding },
        .{ .at = 32, .value = 6, .want = error.Alignment },
        .{ .at = 54, .value = 200, .want = error.Wav },
    }) |case| {
        @memcpy(&bad, good);
        bad[case.at] = case.value;
        try T.expectError(case.want, decode(T.allocator, &bad));
    }
    @memcpy(&bad, good);
    std.mem.writeInt(u32, bad[header..][0..4], @bitCast(std.math.nan(f32)), .little);
    try T.expectError(error.NonFinite, decode(T.allocator, &bad));
}
