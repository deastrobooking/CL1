//! Integer-only inference for a quantized multilayer perceptron.
//!
//! This file is the deployment half of the host / target split. It needs no
//! allocator, no floating point and no operating system, and it imports
//! nothing from the training engine, so it builds for a bare-metal target
//! (`zig build runtime`). The host writes the blob with `quant/export.zig`.
//!
//! Blob, little-endian:
//!
//!   header (28 bytes)
//!     u32 magic "CL1Q"      u16 version   u16 layer count
//!     u32 total length      u32 FNV-1a of bytes [16, total length)
//!     u32 input width       i32 input zero point   u32 input scale (f32 bits)
//!   per layer
//!     u32 in   u32 out   i32 multiplier   u32 shift   i32 output zero point
//!     u32 flags (bit 0: ReLU)   u32 output scale (f32 bits)
//!     i8  weights[out][in]      one contiguous row per output
//!     zero padding to a multiple of 4
//!     i32 bias[out]             at scale input_scale * weight_scale
//!
//! A layer computes, per output j:
//!   acc = bias[j] + sum_i weights[j][i] * (x[i] - input zero point)
//!   y[j] = clamp(rescale(acc) + output zero point, lo, 127)
//! with lo = output zero point under ReLU, else -128. The scales are carried
//! for the host; the runtime never reads them as numbers.
const std = @import("std");

pub const magic: u32 = 0x51314c43;
pub const version: u16 = 1;
pub const header_len = 28;
pub const layer_header_len = 28;
pub const max_width = 1 << 16;

pub const Error = error{ Truncated, BadMagic, BadVersion, BadLength, BadChecksum, BadLayer, Shape, Scratch };

/// round-half-up(acc * mult / 2^shift): the one fixed-point rescale, shared
/// with `quant.Multiplier`. `shift` must be at least 1.
pub fn rescale(acc: i32, mult: i32, shift: u6) i64 {
    const prod: i64 = @as(i64, acc) * mult;
    return (prod + (@as(i64, 1) << (shift - 1))) >> shift;
}

pub fn checksum(bytes: []const u8) u32 {
    var h: u32 = 0x811c9dc5;
    for (bytes) |b| h = (h ^ b) *% 0x01000193;
    return h;
}

fn word(bytes: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, bytes[at..][0..4], .little);
}

fn int(bytes: []const u8, at: usize) i32 {
    return @bitCast(word(bytes, at));
}

const Layer = struct {
    in: usize,
    out: usize,
    mult: i32,
    shift: u6,
    zero: i32,
    relu: bool,
    scale_bits: u32,
    weights: usize,
    bias: usize,
    end: usize,

    /// Reads and checks the layer whose header starts at `at`.
    fn read(bytes: []const u8, at: usize) Error!Layer {
        if (bytes.len - at < layer_header_len) return error.Truncated;
        const in = word(bytes, at);
        const out = word(bytes, at + 4);
        const mult = int(bytes, at + 8);
        const shift = word(bytes, at + 12);
        const zero = int(bytes, at + 16);
        const flags = word(bytes, at + 20);
        if (in == 0 or out == 0 or in > max_width or out > max_width) return error.BadLayer;
        if (mult < 1 << 30 or shift < 31 or shift > 62) return error.BadLayer;
        if (zero < -128 or zero > 127 or flags > 1) return error.BadLayer;
        const weights = at + layer_header_len;
        const bias = std.mem.alignForward(usize, weights + @as(usize, in) * out, 4);
        const end = bias + @as(usize, out) * 4;
        if (end > bytes.len) return error.Truncated;
        return .{ .in = in, .out = out, .mult = mult, .shift = @intCast(shift), .zero = zero, .relu = flags == 1, .scale_bits = word(bytes, at + 24), .weights = weights, .bias = bias, .end = end };
    }
};

pub const Model = struct {
    bytes: []const u8,
    layers: usize,
    in_width: usize,
    out_width: usize,
    /// Widest activation, input included.
    widest: usize,
    in_zero: i32,
    in_scale_bits: u32,
    out_zero: i32,
    out_scale_bits: u32,

    /// Checks every field. A model that parses cannot make `run` read or
    /// write out of bounds, whatever the bytes were.
    pub fn parse(bytes: []const u8) Error!Model {
        if (bytes.len < header_len) return error.Truncated;
        if (word(bytes, 0) != magic) return error.BadMagic;
        if (std.mem.readInt(u16, bytes[4..6], .little) != version) return error.BadVersion;
        const layers = std.mem.readInt(u16, bytes[6..8], .little);
        if (word(bytes, 8) != bytes.len) return error.BadLength;
        if (word(bytes, 12) != checksum(bytes[16..])) return error.BadChecksum;
        const in_width = word(bytes, 16);
        const in_zero = int(bytes, 20);
        if (layers == 0 or in_width == 0 or in_width > max_width) return error.BadLayer;
        if (in_zero < -128 or in_zero > 127) return error.BadLayer;
        var m = Model{ .bytes = bytes, .layers = layers, .in_width = in_width, .out_width = in_width, .widest = in_width, .in_zero = in_zero, .in_scale_bits = word(bytes, 24), .out_zero = in_zero, .out_scale_bits = word(bytes, 24) };
        var at: usize = header_len;
        for (0..layers) |_| {
            const l = try Layer.read(bytes, at);
            if (l.in != m.out_width) return error.Shape;
            m.out_width = l.out;
            m.widest = @max(m.widest, l.out);
            m.out_zero = l.zero;
            m.out_scale_bits = l.scale_bits;
            at = l.end;
        }
        if (at != bytes.len) return error.BadLength;
        return m;
    }

    pub fn scratchLen(m: Model) usize {
        return 2 * m.widest;
    }

    /// Runs the network. The result is a slice of `scratch`, which must hold
    /// at least `scratchLen()` bytes and must not overlap `input`.
    pub fn run(m: Model, input: []const i8, scratch: []i8) Error![]const i8 {
        if (input.len != m.in_width) return error.Shape;
        if (scratch.len < m.scratchLen()) return error.Scratch;
        var x: []const i8 = input;
        var zero = m.in_zero;
        var at: usize = header_len;
        for (0..m.layers) |index| {
            const l = Layer.read(m.bytes, at) catch unreachable; // checked by parse
            const y = scratch[(index % 2) * m.widest ..][0..l.out];
            const lo: i64 = if (l.relu) l.zero else -128;
            for (y, 0..) |*o, j| {
                const row = m.bytes[l.weights + j * l.in ..][0..l.in];
                // 64 bits: a full-width row can exceed i32 before the bias.
                var acc: i64 = int(m.bytes, l.bias + j * 4);
                for (row, x) |w, v| acc += @as(i32, @as(i8, @bitCast(w))) * (@as(i32, v) - zero);
                const sat: i32 = @intCast(std.math.clamp(acc, std.math.minInt(i32), std.math.maxInt(i32)));
                o.* = @intCast(std.math.clamp(rescale(sat, l.mult, l.shift) + l.zero, lo, 127));
            }
            x = y;
            zero = l.zero;
            at = l.end;
        }
        return x;
    }
};

/// A hand-assembled one-layer model, [2] -> [1]: weights {2, -3}, bias 5,
/// rescale by one half, output zero point 1.
pub fn handBlob() [64]u8 {
    var b: [64]u8 = @splat(0);
    const put = struct {
        fn at(dst: []u8, pos: usize, v: u32) void {
            std.mem.writeInt(u32, dst[pos..][0..4], v, .little);
        }
    }.at;
    put(&b, 0, magic);
    std.mem.writeInt(u16, b[4..6], version, .little);
    std.mem.writeInt(u16, b[6..8], 1, .little);
    put(&b, 8, b.len);
    put(&b, 16, 2); // input width
    put(&b, 20, 0); // input zero point
    put(&b, 28, 2); // in
    put(&b, 32, 1); // out
    put(&b, 36, 1 << 30); // multiplier
    put(&b, 40, 31); // shift
    put(&b, 44, 1); // output zero point
    b[56] = 2;
    b[57] = @bitCast(@as(i8, -3));
    put(&b, 60, 5); // bias
    put(&b, 12, checksum(b[16..]));
    return b;
}

const T = std.testing;

test "hand-assembled blob: every step of one layer by hand" {
    const blob = handBlob();
    const m = try Model.parse(&blob);
    try T.expectEqual(@as(usize, 1), m.out_width);
    var scratch: [4]i8 = undefined;
    // 2*10 - 3*4 + 5 = 13; half of 13 rounds up to 7; plus zero point 1.
    try T.expectEqualSlices(i8, &.{8}, try m.run(&.{ 10, 4 }, &scratch));
    // Saturation at both ends.
    try T.expectEqualSlices(i8, &.{127}, try m.run(&.{ 127, -128 }, &scratch));
    try T.expectEqualSlices(i8, &.{-128}, try m.run(&.{ -128, 127 }, &scratch));
    try T.expectError(error.Shape, m.run(&.{1}, &scratch));
    try T.expectError(error.Scratch, m.run(&.{ 1, 2 }, scratch[0..3]));
}

test "rescale rounds halves up, for negative values too" {
    try T.expectEqual(@as(i64, 7), rescale(13, 1 << 30, 31));
    try T.expectEqual(@as(i64, -6), rescale(-13, 1 << 30, 31)); // -6.5 -> -6
    try T.expectEqual(@as(i64, 0), rescale(-1, 1 << 30, 32)); // -0.25 -> 0
    try T.expectEqual(@as(i64, std.math.minInt(i32)), rescale(std.math.minInt(i32), std.math.maxInt(i32), 31) - 1);
}

test "damaged blobs are rejected or run safely" {
    const good = handBlob();
    try T.expectError(error.Truncated, Model.parse(good[0..10]));
    try T.expectError(error.BadLength, Model.parse(good[0..60]));
    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    var scratch: [2 * max_width]i8 = undefined;
    var input: [max_width]i8 = @splat(3);
    var parsed: usize = 0;
    for (0..20000) |round| {
        var b = good;
        for (0..rng.intRangeAtMost(usize, 1, 3)) |_| {
            const at = rng.uintLessThan(usize, b.len);
            b[at] = if (rng.boolean()) rng.int(u8) else b[at] ^ (@as(u8, 1) << rng.int(u3));
        }
        // Half the time repair the checksum, so damage reaches the field checks.
        if (round % 2 == 0) std.mem.writeInt(u32, b[12..16], checksum(b[16..]), .little);
        const len = if (round % 7 == 0) rng.uintAtMost(usize, b.len) else b.len;
        const m = Model.parse(b[0..len]) catch continue;
        parsed += 1;
        _ = try m.run(input[0..m.in_width], &scratch);
    }
    try T.expect(parsed > 100); // the repaired half does get past the checksum
}
