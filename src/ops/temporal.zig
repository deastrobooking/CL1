//! Temporal cross-correlation. Weights run from oldest tap to newest.
//! Batch layout [B,T,C], stream layout [T,C], weights [K,C,O].
const std = @import("std");
const spatial = @import("spatial.zig");
const Layout = @import("../core/layout.zig").Layout;

pub const Options = struct {
    padding: enum { valid, same, causal } = .valid,
    dilation: usize = 1,
    stride: usize = 1,

    pub fn span(o: Options, taps: usize) !usize {
        if (taps == 0 or o.dilation == 0 or o.stride == 0) return error.Shape;
        return std.math.add(usize, 1, try std.math.mul(usize, taps - 1, o.dilation));
    }

    /// Same padding puts an odd extra sample on the future side.
    pub fn spatialOptions(o: Options, taps: usize) !spatial.ConvOptions {
        const history = try o.span(taps) - 1;
        const before = switch (o.padding) {
            .valid => 0,
            .same => history / 2,
            .causal => history,
        };
        return .{
            .stride = o.stride,
            .padding = before,
            .padding_bottom = if (o.padding == .same) history - before else 0,
            .padding_w = 0,
            .dilation = o.dilation,
            .dilation_w = 1,
        };
    }
};

/// One causal stride-one stream per layer and independent audio sequence.
/// All slices are borrowed. The ring, input and output must be disjoint.
/// Bind once outside the callback. Neither reset nor process allocates.
pub const Stream = struct {
    kernel: spatial.Conv,
    weights: []const f32,
    ring: []f32,
    cursor: usize = 0,

    /// A mirrored ring keeps every window contiguous across a wrap.
    pub fn workspace(taps: usize, inputs: usize, dilation: usize) !usize {
        if (inputs == 0) return error.Shape;
        const frames = try (Options{ .dilation = dilation }).span(taps);
        return std.math.mul(usize, 2, try std.math.mul(usize, inputs, frames));
    }

    pub fn init(taps: usize, inputs: usize, outputs: usize, dilation: usize, weights: []const f32, memory: []f32) !Stream {
        const size = try workspace(taps, inputs, dilation);
        if (memory.len < size or outputs == 0) return error.Shape;
        const w = try Layout.dense(&.{ taps, 1, inputs, outputs });
        if (weights.len != try w.count()) return error.Shape;
        const x = try Layout.dense(&.{ 1, size / 2 / inputs, 1, inputs });
        const kernel = try spatial.Conv.init(x, w, .{ .dilation = dilation, .dilation_w = 1 });
        var state = Stream{ .kernel = kernel, .weights = weights, .ring = memory[0..size] };
        state.reset();
        return state;
    }

    pub fn reset(s: *Stream) void {
        s.cursor = 0;
        @memset(s.ring, 0);
    }

    /// Bias and nonlinearities belong to the calling layer. Validate the
    /// complete block before advancing state, including on a short output.
    pub fn process(s: *Stream, input: []const f32, output: []f32) !void {
        const ci = s.kernel.ci;
        const co = s.kernel.co;
        if (input.len % ci != 0 or output.len % co != 0 or input.len / ci != output.len / co) return error.Shape;
        const half = s.ring.len / 2;
        for (0..input.len / ci) |t| {
            const frame = input[t * ci ..][0..ci];
            @memcpy(s.ring[s.cursor..][0..ci], frame);
            @memcpy(s.ring[half + s.cursor ..][0..ci], frame);
            s.cursor += ci;
            if (s.cursor == half) s.cursor = 0;
            spatial.conv(false, s.kernel, s.ring[s.cursor..][0..half], s.weights, output[t * co ..][0..co]);
        }
    }
};

const T = std.testing;

test "streaming causal convolution matches an independent sum, including SIMD tails and reset" {
    const ci = 2;
    const co = 9;
    const taps = 3;
    const dilation = 3;
    var x: [37 * ci]f32 = undefined;
    var w: [taps * ci * co]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) - 5;
    for (&w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3;
    var memory: [28]f32 = undefined;
    var s = try Stream.init(taps, ci, co, dilation, &w, &memory);
    var y: [37 * co]f32 = undefined;
    try s.process(x[0..2], y[0..co]);
    try T.expectError(error.Shape, s.process(x[2..4], y[0..1]));
    try s.process(&.{}, &.{});
    try s.process(x[2..32], y[co .. 16 * co]);
    try s.process(x[32..], y[16 * co ..]);
    for (0..37) |t| {
        for (0..co) |o| {
            var expected: f32 = 0;
            for (0..taps) |k| {
                const lag = (taps - 1 - k) * dilation;
                if (t < lag) continue;
                for (0..ci) |i| expected += x[(t - lag) * ci + i] * w[(k * ci + i) * co + o];
            }
            try T.expectEqual(expected, y[t * co + o]);
        }
    }
    s.reset();
    var again: @TypeOf(y) = undefined;
    try s.process(&x, &again);
    try T.expectEqualSlices(f32, &y, &again);
}

test "invalid temporal geometry is rejected before execution" {
    try T.expectError(error.Shape, Stream.workspace(0, 2, 1));
    try T.expectError(error.Shape, Stream.workspace(3, 2, 0));
    try T.expectError(error.Overflow, Stream.workspace(3, 2, std.math.maxInt(usize)));
    try T.expectError(error.Shape, Stream.init(3, 1, 1, 1, &.{ 1, 2, 3 }, &.{}));
}
