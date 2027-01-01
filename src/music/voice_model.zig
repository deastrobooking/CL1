//! CL1 Voice: twelve features a frame from CL1 Pitch and the audio, a temporal
//! network of 35,718 parameters, and a decoder that says where one intended
//! note ends and the next begins.
const std = @import("std");
const net = @import("net.zig");
const fixtures = @import("fixtures.zig");
const pitch_model = @import("pitch_model.zig");
const pitch = @import("../audio/pitch.zig");
const notes = @import("../audio/notes.zig");
const stft = @import("../audio/stft.zig");
const gemm = @import("../ops/gemm.zig");

const A = std.mem.Allocator;

pub const architecture = 0x564f4901;
pub const features = 12;
const channels = 48;
/// Frames of context the dilated stack needs on each side.
pub const halo = 31;

const Spectra = stft.Stft(512, 160);

/// Positive spectral flux and the share of magnitude above 4 kHz for the
/// frame centred on `centre`. `last` holds the previous unit-sum magnitudes.
fn texture(plan: *const Spectra, x: []const f32, centre: usize, last: *[Spectra.bins]f32) struct { flux: f32, high: f32 } {
    var work: Spectra.Work = undefined;
    for (&work, 0..) |*v, j| {
        const at = centre + j;
        const hann = 0.5 - 0.5 * @cos(2 * std.math.pi * @as(f32, @floatFromInt(j)) / 512);
        v.* = .{ .r = if (at >= 256 and at - 256 < x.len) x[at - 256] * hann else 0 };
    }
    plan.fft(&work, false);
    var now: [Spectra.bins]f32 = undefined;
    var sum: f32 = 0;
    for (&now, work[0..Spectra.bins]) |*m, v| {
        m.* = @sqrt(v.r * v.r + v.i * v.i);
        sum += m.*;
    }
    var flux: f32 = 0;
    var high: f32 = 0;
    for (&now, last, 0..) |*m, *before, k| {
        m.* /= sum + 1e-6;
        flux += @max(0, m.* - before.*);
        if (k > 128) high += m.*;
        before.* = m.*;
    }
    return .{ .flux = flux, .high = high };
}

/// [frames, 12], unstandardized; the caller frees it.
pub fn describe(gpa: A, x: []const f32, track: []const pitch_model.Estimate) ![]f32 {
    const out = try gpa.alloc(f32, track.len * features);
    errdefer gpa.free(out);
    const plan = try gpa.create(Spectra);
    defer gpa.destroy(plan);
    plan.* = Spectra.init();
    // Pitch with gaps of up to five frames bridged; longer ones stay zero.
    const contour = try gpa.alloc(f32, track.len);
    defer gpa.free(contour);
    for (contour, track) |*c, e| c.* = e.pitch;
    var i: usize = 1;
    while (i < contour.len) : (i += 1) {
        if (contour[i] != 0 or contour[i - 1] == 0) continue;
        var end = i;
        while (end < contour.len and contour[end] == 0) end += 1;
        if (end < contour.len and end - i <= 5) {
            const from = contour[i - 1];
            const step = (contour[end] - from) / @as(f32, @floatFromInt(end - i + 1));
            for (i..end) |k| contour[k] = from + step * @as(f32, @floatFromInt(k - i + 1));
        }
        i = end;
    }
    var last: [Spectra.bins]f32 = @splat(0);
    var level_before: f32 = 0;
    var slope_before: f32 = 0;
    for (track, 0..) |e, m| {
        const row = out[m * features ..][0..features];
        const p = contour[m];
        const prior = if (m > 0) contour[m - 1] else 0;
        const slope: f32 = if (p > 0 and prior > 0) std.math.clamp(p - prior, -4, 4) else 0;
        const level: f32 = @log(@max(1e-6, e.level));
        const t = texture(plan, x, m * pitch.hop, &last);
        row.* = .{
            if (p > 0) p else 0,
            slope,
            if (m > 0) slope - slope_before else 0,
            if (p > 0) p - @round(p) else 0,
            e.voiced,
            e.mass,
            e.entropy,
            e.octave,
            level,
            if (m > 0) level - level_before else 0,
            if (m > 0) t.flux else 0,
            t.high,
        };
        slope_before = slope;
        level_before = level;
    }
    return out;
}

const Shape = struct { batch: usize, frames: usize, training: bool };

fn build(s: Shape, g: *net.Graph) anyerror!?net.ValueId {
    const t = g.tape;
    const x = try g.input(&.{ s.batch, s.frames, 1, features });
    var h = try g.conv(x, 1, 1, features, channels, .{}, .{ .he = features });
    for ([_]usize{ 1, 2, 4, 8, 16 }) |d| {
        // Time is padded and dilated; the width of one is left alone.
        const branch = try g.conv(h, 3, 1, channels, channels, .{ .padding = d, .dilation = d, .padding_w = 0, .dilation_w = 1 }, .{ .small = 3 * channels });
        h = try t.add(h, try t.relu(branch));
    }
    var loss: ?net.ValueId = null;
    // Active, attack and release, each two classes; attacks count double.
    for ([_]f32{ 1, 2, 1 }) |weight| {
        const head = try g.conv(h, 1, 1, channels, 2, .{}, .{ .small = channels });
        try g.output(head);
        if (!s.training) continue;
        const rows = try t.reshape(head, &.{ s.batch * s.frames, 2 });
        var ce = try g.crossEntropy(rows, s.batch * s.frames);
        if (weight != 1) ce = try g.scaled(ce, weight);
        loss = if (loss) |l| try t.add(l, ce) else ce;
    }
    return loss;
}

/// A take's features and the three labels of every frame.
pub const Example = struct {
    x: []f32,
    labels: [3][]u32,

    pub fn deinit(e: *Example, gpa: A) void {
        gpa.free(e.x);
        for (e.labels) |l| gpa.free(l);
    }

    /// `track` is CL1 Pitch's output for the take's audio, so training sees
    /// the errors inference will.
    pub fn init(gpa: A, take: fixtures.Take, track: []const pitch_model.Estimate) !Example {
        const x = try describe(gpa, take.audio, track);
        errdefer gpa.free(x);
        var labels: [3][]u32 = undefined;
        var made: usize = 0;
        errdefer for (labels[0..made]) |l| gpa.free(l);
        while (made < 3) : (made += 1) {
            labels[made] = try gpa.alloc(u32, track.len);
            @memset(labels[made], 0);
        }
        for (take.notes) |n| {
            @memset(labels[0][n.start..@min(n.end, track.len)], 1);
            for ([_]struct { head: usize, at: usize }{ .{ .head = 1, .at = n.start }, .{ .head = 2, .at = n.end } }) |mark| {
                const from = mark.at -| 1;
                const to = @min(track.len, mark.at + 2);
                if (from < to) @memset(labels[mark.head][from..to], 1);
            }
        }
        return .{ .x = x, .labels = labels };
    }
};

fn statistics(examples: []const Example, out: *[2 * features]f32) void {
    for (0..features) |f| {
        var n: f64 = 0;
        var mean: f64 = 0;
        var square: f64 = 0;
        for (examples) |e| {
            var i = f;
            while (i < e.x.len) : (i += features) {
                // Welford, so nothing is read twice.
                n += 1;
                const d = e.x[i] - mean;
                mean += d / n;
                square += d * (e.x[i] - mean);
            }
        }
        out[f] = @floatCast(mean);
        out[features + f] = @floatCast(1 / @max(1e-3, @sqrt(square / @max(1, n))));
    }
}

fn standardize(stats: []const f32, from: []const f32, to: []f32) void {
    for (to, from, 0..) |*o, v, i| o.* = (v - stats[i % features]) * stats[features + i % features];
}

pub const Train = struct { steps: u64 = 500, batch: usize = 8, frames: usize = 256, rate: f64 = 3e-3, seed: u64 = 11 };

pub fn fit(gpa: A, weights: *net.Weights, examples: []const Example, set: Train, team: ?*gemm.Team) !f32 {
    if (examples.len == 0) return error.NoData;
    for (examples) |e| if (e.labels[0].len < set.frames) return error.ShortTake;
    var stats: [2 * features]f32 = undefined;
    statistics(examples, &stats);
    try weights.setExtra(&stats);
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .batch = set.batch, .frames = set.frames, .training = true }, build);
    defer runner.deinit();
    var opt = try runner.optimizer(weights, set.rate, set.steps);
    defer opt.deinit();
    var total: f64 = 0;
    const tail = @max(1, set.steps / 10);
    for (0..set.steps) |step| {
        var prng = std.Random.DefaultPrng.init(set.seed +% step *% 0x9e3779b97f4a7c15);
        const r = prng.random();
        const input = try runner.input(0);
        for (0..set.batch) |b| {
            const e = examples[r.uintLessThan(usize, examples.len)];
            const at = r.uintLessThan(usize, e.labels[0].len - set.frames + 1);
            standardize(&stats, e.x[at * features ..][0 .. set.frames * features], input[b * set.frames * features ..][0 .. set.frames * features]);
            for (0..3) |head| @memcpy((try runner.labels(head))[b * set.frames ..][0..set.frames], e.labels[head][at..][0..set.frames]);
        }
        const loss = try runner.step(&opt, set.batch);
        if (step + tail >= set.steps) total += loss;
    }
    return @floatCast(total / @as(f64, @floatFromInt(tail)));
}

/// Per frame: the probability of being in a note, of an attack, of a release.
pub const Events = struct {
    active: []f32,
    attack: []f32,
    release: []f32,

    pub fn deinit(e: *Events, gpa: A) void {
        gpa.free(e.active);
        gpa.free(e.attack);
        gpa.free(e.release);
    }
};

const tile = 512;

/// Rendered in tiles with the whole receptive field on both sides, so tile
/// boundaries change nothing.
pub fn infer(gpa: A, weights: *net.Weights, x: []const f32, team: ?*gemm.Team) !Events {
    if (weights.extra.len != 2 * features) return error.Architecture;
    const frames = x.len / features;
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .batch = 1, .frames = tile + 2 * halo, .training = false }, build);
    defer runner.deinit();
    var out: [3][]f32 = undefined;
    var made: usize = 0;
    errdefer for (out[0..made]) |o| gpa.free(o);
    while (made < 3) : (made += 1) out[made] = try gpa.alloc(f32, frames);
    var first: usize = 0;
    while (first < frames) : (first += tile) {
        const input = try runner.input(0);
        @memset(input, 0);
        // Frame i of the input is frame first + i - halo of the take.
        const from = first -| halo;
        const to = @min(frames, first + tile + halo);
        standardize(weights.extra, x[from * features .. to * features], input[(from + halo - first) * features ..][0 .. (to - from) * features]);
        const result = try runner.session.forward();
        for (out, runner.outputs) |o, id| {
            const logits = try result.value(id);
            for (first..@min(frames, first + tile)) |m| {
                const pair = logits[(m - first + halo) * 2 ..][0..2];
                o[m] = 1 / (1 + @exp(pair[0] - pair[1]));
            }
        }
    }
    return .{ .active = out[0], .attack = out[1], .release = out[2] };
}

/// The plan's decoder. The caller frees the spans.
pub fn decode(gpa: A, e: Events, track: []const pitch_model.Estimate) ![]notes.Span {
    const n = track.len;
    std.debug.assert(e.active.len == n);
    // Attack peaks that a note follows, no two within 40 ms.
    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(gpa);
    for (0..n) |i| {
        const p = e.attack[i];
        if (p <= 0.6 or (i > 0 and e.attack[i - 1] >= p) or (i + 1 < n and e.attack[i + 1] > p)) continue;
        var supported = false;
        for (e.active[i..@min(n, i + 4)]) |a| supported = supported or a > 0.5;
        if (!supported) continue;
        if (starts.items.len > 0 and i - starts.items[starts.items.len - 1] < 4) {
            if (p > e.attack[starts.items[starts.items.len - 1]]) starts.items[starts.items.len - 1] = i;
        } else try starts.append(gpa, i);
    }
    // A phrase already sounding at the start of the selection.
    if (n > 0 and e.active[0] > 0.5 and (starts.items.len == 0 or starts.items[0] >= 4)) try starts.insert(gpa, 0, 0);
    var out: std.ArrayList(notes.Span) = .empty;
    errdefer out.deinit(gpa);
    const voiced = try gpa.alloc([2]f32, n);
    defer gpa.free(voiced);
    for (starts.items, 0..) |first, k| {
        const next = if (k + 1 < starts.items.len) starts.items[k + 1] else n;
        var end = first + 1;
        var quiet: usize = 0;
        while (end < next) : (end += 1) {
            quiet = if (e.active[end] <= 0.5) quiet + 1 else 0;
            if (quiet == 4) {
                end -= 3;
                break;
            }
            const r = e.release[end];
            if (end - first >= 5 and r > 0.6 and (end + 1 == n or e.release[end + 1] <= r)) break;
        }
        // The anchor is the confidence-weighted median of the voiced frames.
        var count: usize = 0;
        var total: f32 = 0;
        for (track[first..end]) |t| if (t.pitch > 0) {
            voiced[count] = .{ t.pitch, t.voiced };
            total += t.voiced;
            count += 1;
        };
        if (count == 0) continue;
        std.mem.sort([2]f32, voiced[0..count], {}, struct {
            fn less(_: void, a: [2]f32, b: [2]f32) bool {
                return a[0] < b[0];
            }
        }.less);
        var seen: f32 = 0;
        var at: usize = 0;
        while (at + 1 < count and seen + voiced[at][1] < total / 2) : (at += 1) seen += voiced[at][1];
        try out.append(gpa, .{ .first = first, .end = end, .note = @intFromFloat(std.math.clamp(@round(voiced[at][0]), 0, 127)) });
    }
    return out.toOwnedSlice(gpa);
}

const T = std.testing;

test "the network has the planned size and tiles do not show" {
    var w = net.Weights.init(T.allocator, 2);
    defer w.deinit();
    var stats: [2 * features]f32 = @splat(0);
    @memset(stats[features..], 1);
    try w.setExtra(&stats);
    const frames = tile + 80;
    const x = try T.allocator.alloc(f32, frames * features);
    defer T.allocator.free(x);
    var prng = std.Random.DefaultPrng.init(4);
    for (x) |*v| v.* = prng.random().float(f32) - 0.5;
    var whole = try infer(T.allocator, &w, x, null);
    defer whole.deinit(T.allocator);
    try T.expectEqual(@as(usize, 35_718), w.count());
    // The same frames seen from a different tile position.
    var part = try infer(T.allocator, &w, x[100 * features ..], null);
    defer part.deinit(T.allocator);
    for (halo..frames - 100) |m| try T.expectApproxEqAbs(whole.attack[100 + m], part.attack[m], 1e-5);
}

test "the decoder keeps repeated notes apart and ends at silence" {
    var active: [40]f32 = @splat(0);
    var attack: [40]f32 = @splat(0);
    var release: [40]f32 = @splat(0);
    @memset(active[5..30], 0.9);
    attack[5] = 0.9;
    attack[17] = 0.8;
    var track: [40]pitch_model.Estimate = @splat(.{ .pitch = 0, .voiced = 0, .mass = 0, .entropy = 0, .octave = 0, .level = 0 });
    for (track[5..30]) |*e| {
        e.pitch = 62.2;
        e.voiced = 0.9;
    }
    const spans = try decode(T.allocator, .{ .active = &active, .attack = &attack, .release = &release }, &track);
    defer T.allocator.free(spans);
    try T.expectEqualSlices(notes.Span, &.{ .{ .first = 5, .end = 17, .note = 62 }, .{ .first = 17, .end = 30, .note = 62 } }, spans);
}
