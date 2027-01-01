//! CL1 Drums: a compact band model over a 2048/512 STFT of a stereo region,
//! predicting one gain per frame and bin shared by both channels. The real
//! head has 236,513 parameters and the complex one 238,658. The same geometry
//! with a kick target is CL1 Kick. The remainder is always mix - estimate.
const std = @import("std");
const net = @import("net.zig");
const wav = @import("../audio/wav.zig");
const stft = @import("../audio/stft.zig");
const stems = @import("../audio/stems.zig");
const gemm = @import("../ops/gemm.zig");

const A = std.mem.Allocator;
const Transform = stems.Transform;
const C = Transform.C;

pub const architecture_real = 0x44525501;
pub const architecture_complex = 0x44525502;

pub const bands = 32;
pub const slots = 33;
const features = 6 * slots + 1;
const channels = 64;
/// Six 3x3 layers see six frames to each side.
pub const context = 6;

pub fn bandStart(j: usize) usize {
    return Transform.bins * j / bands;
}

pub const Head = enum { real, complex };

/// The spectra of a stereo region: both channels, bins by frames.
pub const Spectrum = struct {
    z: []C,
    frames: usize,
    samples: usize,

    pub fn deinit(s: *Spectrum, gpa: A) void {
        gpa.free(s.z);
    }
    fn channel(s: Spectrum, c: usize) []C {
        return s.z[c * s.frames * Transform.bins ..][0 .. s.frames * Transform.bins];
    }

    pub fn of(gpa: A, plan: *const Transform, sound: wav.Sound) !Spectrum {
        if (sound.channels != 2) return error.Channels;
        const len = sound.frames();
        const frames = Transform.frames(len);
        if (frames == 0) return error.NoData;
        const z = try gpa.alloc(C, 2 * frames * Transform.bins);
        errdefer gpa.free(z);
        const audio = try gpa.alloc(f32, len);
        defer gpa.free(audio);
        var work: Transform.Work = undefined;
        const s = Spectrum{ .z = z, .frames = frames, .samples = len };
        for (0..2) |c| {
            sound.channel(c, audio);
            plan.forward(audio, s.channel(c), &work);
        }
        return s;
    }
};

/// The six features of every slot for `count` frames from `first`, which may
/// run past either end; out [count, 32, 199].
fn describe(s: Spectrum, first: isize, count: usize, out: []f32) void {
    @memset(out, 0);
    for (0..count) |t| {
        const m = first + @as(isize, @intCast(t));
        if (m < 0 or m >= s.frames) continue;
        const frame: usize = @intCast(m);
        for (0..bands) |j| {
            const row = out[(t * bands + j) * features ..][0..features];
            row[features - 1] = @as(f32, @floatFromInt(j)) / (bands - 1);
            for (bandStart(j)..bandStart(j + 1), 0..) |bin, slot| {
                const l = s.channel(0)[frame * Transform.bins + bin];
                const r = s.channel(1)[frame * Transform.bins + bin];
                const pl = l.r * l.r + l.i * l.i;
                const pr = r.r * r.r + r.i * r.i;
                const a = @sqrt(pl + pr + 1e-8);
                row[slot * 6 ..][0..6].* = .{ l.r / a, l.i / a, r.r / a, r.i / a, std.math.log1p(@sqrt(pl)), std.math.log1p(@sqrt(pr)) };
            }
        }
    }
}

/// Weight of the mean square of the head's raw outputs in the training loss.
/// The best mask is often exactly 0 or 1, which pushes those outputs outward
/// until tanh rounds to one in f32, its gradient is zero and the model can
/// never move again. The penalty keeps them finite and pulls them back.
const headroom = 1e-3;

const Loss = enum { none, spectral, surrogate };
const Shape = struct { frames: usize, head: Head, loss: Loss };

fn build(s: Shape, g: *net.Graph) anyerror!?net.ValueId {
    const t = g.tape;
    const x = try g.input(&.{ 1, s.frames, bands, features });
    var h = try t.relu(try g.conv(x, 1, 1, features, channels, .{}, .{ .he = features }));
    for (0..6) |_| {
        const branch = try g.conv(h, 3, 3, channels, channels, .{ .padding = 1 }, .{ .small = 9 * channels });
        h = try t.add(h, try t.relu(branch));
    }
    const dims = [_]usize{ 1, s.frames, bands, slots };
    var gain: net.ValueId = undefined;
    var imaginary: ?net.ValueId = null;
    var penalty: net.ValueId = undefined;
    if (s.head == .real) {
        // (1 + tanh(z / 2)) / 2.
        const z = try g.conv(h, 1, 1, channels, slots, .{}, .{ .small = channels });
        gain = try g.shifted(try g.scaled(try t.tanh(try g.scaled(z, 0.5)), 0.5), 0.5);
        penalty = try t.mean(try t.mul(z, z));
    } else {
        const u = try g.conv(h, 1, 1, channels, slots, .{}, .{ .small = channels });
        const v = try g.conv(h, 1, 1, channels, slots, .{}, .{ .small = channels });
        gain = try g.shifted(try g.scaled(try t.tanh(u), 1.5), 0.5);
        imaginary = try t.tanh(v);
        penalty = try t.add(try t.mean(try t.mul(u, u)), try t.mean(try t.mul(v, v)));
    }
    try g.output(gain);
    if (imaginary) |i| try g.output(i);
    switch (s.loss) {
        .none => return null,
        .spectral => {
            // |hX - D|^2 summed over channels is |h|^2 P - 2 Re(h* C) + |D|^2,
            // with P = sum |X|^2 and C = sum conj(X) D.
            const power = try g.input(&dims);
            const real = try g.input(&dims);
            const imag: ?net.ValueId = if (imaginary != null) try g.input(&dims) else null;
            var square = try t.mul(gain, gain);
            if (imaginary) |i| square = try t.add(square, try t.mul(i, i));
            var cross = try t.mul(gain, real);
            if (imaginary) |i| cross = try t.add(cross, try t.mul(i, imag.?));
            const error_ = try t.sum(try t.sub(try t.mul(square, power), try g.scaled(cross, 2)));
            return try t.add(error_, try g.scaled(penalty, headroom));
        },
        .surrogate => {
            // The gradient of an outside loss, fed back through the gains.
            const real = try g.input(&dims);
            var total = try t.sum(try t.mul(gain, real));
            if (imaginary) |i| total = try t.add(total, try t.sum(try t.mul(i, try g.input(&dims))));
            return try t.add(total, try g.scaled(penalty, headroom));
        },
    }
}

/// A stereo mix with the target to extract from it.
pub const Clip = struct { mix: wav.Sound, target: wav.Sound };

const Prepared = struct { mix: Spectrum, target: Spectrum };

pub const Train = struct {
    steps: u64 = 300,
    frames: usize = 64,
    rate: f64 = 1e-3,
    seed: u64 = 17,
    /// When nonzero, alternate between the prefix of generated clips and the sessions.
    generated: usize = 0,

    fn draw(set: Train, r: std.Random, step: usize, count: usize) usize {
        if (set.generated == 0) return r.uintLessThan(usize, count);
        if (step % 2 == 0) return r.uintLessThan(usize, set.generated);
        return set.generated + r.uintLessThan(usize, count - set.generated);
    }
};

test "mixed drum training balances sources independently of clip counts" {
    const set = Train{ .generated = 32 };
    var prng = std.Random.DefaultPrng.init(7);
    for (0..400) |i| {
        const k = set.draw(prng.random(), i, 36);
        try std.testing.expect(k < 36 and (k < 32) == (i % 2 == 0));
    }
}

/// Returns the mean complex squared error over the last tenth of the steps,
/// as a fraction of the target's energy.
pub fn fit(gpa: A, weights: *net.Weights, head: Head, clips: []const Clip, set: Train, team: ?*gemm.Team) !f32 {
    if (clips.len <= set.generated) return error.NoData;
    const plan = try gpa.create(Transform);
    defer gpa.destroy(plan);
    plan.* = Transform.init();
    const data = try gpa.alloc(Prepared, clips.len);
    defer gpa.free(data);
    var made: usize = 0;
    defer for (data[0..made]) |*d| {
        d.mix.deinit(gpa);
        d.target.deinit(gpa);
    };
    // One fixed scale from the training targets: their energy per coefficient.
    var energy: f64 = 0;
    var coefficients: f64 = 0;
    for (clips, data) |clip, *d| {
        if (clip.mix.data.len != clip.target.data.len) return error.Pair;
        d.mix = try Spectrum.of(gpa, plan, clip.mix);
        errdefer d.mix.deinit(gpa);
        d.target = try Spectrum.of(gpa, plan, clip.target);
        made += 1;
        for (d.target.z) |v| energy += @as(f64, v.r) * v.r + @as(f64, v.i) * v.i;
        coefficients += @floatFromInt(d.target.z.len);
    }
    const scale: f32 = @floatCast(1 / @max(1e-9, energy / coefficients));

    const frames = set.frames + 2 * context;
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .frames = frames, .head = head, .loss = .spectral }, build);
    defer runner.deinit();
    var opt = try runner.optimizer(weights, set.rate, set.steps);
    defer opt.deinit();
    var total: f64 = 0;
    const tail = @max(1, set.steps / 10);
    for (0..set.steps) |step| {
        var prng = std.Random.DefaultPrng.init(set.seed +% step *% 0x9e3779b97f4a7c15);
        const r = prng.random();
        const d = data[set.draw(r, step, data.len)];
        const first: isize = @intCast(r.uintLessThan(usize, d.mix.frames -| set.frames + 1));
        describe(d.mix, first - context, frames, try runner.input(0));
        const power = try runner.input(1);
        const real = try runner.input(2);
        const imag: []f32 = if (head == .complex) try runner.input(3) else &.{};
        @memset(power, 0);
        @memset(real, 0);
        @memset(imag, 0);
        var ideal: f64 = 0;
        // Only the scored frames count; the context around them does not.
        var count: usize = 0;
        for (0..set.frames) |k| {
            const m = @as(usize, @intCast(first)) + k;
            if (m < d.mix.frames) count += 2 * Transform.bins;
        }
        const weight = scale / @as(f32, @floatFromInt(@max(count, 1)));
        for (0..set.frames) |k| {
            const m = @as(usize, @intCast(first)) + k;
            if (m >= d.mix.frames) break;
            for (0..bands) |j| for (bandStart(j)..bandStart(j + 1), 0..) |bin, slot| {
                const at = ((k + context) * bands + j) * slots + slot;
                for (0..2) |c| {
                    const x = d.mix.channel(c)[m * Transform.bins + bin];
                    const y = d.target.channel(c)[m * Transform.bins + bin];
                    power[at] += weight * (x.r * x.r + x.i * x.i);
                    real[at] += weight * (x.r * y.r + x.i * y.i);
                    if (head == .complex) imag[at] += weight * (x.r * y.i - x.i * y.r);
                    ideal += weight * (y.r * y.r + y.i * y.i);
                }
            };
        }
        const loss = try runner.step(&opt, 1);
        if (step + tail >= set.steps) total += loss + ideal;
    }
    return @floatCast(total / @as(f64, @floatFromInt(tail)));
}

/// One complex gain per frame and bin, from the slot outputs.
fn applyGains(mix: Spectrum, out: Spectrum, first: usize, count: usize, offset: usize, real: []const f32, imag: ?[]const f32) void {
    for (0..count) |k| {
        const m = first + k;
        for (0..bands) |j| for (bandStart(j)..bandStart(j + 1), 0..) |bin, slot| {
            const at = ((k + offset) * bands + j) * slots + slot;
            const hr = real[at];
            // DC and Nyquist of a real signal are real.
            const hi = if (imag) |v| (if (bin == 0 or bin == Transform.bins - 1) 0 else v[at]) else 0;
            for (0..2) |c| {
                const x = mix.channel(c)[m * Transform.bins + bin];
                out.channel(c)[m * Transform.bins + bin] = .{ .r = hr * x.r - hi * x.i, .i = hr * x.i + hi * x.r };
            }
        };
    }
}

/// The estimate of the target, rendered in tiles of `tile` frames with the
/// network's whole context around each. Sample zero, length and channel order
/// are the mix's.
pub fn separate(gpa: A, weights: *net.Weights, head: Head, mix: wav.Sound, tile: usize, team: ?*gemm.Team) !wav.Sound {
    const plan = try gpa.create(Transform);
    defer gpa.destroy(plan);
    plan.* = Transform.init();
    var x = try Spectrum.of(gpa, plan, mix);
    defer x.deinit(gpa);
    const y = try gpa.alloc(C, x.z.len);
    defer gpa.free(y);
    const out = Spectrum{ .z = y, .frames = x.frames, .samples = x.samples };
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .frames = tile + 2 * context, .head = head, .loss = .none }, build);
    defer runner.deinit();
    var first: usize = 0;
    while (first < x.frames) : (first += tile) {
        describe(x, @as(isize, @intCast(first)) - context, tile + 2 * context, try runner.input(0));
        const result = try runner.session.forward();
        const real = try result.value(runner.outputs[0]);
        const imag = if (head == .complex) try result.value(runner.outputs[1]) else null;
        applyGains(x, out, first, @min(tile, x.frames - first), context, real, imag);
    }
    const data = try gpa.alloc(f32, mix.data.len);
    errdefer gpa.free(data);
    const audio = try gpa.alloc(f32, x.samples);
    defer gpa.free(audio);
    var work: Transform.Work = undefined;
    for (0..2) |c| {
        plan.inverse(out.channel(c), audio, &work);
        for (audio, 0..) |v, i| data[2 * i + c] = v;
    }
    return .{ .rate = mix.rate, .channels = 2, .data = data };
}

const Fine = stft.Stft(512, 128);

/// The plan's printed-waveform loss for one channel, and its gradient:
/// mean |d - want| plus a quarter of the mean log-magnitude error at two
/// resolutions.
pub fn waveformLoss(gpa: A, d: []const f32, want: []const f32, grad: []f32) !f64 {
    std.debug.assert(d.len == want.len and d.len == grad.len and d.len > 0);
    const n: f64 = @floatFromInt(d.len);
    var loss: f64 = 0;
    for (d, want, grad) |a, b, *g| {
        loss += @abs(a - b) / n;
        g.* = @floatCast(std.math.sign(a - b) / n);
    }
    const back = try gpa.alloc(f32, d.len);
    defer gpa.free(back);
    inline for (.{ Fine, Transform }) |S| {
        const plan = try gpa.create(S);
        defer gpa.destroy(plan);
        plan.* = S.init();
        var sum: f64 = 0;
        for (plan.analysis) |v| sum += v;
        const floor = (1e-4 * sum) * (1e-4 * sum);
        const count = S.frames(d.len) * S.bins;
        const z = try gpa.alloc(S.C, 2 * count);
        defer gpa.free(z);
        var work: S.Work = undefined;
        plan.forward(d, z[0..count], &work);
        plan.forward(want, z[count..], &work);
        const weight = 0.25 / 2.0 / @as(f64, @floatFromInt(count));
        for (z[0..count], z[count..]) |*a, b| {
            const pa = @as(f64, a.r) * a.r + @as(f64, a.i) * a.i + floor;
            const pb = @as(f64, b.r) * b.r + @as(f64, b.i) * b.i + floor;
            const e = 0.5 * (@log(pa) - @log(pb));
            loss += weight * @abs(e);
            const k: f64 = weight * std.math.sign(e) / pa;
            a.* = .{ .r = @floatCast(k * a.r), .i = @floatCast(k * a.i) };
        }
        plan.forwardVjp(z[0..count], back, &work);
        for (grad, back) |*g, v| g.* += v;
    }
    return loss;
}

/// Fine-tunes on the printed waveform. Each step takes `samples` of one clip,
/// runs the network, measures the loss of the print and returns its gradient
/// through the inverse transform to the gains.
pub fn fineTune(gpa: A, weights: *net.Weights, head: Head, clips: []const Clip, samples: usize, set: Train, team: ?*gemm.Team) !struct { first: f64, last: f64 } {
    if (clips.len <= set.generated) return error.NoData;
    const plan = try gpa.create(Transform);
    defer gpa.destroy(plan);
    plan.* = Transform.init();
    const frames = Transform.frames(samples);
    var runner = try net.Runner.init(gpa, weights, team, Shape{ .frames = frames, .head = head, .loss = .surrogate }, build);
    defer runner.deinit();
    var opt = try runner.optimizer(weights, set.rate, set.steps);
    defer opt.deinit();
    const y = try gpa.alloc(C, 2 * frames * Transform.bins);
    defer gpa.free(y);
    const out = Spectrum{ .z = y, .frames = frames, .samples = samples };
    const dy = try gpa.alloc(C, frames * Transform.bins);
    defer gpa.free(dy);
    const buffers = try gpa.alloc(f32, 4 * samples);
    defer gpa.free(buffers);
    const printed = buffers[0..samples];
    const want = buffers[samples .. 2 * samples];
    const gradient = buffers[2 * samples .. 3 * samples];
    var work: Transform.Work = undefined;
    var first_loss: f64 = 0;
    var last_loss: f64 = 0;
    const tenth = @max(1, set.steps / 10);
    for (0..set.steps) |step| {
        var prng = std.Random.DefaultPrng.init(set.seed +% step *% 0x9e3779b97f4a7c15);
        const r = prng.random();
        const clip = clips[set.draw(r, step, clips.len)];
        if (clip.mix.frames() < samples) return error.ShortTake;
        const at = r.uintLessThan(usize, clip.mix.frames() - samples + 1);
        const part = wav.Sound{ .rate = clip.mix.rate, .channels = 2, .data = clip.mix.data[2 * at ..][0 .. 2 * samples] };
        var x = try Spectrum.of(gpa, plan, part);
        defer x.deinit(gpa);
        describe(x, 0, frames, try runner.input(0));
        const real_in = try runner.input(1);
        const imag_in: []f32 = if (head == .complex) try runner.input(2) else &.{};
        @memset(real_in, 0);
        @memset(imag_in, 0);
        const result = try runner.session.forward();
        applyGains(x, out, 0, frames, 0, try result.value(runner.outputs[0]), if (head == .complex) try result.value(runner.outputs[1]) else null);
        var loss: f64 = 0;
        for (0..2) |c| {
            plan.inverse(out.channel(c), printed, &work);
            for (want, 0..) |*v, i| v.* = clip.target.data[2 * (at + i) + c];
            loss += try waveformLoss(gpa, printed, want, gradient) / 2;
            plan.inverseVjp(gradient, dy, &work);
            // dL/dh = Re(conj(X) dY) for the real part, Im for the imaginary.
            for (0..frames) |m| for (0..bands) |j| for (bandStart(j)..bandStart(j + 1), 0..) |bin, slot| {
                const k = (m * bands + j) * slots + slot;
                const a = x.channel(c)[m * Transform.bins + bin];
                const b = dy[m * Transform.bins + bin];
                real_in[k] += 0.5 * (a.r * b.r + a.i * b.i);
                if (head == .complex and bin != 0 and bin != Transform.bins - 1) imag_in[k] += 0.5 * (a.r * b.i - a.i * b.r);
            };
        }
        _ = try runner.step(&opt, 1);
        if (step < tenth) first_loss += loss / @as(f64, @floatFromInt(tenth));
        if (step + tenth >= set.steps) last_loss += loss / @as(f64, @floatFromInt(tenth));
    }
    return .{ .first = first_loss, .last = last_loss };
}

const T = std.testing;

fn noise(gpa: A, frames: usize, seed: u64) !wav.Sound {
    const data = try gpa.alloc(f32, 2 * frames);
    var prng = std.Random.DefaultPrng.init(seed);
    for (data) |*v| v.* = 0.3 * (prng.random().float(f32) - 0.5);
    return .{ .rate = 48000, .channels = 2, .data = data };
}

test "planned sizes, half gain at the start and tiles that do not show" {
    for ([_]Head{ .real, .complex }, [_]usize{ 236_513, 238_658 }) |head, size| {
        var w = net.Weights.init(T.allocator, 5);
        defer w.deinit();
        var runner = try net.Runner.init(T.allocator, &w, null, Shape{ .frames = 8, .head = head, .loss = .none }, build);
        runner.deinit();
        try T.expectEqual(size, w.count());
    }
    var w = net.Weights.init(T.allocator, 5);
    defer w.deinit();
    var mix = try noise(T.allocator, 12_000, 1);
    defer mix.deinit(T.allocator);
    var a = try separate(T.allocator, &w, .real, mix, 16, null);
    defer a.deinit(T.allocator);
    var b = try separate(T.allocator, &w, .real, mix, 40, null);
    defer b.deinit(T.allocator);
    for (a.data, b.data, mix.data) |u, v, x| {
        try T.expectApproxEqAbs(u, v, 1e-5);
        // Near-zero heads give about half the mix.
        try T.expectApproxEqAbs(x / 2, u, 0.05);
    }
}

test "the printed-waveform gradient matches finite differences" {
    var prng = std.Random.DefaultPrng.init(2);
    var d: [3000]f32 = undefined;
    var want: [3000]f32 = undefined;
    for (&d, &want) |*a, *b| {
        a.* = prng.random().float(f32) - 0.5;
        b.* = prng.random().float(f32) - 0.5;
    }
    var grad: [3000]f32 = undefined;
    var scratch: [3000]f32 = undefined;
    _ = try waveformLoss(T.allocator, &d, &want, &grad);
    // Along the gradient itself, where the true slope is far from zero. The
    // loss has kinks, so the step is small.
    var most: f32 = 0;
    for (grad) |g| most = @max(most, @abs(g));
    var direction: [3000]f32 = undefined;
    var slope: f64 = 0;
    for (&direction, grad) |*v, g| {
        v.* = g / most;
        slope += @as(f64, v.*) * g;
    }
    const step = 1e-4;
    const original = d;
    for (&d, original, direction) |*a, o, v| a.* = o + step * v;
    const up = try waveformLoss(T.allocator, &d, &want, &scratch);
    for (&d, original, direction) |*a, o, v| a.* = o - step * v;
    const down = try waveformLoss(T.allocator, &d, &want, &scratch);
    try T.expectApproxEqRel(slope, (up - down) / (2 * step), 0.01);
}

test "a saturated head is pulled back and can learn again" {
    var mix = try noise(T.allocator, 24_000, 3);
    defer mix.deinit(T.allocator);
    const clips = [_]Clip{.{ .mix = mix, .target = mix }};
    for ([_]Head{ .real, .complex }) |head| {
        var w = net.Weights.init(T.allocator, 5);
        defer w.deinit();
        var first = try separate(T.allocator, &w, head, mix, 32, null);
        first.deinit(T.allocator);
        // The head's last bias, far into the flat part of tanh.
        const bias = w.tensors.items[w.tensors.items.len - 1];
        for (bias.st.data) |*v| v.* = 40;
        _ = try fit(T.allocator, &w, head, &clips, .{ .steps = 8, .frames = 16, .rate = 0.05 }, null);
        // Without the penalty it would still be exactly 40.
        for (bias.st.data) |v| try T.expect(v < 39.95);
    }
}

test "spectral and waveform training both lower their error" {
    // The target is the low half of the spectrum: a thing the gains can learn.
    var mix = try noise(T.allocator, 24_000, 3);
    defer mix.deinit(T.allocator);
    var target = try wav.Sound.scaled(T.allocator, mix, 1);
    defer target.deinit(T.allocator);
    for (0..2) |c| {
        var state: f32 = 0;
        for (0..24_000) |i| {
            state += 0.1 * (mix.data[2 * i + c] - state);
            target.data[2 * i + c] = state;
        }
    }
    const clips = [_]Clip{.{ .mix = mix, .target = target }};
    for ([_]Head{ .real, .complex }) |head| {
        var w = net.Weights.init(T.allocator, 5);
        defer w.deinit();
        var before = try separate(T.allocator, &w, head, mix, 32, null);
        defer before.deinit(T.allocator);
        _ = try fit(T.allocator, &w, head, &clips, .{ .steps = 12, .frames = 16, .rate = 2e-3 }, null);
        var after = try separate(T.allocator, &w, head, mix, 32, null);
        defer after.deinit(T.allocator);
        try T.expect(stems.score(target.data, after.data).? > stems.score(target.data, before.data).? + 1);
        const tuned = try fineTune(T.allocator, &w, head, &clips, 24_000, .{ .steps = 10, .rate = 5e-4 }, null);
        try T.expect(tuned.last < tuned.first);
    }
}
