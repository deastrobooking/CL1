//! C entry points of the int8 runtime. Root file of the static library that
//! `zig build runtime` cross-compiles for a bare-metal target.
//!
//!   int cl1_scratch_len(const uint8_t *blob, size_t blob_len);
//!   int cl1_run(const uint8_t *blob, size_t blob_len,
//!               const int8_t *input, size_t input_len,
//!               int8_t *out, size_t out_cap,
//!               int8_t *scratch, size_t scratch_len);
//!
//! Both return a length (zero or more) or a negative error code. Nothing is
//! allocated and no state is kept between calls.
const infer = @import("infer.zig");

fn code(e: infer.Error) c_int {
    return switch (e) {
        error.Truncated => -1,
        error.BadMagic => -2,
        error.BadVersion => -3,
        error.BadLength => -4,
        error.BadChecksum => -5,
        error.BadLayer => -6,
        error.Shape => -7,
        error.Scratch => -8,
    };
}

/// Bytes of scratch `cl1_run` needs for this blob.
export fn cl1_scratch_len(blob: [*]const u8, blob_len: usize) c_int {
    const m = infer.Model.parse(blob[0..blob_len]) catch |e| return code(e);
    return @intCast(m.scratchLen());
}

/// Writes the output codes to `out` and returns how many there are.
export fn cl1_run(blob: [*]const u8, blob_len: usize, input: [*]const i8, input_len: usize, out: [*]i8, out_cap: usize, scratch: [*]i8, scratch_len: usize) c_int {
    const m = infer.Model.parse(blob[0..blob_len]) catch |e| return code(e);
    if (out_cap < m.out_width) return code(error.Shape);
    const y = m.run(input[0..input_len], scratch[0..scratch_len]) catch |e| return code(e);
    @memcpy(out[0..y.len], y);
    return @intCast(y.len);
}

test "C entry points" {
    const std = @import("std");
    const blob = infer.handBlob();
    var out: [1]i8 = undefined;
    var scratch: [4]i8 = undefined;
    const in = [_]i8{ 10, 4 };
    try std.testing.expectEqual(@as(c_int, 4), cl1_scratch_len(&blob, blob.len));
    try std.testing.expectEqual(@as(c_int, 1), cl1_run(&blob, blob.len, &in, 2, &out, 1, &scratch, 4));
    try std.testing.expectEqual(@as(i8, 8), out[0]);
    try std.testing.expectEqual(@as(c_int, -1), cl1_run(&blob, 5, &in, 2, &out, 1, &scratch, 4));
    try std.testing.expectEqual(@as(c_int, -7), cl1_run(&blob, blob.len, &in, 2, &out, 0, &scratch, 4));
    try std.testing.expectEqual(@as(c_int, -8), cl1_run(&blob, blob.len, &in, 2, &out, 1, &scratch, 1));
}
