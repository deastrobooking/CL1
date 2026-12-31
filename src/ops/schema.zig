//! Semantic operator table: stable IDs and contracts, no kernels.
//!
//! Audit section 8.2 splits the registry in two. This file is the semantic
//! half: what an operation means, what backward must keep alive, and what
//! numerical freedom a plan was built under. Kernels live in cpu.zig and
//! are free to change without touching a persisted ID.
const std = @import("std");

/// 32-bit and explicit: IDs are persisted, enum order is not (review 4.7).
/// Core ops stay below `extension_base`; out-of-tree ops go at or above it.
pub const OpId = enum(u32) {
    add = 1,
    sub = 2,
    mul = 3,
    neg = 16,
    relu = 17,
    tanh = 18,
    matmul = 32,
    sum = 48,
    softmax_cross_entropy = 49,
    softmax = 50,
    layer_norm = 51,
    fake_quant = 56,
    geometric = 64,
    conv2d = 80,
    max_pool2d = 81,
    avg_pool2d = 82,
    batch_norm = 83,
    batch_moments = 84,
    scan = 96,
};
pub const extension_base: u32 = 0x8000_0000;

/// Signature families. One scalar evaluator cannot express all of these
/// iteration domains, so each family gets its own kernel entry point.
pub const Family = enum {
    elementwise_binary,
    elementwise_unary,
    matrix_product,
    reduction,
    /// Fused loss with integer targets as an attribute.
    fused_loss,
    /// Quantize-dequantize with a straight-through gradient.
    quantizer,
    /// Bilinear over a protected trailing coefficient axis (Clifford).
    structured_bilinear,
    /// Bilinear over sliding windows of an NHWC image.
    spatial_product,
    /// Window reduction over an NHWC image.
    spatial_pool,
    /// Maps each row of the last axis to a row of the same length.
    row_map,
    /// First-order linear recurrence along the last axis.
    recurrence,
    /// Statistics per channel over every other axis.
    channel_norm,
};

pub const Effects = enum { pure };

/// What the pullback reads. Computed per operation here; a tape may narrow
/// it further by which derivatives were actually requested.
pub const Saves = packed struct(u8) {
    in0: bool = false,
    in1: bool = false,
    out: bool = false,
    _pad: u5 = 0,
};

pub const DType = enum(u8) { f32 = 1 };

/// Type rule. Only f32 exists today; mixed inputs are rejected rather than
/// silently promoted, so adding bf16/f64 forces an explicit decision here.
pub fn promote(a: DType, b: DType) error{DTypeMismatch}!DType {
    if (a != b) return error.DTypeMismatch;
    return a;
}

/// Part of any plan key: a plan built under `fma_allowed` is not
/// bit-equivalent to one built under `strict` (review 4.2).
pub const NumericPolicy = enum(u8) {
    /// Separate multiply and add, reductions in logical index order.
    strict = 0,
    /// Contracted multiply-add permitted: matmul uses the packed engine.
    fma_allowed = 1,
};
pub const default_policy: NumericPolicy = .strict;

pub const Spec = struct {
    id: OpId,
    name: []const u8,
    schema_version: u16 = 1,
    family: Family,
    arity: u8,
    saves: Saves,
    effects: Effects = .pure,
};

pub const registry = [_]Spec{
    .{ .id = .add, .name = "add", .family = .elementwise_binary, .arity = 2, .saves = .{} },
    .{ .id = .sub, .name = "sub", .family = .elementwise_binary, .arity = 2, .saves = .{} },
    .{ .id = .mul, .name = "mul", .family = .elementwise_binary, .arity = 2, .saves = .{ .in0 = true, .in1 = true } },
    .{ .id = .neg, .name = "neg", .family = .elementwise_unary, .arity = 1, .saves = .{} },
    .{ .id = .relu, .name = "relu", .family = .elementwise_unary, .arity = 1, .saves = .{ .out = true } },
    .{ .id = .tanh, .name = "tanh", .family = .elementwise_unary, .arity = 1, .saves = .{ .out = true } },
    .{ .id = .matmul, .name = "matmul", .family = .matrix_product, .arity = 2, .saves = .{ .in0 = true, .in1 = true } },
    .{ .id = .sum, .name = "sum", .family = .reduction, .arity = 1, .saves = .{} },
    .{ .id = .softmax_cross_entropy, .name = "softmax_cross_entropy", .family = .fused_loss, .arity = 1, .saves = .{ .in0 = true } },
    .{ .id = .fake_quant, .name = "fake_quant", .family = .quantizer, .arity = 1, .saves = .{ .in0 = true } },
    .{ .id = .geometric, .name = "geometric", .family = .structured_bilinear, .arity = 2, .saves = .{ .in0 = true, .in1 = true } },
    .{ .id = .conv2d, .name = "conv2d", .family = .spatial_product, .arity = 2, .saves = .{ .in0 = true, .in1 = true } },
    .{ .id = .max_pool2d, .name = "max_pool2d", .family = .spatial_pool, .arity = 1, .saves = .{ .in0 = true } },
    .{ .id = .batch_norm, .name = "batch_norm", .family = .channel_norm, .arity = 1, .saves = .{ .in0 = true } },
    .{ .id = .batch_moments, .name = "batch_moments", .family = .channel_norm, .arity = 1, .saves = .{} },
    .{ .id = .avg_pool2d, .name = "avg_pool2d", .family = .spatial_pool, .arity = 1, .saves = .{} },
    .{ .id = .softmax, .name = "softmax", .family = .row_map, .arity = 1, .saves = .{ .out = true } },
    .{ .id = .layer_norm, .name = "layer_norm", .family = .row_map, .arity = 1, .saves = .{ .in0 = true } },
    .{ .id = .scan, .name = "scan", .family = .recurrence, .arity = 2, .saves = .{ .in0 = true, .out = true } },
};

comptime {
    if (registry.len != @typeInfo(OpId).@"enum".field_names.len) @compileError("op without a registry entry");
    for (registry, 0..) |x, i| {
        if (@backingInt(x.id) >= extension_base) @compileError("core op in extension range");
        for (registry[0..i]) |y| {
            if (x.id == y.id or std.mem.eql(u8, x.name, y.name)) @compileError("duplicate op");
        }
    }
}

pub fn spec(id: OpId) Spec {
    inline for (registry) |s| if (s.id == id) return s;
    unreachable;
}

/// Checked lookup for IDs that came from outside (a decoded graph, an ABI).
pub fn lookup(raw: u32) error{UnknownOp}!Spec {
    for (registry) |s| if (@backingInt(s.id) == raw) return s;
    return error.UnknownOp;
}

const T = std.testing;

test "lookup is by stable id, not enum order" {
    try T.expectEqualStrings("mul", (try lookup(3)).name);
    try T.expectEqualStrings("matmul", (try lookup(32)).name);
    try T.expectError(error.UnknownOp, lookup(99));
    try T.expectError(error.UnknownOp, lookup(extension_base));
}

test "save contract: add keeps nothing, mul keeps both" {
    try T.expectEqual(Saves{}, spec(.add).saves);
    try T.expect(spec(.mul).saves.in0 and spec(.mul).saves.in1 and !spec(.mul).saves.out);
    try T.expect(spec(.tanh).saves.out and !spec(.tanh).saves.in0);
}

test "dtype promotion is explicit" {
    try T.expectEqual(DType.f32, try promote(.f32, .f32));
}
