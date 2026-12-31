//! The IDX format of the MNIST files: a big-endian header, then one byte per
//! pixel or label. The bytes are untrusted, so every length and label is
//! checked before anything is read through them.
const std = @import("std");
const cpu = @import("../ops/cpu.zig");
const A = std.mem.Allocator;

const image_magic = 2051;
const label_magic = 2049;

fn word(b: []const u8, at: usize) usize {
    return std.mem.readInt(u32, b[at..][0..4], .big);
}

/// What the caller requires of a split.
pub const Shape = struct { count: usize, rows: usize, cols: usize, classes: usize };

/// Borrows the two file images it was parsed from.
pub const Images = struct {
    shape: Shape,
    pixels: []const u8,
    labels: []const u8,

    pub fn parse(images: []const u8, labels: []const u8, want: Shape) !Images {
        if (images.len < 16 or labels.len < 8) return error.ShortHeader;
        if (word(images, 0) != image_magic or word(labels, 0) != label_magic) return error.BadMagic;
        if (word(images, 8) != want.rows or word(images, 12) != want.cols) return error.Geometry;
        if (want.count == 0 or word(images, 4) != want.count or word(labels, 4) != want.count) return error.RecordCount;
        const size = try std.math.mul(usize, try std.math.mul(usize, want.count, want.rows), want.cols);
        if (images.len - 16 != size or labels.len - 8 != want.count) return error.Payload;
        for (labels[8..]) |y| if (y >= want.classes) return error.Label;
        return .{ .shape = want, .pixels = images[16..], .labels = labels[8..] };
    }

    /// Fills a fixed-size batch with the samples `ids`, pixels scaled to
    /// [0, 1]. A short batch is padded with zero images whose label is
    /// ignored by the cross-entropy.
    pub fn gather(d: Images, ids: []const usize, x: []f32, y: []u32) !void {
        const width = d.shape.rows * d.shape.cols;
        const batch = y.len;
        if (ids.len == 0 or ids.len > batch or x.len != batch * width) return error.BatchSize;
        for (ids) |id| if (id >= d.labels.len) return error.Sample;
        for (ids, 0..) |id, i| {
            y[i] = d.labels[id];
            for (d.pixels[id * width ..][0..width], x[i * width ..][0..width]) |u, *v| v.* = @as(f32, @floatFromInt(u)) * (1.0 / 255.0);
        }
        @memset(x[ids.len * width ..], 0);
        @memset(y[ids.len..], cpu.ignore_label);
    }
};

/// One split read from disk.
pub const Files = struct {
    image_bytes: []u8,
    label_bytes: []u8,
    data: Images,

    /// Reads `<name>-images-idx3-ubyte` and `<name>-labels-idx1-ubyte`.
    pub fn open(gpa: A, io: std.Io, dir: std.Io.Dir, name: []const u8, want: Shape) !Files {
        const size = try std.math.mul(usize, try std.math.mul(usize, want.count, want.rows), want.cols);
        var buf: [256]u8 = undefined;
        const images = try dir.readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}-images-idx3-ubyte", .{name}), gpa, .limited(size + 18));
        errdefer gpa.free(images);
        const labels = try dir.readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}-labels-idx1-ubyte", .{name}), gpa, .limited(want.count + 10));
        errdefer gpa.free(labels);
        return .{ .image_bytes = images, .label_bytes = labels, .data = try Images.parse(images, labels, want) };
    }

    pub fn close(f: *Files, gpa: A) void {
        gpa.free(f.image_bytes);
        gpa.free(f.label_bytes);
        f.* = undefined;
    }
};

const T = std.testing;

// Two 2x3 images with labels 3 and 9.
fn fixture() struct { img: [28]u8, lab: [10]u8 } {
    var img = [_]u8{ 0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3 } ++ @as([12]u8, @splat(0));
    img[16] = 255;
    img[22] = 51;
    return .{ .img = img, .lab = .{ 0, 0, 8, 1, 0, 0, 0, 2, 3, 9 } };
}
const small = Shape{ .count = 2, .rows = 2, .cols = 3, .classes = 10 };

test "a short batch is gathered in order and padded with ignored rows" {
    const f = fixture();
    const d = try Images.parse(&f.img, &f.lab, small);
    var x: [18]f32 = @splat(7);
    var y: [3]u32 = undefined;
    try d.gather(&.{ 1, 0 }, &x, &y);
    try T.expectApproxEqAbs(@as(f32, 0.2), x[0], 1e-6);
    try T.expect(x[6] == 1 and x[12] == 0 and x[17] == 0);
    try T.expectEqualSlices(u32, &.{ 9, 3, cpu.ignore_label }, &y);
    try T.expectError(error.Sample, d.gather(&.{ 0, 2 }, &x, &y));
    try T.expectError(error.BatchSize, d.gather(&.{}, &x, &y));
    try T.expectError(error.BatchSize, d.gather(&.{0}, x[0..12], &y));
}

test "damaged IDX files are refused" {
    var f = fixture();
    try T.expectError(error.Payload, Images.parse(f.img[0..27], &f.lab, small));
    try T.expectError(error.ShortHeader, Images.parse(f.img[0..3], &f.lab, small));
    var more = small;
    more.count = 1;
    try T.expectError(error.RecordCount, Images.parse(&f.img, &f.lab, more));
    f.img[2] = 0;
    try T.expectError(error.BadMagic, Images.parse(&f.img, &f.lab, small));
    f.img[2] = 8;
    f.img[11] = 3;
    try T.expectError(error.Geometry, Images.parse(&f.img, &f.lab, small));
    f.img[11] = 2;
    f.lab[9] = 10;
    try T.expectError(error.Label, Images.parse(&f.img, &f.lab, small));
}

test "a split is read from disk, and a longer file is refused" {
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    const f = fixture();
    try tmp.dir.writeFile(T.io, .{ .sub_path = "train-images-idx3-ubyte", .data = &f.img });
    try tmp.dir.writeFile(T.io, .{ .sub_path = "train-labels-idx1-ubyte", .data = &f.lab });
    var files = try Files.open(T.allocator, T.io, tmp.dir, "train", small);
    try T.expectEqual(@as(u8, 9), files.data.labels[1]);
    files.close(T.allocator);
    try tmp.dir.writeFile(T.io, .{ .sub_path = "train-labels-idx1-ubyte", .data = &(f.lab ++ [_]u8{0}) });
    try T.expectError(error.Payload, Files.open(T.allocator, T.io, tmp.dir, "train", small));
}
