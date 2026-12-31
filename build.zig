const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("cl1", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // zig build test
    const tests = b.addTest(.{ .root_module = mod });
    const test_step = b.step("test", "Run every unit test in the engine");
    test_step.dependOn(&b.addRunArtifact(tests).step);

    // zig build example -- trains a small MLP and prints the loss curve
    const example = b.addExecutable(.{
        .name = "train_xor",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/train_xor.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "cl1", .module = mod }},
        }),
    });
    const example_step = b.step("example", "Train the XOR MLP example");
    example_step.dependOn(&b.addRunArtifact(example).step);

    // zig build bench -- always ReleaseFast, numbers are meaningless otherwise
    const bench_mod = b.addModule("cl1_fast", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    const use_blas = b.option(bool, "blas", "Compare matmul against Accelerate (default: on for macOS)") orelse (target.result.os.tag == .macos);
    const bench_options = b.addOptions();
    bench_options.addOption(bool, "blas", use_blas);
    const bench = b.addExecutable(.{
        .name = "baseline",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/baseline.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "cl1", .module = bench_mod }},
        }),
    });
    bench.root_module.addOptions("build_options", bench_options);
    if (use_blas) bench.root_module.linkFramework("Accelerate", .{});
    const bench_step = b.step("bench", "Run the baseline performance harness");
    bench_step.dependOn(&b.addRunArtifact(bench).step);
}
