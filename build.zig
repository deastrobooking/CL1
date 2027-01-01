const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("cl1", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Host-facing module. The DAW supplies model bytes and audio in memory.
    const inference = b.addModule("cl1_inference", .{
        .root_source_file = b.path("src/inference.zig"),
        .target = target,
        .optimize = optimize,
    });

    // zig build test
    const tests = b.addTest(.{ .root_module = mod });
    const test_step = b.step("test", "Run every unit test in the engine");
    test_step.dependOn(&b.addRunArtifact(tests).step);

    const check_music = b.addExecutable(.{
        .name = "check_music",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/check_music.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "cl1_inference", .module = inference }},
        }),
    });
    test_step.dependOn(&check_music.step);
    const check_run = b.addRunArtifact(check_music);
    check_run.addPassthruArgs();
    b.step("check-music", "Check a local Pitch, Voice and Drums bundle on generated probes").dependOn(&check_run.step);

    // The guide modules are standalone files: each is its own test root.
    // (Guide 05 is already covered: src/ops/gemm.zig imports it.)
    for ([_][]const u8{ "g02_tape", "g03_ownership", "g04_plans", "g06_engine" }) |name| {
        const guide = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(b.fmt("src/guides/{s}.zig", .{name})),
            .target = target,
            .optimize = optimize,
        }) });
        test_step.dependOn(&b.addRunArtifact(guide).step);
    }

    // zig build runtime: the int8 runtime as a static library for a
    // bare-metal Cortex-M4, with no operating system and no libc. `test`
    // depends on it, so the freestanding build cannot rot unnoticed.
    const mcu = b.resolveTargetQuery(.{ .cpu_arch = .thumb, .os_tag = .freestanding, .abi = .eabi, .cpu_model = .{ .explicit = &std.Target.arm.cpu.cortex_m4 } });
    const runtime = b.addLibrary(.{
        .name = "cl1rt",
        .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/runtime/c_abi.zig"),
            .target = mcu,
            .optimize = .ReleaseSmall,
            .unwind_tables = .none,
        }),
    });
    runtime.bundle_compiler_rt = true; // 64-bit shifts on a 32-bit core
    const runtime_step = b.step("runtime", "Cross-compile the int8 runtime for a bare-metal Cortex-M4");
    runtime_step.dependOn(&b.addInstallArtifact(runtime, .{}).step);
    test_step.dependOn(&runtime.step);
    const abi_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/runtime/c_abi.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    test_step.dependOn(&b.addRunArtifact(abi_tests).step);

    // zig build example / zig build classify
    for ([_][3][]const u8{
        .{ "example", "train_xor", "Train the XOR MLP example" },
        .{ "classify", "train_classifier", "Train a classifier, then check it with int8 weights" },
    }) |e| {
        const exe = b.addExecutable(.{
            .name = e[1],
            .root_module = b.createModule(.{
                .root_source_file = b.path(b.fmt("examples/{s}.zig", .{e[1]})),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "cl1", .module = mod }},
            }),
        });
        b.step(e[0], e[2]).dependOn(&b.addRunArtifact(exe).step);
    }

    // zig build mnist -- [data directory] [--fma]. The data is not part of the
    // repository; the tests of the application use synthetic images. Always
    // optimized: a Debug run takes far too long to be useful.
    const mnist_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("examples/train_mnist.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "cl1", .module = mod }},
    }) });
    test_step.dependOn(&b.addRunArtifact(mnist_tests).step);
    const release = b.addModule("cl1_release", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
    });
    const mnist = b.addExecutable(.{
        .name = "train_mnist",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/train_mnist.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{.{ .name = "cl1", .module = release }},
        }),
    });
    const run_mnist = b.addRunArtifact(mnist);
    run_mnist.addPassthruArgs();
    b.step("mnist", "Train and test on MNIST (guide 08)").dependOn(&run_mnist.step);

    // zig build cifar -- [directory] [--epochs N] ... ReleaseFast: an epoch
    // of a residual network is minutes of arithmetic.
    const cifar_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("examples/train_cifar.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "cl1", .module = mod }},
    }) });
    test_step.dependOn(&b.addRunArtifact(cifar_tests).step);
    const fast = b.addModule("cl1_cifar", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    const cifar = b.addExecutable(.{
        .name = "train_cifar",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/train_cifar.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "cl1", .module = fast }},
        }),
    });
    const run_cifar = b.addRunArtifact(cifar);
    run_cifar.addPassthruArgs();
    b.step("cifar", "Train and test a residual network on CIFAR-10").dependOn(&run_cifar.step);

    // zig build audio -- midi ... | oracle ...
    const audio_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("examples/audio.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "cl1", .module = mod }},
    }) });
    test_step.dependOn(&b.addRunArtifact(audio_tests).step);
    const audio_tool = b.addExecutable(.{
        .name = "cl1_audio",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/audio.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "cl1", .module = fast }},
        }),
    });
    const run_audio = b.addRunArtifact(audio_tool);
    run_audio.addPassthruArgs();
    b.step("audio", "Transcribe to MIDI, or score separation baselines").dependOn(&run_audio.step);

    // zig build music -- all DIR | pitch | voice | drums | kick | synth | ...
    const music = b.addExecutable(.{
        .name = "cl1_music",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/music.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "cl1", .module = fast }},
        }),
    });
    const run_music = b.addRunArtifact(music);
    run_music.addPassthruArgs();
    b.step("music", "Prototype the music models: train, score, transcribe, split, play").dependOn(&run_music.step);
    // The test step compiles it too.
    test_step.dependOn(&music.step);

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
