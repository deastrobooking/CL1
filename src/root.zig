//! CL1: a native Zig engine for model training and predictable inference.
//!
//! Layering (each layer imports only the ones above it):
//!   core      layout, storage, tensor handles
//!   ops       semantic schema and CPU kernels
//!   autograd  eager tape with logical gradients; one set of derivative rules
//!   compile   lowers a tape into a prepared, allocation-free program
//!   nn        layers, losses, simple optimizers
//!   train     parameter groups, schedules, checkpoints
//!   data      dataset file formats
//!   memory    fixed-workspace planning
//!   research  reference kernels that have not yet earned a registry entry
pub const layout = @import("core/layout.zig");
pub const alias = @import("core/alias.zig");
pub const tensor = @import("core/tensor.zig");
pub const schema = @import("ops/schema.zig");
pub const cpu = @import("ops/cpu.zig");
pub const clifford = @import("ops/clifford.zig");
pub const gemm = @import("ops/gemm.zig");
pub const spatial = @import("ops/spatial.zig");
pub const autograd = @import("autograd/tape.zig");
pub const compile = struct {
    pub const program = @import("compile/program.zig");
    pub const session = @import("compile/session.zig");
};
pub const nn = struct {
    pub const layers = @import("nn/layers.zig");
    pub const optim = @import("nn/optim.zig");
};
pub const train = @import("train/optimizer.zig");
pub const data = struct {
    pub const idx = @import("data/idx.zig");
};
pub const quant = @import("quant/quant.zig");
pub const memory = struct {
    pub const plan = @import("memory/plan.zig");
};
pub const research = struct {
    pub const tensor_train = @import("research/tensor_train.zig");
    pub const latent = @import("research/latent.zig");
    pub const ssm = @import("research/ssm.zig");
    pub const optical = @import("research/optical.zig");
};

pub const Layout = layout.Layout;
pub const Tensor = tensor.Tensor;
pub const Tape = autograd.Tape;
pub const ValueId = autograd.ValueId;
pub const Grads = autograd.Grads;
pub const Program = compile.program.Program;
pub const Session = compile.session.Session;
pub const Optimizer = train.Optimizer;

test {
    const std = @import("std");
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(nn);
    std.testing.refAllDecls(memory);
    std.testing.refAllDecls(compile);
    std.testing.refAllDecls(data);
    std.testing.refAllDecls(research);
}
