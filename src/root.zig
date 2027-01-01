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
//!   quant     quantizers, fixed point, and the int8 model exporter
//!   runtime   integer-only inference; imports nothing from the engine
//!   memory    fixed-workspace planning
//!   research  reference kernels that have not yet earned a registry entry
pub const layout = @import("core/layout.zig");
pub const alias = @import("core/alias.zig");
pub const tensor = @import("core/tensor.zig");
pub const schema = @import("ops/schema.zig");
pub const cpu = @import("ops/cpu.zig");
pub const clifford = @import("ops/clifford.zig");
pub const gemm = @import("ops/gemm.zig");
pub const temporal = @import("ops/temporal.zig");
pub const spatial = @import("ops/spatial.zig");
pub const norm = @import("ops/norm.zig");
pub const rows = @import("ops/rows.zig");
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
/// The music model plan's signal layer: files, time, pitch, notes, spectra.
pub const audio = struct {
    pub const wav = @import("audio/wav.zig");
    pub const clock = @import("audio/clock.zig");
    pub const midi = @import("audio/midi.zig");
    pub const resample = @import("audio/resample.zig");
    pub const pitch = @import("audio/pitch.zig");
    pub const notes = @import("audio/notes.zig");
    pub const stft = @import("audio/stft.zig");
    pub const stems = @import("audio/stems.zig");
};
/// The music model plan's models, their training and decoding.
pub const music = struct {
    pub const repeat = @import("music/repeat.zig");
    pub const gesture = @import("music/gesture.zig");
    pub const phrase = @import("music/phrase.zig");
    pub const ensemble = @import("music/ensemble.zig");
    pub const room_send = @import("music/room_send.zig");
    pub const c3 = @import("music/c3.zig");
    pub const saturation = @import("music/saturation.zig");
    pub const circuit = @import("music/circuit.zig");
    pub const distressor = @import("music/distressor.zig");
    pub const forge = @import("music/forge.zig");
    pub const rev = @import("music/rev.zig");
    pub const rev_fit = @import("music/rev_fit.zig");
    pub const net = @import("music/net.zig");
    pub const fixtures = @import("music/fixtures.zig");
    pub const labels = @import("music/labels.zig");
    pub const score = @import("music/score.zig");
    pub const pitch = @import("music/pitch_model.zig");
    pub const voice = @import("music/voice_model.zig");
    pub const drums = @import("music/drum_model.zig");
    pub const poly = @import("music/poly.zig");
    pub const motion = @import("music/motion.zig");
    pub const space = @import("music/space.zig");
    pub const duo = @import("music/duo.zig");
    pub const morph = @import("music/morph.zig");
    pub const morph_train = @import("music/morph_train.zig");
    pub const synth = @import("music/synth_model.zig");
};
pub const data = struct {
    pub const idx = @import("data/idx.zig");
    pub const cifar = @import("data/cifar.zig");
    pub const sampler = @import("data/sampler.zig");
};
pub const quant = @import("quant/quant.zig");
/// Host side of deployment: writes the blob the int8 runtime reads.
pub const exporter = @import("quant/export.zig");
/// Integer-only inference. Also built on its own for bare-metal targets.
pub const runtime = @import("runtime/infer.zig");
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
    std.testing.refAllDecls(audio);
    std.testing.refAllDecls(music);
    _ = music.gesture;
    _ = music.phrase;
    _ = studio;
    _ = workstation;
    _ = synth_stack;
    _ = pads;
    _ = music.ensemble;
    _ = music.room_send;
    _ = music.rev;
    _ = music.rev_fit;
    _ = music.c3;
    _ = music.saturation;
    _ = music.circuit;
    _ = music.distressor;
    _ = music.forge;
    _ = music.synth.temporal;
    _ = music.synth.instrument;
    std.testing.refAllDecls(research);
    _ = @import("golden.zig");
}

pub const flagship = @import("music/flagship.zig");
pub const studio = @import("music/studio.zig");
pub const workstation = @import("music/workstation.zig");
pub const synth_stack = @import("music/stack.zig");
pub const pads = @import("music/pads.zig");
