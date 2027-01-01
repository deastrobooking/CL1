# CL1 in Symbiosis

**Local inference only.** The musician chooses a clip and an action. CL1 processes that selection in memory and returns notes or audio. Symbiosis keeps the original and lets the musician undo the result.

No training, uploads, project scanning, telemetry, feedback capture or dataset export. Audio, MIDI, corrections and features never go to a dataset tool. Only the requested result becomes part of the song. Discard analysis buffers after the job. The feature must work offline with the developer tools absent.

## Play CL1 Morph

In the Symbiosis source build with the S5 adapter, add **CL1 Morph** from Instruments. Connect Notes and stereo Out. Pick Amber and Cedar as the two scenes. Hold a note and move Morph. Open, Drive, Body and String adjust the sound. Level controls the output.

Symbiosis draws the panel using the module descriptor. Use the [S5 guide](CL1_Synth_S5.md) for the offline browser editor, local checkpoint, staging instructions and current limits. Try the [three automation scenes](symbiosis/README.md#a1-automation) to compare two sweeps on the same instrument.

## What the Symbiosis preview supports

Checked against [Symbiosis b178a56](https://github.com/ECOSYSTEM313/Symbiosis/tree/b178a56d436e9ceff7193be3381085f1f927fd94). The [clip editor guide](https://github.com/ECOSYSTEM313/Symbiosis/blob/b178a56d436e9ceff7193be3381085f1f927fd94/CL1/Guides/Analysis.md) shows the controls. The [host adapter](https://github.com/ECOSYSTEM313/Symbiosis/blob/b178a56d436e9ceff7193be3381085f1f927fd94/src/app/cl1_analysis.zig) runs adapted inference from `src/cl1` on workers and uses embedded checkpoints with checked digests.

- **CL1 → CL1 PITCH** converts a monophonic instrument to editable MIDI. **CL1 → CL1 VOICE** adds vocal phrasing for a single singer. Both feed the existing Starling workflow.
- **SPLIT AUDIO → CL1 DRUMS** produces aligned Drums and Rest tracks. The host handles conversion to and from 48 kHz. Its alignment and recombination test covers 44.1, 48 and 96 kHz. **VOICE+REST** uses Watershed for vocal isolation.
- The [R1 Repeat](https://github.com/ECOSYSTEM313/Symbiosis/blob/b178a56d436e9ceff7193be3381085f1f927fd94/CL1/Repeater/README.md) and [R2 Memory](https://github.com/ECOSYSTEM313/Symbiosis/blob/b178a56d436e9ceff7193be3381085f1f927fd94/CL1/Memory/README.md) guides describe the respective single-band and independent three-band repeat controls.

## Reference API for another host

The following examples use CL1's [standalone Zig module](../src/inference.zig). Import only the `cl1_inference` build module in the host. Bundle reviewed model files read-only. Run both actions on a background worker because they allocate memory.

| Action | Host hook | Call and result |
|---|---|---|
| Starling → Convert to MIDI | `src/app/starling.zig` after `Takes.render` | Call `transcribe` with mono f32 samples, source rate and Pitch bytes. Add Voice bytes for sung phrasing. Insert a new MIDI clip with notes and bends |
| Drums + remainder | `src/app/apart.zig` in the drums branch | Call `separate` with 48 kHz interleaved stereo f32 and Drums bytes. Place both outputs at the same origin |

```zig
const cl1 = @import("cl1_inference");

// In the Starling worker. Omit voice_model for a solo instrument.
var midi = try cl1.transcribe(alloc, mono, rate, .{
    .pitch_model = pitch_bytes,
    .voice_model = voice_bytes,
    .refine = true,
});
defer midi.deinit(alloc);

// In a separate CL1 Drums job.
var pair = try cl1.separate(alloc, stereo, 48000, drums_bytes);
defer pair.deinit(alloc);
```

- **Starling** returns positions in source sample frames. Convert to project time once. Preserve bends with a ±2-semitone instrument range. Keep existing Chords, Hits and live tracking unchanged. Voice needs future context.
- **CL1 Drums** returns `pair.target` and `pair.rest`. Reject other rates until the host has a tested round trip. Route the pair through existing effects once. Mute the original only after both tracks are ready.
- **Both** transfer ownership or copy the result before freeing it. On the main thread verify the clip revision and cancellation flag before insertion. Discard stale jobs. Reopening a project must play saved results even without the model.

## Release check

Run on the development machine with a local candidate directory containing `pitch.cl1m`, `voice.cl1m` and `drums.cl1m`.

```sh
tools/zig build check-music -Doptimize=ReleaseSafe -- data/music
# Stage this exact preview once, on the developer Mac
tools/stage_music.sh
```

The [check](../examples/check_music.zig) uses a generated tone and stereo impulses. It verifies note pitch, bounds and recombination. It cannot establish musical quality or model identity. The staging script checks the [three pinned SHA-256 digests](../tools/music-preview-01.sha256) and creates `data/releases/music-preview-01` locally. Verify the same trusted digests in the host build. Drums and Kick share an architecture ID. Keep Voice paired with its tested Pitch version.

Before release, verify offline operation, no writes outside requested project results, correct timing on warped and reversed clips, cancellation, undo and missing-model recovery. Compare against the current DAW on independently prepared test material. Keep the feature experimental until these checks pass.

## Play the experimental S2 instrument

Use [S2](CL1_Synth_S2.md) in a 48 kHz rack. Verify the developer-supplied checkpoint digest and load it on a worker. Keep the instrument at a stable address until every voice has stopped.

```zig
// Once on a worker, in stable host storage
rack.instrument = try cl1.Synth.init(alloc, model_bytes, 48000);
rack.lead = rack.instrument.voice(transport_sample);

// In the callback, one mono buffer and queue per voice
rack.lead.render(mono, &queue);
```

Sort `[]const cl1.SynthEvent` by absolute sample. Pass the unconsumed suffix forward. Send `.on` with MIDI pitch and normalized velocity, then `.off`. Another note on the same voice plays legato. Pressure, timbre and wheel use 0–1. Wheel changes harmonic balance. Use finite controls and start with pitches 28–68 and velocities 0.1–1. The host owns voice allocation, gain and mixing. Reset each voice with `rack.lead.reset(new_sample)` on seek or panic and discard stale events. Fade before stealing a voice to avoid clicks.

Keep the callback free of file access, training and logging. The existing clip preview and its manifest stay separate. This instrument still needs a Symbiosis rack adapter and callback tests.

## Load an S3 instrument

For a patch learned from isolated notes, use the [S3 guide](CL1_Synth_S3.md). Verify the reviewed `synth3.cl1m` digest before loading it on a worker. Store the instrument in stable host memory like S2.

```zig
rack.patch = try cl1.Instrument.init(alloc, model_bytes, 48000);
rack.voice = rack.patch.voice(transport_sample);
// In the callback
rack.voice.render(mono, &queue);
```

Use the same absolute event clock and reset behavior as S2. Send note-on and note-off only. Keep a separate voice for each overlapping note and allow half a second for its release. The preview covers pitches 40–64 and velocities 0.25–1. No training inputs, manifest or WAV files ship with the instrument. Leave the feature disabled if the model fails validation.

## Play S4 Morph

Use [S4](CL1_Synth_S4.md) as a local instrument. On a worker verify the checkpoint digest, load it into stable rack storage and optionally prepare one shared cache. Keep both alive while any voice is playing.

```zig
rack.s4 = try cl1.Morph.init(alloc, model_bytes);
rack.cache.build(&rack.s4.model); // rack.cache is cl1.MorphCache
rack.voice = try rack.s4.voice(sample_rate, transport_sample);
rack.voice.cache = &rack.cache; // omit for direct network evaluation

// In the callback, queue is a sorted []const cl1.MorphEvent
rack.voice.render(mono, &queue);
```

Map the triangle to normalized `.analog`, `.table` and `.fm` weights in a `cl1.MorphPatch`. Send a complete `.patch` on change. Color, interaction, brightness and pressure run from 0 to 1. Bend uses semitones. Send `.on` with MIDI pitch and normalized velocity and `.off` on release. Use absolute sample positions, preserve unconsumed events, and call `reset(new_sample)` on seek or panic. Reapply the patch after reset. The host handles voice assignment, mixing and gain. Rates from 32 through 192 kHz are accepted.

This is a proposed rack connection. Only the local model and inference module are needed. Keep the web preview, training tool and developer checks outside the DAW.

## Sync S4.1 motion

Use the existing S4 checkpoint and [S4.1 controls](CL1_Synth_S41.md). Prepare a `cl1.MorphPath{}` off the audio thread. Call `try path.append(.{ analog, table, fm })` for each point, then publish an immutable path with at least two distinct points. Keep one `cl1.MorphTransport{}` per synchronized group. Set its mode to `.loop`, `.bounce` or `.once`. Use `setReverse` for direction changes.

Call `try motion.tempo(bpm, beats_per_cycle)` on tempo changes. On a seek call `motion.seek(quarter_notes_from_clip_start)` and reset each voice at the matching absolute sample. Split processing at tempo changes and at the motion grid. Use this pattern inside the block loop.

```zig
const n = @min(block_remaining, motion.available());
const phase = motion.cycles;
if (motion.tick(n, sample_rate)) {
    const point = path.at(phase, motion.mode, motion.reverse);
    patch.analog = point[0];
    patch.table = point[1];
    patch.fm = point[2];
    for (voices) |*v| v.apply(.{ .at = v.clock, .kind = .{ .patch = patch } });
}
// Render n frames from each voice into the host mixer before advancing again.
```

Advance the clock once for the whole group. Preserve the remaining slice across callbacks. Only advance while the transport runs. The browser's save/load controls are for explicit user-managed patch files. The host can store patch settings in its ordinary project format without a dataset connection. No DAW modifications ship in this preview.

## Play S4.2 with per-note expression

Prepare the S4 instrument and its read-only cache on a worker. Keep them at stable addresses. The new [six-voice rack](CL1_Synth_S42.md) owns the voice clocks, allocator logic and mono mix.

```zig
rack.poly = try cl1.MorphRack.init(&rack.s4.model, &rack.cache, sample_rate);
try rack.poly.path.append(.{ 1, 0, 0 });
try rack.poly.path.append(.{ 0, 1, 0 });
try rack.poly.path.append(.{ 0, 0, 1 });
rack.poly.expression(true, 0.65);
try rack.poly.play(.loop, false, bpm, 4, true);
```

In the callback, split the output at each incoming event sample. Render the preceding slice with `rack.poly.render(mono)`, then apply `rack.poly.midi(status, data1, data2)` before rendering the next slice. Supply a zero second data byte for channel pressure. Pass complete MIDI 1 channel messages. Feed the rack from the host's selected input. The browser device selector belongs only to the standalone preview.

Use `play` with the last argument false to change tempo while preserving phase. Call `panic()` and `seek(quarter_notes)` on discontinuities. Use `stopMotion()` to freeze motion. Avoid mutating the path from a concurrent UI thread. The rack renders a complete mono buffer and overwrites its destination. Mix it with other tracks afterward. No training or performance capture takes place in the rack.

## Add S4.3 oscillator B and stereo effects

Prepare one `cl1.MorphSpace` per rack on a worker. It contains approximately 1.1 MiB of delay history, so keep it off the callback stack. Initialize it with `.{}`. Keep the model and cache at stable addresses as in S4.2.

```zig
rack.poly.layer(.{
    .b = .{ .analog = 0, .table = 0.92, .fm = 0.08, .color = 0.65 },
    .balance = 0.43, .tune = 0.09, .orbit = 0.78, .speed = 0.17,
    .attack = 0.08, .decay = 0.72, .sustain = 0.78, .release = 0.86,
});
rack.space.set(0.62, 0.23);

// Per event-aligned slice. Left and right must be disjoint and equally long.
rack.poly.render(left);
rack.space.process(left, right, sample_rate, bpm);
```

Use seconds for the envelope, semitones for tuning, Hz for speed and normalized numbers for the mix controls. Update the layer from the audio thread at the appropriate event boundary. Smooth rapid parameter automation in the host. Continue processing release and effect tails. Call both `rack.poly.panic()` and `rack.space.reset()` on emergency stop. Never serialize delay history, model caches, MIDI events or live voice state with an instrument preset. The [S4.3 preview](CL1_Synth_S43.md) is separate from the Symbiosis application.
