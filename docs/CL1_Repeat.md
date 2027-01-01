# CL1 Repeat and Memory

CL1 provides two stereo effects. **Repeat (R1)** chooses one band or the full signal for a capture. **Memory (R2)** holds three independent loops. Try Three Clocks to hear a quarter-note bass loop, eighth-note triplet mids and reversed sixteenth-note highs. Set Low Grid to Live to leave the bass untouched.

## Run locally

From a CL1 checkout with Zig 0.17.1 and Python 3, run the following commands.

```sh
tools/zig test src/music/repeat.zig
python3 tools/memory_preview.py
```

Open `zig-out/R2.html` in Chrome. Click Play to hear the synthetic test signal, or Open audio to loop a local file. Set the tempo manually. Dry clears loop history while the source continues. Stop ends browser playback. The page contains its own Wasm, presets and test signal. It needs no server, network, model download or DAW checkout. The generated page stays under the ignored build directory.

## Native API

Use `cl1.music.repeat` or `cl1_inference.repeat`. The [adapter](../src/music/repeat.zig) exposes Repeat and Memory with the same in-place block interface.

```zig
const repeat = @import("cl1_inference").repeat;

pub fn audition(allocator: @import("std").mem.Allocator, frames: []repeat.Pair) !void {
    var fx = try repeat.Memory.init(allocator, 48000);
    defer fx.deinit(allocator);
    fx.set("MODE", 4); // Weave
    fx.set("LOW GRID", 0); // Live
    fx.process(frames, .{ .playing = true, .bpm = 120 });
}
```

For streaming, initialize once off the audio thread and keep the instance across blocks. Call process on stereo f32 pairs. Split at control events. Supply the optional beat in quarter notes when the host reports a timeline position. With only tempo available, omit beat to advance the local clock. Reset on stream discontinuities. Deinitialize with the original allocator. Each stereo effect reserves two seconds of three-band history, about 2.3 MB at 48 kHz.

Read `Memory.params` or `Repeat.params` for control names, indices and ranges. Mode values 0–3 are Stop, Listen, Hold and Auto. Memory also has Weave at 4. Listen captures a rolling history. Hold or a high transport hold signal latches each available slice. Auto needs a running transport. Weave repeats on a schedule even for steady textures. Stop passes the dry input and invalidates all slices. History is not serialized or securely erased. The bands overlap around 240 Hz and 3.4 kHz. Captured lengths stay fixed until recapture.

## Model and verification

Both engines use the same five frozen logistic coefficients in [cl1_repeat.zig](../src/music/repeat/cl1_repeat.zig). The model scores accents in eight RMS cells. R1 ranks bands and R2 evaluates each on its own grid. The optional [offline fitting script](../tools/fit_repeat.py) uses NumPy and synthetic noise envelopes. It prints the fit without modifying either engine. The reported 87.75% result is for 2,000 synthetic validation examples only. No training or session capture runs in the host.

The two effect sources are shared with Symbiosis under [its MIT license](../src/music/repeat/LICENSE). The small local [DSP interface](../src/music/repeat/dsp.zig) supplies the parameter and transport types they need. Host registration, plug-in formats, rack projects and launchers live in the separate Symbiosis repository. A CL1 commit does not include those host changes.

Use Node to test the preview after building it. The optional cross-repository checks compare engine files, preview sources, preset controls and rendered stereo samples. Both builds receive the same test input.

```sh
node tools/check_memory_preview.mjs zig-out/R2.html
# Optional, with a local Symbiosis checkout
python3 tools/memory_preview.py --check-host ../Symbiosis
node tools/check_memory_preview.mjs zig-out/R2.html ../Symbiosis/CL1/Memory/R2.html
```

For changes to the shared engines, review both copies and run the checks in each repository. Keep the host's own dsp.zig in place. The comparison commands only read the host checkout.
