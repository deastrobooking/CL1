# CL1 in Symbiosis

**Local inference only.** The musician chooses a clip and an action. CL1 processes that selection in memory and returns notes or audio. Symbiosis keeps the original and lets the musician undo the result.

No training, uploads, project scanning, telemetry, feedback capture or dataset export. Audio, MIDI, corrections and features never go to a dataset tool. Only the requested result becomes part of the song. Discard analysis buffers after the job. The feature must work offline with the developer tools absent.

## Connect the two actions

The [Zig module](../src/inference.zig) is available in CL1. The Symbiosis UI changes below are proposed. Import only the `cl1_inference` build module in the host. Bundle reviewed model files read-only. Run both actions on a background worker because they allocate memory.

| Action | Host hook | Call and result |
|---|---|---|
| Starling → Convert to MIDI | `src/app/starling.zig` after `Takes.render` | Call `transcribe` with mono f32 samples, source rate and Pitch bytes. Add Voice bytes for sung phrasing. Insert a new MIDI clip with notes and bends |
| Watershed → Drums + remainder | `src/app/apart.zig` through `Network.run` | Add a drums pair to `Want`. Call `separate` with 48 kHz interleaved stereo f32 and Drums bytes. Place both outputs at the same origin |

```zig
const cl1 = @import("cl1_inference");

// In the Starling worker. Omit voice_model for a solo instrument.
var midi = try cl1.transcribe(alloc, mono, rate, .{
    .pitch_model = pitch_bytes,
    .voice_model = voice_bytes,
    .refine = true,
});
defer midi.deinit(alloc);

// In a separate Watershed job.
var pair = try cl1.separate(alloc, stereo, 48000, drums_bytes);
defer pair.deinit(alloc);
```

- **Starling** returns positions in source sample frames. Convert to project time once. Preserve bends with a ±2-semitone instrument range. Keep existing Chords, Hits and live tracking unchanged. Voice needs future context.
- **Watershed** returns `pair.target` and `pair.rest`. Reject other rates until the host has a tested round trip. Route the pair through existing effects once. Mute the original only after both tracks are ready.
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
