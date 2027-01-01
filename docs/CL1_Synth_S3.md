# S3 instrument modeling from WAV files

S3 fits one pitched, monophonic instrument patch at a time. An external Zig tool measures isolated notes and trains a small network. The host loads one checked model and runs the oscillator bank locally. The instrument has no recording, dataset or training interface.

## Try the reference patch

Run these commands in CL1. Choose an empty directory. The first command creates original, isolated pluck test tones with 16 decaying modes and a short noise transient. It refuses to overwrite WAVs. The second command writes or replaces the working model and scorecard. The third exercises the playback API.

```sh
tools/zig build music -- patch-fixture data/studio/my-pluck
tools/zig build music -- synth3 data/studio/my-pluck
tools/zig build check-music -Doptimize=ReleaseSafe -- data/studio/my-pluck --synth3
```

## Fit your own instrument

Skip the fixture command. Use a separate directory per patch version. Export dry mono 48 kHz WAV files with consistent gain, fixed pitch and a single attack at sample zero. Disable effects, detuning and unison for the first test. Preserve relative dynamics across velocities. Supply at least 24,000 samples after note-off. The loader accepts PCM16, PCM24 or float32. Keep peaks within ±1.

Create `patch.tsv` in the same directory. These are illustrative rows, without a header.

```text
train   48  0.25  28800   low-soft.wav
train   48  0.75  28800   low-hard.wav
test    48  0.50  28800   low-mid.wav
test    52  0.75  28800   mid-hard.wav
```

Columns are split, MIDI pitch (36–76), normalized velocity (0.05–1), note-off sample (4,800–96,000) and a local WAV basename without whitespace. Start comment lines with #. Use both splits. Keep a pitch/velocity pair and all versions of one performance in a single split. The tool rejects identical decoded audio and shared pitch/velocity pairs across splits. It cannot identify alternate edits of a recording. Keep provenance and permission records in the external studio.

Start with several velocities across the playable range. Reserve pitches and at least one intermediate velocity. Include multiple hold lengths when testing sustain. Run the last two commands above with your directory. Keep unpublished patch files and source recordings outside the DAW bundle.

## How S3 works

The [analyzer](../src/music/synth_instrument.zig) projects each four-period Hann window onto 32 sine and cosine pairs at multiples of the labelled fundamental. It measures residual RMS after subtracting the reconstructed partials. Multiplying that RMS by √3 gives a uniform-noise amplitude. The larger of total partial amplitude and noise amplitude sets the level. The targets are log normalized partials, log normalized noise and log level with a floor of 0.0001. The 10 ms analysis grid and centered windows apply only to offline fitting.

Only training frames determine normalization and optimizer updates. A fresh 8→32→32→34 tanh controller learns pitch, velocity and attack, decay and release timing. It reuses the S1 network shape. S2's gesture history would need expression labels, which isolated note files lack. S3 ignores wheel, pressure and timbre. It has its own architecture ID `0x53594e03`. No S1 or S2 weights are required.

The [voice](../src/music/synth_model.zig) interpolates controls over 16 samples at 48 kHz. It has a short attack ramp, a learned release and a safety fade over the final 20 ms of a 500 ms tail. Held-time features stop advancing at two seconds. The oscillator bank supplies phase. Inharmonic partials, stereo width, detailed attack noise and effects are outside this model.

## Development results

The reference run used 40 training notes, 4,400 frames and 4,000 updates. All notes started at sample zero and ended their hold at 600 ms. The 2,466-parameter checkpoint is 10,156 bytes. Adding ten extra held-out notes produced a byte-identical model. A separate attempt to supply more timing features raised new-pitch playback RMSE from 0.0008369 to 0.0011914, so the preview uses the original eight-input encoding with three neutral expression lanes.

| Test | Nearest training note | S3 controller | S3 rendered audio |
|---|---:|---:|---:|
| 12 notes at unseen pitches 44, 52 and 60 | 0.0000764 | 0.0010265 | 0.0008369 |
| 10 notes at unseen velocity 0.625 | 0.0032735 | 0.0008707 | 0.0008211 |

Each value is RMS error across 32 absolute partial amplitudes and one absolute noise amplitude. Lower is better. The lookup uses measured training features from the closest note by pitch distance plus 12 times normalized velocity distance. The controller column uses predicted features. Only the last column includes oscillator playback followed by reanalysis. The measurement ignores phase and does not establish listening quality.

The patch varies little with pitch at a fixed velocity. The nearest note wins that test. S3 is better at the untrained velocity. Compare against linear interpolation between velocity layers before making a broader claim. Check multiple hold lengths and real patch renders next. The current development data cannot verify those cases.

The local experimental bundle is `data/releases/synth-preview-02`. The model SHA-256 is `57452ec1313c371bf060bfd74df4d8cfe631efbfb742a03412c4c35f5bed54af`. See [Symbiosis playback](CL1_Symbiosis_Integration.md#load-an-s3-instrument) for the proposed host adapter. Live callback performance and listening tests remain open.
