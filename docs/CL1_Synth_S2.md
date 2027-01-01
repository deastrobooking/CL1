# S2 neural instrument preview

S2 plays a programmed 32-partial patch with an expressive noise burst. S1 provides the basic sound. S2 learns how recent pressure, timbre, wheel and note changes affect the next control setting. A deterministic oscillator bank handles pitch, partial taper near Nyquist and the amplitude envelope. There is no lookahead.

## Reproduce on the developer machine

Use a fresh working directory for each experiment. Copy the frozen S1 checkpoint from an existing run or train it first with `tools/zig build music -- synth data/music`. The commands below write the working checkpoint and scorecard. Only the S2 file goes to the host.

```sh
mkdir -p data/studio/synth-02
cp data/music/synth.cl1m data/studio/synth-02/
tools/zig build music -- synth2 data/studio/synth-02
tools/zig build check-music -Doptimize=ReleaseSafe -- data/studio/synth-02 --synth2
```

The [trainer](../src/music/synth_temporal.zig) freezes 2,466 parameters and trains 2,546 more over 3,000 optimizer steps of eight 32-update sequences. The 20,340-byte checkpoint includes the original S1 parameters and normalization statistics. Architecture ID `0x53594e02` distinguishes this file from S1. The [Symbiosis guide](CL1_Symbiosis_Integration.md) covers playback.

## What the model learns

The teacher averages five expression settings, repeating the first setting at the left boundary. A legato change reduces log noise by 0.6 initially and returns to normal over ten updates. The training target is the difference between these 34 target log amplitudes and S1's predictions. The loss is mean squared error across all outputs and steps. Both models see identical controls.

Three causal convolutions with 16 channels, three taps, ReLU and dilations 1, 2 and 4 feed a linear projection. Each voice keeps its own history. A prediction sees the current step and 14 earlier steps, normally 4.67 ms of history. An off-grid event advances the model immediately and restarts the 16-sample clock. Simultaneous events share one update. Dense automation shortens the effective history and increases CPU cost. Training uses regular ticks.

## Development measurements

Each row uses 256 unseen sequences from the same generator. Errors are RMS in natural-log amplitude units. Lower is better. The last row isolates the ten updates after the second note. The other rows include the whole sequence, even before a change.

| Gesture | S1 | S2 | S2 with history cleared every update |
|---|---:|---:|---:|
| Attack | 0.17186 | 0.03573 | 0.17175 |
| Legato | 0.22675 | 0.05481 | 0.22572 |
| Expression | 0.28087 | 0.05088 | 0.27778 |
| Release | 0.26894 | 0.05444 | 0.26166 |
| Legato noise alone | 0.36514 | 0.29608 | 0.36613 |

An experimental ninth input flagged exact note starts. It raised legato sequence error to 0.05763 and left burst error at 0.29612. We kept the eight-input model. These scores informed model selection. Reserve fresh performances for release evaluation.

The smoke test verifies equal samples across block sizes, release to silence, queue consumption, reset, checksum rejection and sample rate handling. A separate unit test compares the playback kernels with the training graph across ring wraps and two interleaved streams.

## Timing and release status

The final local run timed 20,000 blocks per voice count at 48 kHz, with 64 frames per block. The budget of 333.3 µs reserves a quarter of a block for synthesis. This loop renders held notes on a normal thread and excludes the host mixer and device.

| Voices | p99.9 µs | Worst µs |
|---:|---:|---:|
| 1 | 22.2 | 51.7 |
| 4 | 67.5 | 122.1 |
| 8 | 77.4 | 149.8 |

Another run of this model reached 382.6 µs for four voices and 379.7 µs for eight. Keep this preview experimental. Test dense automation, simultaneous starts, sustained polyphony and competing plugins in the real callback before setting a voice limit.

The checkpoint staged locally in `data/releases/synth-preview-01` has SHA-256 `432c6dd82bf32155aca9195bb99b1555a89297ad7c8b4e9f3b99f183bbb466a5`. Recheck the digest before bundling. Generated artifacts stay outside source control.

Next, use [external patch renders](CL1_External_Dataset_Studio.md#synth--learn-an-actual-patch) to test an owned instrument against S1 with a simple control smoother. Include long releases and blind listening comparisons. The current 32-step training windows span only about 11 ms. They establish neither perceptual quality nor faithful reproduction of a real instrument.
