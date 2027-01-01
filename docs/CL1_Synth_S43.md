# S4.3 Morph · Dual oscillator

Open `data/releases/synth-preview-043/S4.3.html` in desktop Chrome. Start with **Twin tides**, press **Hold chord**, then **Play path**. The labeled circles show oscillator A for each sounding note. The mint diamond shows oscillator B for the voice with the strongest envelope. The scope displays A at a reference pitch before layering and effects.

## Hear the differences

**S4.3-stereo.wav** compares four isolated A3 notes at the same velocity. Each plays for two seconds and releases for one second. The last 50 ms of each example fades to silence.

| Start | Patch | Try this |
|---|---|---|
| 0 s | Twin tides | Turn B mix to zero and back to hear the second oscillator drift |
| 3 s | Neon sync | Toggle Hard sync, then sweep B tune slowly |
| 6 s | Pulse garden | Move Pulse width and PWM depth. The speed control is on Osc B |
| 9 s | Porcelain | Lower Metal mix to hear the pitched core. Change the fractional ratio for a different bell |

Four more new presets explore the same controls. **Folded wire** drives the fold stage. **Night choir** uses a slow attack and a wide chorus. **Iron rain** combines a reset oscillator with metallic sidebands. **Sub current** layers the octave below. The ten earlier presets remain available.

## Four panels

- **Osc A** shapes the original neural oscillator. The triangle, path, modulation and per-note expression continue to work. Volume controls the whole browser instrument.
- **Osc B** uses the same trained model with its own Color and source blend. B source moves through analog, wavetable and FM. B orbit moves independently of A's path, in Hz. Tune spans two octaves in either direction. To hear the orbit, raise both B mix and B orbit. Hard sync restarts the slave waveform at A's period.
- **Shape** blends a variable-width pulse into A. The Orbit / PWM rate drives the width modulation. Fold processes the remaining neural A signal. Metal adds a separate FM layer to the two-oscillator mix. At full Metal mix the FM layer plays alone. Its ratio spans 0.125–8 with 0.001 resolution.
- **Amp + FX** sets the per-note attack, decay, sustain and release. Chorus spreads the voices in stereo. Echo taps are a half beat on the right and three quarters of a beat on the left. Tempo controls delay even if the path is stopped.

**Save patch & path** writes a user-selected local JSON file. S4.1 and S4.2 files load with the new layers and effects disabled. The old previews are still in their own directories. The instrument does not save played notes, microphone data or MIDI device identities. MIDI is optional. See the [S4.2 playing guide](CL1_Synth_S42.md) for the fixed lower-zone profile.

## Sound engine

The same 14,192-parameter S4 model supplies both banks. Each voice has two oscillator phases, an FM modulator phase, a modulation clock, an envelope and its own coefficient ramps. S4.3 changes synthesis and routing without retraining the network. The [spectral implementation](../src/music/duo.zig) operates on up to 32 harmonics per oscillator.

**Hard sync.** A slave partial with frequency f cycles per master period becomes sin(2πft) on 0 ≤ t < 1, repeated at the master rate. For integer master harmonic n ≥ 1 its sine and cosine coefficients are

```text
s[n] = n sin(2πf) / (π(f² − n²))
c[n] = f (1 − cos(2πf)) / (π(f² − n²))
```

At f = n the coefficients are 1 and 0. The renderer sums the projected partials, omits DC, tapers the top of the audible band and limits the coefficient sum. This approximates a reset waveform with a finite number of harmonics. The unsynced oscillator runs freely.

**Pulse and fold.** The centered, DC-free pulse uses cosine coefficients proportional to sin(πhD)/h with duty D clamped to 5–95%. The fold stage uses a low-passed copy x of A and the cubic 2.4x − 3.2x³. It turns back above magnitude 0.5. Only harmonics below or at 15% of the sample rate enter the cubic, leaving room for third-order products. At extreme pitches the wet branch can lose its fundamental.

**Metal.** For a fractional ratio r and modulation index β, each Bessel coefficient Jₙ(β) generates sidebands at (1 ± nr) times the carrier. Separate carrier and modulator phase accumulators preserve noninteger ratios. Signed frequency handles negative sidebands. Each sideband receives its own Nyquist taper. This is a parallel operator. A's existing integer operator remains available.

**Stereo.** The [stereo bus](../src/music/space.zig) uses one caller-owned history buffer per rack. Two modulated short taps provide width. Longer taps use damped feedback. Delay changes slew toward the new tempo. The direct signal has no additional buffering. The output ceiling is a safety clamp. Leave headroom when layering notes.

## Reproduce and check

The standalone page embeds the Zig WebAssembly renderer and verified local weights. The WAV print requires a fresh destination filename.

```sh
mkdir -p data/studio/try-duo
cp data/releases/synth-preview-04/synth4.cl1m data/studio/try-duo/
python3 tools/morph_preview.py data/studio/try-duo/synth4.cl1m data/studio/try-duo/S4.3.html
node tools/check_morph_preview.mjs data/studio/try-duo/S4.3.html
tools/zig build music -- duo-probe data/studio/try-duo
tools/zig build check-music -Doptimize=ReleaseFast -- data/studio/try-duo --synth4
```

Numerical tests compare sync with midpoint integration and low-pitch fractional FM with direct phase modulation. The embedded six-voice stereo output matched sample for sample at block sizes 1, 37, 64, 128 and 257. For static MIDI 105 at 48 kHz the measured energy outside the six legal harmonic bins was below −140 dB for isolated pulse, fold and sync settings. These narrow checks do not establish alias-free playback during rapid pitch changes, nonlinear modulation, hard switching or output clipping.

Chrome checks covered sound from every preset, JSON round trips, legacy patch loading, malformed input, stop and simulated MIDI. Physical controllers and live Symbiosis playback remain unverified. See the [host guide](CL1_Symbiosis_Integration.md#add-s43-oscillator-b-and-stereo-effects).

## Timing on the development machine

The full native test renders six independently moving voices, sync, pulse modulation, folding, fractional FM and stereo effects for 10,000 blocks of 64 frames at 48 kHz. A block lasts 1.33 ms. Timing includes the mix and effects on an ordinary thread.

| Run | Median | p99.9 | Maximum |
|---|---:|---:|---:|
| Concurrent builds | 0.117 ms | 7.011 ms | 19.971 ms |
| After builds | 0.116 ms | 0.451 ms | 6.086 ms |

Both runs missed the deadline at least once. The test cannot separate scheduling delays from synthesis cost. Treat S4.3 as an instrument preview until profiling in the actual host establishes callback reliability.
