# S4 Morph

The original S4 preview below remains available. The current preview packer builds [S4.3 Morph](CL1_Synth_S43.md) using the same checkpoint.

S4 is a neural oscillator that moves continuously between virtual analog, wavetable and harmonic FM. Its three corners share one phase clock. Seven learned spectra determine the path through the triangle. Turn **Interaction** down to compare a straight blend with the nonlinear combinations.

## Play it

Open `data/releases/synth-preview-04/S4.html` in desktop Chrome. Click **Hold A3**, set **Color** near halfway and drag around the triangle. Try the following comparisons at a moderate volume.

| What to play | What to change | What to listen for |
|---|---|---|
| Copper saw | Sweep Color slowly | The resonant band moves as the oscillator approaches a square wave |
| Hollow reed | Sweep Color from left to right | Four continuous table frames shift the strongest partials |
| Glass FM | Reduce Color, then bring it back | The sidebands shrink and spread |
| Liquid crystal | Alternate Interaction between 0 and 100% | The table's read phase bends with FM |
| Prism | Hold a chord and enable Orbit | One shared movement changes the color of six independent voices |

The waveform panel shows the current A3 cycle and its 32 partial magnitudes before the voice envelope. The preview keyboard supports mouse, touch and computer keys. Use + and − to transpose. Space stops playback. Expand **Current patch** for a Zig literal. The page embeds the checkpoint and the same Zig code compiled to WebAssembly. AudioWorklet runs synthesis. The display and Orbit automation use the browser frame clock. The preview does not access the microphone, send requests or persist performances.

The separate `S4-sweep.wav` holds one A3. The path visits virtual analog at 0 s, table at 2 s, FM at 4 s, virtual analog at 6 s, then the center at 8 s. Color rises in the center until release at 10 s. This is a diagnostic sweep with simultaneous Color and position changes.

## What the network learns

The [external teacher](../src/music/morph_train.zig) builds 513 control positions from mathematical oscillators. It uses no recorded music, external weights, sample packs or DAW data. Let θ be oscillator phase in radians, c the normalized Color and m = sin(2θ).

* **A** uses partials 1–32. Start with a 1/h saw series and multiply even partials by 1−c and odd partials by 1+c. Set r = h/(2.5+22c²). Apply the low-pass magnitude 1/√((1−r²)²+0.32r²) and tanh drive 0.75+0.9c. This approximates a resonant oscillator and saturation in steady state. It does not model a particular circuit.
* **T** scans four original frames using smoothstep interpolation. The frames use harmonic sets {1,3,5}, {1,2,4,6}, {1,4,5,6} and {1,7,11,15}. The signed amplitudes live in `wave`.
* **F** uses sin(θ+(0.25+4c)m). This phase formulation implements sinusoidal FM at a fixed 2:1 ratio for constant index. Changing Color moves between learned periodic spectra. Arbitrary operator ratios, free-running modulators and inharmonic sidebands are outside this design.
* **AT** uses tanh(1.1A+1.35T+0.6 sin(3θ)T²).
* **AF** runs the analog formula at θ+(0.12+0.65c)m with drive 1.25.
* **TF** reads the table at θ+(0.08+0.36c)m.
* **ATF** uses tanh(0.8AF+0.8TF+0.7F+1.3ATFₚ), where ATFₚ denotes the product A·T·F of the original corner samples.

Each waveform is odd in phase. A 1,024-point FFT of one complete cycle yields signed coefficients −2 Im(X[h])/1024. Retain harmonics 1–32 and normalize each row to unit L2 norm. A signed coefficient can pass through zero and reverse polarity. The teacher uses finite sampling, so the reference itself is an approximation to the continuous functions.

The network takes 2c−1 and cos(kπc) for k from 1 through 16. Two 48-unit tanh layers feed a 224-value linear head, seven rows of 32. Training minimizes mean squared coefficient error with 64 examples per update over 6,000 updates. There are 14,192 parameters. The network learns the seven Color curves. Triangle positioning, interaction strength, pitch, brightness and the envelope are explicit DSP operations. This separation allows a player to move the triangle without reevaluating the network.

## Morph law and playback

Normalize the three coordinates a, t, f to sum to one. A zero vector selects analog. Let k be Interaction, b = 0.75 × 27atf and q = k(1−b). In row order A, T, F, AT, AF, TF, ATF, use

```text
[(1−k)a + qa², (1−k)t + qt², (1−k)f + qf²,
 2qat, 2qaf, 2qtf, kb]
```

All weights are nonnegative and sum to one. Each corner stays exact. At k = 1 an edge midpoint uses 50% of its hybrid and 25% of each neighbor. The triangle center gives the three-way hybrid 75%. The nonlinear waves are generated before spectral projection, so morphing can introduce partials absent in a straight blend.

The [renderer](../src/music/morph.zig) applies a brightness roll-off and linearly tapers harmonics from 90% of Nyquist to Nyquist. A bounded energy correction and coefficient L1 ceiling of 0.94 limit single-voice peaks. The code interpolates signed coefficients over 64 samples from their current values even when a new change interrupts a ramp. Pitch changes immediately and any newly ultrasonic partial is removed immediately. A 4 ms attack and 180 ms release shape the voice. Bend is in semitones, limited to ±24. Pressure adds up to 0.35 to Color. There is no lookahead.

The shared optional 230,272-byte cache samples the loaded model at 257 colors. Adjacent rows interpolate linearly. The browser uses this path. The native host can choose direct evaluation for independent automation. The cache and model must remain immutable while voices use them.

## Measurements and limits

The development run used the local model with SHA-256 `04051276a99f9f387d153da37fdf16c2579f3bd05498a2ab8408e67f2e5191e4`. The checkpoint is 56,788 bytes with architecture ID `0x53594e04`.

| Test | Signal-to-error ratio |
|---|---:|
| Analog / table / FM | 55.95 / 54.58 / 53.95 dB |
| AT / AF / TF | 57.89 / 55.80 / 53.11 dB |
| Three-way hybrid | 52.46 dB |
| 4,096 interior positions | 55.31 dB |
| Exact corner crossfade against the same hybrid target | 8.21 dB |
| Cached vs direct predictions, 4,097 colors | 76.89 dB |

The first five rows use 512 unseen Color midpoints. The interior check draws eight random normalized triples at each midpoint with full Interaction. The score is 10 log₁₀ of total reference power divided by total squared error. The crossfade comparison quantifies how far the programmed hybrid departs from a linear blend. It cannot determine preference or perceived quality. No instrument recordings entered training or validation.

The smoke test checks checksum rejection, release, reset and identical output at block sizes 1, 37, 64 and 257 at 44.1, 48 and 96 kHz. The settled MIDI 105 test at 48 kHz measured approximately −147 dB residual power after projecting out the six legal harmonics at 21 Color positions. That is a narrow coherent-tone check. Fast modulation, pitch jumps, clipping and downstream nonlinear effects can still create audible artifacts.

The staged native check with eight voices and 64-frame blocks at 48 kHz measured p99.9 of 25.54 µs held, 156.96 µs with independent Color changes every block and 26.96 µs with cached changes. In earlier runs under load a cached block reached 8.74 ms and a direct block reached 14.36 ms. The deadline is 1.33 ms. These are wall times on a normal thread. Profile the actual Symbiosis callback under competing plugin load before choosing a polyphony limit.

## Reproduce

Use a fresh directory. Training replaces its checkpoint and scorecard. The WAV command refuses to replace an existing print. The packer uses Python's standard library and the repository Zig compiler.

```sh
tools/zig build music -- synth4 data/studio/my-s4
tools/zig build check-music -Doptimize=ReleaseFast -- data/studio/my-s4 --synth4
tools/zig build music -- morph-probe data/studio/my-s4
python3 tools/morph_preview.py data/studio/my-s4/synth4.cl1m data/studio/my-s4/S4.html
```

The [Symbiosis guide](CL1_Symbiosis_Integration.md#play-s4-morph) covers the native host interface. The browser is a standalone audition tool. For the next listening test, level-match direct and hybrid morphs, compare static and automated patches, and check whether a wider harmonic bank adds enough detail on low notes to justify the cost.
