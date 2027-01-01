# CL1 music models: prototype status

Every model in [the development plan](CL1_Music_Model_Plan.md) now has its network, features, training, decoding and baseline comparison in native Zig. Every number below comes from **synthesized audio**. It shows that each pipeline works and learns. It says nothing about quality on recordings.

See [Dataset Studio experiments](CL1_External_Dataset_Studio.md#working-pilot-in-this-checkout) for the optional metadata catalog, mixed drum training and pitch refinement.

The training examples below run in the external development environment. See [Symbiosis integration](CL1_Symbiosis_Integration.md) for the inference-only module and [temporal kernels](CL1_Native_Temporal_Neural_Networks.md) for the Voice implementation.

## Run it

```sh
tools/zig build music -- all data/music                      # train and score everything, about 90 s
tools/zig build music -- midi data/music in.wav out.mid [--voice] [--refine] [--bpm 120]
tools/zig build music -- split data/music mix.wav outdir [--kick]    # 48 kHz stereo in, two prints out
tools/zig build music -- play data/music out.wav             # a phrase from the synth controller
```

With your own material:

```sh
tools/zig build music -- pitch data/music --take bass.wav contour.csv
tools/zig build music -- voice data/music --take hum.wav contour.csv notes.json
tools/zig build music -- drums data/music --session path/to/session
```

`contour.csv` has rows `sample,hz,voiced,status` (status `uncertain` is ignored). `notes.json` is a list of `{"start","end","pitch"}` in source samples. A session folder holds `session.json` and its exports, as in section 6 of the plan. `--take` and `--session` repeat; takes are added to the synthesized training set, sessions replace it by default. Add `--mix-fixtures` to the drums command to alternate generated clips and supplied training sessions.

## First full run

Apple M3 Pro, 8 threads, ReleaseFast, 2026-12-31. Held-out material is generated with different seeds; for Pitch it also uses timbres never trained.

| Model | Parameters | Training | Held-out result | Baseline |
|---|---:|---:|---|---|
| Pitch | 73,922 | 13 s | 5.1 cents median, 5.1% false voicing, 1.14% octave errors | Correlation peak: **0.1 cents**, 15.1% false voicing, 1.82% octave errors |
| Voice | 35,718 | 5 s | note F1 0.969, 7.1 edits/min | Instrument rules: 0.407, 162 edits/min |
| Drums, real head | 236,513 | 9 s | drums 4.40 dB, rest 11.95 dB | Half gain: -2.31 and 5.24 dB. Oracle mask: 10.16 and 17.71 dB |
| Drums, complex head | 238,658 | 9 s | drums 3.19 dB, rest 10.74 dB | same data, steps and loss as the real head |
| Drums, real, fine-tuned on the print | 236,513 | +2 s | drums 4.51 dB, rest 12.06 dB | |
| Synth S1 | 2,466 | 2 s | log-domain RMS error 0.020 | Lookup table of 29,376 numbers: 0.101 |

Kick routes, on the same four clips:

| Route | Kick | Leakage where there is no kick |
|---|---:|---:|
| K1 true drum bus in | 25.05 dB | -38.5 dB of the mix |
| K2 estimated drum bus, K1 unchanged | 3.61 dB | -23.6 dB |
| K3 full mix in, one pass | 3.84 dB | -21.6 dB |
| K4 estimated bus, K1 adapted | 3.54 dB | -24.8 dB |

Synth render cost for 64-sample blocks: p99.9 of 6 to 120 microseconds for 1 to 8 voices against a budget of 333. Single blocks took up to 2 ms in one run, on an ordinary thread.

The original edits/min column included artificial gaps between clips. Current runs count unmatched events per minute of actual audio. The original Voice counts give 8.33 unmatched events/min over 72 seconds. Real editing effort needs a separate user trial.

## What the numbers say

- **Pitch does not yet beat its baseline on accuracy.** On clean single tones a correlation peak is almost exact, and quarter-semitone classes are coarser. The learned model does better at deciding what is voiced. Recordings with noise, breath and room sound are where the comparison has to be made again.
- **Voice's gain is large and flattering.** It was trained by the same generator that scores it.
- **The kick routes are close.** The difference between K2, K3 and K4 is smaller than four synthetic clips can decide. The large gap to K1 says the upstream drum estimate is what limits the cascade.
- **A drum model can saturate.** The best mask is often exactly 0 or 1. Without a penalty on the head's raw outputs, the bus-fed kick model drove 98.8% of its gains there, where the gradient is zero in f32, and it could not be adapted at all. The loss now includes that penalty, which the plan does not mention.

## Not built

| Plan item | State |
|---|---|
| Recorded fixtures, locked test set, blind listening, edit trials | Need real sessions |
| Pitch: FFT correlation route, uncertain spans shown to the user, channel choice in `music midi` (it reads the first) | Direct lag loop only |
| Voice: expression lane, review flag under 50 ms, split command | Decoder and velocity only |
| Drums: low-frequency band split, 8192 resolution, second correction pass, other sample rates | Fixed 32 equal bands at 48 kHz |
| Drums fine-tune: real context around crops, loss on the owned interval only | Each crop is zero-extended and scored whole |
| Synth S2, legato hold-out, a real audio callback harness | S1 only; timing is render cost |
| Training recipes: three seeds, `--resume` from optimizer state | Fixed seeds; exact resume is tested for Pitch but not offered by the command |
| Scorecard: checkpoint hash, split revision, peak memory, worst examples | Metrics and times only |

## Music preview 01

**Internal compatibility candidate.** The [staging script](../tools/stage_music.sh) selects the existing stock Pitch, Voice and real-head Drums checkpoints by [digest](../tools/music-preview-01.sha256). Re-running training can produce different bytes. Review new weights as another version instead of changing a released digest. The local preview directory is ignored by Git. No package has been published.

| File | Parameters | Scope |
|---|---:|---|
| `pitch.cl1m` | 73,922 | Monophonic instrument tracking and MIDI. Analysis runs at 16 kHz |
| `voice.cl1m` | 35,718 | Offline phrasing with the matching Pitch checkpoint. Requires future context |
| `drums.cl1m` | 236,513 | Offline 48 kHz stereo drum target plus complementary remainder |

The stock scorecard describes generated fixtures. The personal and mixed experiments, source audio, labels and optimizer state are excluded. The [host interface](CL1_Symbiosis_Integration.md) accepts model bytes and sample buffers only. It is a worker-thread interface. Long clips still allocate full analysis buffers.

In the local smoke check both transcription modes returned one MIDI 57 event for a gated 220 Hz tone. The stereo test returned 36,013 frames with a peak reconstruction error of approximately 2.98 × 10⁻⁸. The saved Voice checkpoint also produced identical MIDI bytes on the synthetic demo before and after the Conv1D migration.

Release remains gated on independent recorded benchmarks outside the DAW, operator listening tests, model provenance review, memory bounds and host integration checks. No live latency or separation quality claim follows from the smoke check.
