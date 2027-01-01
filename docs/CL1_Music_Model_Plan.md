# CL1 music models

**Design proposal for native Zig training and inference**

The first two products are **turn a performance into editable MIDI** and **split a stereo region into useful stems**. Build them alongside each other. Give neural synthesis a small, separate timing experiment once the first two have working baselines.

All training uses separately prepared assets in the [external development environment](CL1_External_Dataset_Studio.md). [Symbiosis](CL1_Symbiosis_Integration.md) runs local inference only. Use CL1 checkpoints and Zig kernels throughout. Each model has its own training target and can be replaced independently. No external checkpoints, teacher models, embedding services or compatibility work are required.

## 1. What to build

| Priority | Model | First producer action | Proposed trainable parameters |
|---|---|---|---:|
| 1A | Pitch | Drop in a solo bass or lead, inspect the pitch curve and drag out MIDI | 73,922 |
| 1A | Voice | Hum a phrase, keep the slides and fix a repeated note with one edit | 35,718 additional |
| 1B | Drums | Audition the drums and the removal, then print both at the selected positions | 236,513 real or 238,658 complex |
| 1B | Kick | Replace a kick while retaining the bass and the rest of the kit | Separate checkpoint with the Drums geometry |
| Exploratory | Synth | Play a velocity-sensitive bass patch through a small neural controller | 2,466 plus a fixed DSP voice |

These are exact counts for the proposed dense layers and biased convolutions below. They exclude fixed feature extraction, temporary storage and optimizer state. The small sizes make experiments affordable to debug. Quality, throughput and callback safety are unmeasured.

**First demo.** Record a hummed bass idea. Drag its notes to an instrument track. Compare the pitch curve with the bend lane. In the same session, remove the drums from a stereo bounce, audition the remaining bass and print the two tracks. Both features should work independently. A user with a clean microphone take should never have to run a separator.

## 2. Pitch — monophonic audio to a continuous curve

### Scope and output

Start offline with one pitched source at a time. Accept a selected mono channel or an explicit stereo downmix. Offer a channel selector when the sum cancels. A chord, double-tracked vocal or complete mix is outside the training contract. Mark uncertain spans and let the user audition them.

Every 10 ms return the original sample position, voiced probability, pitch in fractional MIDI units, confidence and loudness. Make the unquantized curve a saved result. Users can then change note sensitivity, tuning or bend range without rerunning the model.

### Fixed signal path

1. Convert the analysis copy to 16 kHz with a band-limited resampler. Preserve the original timeline, compensate filter delay and map frame index $m$ back to `origin + round(m * original_rate / 100)`. Never accumulate rounded hop sizes.
2. Center a 1,536-sample window on each grid point. Use zeros outside the selection, subtract the valid-sample mean and record the valid fraction. Offline context is 48 ms on each side. This path is unsuitable for immediate live monitoring.
3. Form 256 logarithmically spaced lags from $16000/f(96)$ to $16000/f(24)$, where $f(p)=440\cdot2^{(p-69)/12}$. Compute integer-lag normalized correlations once, then linearly interpolate the lag table. Use the same overlap for numerator and both energies.

$$
r_d=\frac{\sum_{j=d}^{1535}x_jx_{j-d}}
{\sqrt{(\sum_{j=d}^{1535}x_j^2)(\sum_{j=d}^{1535}x_{j-d}^2)+10^{-12}}}.
$$

4. Append log RMS, change in log RMS, zero-crossing fraction and valid fraction. Floor RMS at $10^{-6}$. Initialize the first difference to zero. Standardize with training-set means and scales stored beside the checkpoint.
5. Benchmark the direct lag loop first. If needed, zero-pad to 4096, take the inverse FFT of the squared FFT magnitude and obtain the two energy sums from prefix sums. Compare all used lags against the direct loop before switching. Circular wraparound would create false periods at clip edges.

### Network and targets

`[B,T,260] → Dense 128 → ReLU → Dense 96 → ReLU → Dense 290 → softmax`. Flatten batch and time for the dense operations. The count is $261(128)+129(96)+97(290)=73{,}922$.

Classes 0 through 288 represent MIDI 24 through 96 in quarter-semitone steps. Class 289 means unvoiced. Train on nearest-bin cross-entropy first. Mask ambiguous frames and pitched frames outside the supported range. Label actual rests and unpitched breaths as unvoiced. A silent example should never be forced to the lowest pitch.

Let $v=1-P(289)$. Find the strongest pitched bin and average the five bins around it, clipped to range and renormalized. Convert the weighted bin index to semitones. Return no pitch if $v$ or local mass is too small. Averaging the entire posterior can place the estimate halfway between two competing octaves. Keep the runner-up octave score for diagnosis.

**Baseline.** Use the same windows with a deterministic correlation peak picker, parabolic interpolation and a voicing threshold. Compare against the learned head with identical downstream segmentation. Keep this baseline available for debugging low notes, missing fundamentals and octave jumps.

### Instrument MIDI without a second model

Start a candidate at $v\ge0.75$ for three frames and backdate to the first qualifying frame. End it after four consecutive frames below 0.40. Split when a new median pitch stays at least 0.75 semitone from the current anchor for five frames. Allow a same-pitch retrigger when a clear attack follows a level dip. Treat these as validation-tuned defaults. Keep raw boundaries so a user can restore a short grace note.

Anchor each event to the nearest integer MIDI note of its stable median pitch. Preserve the residual as a separate curve. For a receiving instrument configured to $\pm R$ semitones, encode

$$
b_t=\operatorname{clamp}_{[0,16383]}
\left(\operatorname{round}(8192+8192(p_t-n)/R)\right).
$$

Default to $R=2$, flag clipped bends and offer a wider matched range before export. Emit the old note-off, reset bend, set the initial bend and emit the new note-on in that order at coincident times. Reset on stop and seek. A note-only export omits bend events. Single-channel bends assume one active note. Store timing in samples internally and integrate the project tempo map when converting to ticks. Grid snapping is an optional edit.

## 3. Voice — turn pitch into musical intent

Singers can sing the same note twice, slide through several semitones in one gesture or add vibrato to a held note. The Pitch model estimates the fundamental. Voice decides where one intended note ends and the next starts.

### Separate the labels

For recorded takes, annotate phrase boundaries, intended note anchors, attacks and releases. Mark breath, consonants, scoops and uncertain spans separately. A sung note may be intentionally flat against the guide. Keep the measured contour and edited note label distinct. A guide MIDI file alone cannot establish where a singer actually entered.

Train the note model on **predicted** Pitch features. Generate training-set predictions from folds that exclude the current performer or project. Freeze the pitch checkpoint for the first experiment. Compare with manually corrected contours to quantify how much error comes from tracking.

### Network

Each frame supplies 12 scalars. Use interpolated pitch for short gaps, zero-fill long gaps, and retain voicing as an explicit feature.

| Feature group | Values |
|---|---|
| Contour | Pitch, first difference, second difference, distance from nearest semitone |
| Reliability | Voicing, local posterior mass, entropy, octave competitor mass |
| Articulation | Log RMS, change in log RMS, positive spectral flux, high-band energy fraction above 4 kHz |

Compute the last two features on a 512-point Hann STFT of the 16 kHz analysis copy, centered on the same grid. Use the sum of positive changes in unit-sum magnitudes for flux and a floored energy denominator for the fraction. Zero the first flux value. Standardize using training statistics.

Project 12 inputs to 48 channels. Use five residual blocks with one width-three temporal convolution each, dilations 1, 2, 4, 8 and 16, symmetric padding and ReLU on the branch before adding it back. Project 48 to six logits. Interpret them as three independent two-class softmax heads for note-active, attack and release. Count $13(48)+5(3\cdot48+1)48+49(6)=35{,}718$. The receptive field is 63 frames, with 310 ms of future feature centers. Render offline with a 31-frame halo on both sides plus the feature windows.

Use mean cross-entropy per head with weights 1, 2 and 1. Label an attack or release positive within one frame of its annotation. Sample both boundary-rich and ordinary regions. Evaluate on complete takes at their natural event rates. Tune thresholds only on validation takes.

### Decoder and editing behavior

- Start a note on an attack peak above 0.6 supported by active probability above 0.5 within the next three frames. Permit an already active phrase at the selection edge.
- A second supported attack closes the old note and starts another even at identical pitch. Suppress duplicate peaks within 40 ms, retaining the stronger one.
- End at a release peak above 0.6 or four inactive frames. Close any pending note at the clip end. Flag segments shorter than 50 ms for review.
- Use the confidence-weighted median of voiced frames for the anchor. Leave an uncertain region when no reliable anchor exists. A sustained glide inside one predicted note becomes a bend. An explicit split command can convert it to steps.
- Estimate velocity from attack RMS relative to the take's robust loudness range. Map the 10th to 90th percentiles to 35 through 115, clamp to 1 through 127 and use 80 for a flat range. Offer an optional expression lane from smoothed level. These are performance controls inferred from audio.

Compare the same takes with three decoders — plain pitch rounding, the instrument rules and Voice. Ship Voice only if repeated notes and slides need fewer edits without increasing phantom notes on breaths. A useful next specialization is bass-to-MIDI with its own attack thresholds and training renders. Polyphonic transcription would need independently active note classes and a new evaluation set.

## 4. Drums — stereo target and complementary remainder

### First contract

Accept 48 kHz stereo regions, preserve original sample zero and tail length, and return a drum estimate $\hat d$ and $r=x-\hat d$. Both are float tracks. The first model processes premaster mixes. For other rates, add a tested resampling round trip and compute the residual against the original-rate input after restoring the target to the exact original length.

Train on aligned drum and remainder buses. Form $x=d+r$ from the two exports. Null-check against an independent premaster. Keep sidechain triggers live during export and assign each shared return once. Retain a separate evaluation group for limited bounces whose buses no longer add linearly.

### Compact band model

Use the [native DSP guide](Zig_Audio_Tensors_and_Differentiable_DSP.md) convention, sine window, $N=2048$, $H=512$, all intersecting frames and 1,025 stored bins. Each frame has 32 ordered bands of 33 slots. Band $j$ covers bins from $\lfloor1025j/32\rfloor$ inclusive to $\lfloor1025(j+1)/32\rfloor$ exclusive. Pad empty slots with zeros and ignore their predictions.

Each slot has six features. With $a=\sqrt{|L|^2+|R|^2+10^{-8}}$, use real and imaginary components of $L/a,R/a$ plus $\log(1+|L|),\log(1+|R|)$. Append normalized band position $j/31$ once per band. This gives `[B,T,32,199]`. Preserve the uncompressed complex mixture for reconstruction.

| Layer | Output per time and band | Parameters |
|---|---:|---:|
| Shared $1\times1$ projection and ReLU | 64 | 12,800 |
| Six residual $3\times3$ convolutions, dilation 1, zero padding 1, ReLU on each branch | 64 | 221,568 |
| Real head, $1\times1$ followed by sigmoid | 33 | 2,145 |
| Alternative complex head, $1\times1$ | 66 | 4,290 |

Choose one head. Both apply the same gain to left and right. The real version uses $h=(1+\tanh(z/2))/2$. The complex version uses $h=0.5+1.5\tanh(u)+i\tanh(v)$ with imaginary DC and Nyquist set to zero. Initialize head weights near zero for an approximately half-gain prediction. Unpack valid slots, multiply the original spectrum and synthesize. The network sees 13 frame centers and up to 13 bands at a time. Six frames of network context on each side are needed in addition to overlap-add coverage.

The first experiment uses fixed bands with a learned projection. It can lose within-band detail. Measure kick attack, bass bleed and cymbal tails before widening. Compare equal-width bands to a low-frequency split using smaller bass bands and additional high-frequency slots under a recorded compute budget.

### Training sequence

1. Establish mixture passthrough, half gain and a bounded real oracle $h^*=\operatorname{clip}_{[0,1]}(\sum_c\Re(X_c^*D_c)/\sum_c|X_c|^2)$ on nonzero bins. Set silent bins to zero. The oracle uses target information and bounds that per-bin objective only.
2. Train the real head on fixed spectra with mean complex squared error. Overfit one two-second crop. Listen for time shifts and verify the complementary print independently.
3. Compare the complex head under the same data, steps and loss. Save isolated examples where the bounded real oracle fails because kick and bass cancel in the mixture.
4. Fine-tune through the printed waveform using the objective below. Begin with an auxiliary 512/128 analysis and the main 2048/512 analysis. Add 8192/2048 only if sustained low-frequency errors justify the extra context.
5. If failures span multiple beats, test longer temporal context before increasing width. Evaluate a trained correction pass only after the single pass is stable. Feed mixture and first estimate to a residual predictor trained on held-out-fold predictions, then recompute the remainder.

For a fixed, training-derived amplitude normalization, use this initial fine-tuning loss with $J$ waveform scalars and $I_q$ complex coefficients per resolution.

$$
L=\frac{1}{J}\sum_t|\hat d_t-d_t|
+\frac{0.25}{|Q|}\sum_{q\in Q}\frac{1}{I_q}
\sum_i\left|\ell_q((A_q\hat d)_i)-\ell_q((A_qd)_i)\right|,
\qquad
\ell_q(z)=\tfrac12\log(|z|^2+\epsilon_q^2).
$$

Use $\epsilon_q=10^{-4}\sum_j w_q[j]$ as a starting floor and zero subgradient at an exact match. Log branch gradient norms before tuning weights. The additive remainder has the opposite waveform residual, so a second identical absolute loss would just double that contribution. Listen to both outputs and measure their spectral errors independently.

For training, sample two-second scored regions with surrounding real audio. Use the global hop grid, include all synthesis frames intersecting the scored interval and the six extra context frames on each side. For spectral loss, render enough neighboring samples to support the loss windows as well. Crop scores to the owned region. Zero extension belongs at real file edges.

## 5. Kick — let the experiment choose the routing

Use consistent kick labels including the same layers and dedicated returns across all exports. Store the isolated kick, full drums, non-kick drums and non-drum remainder. Include sidechained sub bass, distorted kicks, long decays, simultaneous claps and passages with no kick.

| Run | Input → target | What it measures |
|---|---|---|
| K1 | True drum bus → kick | Specialist capability on a clean bus |
| K2 | Estimated drums → kick using frozen K1 | Damage caused by the upstream separator |
| K3 | Mix → kick using a separately trained model | Direct extraction at one pass |
| K4 | Estimated drums → kick with training on out-of-fold drum estimates | Whether adaptation recovers the K2 gap |

Use the same held-out songs for every row. For a full-mix replacement, always print `original mix − estimated kick`. Subtracting from the estimated drum bus alone would discard the music. For a drum-bus edit, subtract from the selected bus. Compare attacks over the first 30 ms, tails over the following 250 ms, and bass leakage during kick-free passages. Choose the direct route if listening and leakage results tie. It needs one inference pass.

## 6. Shared session data and training plan

Keep a versioned manifest per session. Pitch labels require event time and a contour. Stem labels require sample-aligned additive exports. A session can supply one without the other.

```json
{
  "schema": 1,
  "family": "session_007",
  "take": "take_03",
  "split": "train",
  "sample_rate": 48000,
  "origin_sample": 96000,
  "length_samples": 384000,
  "tempo_map": "tempo.json",
  "audio": {
    "premaster": "premaster.wav",
    "drums": "drums.wav",
    "kick": "kick.wav",
    "rest": "rest.wav",
    "voice": "dry_take.wav"
  },
  "labels": {
    "notes": "edited_notes.json",
    "contour": "reviewed_pitch.csv",
    "performer": "singer_02",
    "routing_revision": 2
  }
}
```

Store note events with start and exclusive end sample, intended anchor, optional velocity and annotation confidence. Contour rows hold sample position, measured Hz, voiced flag and review status. Keep samples relative to the exported file and add the absolute origin exactly once. Track recording provenance, patch ID, export settings and content hashes. Cache keys include all transforms and the split revision.

**First collection targets**

- Pitch — render controlled single-note sweeps, attacks, rests, detuning, rapid transitions and bends across 12 patches. Reserve whole patches and separately record real bass and lead inputs. Capture oscillator frequency where available. A MIDI note number alone misses glide, detune and patch transposition.
- Voice — collect 60 short takes from at least six performers if available. Include hum, open vowel, consonants, identical repeated pitches, vibrato, slides and breath-only takes. Hold out performers. With one singer, hold out recording days and report personalization only.
- Separation — start with ten independent project families, provisionally six training, two validation and two locked test. Include busy and sparse excerpts and true negative regions. This is a pipeline pilot. Expand to 50 families before drawing broader conclusions.

Split before windowing. Keep variations, stems, alternate masters and augmented copies of a project together. When evaluating unseen singers, also isolate singer identity. For a personal adaptation test, score a held-out session before and after adaptation using only earlier sessions for updates.

Apply time shifts to events and audio together. Alter pitch labels consistently with pitch augmentation. For stems, transform source buses and reconstruct the mixture afterward. Preserve stereo relationships. Sample target-present and target-absent examples deliberately and record actual validation prevalence.

**Starting recipes** use f32 AdamW, gradient norm clipping at 1 and a fixed seed. Start Pitch at $10^{-3}$ with 2,048 frames per update, Voice at $3\times10^{-4}$ with eight four-second sequences, and separation at $2\times10^{-4}$ with one two-second region per microbatch accumulated over four regions. Average over valid counts. Log per-task validation curves and compare three seeds for finalists. Record parameters, optimizer, sampling state, augmentation streams, normalization, label version and decoder settings. Verify that a resumed run sees the same next batch and update.

## 7. Acceptance tests

Set thresholds on validation data, freeze the decoder and evaluate the locked set once per selected release. The following are provisional decision rules, with no measured results implied.

| Product | Primary comparison | Guard against |
|---|---|---|
| Pitch | Reduce median absolute cents error versus peak picking on jointly voiced frames | Report voiced recall, false voicing, octave errors and coverage so abstention cannot win |
| Voice | Reduce median edits per minute by at least 20% versus the instrument rules, with improved note F1 | Split, merge, delete, insert, retune and timing edits counted separately. Report breath false positives |
| Drums | Improve median drum and remainder signal-to-error ratios over half gain by 3 dB each on active regions | Also beat mixture passthrough on target isolation, check sparse sections and use blind listening for transients and stereo damage |
| Kick | Prefer the route with better blind replacement ratings and lower kick-free bass leakage | Inspect failures by project, compare CPU time and count missed hits |
| All prints | Exact sample count, zero lag and peak recombination error below $10^{-5}$ for unit-scale f32 fixtures | Test silence, single-sample edges, channel swaps and different render tile sizes |

For pitch use $1200\log_2(\hat f/f)$ cents. Count a note match once, with a one-to-one assignment within 50 ms of onset and 50 cents of anchor. Also report a stricter score requiring offset within the larger of 50 ms or 20% of duration. Report bend error on matched voiced spans separately. For edit trials randomize output order and keep the user and correction instructions fixed.

For active stems use $10\log_{10}(\sum s^2/(\sum(s-\hat s)^2+\epsilon))$ with no gain fitting. Split results by target and remainder. On silent targets report output RMS and peak leakage instead. Average per project before aggregating so long sessions cannot dominate. A perfect null is possible with a useless split.

## 8. Optional synthesis experiment — one playable bass voice

The practical question is whether a tiny learned controller can capture a patch's evolving timbre while a native oscillator bank handles sample timing. Start from MIDI. Microphone-driven synthesis inherits pitch detection delay and needs its own latency measurement.

**S1, proposed controller.** At 48 kHz refresh controls every 16 samples and immediately on a note or controller event. Feed normalized pitch, velocity, gate, time since attack, time since release, pressure, timbre and modulation wheel into `8 → 32 → 32 → 34` with tanh hidden layers. The 34 outputs drive 32 nonnegative harmonic amplitudes, noise gain and a master amplitude. There are $9(32)+33(32)+33(34)=2{,}466$ parameters and 2,368 dense multiply-accumulates per update. At 3,000 regular updates per second this is about 7.1 million dense multiply-accumulates per second per voice before DSP, activation functions and extra event updates.

Advance phase at audio rate. Fade partials out near Nyquist. Smooth controls causally from the last value toward the newest prediction. Apply an immediate deterministic attack and click-safe release envelope. Start with mono and a fixed noise seed. Preserve phase and the control clock across host blocks. Split a block at each event so a note arriving at sample 37 does not wait for sample 48.

Train on isolated renders of one owned bass patch across pitches, velocities, note durations and controller sweeps. Estimate aligned harmonic envelopes and residual noise from the known oscillator pitch. Fit the controller to log harmonic amplitudes and the noise envelope with a fixed normalization separating master level from spectral shape. Hold out combinations and legato gestures. Compare against interpolated lookup tables from the same patch. Advance only if the learned version improves held-out timbre or control interpolation at an acceptable CPU cost.

**S2, conditional follow-up.** If S1 misses attacks or filter motion, predict a correction to its controls with a causal three-layer width-three convolution, 32 channels and dilations 1, 2 and 4. Maintain 14 previous control ticks of history across layers in ring buffers. Train on the control residual. This adds history without future lookahead. Benchmark against simply widening S1. Defer sample-by-sample neural waveform generation until these smaller tests reveal a concrete limitation.

### Timing experiment

At 48 kHz a 32-sample buffer lasts 0.667 ms, 64 samples 1.333 ms and 128 samples 2.667 ms. Target one voice at 64 samples first. Reserve at most 25% of the callback interval at p99.9, about 0.333 ms, for the instrument. Test 1, 4 and 8 voices separately. Record maximum duration, deadline misses, first nonzero output sample, event jitter and CPU model over a ten-minute stress run. A percentile alone cannot establish glitch-free playback.

Preallocate all state, warm the bound plan and keep allocation, locks, logging, file access and worker synchronization outside the callback. Compare identical event streams across block sizes, including a note-on one sample before a boundary. Distinguish model lookahead, render cost, host buffering and measured hardware round-trip delay. No sub-millisecond end-to-end claim follows from the buffer size.

## 9. Implementation order in this checkout

The current [engine roadmap](ROADMAP.md) describes the unified Zig runtime. The [audio guide](Zig_Audio_Tensors_and_Differentiable_DSP.md) provides standalone kernels and an eager analysis adapter. Its VJPs still need integration into the tape and prepared programs.

| Stage | MIDI work | Separation work | Exit test |
|---|---|---|---|
| 0 | Sample clock, labeled fixtures, deterministic MIDI writer and correlation baseline | Aligned float WAV loader, manifest, unit mask and real oracle | Exact event times and null tests on boundary fixtures |
| 1 | Train Pitch with existing dense operations and cross-entropy | Train real Drums on cached frames with existing NHWC convolutions | Overfit a short take and a short stereo region. Save, reload and reproduce |
| 2 | Verify Voice checkpoint parity on the temporal API | Add complex multiplication, packing gradients and transform VJPs | Finite-difference checks and eager versus planned agreement |
| 3 | Compare edits on held-out performers | Evaluate printed losses and K1–K3 on held-out families | Save paired audition regions and per-session metrics |
| 4 | Add bass specialization if errors warrant it | Try K4 or longer context according to measured failures | Repeat a locked evaluation on fresh sessions |
| Optional | Drive S1 from MIDI and test timing | Keep separator rendering on background workers | Publish the callback measurements before expanding synthesis |

**Engine details that affect scheduling**

- [Temporal convolution](CL1_Native_Temporal_Neural_Networks.md) now supports independent past and future padding. Voice uses centered Conv1D for offline analysis. The causal stream is available for future models trained with causal context.
- A fixed reshape of contiguous feature rows is cheap. Band packing, dropping padded slots and broadcasting one complex mask over stereo require explicit mappings and additive reverse rules. Test their gradients on one stereo frame before attempting a song.
- Add fixed audio transforms to `src/ops/schema.zig` and `src/autograd/rules.zig`, then budget worker scratch in `src/compile/program.zig`. The standalone VJPs overwrite their outputs. Accumulate into existing gradients in the engine.
- Keep separate inference and training plans. The compiled session is a candidate for the synthesis controller. Confirm timing and allocation behavior under a real callback harness before deployment.
- Save a scorecard for each experiment with checkpoint hash, split revision, data duration, hardware, peak memory, processing time per second of audio, error metrics and the worst examples. Introduce wider models, attention, new hardware backends or lower precision only when a measured limitation motivates the work.

The first release decision is straightforward. Keep the MIDI path that takes the fewest edits to capture a performance. Keep the separator that makes both solo and removal useful. Give synthesis a larger budget only after one playable voice meets the timing target.
