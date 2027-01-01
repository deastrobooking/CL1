# External Dataset Studio and CL1 model development

**For the model team only.** Dataset Studio is a separate developer tool. It has no connection to a running DAW, no project watcher, no microphone capture and no access to customer sessions. Use separately obtained, approved research assets and independent test fixtures. Training, annotation, evaluation and model selection happen outside Symbiosis.

Only reviewed, versioned inference weights and their release information go into a product build. There is no return path for user audio, MIDI, corrections, features or usage data. The product works without the catalog, a browser, a local service or network access. See the [Symbiosis guide](CL1_Symbiosis_Integration.md).

[Catalog CLI](#reproduce-the-catalog) · [Proposed web app](#2-the-web-app) · [Data contract](#3-data-contract-and-export) · [Validation](#4-when-a-recording-can-enter-training) · [Synthetic data](#5-building-synthetic-examples) · [Models](#6-improving-the-five-existing-models) · [Evaluation](#8-how-we-decide-whether-a-model-improved)

## Working pilot in this checkout

The external catalog CLI and Zig training commands work today. The browser screens, local service and API below are proposals. The catalog utility is an optional Python 3.9+ standard-library tool outside the Zig build. Training and inference run in Zig.

### Reproduce the catalog

```sh
python3 tools/studio_catalog.py --fetch-indexes
python3 tools/studio_catalog.py
python3 -B tools/test_studio_catalog.py
```

The first command requests only the two pinned [SPDMX metadata indexes](https://github.com/pnlong/SPDMX/tree/46ee7c70056c7517f6844e4e051bf76e590926db/indexes) and checks their SHA-256 hashes. The second rebuilds the review queue offline. The publisher's song and track tables contain 253,982 songs and 490,159 stems. The join found 632 candidates with the four requested instrument groups. The default seed selects 64 song IDs in `data/studio/spdmx/spdmx-review.json`. They still require family review, permissions, audio alignment and activity checks. No audio, MIDI or model weights are obtained by this utility.

For an existing local NSynth validation metadata file, run `python3 tools/studio_catalog.py --nsynth-valid /path/to/valid/examples.json --folder data/studio/nsynth`. The utility trusts the supplied partition label. It groups in-range notes by instrument and selects up to 32 instruments. This path has been tested with a small constructed metadata fixture only. Neither catalog grants training approval.

### Local model experiments

```sh
tools/zig build music -- score-pitch data/music
tools/zig build music -- midi data/music take.wav refined.mid --refine
```

On the 12 generated instrument test takes the optional refinement changed median absolute pitch error from 5.1 to 0.1 cents. Recall stayed at 98.5%, false voicing at 5.1% and octave errors at 1.14%. It accepts a correlation estimate only above or at 0.9 confidence and within half a semitone of a voiced neural estimate. The extra correlation pass costs time. With `--voice`, the Voice network still receives its original features and the refined frames drive performance output. This test cannot establish vocal quality.

The mixed run used the four earlier gain variants and CL1's own generated fixtures. It did not train on external audio. To repeat it in a fresh directory on a machine holding the private pilot files, run the following from the repository root.

```sh
d=data/deastro-pilot
run=$(mktemp -d)
tools/zig build music -- drums "$run" --mix-fixtures \
  --session "$d/train0" --session "$d/train1" --session "$d/train2" --session "$d/train3"
tools/zig build music -- split "$run" "$d/probe/mix.wav" "$run"
```

| Real-head checkpoint after waveform tuning | Same-song probe, drums | Same-song probe, rest | Generated drums |
|---|---:|---:|---:|
| Stock | 0.045 dB | 3.262 dB | 4.51 dB |
| Personal | 4.380 dB | 7.597 dB | −4.54 dB |
| Mixed | 3.981 dB | 7.197 dB | 2.82 dB |

The mixed run alternates a random draw from 32 generated clips with a random draw from four supplied sessions at each stage, using 400 spectral steps per head and 60 waveform steps on the real head. This balances update counts. The spectral loss scale still uses energy pooled over all coefficients. The local run under `data/studio/mixed-01/` is experimental. Its probe prints recombine within 2.99 × 10⁻⁸ peak error. The 24-second probe is from the same song and uses processed references. Keep the original default pending evaluation across unrelated recordings.

## 1. What we should improve first

The strongest result from the Deastro pilot is also its biggest warning. A model trained on four gain variations of 72 seconds improved drum separation on a later excerpt of that recording. Its performance on the original synthetic suite fell sharply.

| Drum signal-to-error ratio | Existing CL1 | Personalized | Change |
|---|---:|---:|---:|
| Same recording, seconds 84–108, processed reference | 0.045 dB | 4.380 dB | +4.335 dB |
| Original synthetic suite, rounded | 4.51 dB | −4.54 dB | −9.05 dB |

The first row measures agreement with processed stems. Those stems may contain artifacts, and the excerpt shares instruments and production with training. The gain variants count as **one source recording**. The second row measures a different distribution. Neither row predicts the result on a new Deastro song.

Keep experimental adaptations in the development workspace. The mixed and personal pilot checkpoints are excluded from the proposed first release.

| Priority | Product decision | Evidence to collect next |
|---|---|---|
| 1A | Can Starling turn a hum or solo bass take into MIDI with fewer corrections? | Dry performances, measured pitch, edited notes, timed correction trials |
| 1B | Can Watershed remove drums without damaging the bass and stereo image? | Additive buses from unrelated sessions, kick-free regions and blind listens |
| 2 | Does kick replacement work better directly or through estimated drums? | True kick, full drum bus and full mix for the same intervals |
| 3 | Can one learned instrument play reliably in the rack? | Patch renders, control events and callback traces on the target Mac |

See the [model plan](CL1_Music_Model_Plan.md), [prototype results](CL1_Music_Prototype.md) and [DSP guide](Zig_Audio_Tensors_and_Differentiable_DSP.md). The local pilot lives under `data/deastro-pilot/` in the reviewed workspace. Its private audio and checkpoints are excluded from version control.

## 2. The web app

### A developer reviewing a research bundle

1. In the standalone tool, select an approved research bundle with aligned drum, remainder and premaster WAVs. Review its source, permission record and task before import.
2. In **Inbox**, confirm the project family and roles. Play the sum, drum solo, remainder and difference against the premaster. View the largest errors with the cursor positioned at the offending sample.
3. In **Review**, mark a shared return, uncertain pitch interval or clipped take. Correct a role without changing the original file. Save a new annotation revision.
4. In **Collections**, choose a task and see the usable duration, distinct families, performers, patches and label sources. One click should explain why an item is excluded.
5. Freeze a dataset version. Review the included sources, exclusions and split assignments before scheduling training.
6. In **Experiments**, compare two anonymous renders at the same playhead. Mark bass loss or a missed attack. Save the verdict and time range. Keep listening gain out of training and printed files.
7. In **Models**, stage a reviewed checkpoint for the release engineer. Keep recordings, annotations, private metadata and optimizer state out of the package.

### Minimum useful screens

| Screen | Main controls | Important behavior |
|---|---|---|
| Inbox | Select research bundle, assign role, group versions | Show duplicate sources, missing roles and permission status before ingest |
| Stem review | Synchronized waveforms, solo, mute, sum, residual, loop | Show sample rate, channels, start, length, peak residual, lag and polarity |
| Pitch and note editor | Spectrogram, pitch line, piano roll, split, merge, retune, mark unknown | Independently edit measured contour and intended notes. Preserve pre-edit predictions |
| Library | Search by source, family, singer, drum kit, tempo, key, technique or defect | Show unique source time separately from augmented training time |
| Dataset versions | Coverage matrix, split editor, conflicts, compare revisions, freeze | Prevent overlapping family assignments and silent changes to frozen data |
| Experiments | Recipe, budget, queue, stop, compare, listen | Distinguish synthetic, recorded and personal results. Hide locked examples during tuning |
| Models | Task, compatible engine, size, tests, scope, stage, revoke | Require approval before staging a candidate |

Start with the inbox, the two review screens and version export. A usable dataset should be available before the first training button is implemented.

### Local architecture

```text
Approved research files selected by the developer
                    ↓
External browser UI → local catalog → frozen manifest
                                            ↓
                                    CL1 training worker
                                            ↓
                                   evaluation and review
                                            ↓
                                    release staging area
```

Use a local service bound to loopback, a small browser client, SQLite for metadata and a filesystem for lossless audio. Use an explicit pairing token and origin checks for browser requests. Restrict imports to user-selected roots, resolve symlinks, reject traversal and never pass arbitrary shell commands from the browser. Use opaque asset IDs in URLs. Keep research files and metadata on the development machine.

Decode large files on a worker. Make multiscale waveform peaks and seekable preview chunks once. Stream only the visible interval. Use decoded source samples for measurements, since browser playback may resample. Keep original files immutable. Rebuildable previews and feature caches can be evicted first.

**Storage example.** One hour of stereo 48 kHz f32 uses 1.3824 GB of sample data. Three such streams use about 4.15 GB per hour. Store source assets once, generate mixtures on demand and estimate additional disk usage before a job starts. Back up source bytes, permissions, annotations, frozen manifests and selected checkpoints together. Test a restore with the original absolute paths unavailable.

### Catalog contract

| Entity | Required fields and relationships |
|---|---|
| Project family | Stable ID, display name, related project IDs, performer and kit groups where relevant |
| Take | Family, immutable take ID, render revision, source DAW, origin, duration, tempo map, routing revision |
| Asset | Byte digest, decoded PCM digest and format, sample rate, channels, frames, storage key |
| Take asset | Take ID, asset ID, role, channel map, gain, start offset, capture point and source type |
| Permission | Source ID, evidence reference, permitted purposes, restrictions, attribution, review date, withdrawal state |
| Annotation revision | Take, parent revision, task, author, label source, time spans, review status, content digest |
| Dataset version | Immutable member list, annotation and permission revisions, task, grouping policy, split and exclusions |
| Recipe | Source segments, transforms in order, gain ranges, seed, generator revision and target construction |
| Run | Dataset digest, code revision, checkpoint parent, task, recipe, optimizer, seeds, hardware, metrics and artifacts |
| Model package | Task, architecture, file digests, dependency digests, preprocessing, compatibility, scope, release decision |
| Review | Anonymous A/B assignment, evaluator, time interval, preference, defect tags, comments and reveal state |

A recording can serve multiple tasks. Approval for pitch does not imply the same recording has valid drum references. Keep permissions independent of label quality. Retain source terms and attribution with derived examples. Unknown or withdrawn permissions block new runs under the affected purpose. Trace affected releases for review and exclude affected inputs from future dataset versions.

### Proposed local API

| Request | Effect |
|---|---|
| `POST /imports` | Accept a completed bundle by registered root and relative name. Return a job ID |
| `GET /jobs/{id}` | Return status, progress, validation results and recoverable errors |
| `GET /takes/{id}/audio/{role}` | Serve a bounded audio range with a declared sample clock |
| `PUT /takes/{id}/annotations/{task}` | Save a revision against an expected parent. Reject stale writes |
| `POST /datasets/freeze` | Resolve approved members, check split conflicts and write an immutable manifest |
| `POST /runs` | Queue one versioned recipe against one frozen manifest. Accept an idempotency key |
| `POST /jobs/{id}/cancel` | Stop at a safe boundary and keep the last complete checkpoint |
| `POST /comparisons` | Pair compatible renders, randomize presentation and record the assignment privately |
| `POST /models/{id}/stage` | Create an immutable candidate in the external release staging area |

Use transactions for catalog changes. Write artifacts into a new temporary directory, verify hashes and lengths, then rename into place on the same volume. A recovery pass reconciles completed directories with pending jobs after a crash. Retrying an identical import must produce one take revision. Changes to labels create a new revision without copying PCM.

## 3. Data contract and export

Use a richer **Studio bundle** for collection and generate small training inputs for CL1. Keep source rates intact. Store positions as integer sample frames relative to the file, with the project origin stored separately. Intervals include their start and exclude their end. A stereo sample frame contains two scalar values.

### Proposed Studio bundle

```text
family-014/take-003/
  studio.json
  audio/premaster.wav
  audio/drums.wav
  audio/rest.wav
  audio/kick.wav
  audio/voice-dry.wav
  events/notes.json
  events/contour.csv
  events/controls.json
  events/tempo.json
  routing.json
  checksums.json
  READY
```

Files are task-dependent. Write `READY` last. An absent role is unknown. A verified silent drum bus is a valid negative example. A dry vocal can be a reference for transcription without contributing separately to the stem sum.

```json
{
  "studio_schema": 1,
  "family": "family-014",
  "take": "take-003",
  "revision": 2,
  "rate": 48000,
  "origin_sample": 96000,
  "length_samples": 768000,
  "permission_ref": "review-017",
  "roles": {
    "premaster": {"file": "audio/premaster.wav", "source": "bus"},
    "drums": {"file": "audio/drums.wav", "source": "bus"},
    "rest": {"file": "audio/rest.wav", "source": "bus"},
    "kick": {"file": "audio/kick.wav", "source": "bus", "inside": "drums"},
    "voice_dry": {"file": "audio/voice-dry.wav", "source": "microphone"}
  },
  "sum_roles": ["drums", "rest"],
  "tempo_map": "events/tempo.json",
  "routing": "routing.json",
  "checksums": "checksums.json"
}
```

The sum includes drums once. Kick is a child of drums. For a kick-from-mix task construct the complement as `mix − kick`. For a kick-from-drums task use `drums − kick`. Document how drum bus compression affects the meaning of the isolated kick. When the bus is nonlinear, a solo kick passing through it may differ from the kick heard with the full kit.

### Current CL1 adapter

The current [stem loader](../src/audio/stems.zig) reads `session.json` with plain filenames beside it. The Studio exporter should create a separate flat directory per approved training example. Supply matching 48 kHz stereo files for the existing drum trainer. Keep the richer lineage in the catalog.

```json
{
  "schema": 1,
  "family": "family-014",
  "take": "take-003-r2",
  "split": "train",
  "sample_rate": 48000,
  "length_samples": 768000,
  "audio": {
    "premaster": "premaster.wav",
    "drums": "drums.wav",
    "rest": "rest.wav"
  }
}
```

For [pitch and voice](../src/music/labels.zig), export `take.wav`, `contour.csv` and optionally `notes.json`. Provide one contour row per 10 ms frame. Compute its sample from the absolute frame index to avoid accumulated rounding. The example shows only three consecutive rows. Keep the original timebase until export.

```csv
sample,hz,voiced,status
4800,220.0,1,reviewed
5280,221.1,1,reviewed
5760,0,0,reviewed
```

```json
[
  {"start": 4800, "end": 5760, "pitch": 57}
]
```

The note is a short format example. A training take must cover the trainer's sequence length. The current loader reads the first channel. Select and log the microphone channel explicitly before export. The current loader excludes missing, unknown and uncertain contour frames from Pitch training. Require actual note annotations for Voice. An empty note list is valid only for reviewed negative takes.

### Existing CLI, after validation

From the CL1 repository root, with prepared files under `data/studio` and a fresh output directory, these are separate training operations. Running Voice requires the Pitch checkpoint in that output directory.

```sh
run=data/studio/runs/pilot-001
mkdir -p "$run"
tools/zig build music -- pitch "$run" --take data/studio/take.wav data/studio/contour.csv
tools/zig build music -- voice "$run" --take data/studio/take.wav data/studio/contour.csv data/studio/notes.json
tools/zig build music -- drums "$run" --session data/studio/train/family-014
```

The [current CLI](../examples/music.zig) adds supplied takes to generated Pitch and Voice data. Supplying drum sessions replaces the generated drum training set unless you specify `drums --mix-fixtures` with the directory and sessions as shown above. The reported held-out scores still use generated material. Configurable sampling ratios, evaluating a real validation manifest and loading a parent for adaptation require new trainer support. Keep each run in its own directory because training writes fixed checkpoint names.

## 4. When a recording can enter training

### Separate four kinds of evidence

| Label source | Useful for | Limits |
|---|---|---|
| Direct bus or measured instrument state | Clean separation pairs, oscillator pitch and control targets | Confirm capture position and latency. MIDI keys alone do not establish actual pitch |
| Human-reviewed performance | Intended notes, phrasing, timing and defects | Record reviewer disagreement and uncertain intervals |
| Deterministic synthetic mixture | Broad combinations, edge conditions and exact source sums | Keep the generator and source families distinct across evaluation sets |
| Estimated stem or predicted contour | Optional weak supervision, annotation starting point | Record producing model and version when known. Never use as independent truth for that model |

A corrected interval can be promoted to reviewed status without promoting the untouched remainder. Record a proposed change and its acceptance separately. A producer moving a note to a more musical position may be composing. Have the external annotator classify corrections separately from creative edits.

### Intake checks

1. Verify every asset decodes, channel order is explicit, sample count matches the declared interval and all samples are finite. Flag clipping, silence, DC offset and unexpected rate or channel conversion.
2. For additive separation, compare the independent premaster $p$ with $\sum_i s_i$. Report peak absolute residual, zero-lag relative error and the worst 250 ms windows. Search nearby lags for diagnosis. Never shift individual stems automatically.
3. As a starting policy, flag peak error above $10^{-4}$ in unit-scale float or relative error above −60 dB on active material. At silence use absolute limits. Route failed pairs to review. Do not discard the originals.
4. Review common causes in order — timing, polarity, duplicated returns, missing automation, sidechain changes, different random passes and master limiting. A premaster synthesized by summing the same assets cannot validate the export independently.
5. For transcription, validate note order and bounds, duplicated contour positions, missing rows, frame coverage and label units. Preserve **voiced**, **unvoiced** and **unknown** as distinct states. A pitched sound outside the supported class range is also excluded from the pitch loss.
6. For synthesis, compare recorded events against the rendered onset and record any fixed delay. Save patch revision, tuning, oscillator reset, sample rate, render seed and control interpolation.

### Freeze before sampling

Group related versions, remixes, stems, crops and resampled files by project family. Use decoded PCM hashes to catch renamed copies. Flag near-duplicates for human review. Maintain links to every parent source for remixes. Before generating any mixture, require all parents to belong to the same split. Generate training augmentations only from training parents.

Use distinct experiments for unseen songs, unseen performers, unseen patches and personalization. For example, holding out a recording day of the same singer measures adaptation to that singer. It cannot measure transfer to a new performer. When the library is too small, report the missing experiment.

Proposed pilot coverage is ten unrelated project families split 6/2/2, sixty short vocal takes across six singers where available and at least twelve different instrument patches. These are collection goals. With two test songs, publish both per-song results and avoid broad claims. Keep the locked set closed during tuning. If a failure from that set drives a change, move it into development and create a new locked version.

### Intake fixes and remaining work

The table captures the original review. The current drum CLI checks the declared split and refuses a supplied premaster residual above the peak limit or above −60 dB relative when the peak exceeds $10^{-7}$. Family-level deduplication remains open. Pitch excludes missing and uncertain frames. Voice now requires a notes path for supplied takes and the CLI excludes artificial gaps from its unmatched-event rate. Offset-sensitive scoring, verified annotation coverage and recorded evaluation are still pending.

| Finding | Change | Regression test |
|---|---|---|
| `Session.open` parses family and split but the training path drops them | Preserve owned identifiers or validate while the parsed manifest lives. Enforce the allowlist in both export and trainer | A single `test_locked` or validation session causes rejection before any update or checkpoint write |
| Premaster residual is computed but unused by training | Apply the task's configured review policy and record exceptions | A delayed or duplicated bus cannot pass silently |
| Missing and uncertain Pitch frames become unvoiced | Add validity to `Take`, map invalid targets to `cpu.ignore_label` and exclude from evaluation | Reviewed silence trains the unvoiced class. Unknown frames contribute zero gradient. Skip all-unknown batches |
| Voice can receive unlabeled takes | Require reviewed note coverage independently of contour coverage | Missing notes fail intake. Explicit silent examples remain usable |
| [Note scores](../src/music/score.zig) ignore offsets and count synthetic gaps in the CLI denominator | Score per take, aggregate real durations and add offset-sensitive matching | Twelve six-second takes total 72 seconds. Ten unmatched events yield 8.33 events/min |
| CLI reports generated validation only | Add an evaluation-only command accepting a frozen manifest and immutable model package | Real and generated rows are clearly labeled. The evaluator writes no weights |

## 5. Building synthetic examples

### Separation from existing music

For each recipe draw a project family uniformly, then a take and an interval. This prevents one long recording from dominating the epoch. Sample musical conditions explicitly, including no drums, sparse hits, bass without kick, fills, sustained sub bass and room tails. Maintain the natural distribution in evaluation.

For stereo sources $s_i$ and selected target group $G$, use

$$
u_i=g_i T_i(s_i),\qquad x=c\sum_i u_i,\qquad d=c\sum_{i\in G} u_i,\qquad r=x-d.
$$

Here $T_i$ is a recorded transformation, $g_i$ the source gain and $c$ one shared headroom factor. Derive the mixture from the transformed sources in float. Keep stereo channels linked. Check the recombination error after writing. Independent limiting or normalization breaks the relationship.

| Recipe | First settings to try | What it tests |
|---|---|---|
| Natural session | Original routing and gains | Real production balance |
| Balance variation | Per-role gain between −4 and +4 dB | Quiet drums or dominant bass |
| Hard negative | Remove target completely, retain bass attacks and plucks | Unwanted leakage into the target |
| Cross-project mix | Compatible tempo and key, aligned beats, recorded stretch ratio | Transfer beyond memorized arrangements |
| Controlled collision | Isolated kick plus bass with varied timing and relative phase | Recovery under low-frequency cancellation |
| Mastered input | Apply a documented mix processor after summation | Robustness to distribution shift. Score separately with an explicit residual policy |

Start with natural examples and gain changes. Add one transformation per experiment. Make destructive phase and timing stress tests a separate category. Random combinations are not independent songs.

### Pitch, Voice and instrument renders

- Render one known mono source at a time. Capture actual oscillator frequency where possible, plus note events, detuning, pitch wheel and envelopes. Include repeated pitches, glides, low bass, soft releases and unvoiced regions.
- For singers, collect the dry microphone and an optional guide on separate channels. Annotate the performed start and end, then the intended note. Preserve the original contour even if the producer tunes the final MIDI.
- Build paired clean and noisy inputs from the same training take. Add controlled room response, bleed or gain changes to the input. If time or tuning changes, transform all matching labels too. Keep an unmodified control set.
- Render isolated patches across key, velocity, pressure, timbre, attack and release. Hold out whole patches as well as control combinations. Record legato and repeated attacks separately from isolated notes.

### A reproducible sampling record

```json
{
  "recipe": "drums-balance-v1",
  "dataset": "pilot-003",
  "split": "train",
  "seed": 28017,
  "parents": [
    {"take": "family-014/take-003-r2", "role": "drums", "gain_db": 2},
    {"take": "family-014/take-003-r2", "role": "rest", "gain_db": -1}
  ],
  "start_sample": 192000,
  "frames": 96000,
  "rate": 48000,
  "target_roles": ["drums"],
  "headroom_gain": 0.8
}
```

Resolve parent IDs through the frozen manifest. Derive a seed from dataset version, recipe revision, epoch and example index so thread scheduling cannot change the mixture. Save the resolved recipe for every reported failure. Distinguish unique recorded minutes, generated minutes, repeat count and independent sources on every run page.

### External datasets for the first controlled trials

**Start with two small trials.** Use SPDMX to test whether more arrangements improve drum separation. Use NSynth to test whether unfamiliar instrument sounds cause Pitch to miss notes or jump octaves. Keep independently prepared studio recordings and microphone performances as the deciding tests for both products. These are proposed experiments. No external corpus is included with this guide.

#### Source selection

| Source | Published terms and contents | CL1 decision |
|---|---|---|
| [SPDMX release](https://pnlong.github.io/SPDMX/) and [paper, sections 2–4](https://arxiv.org/html/2611.09140v2) | CC BY 4.0. Paired MIDI and 44.1 kHz mono FLAC stems. The paper identifies 632 songs containing bass, drums, guitar and piano | First external separation experiment. Later use aligned events for instrument transcription and drum-hit detection |
| [NSynth](https://magenta.withgoogle.com/datasets/nsynth) | CC BY 4.0. 305,979 four-second, 16 kHz monophonic examples from 1,006 instruments with instrument, pitch and velocity labels | First instrument range and timbre test. Later evaluate harmonic-envelope estimation on isolated notes |
| [Slakh2100](https://www.slakh.com/) | The original publisher lists CC BY 4.0 for Slakh2100 and Flakh2100. Audio is rendered from Lakh MIDI using sample-based instruments | Secondary comparison. Record the exact release and check upstream composition and rendering permissions before admitting a collection |
| [Lakh MIDI](https://colinraffel.com/projects/lmd/) | The publisher lists CC BY 4.0 for the dataset and describes incomplete per-file authorship information | Keep out of the first pilot. For custom renders prefer our own MIDI and explicitly documented sources |
| [OnAir](https://github.com/sevagh/OnAir-Music-Dataset) | The publisher specifies CC BY-SA 4.0 for the stem collection | Candidate for a separate real-recording comparison after reviewing the intended use and sharing conditions |
| [Gramosynth](https://www.gramosynth.com/) | The vendor describes 48 kHz FLAC stems, annotations, optional MIDI and commercial machine-learning terms for eligible teams | Defer a purchase. Request a small evaluated sample and written terms for the intended uses only if a measured gap remains |

Record the publisher's license statement separately from an internal decision to approve a particular use. Store the release identifier, source URL, creators, attribution text, terms snapshot, modifications and review evidence. Track training, evaluation, audio redistribution and model distribution separately. Follow the [SPDMX citation instructions](https://pnlong.github.io/SPDMX/) for both the audio and any additional PDMX resources used. An asset with incomplete provenance stays in review. A new rendering of the same composition inherits its family link.

#### SPDMX intake for Watershed

There are two different denominators in the [paper's dataset statistics](https://arxiv.org/html/2611.09140v2). Of 253,982 songs, 88,403 have at least two stems, or **34.8% of songs**. Those songs account for 2,734 of 5,469 song-hours, or **50.0% of duration**. Neither figure counts usable drum examples. A piano duet qualifies as multitrack. Show song count, unique mix hours, active drum hours and eligible families separately in Studio.

1. Index the release metadata first. Start with the 632-song subset and select up to 64 distinct eligible composition families for an import test. Use a deterministic seed. Group arrangements of the same work before partitioning. Respect published evaluation partitions and quarantine ambiguous duplicates.
2. Inspect decoded channels, lengths, MIDI alignment and actual activity by stem. A drum program in the score does not guarantee audible drums in the crop. Retain reviewed no-drum intervals as a separate negative category. A combined kit stem cannot supply an isolated kick waveform.
3. Decode and resample the aligned stems to 48 kHz with one timing policy. Sum the drum tracks into the target and all remaining tracks into the complement. Reconstruct the input from these two buses. Record any difference from the supplied mix separately. Check clipping and keep one shared gain.
4. Duplicate mono into L and R for the first CL1 baseline and mark the channel origin as dual mono. For a separate training experiment, pan individual sources before summing and record the pan law and coefficients. Never count either version as captured stereo. Check channel balance, mid/side leakage and mono fold-down on real stereo sessions.
5. Preserve score events and rendered timing separately. Measure per-instrument onset lag before using MIDI as supervision. Quantized score timing cannot establish human expressive timing. A synthesized voice part is unsuitable as the reference for breaths, slides or sung vibrato.

#### NSynth intake for Starling

Keep the published instrument partitions. For a first diagnostic, select up to 32 validation instruments across acoustic, electronic and synthetic sources, then sample available pitches and velocities evenly. Keep a ledger of missing combinations. Filter to the current MIDI 24–96 range for accuracy and report out-of-range responses separately. Preserve 16 kHz audio for Pitch.

Use the nominal note as a **key label**. During a stable, clearly periodic region, measure note identification, octave errors, confidence and the share of frames assigned a pitch. A sampled instrument may be detuned or inharmonic. Compute cents error against a reviewed contour when measuring actual frequency. Mark unreliable intervals unknown. The last second includes decay and may remain pitched. Do not label it wholesale as silence.

Use the existing model first. Break results down by instrument family, pitch range, velocity and attack versus sustain. Add targeted training examples only from the training instruments. Recheck the same validation groups and independent recorded bass and humming takes. Preserve the test partition until model selection is complete.

#### Experiments that justify scaling up

| Comparison | Control | Candidate | Deciding evidence |
|---|---|---|---|
| Drums D1 versus D1-S | 50% CL1-generated crops and 50% verified buses | 25% CL1-generated, 25% SPDMX and 50% the same verified bus pool | Change per unseen stereo project, kick-free bass leakage and blind removal preference |
| Pitch P1 versus P1-N | P1 decoder and a network trained with the existing recipe | Same decoder and training budget with one fifth of generated training draws replaced by approved NSynth draws | Fewer octave errors on unseen instruments without losing voiced recall on dry singers |
| Offline patch transfer | Training on one renderer | Render the same approved training events with several instrument patches, keeping the total example count fixed | Note and bend accuracy on an unseen patch and a recorded instrument |

Keep batch size, updates, seeds and evaluation extracts fixed within a comparison. Log actual draw counts, unique source duration, wall time and disk use. Use the same reviewed bus draws in both drum runs. Stop expansion if improvement occurs only on the imported corpus. If there are too few independent recorded families, report an ingestion or diagnostic result and leave the default model unchanged.

## 6. Improving the five existing models

### Pitch — preserve the precision of the signal estimator

The [current network](../src/music/pitch_model.zig) uses 256 lag features plus four descriptors and 290 classes. On the generated benchmark, the correlation baseline reached 0.1 cents median error against the network's 5.1 cents. The learned model cut false voicing from 15.1% to 5.1%. Those statistics cover different voiced subsets.

**P1.** Without retraining, use neural voicing and a coarse pitch neighborhood, then refine with the best nearby correlation peak. Compare the peak, half-period and double-period candidates. Apply parabolic interpolation only to an interior local maximum with stable curvature. If candidates disagree or the peak is flat, preserve uncertainty.

**P2.** Add a continuous residual in cents beside the quarter-semitone classifier. Train the residual on reviewed voiced frames only. Compare nearest-bin classification, local posterior averaging, P1 and the new head on the same frame intersection. Report coverage and octave errors across all reviewed voiced frames.

**P3.** Calibrate confidence separately for sustained bass, voice and noisy instruments. Test a short causal smoother against the raw contour. Measure onset delay, vibrato depth and slide error. An apparently stable tracker can erase expression.

### Voice — reduce editing work

The existing temporal model sees 31 future frame centers. Keep it offline. First compare Starling, the CL1 instrument decoder and CL1 Voice on identical dry recordings. Save the raw note list before any grid correction.

1. Train on Pitch predictions generated without the current performer or project in the training fold. Compare with corrected contours to quantify upstream errors.
2. Sample same-note retriggers, slides, consonants and breath-only intervals deliberately. Tune onset and release thresholds independently. Keep short events visible for review.
3. Compare the current active, onset and release heads with a duration-aware decoder. Penalize repeated false splits on vibrato. Track missed short notes separately.
4. Add expression only after note boundaries improve. Learn a normalized loudness curve separately from attack velocity. Offer bends, straight notes and an editable expression lane on the same analysis.

### Drums — generalization before width

The [current separator](../src/music/drum_model.zig) has a linked stereo mask, 32 bands and six residual convolutions. Its real head beat its complex head on the generated suite. Start with the real head and change one variable per run.

| Run | Change from matched control | Decision |
|---|---|---|
| D0 | Reproduce stock checkpoint and same-song pilot under the new evaluator | Confirm metric and preprocessing parity |
| D1 | Train on equal numbers of generated and verified bus crops | Measure unseen sessions and generic retention |
| D2 | Replace 20% of D1 draws with personal training examples, yielding 40/40/20 | Keep as a personal option only if it improves held-out sessions |
| D3 | Use real neighboring context during waveform fine-tuning | Compare boundary error and alternate tile sizes |
| D4 | Increase low-frequency resolution or change band widths, one at a time | Compare kick attack and sustained bass leakage |
| D5 | Add dilated temporal context, then independently test a complex residual over the real mask | Compare quality, peak memory, render speed and stereo artifacts |

For D3, keep the global 512-sample hop grid. Start from the samples scored, extend by the loss windows, include all overlapping 2048-sample synthesis frames, then include the network's six neighboring frames on both sides. Score only the owned interval. Pad at physical track boundaries. Test a full render against 16-, 64- and 127-frame tiles. Track the fraction of gains pinned near 0 and 1 alongside the existing raw-output penalty.

After a reliable D1, compare full retraining, head-only adaptation and a small residual branch trained with replay of general examples. Hold update count, validation set and parent checkpoint fixed for adaptation comparisons. Save the generic model unchanged. Log separate gradient norms for waveform and spectral losses, then test weighting, optimizer schedule and moving-average weights independently.

### Kick — measure where separation fails

Run the existing four routes on the same material. Compare true drums to kick, estimated drums to kick, direct full mix to kick and a specialist adapted to estimated drums. Generate training estimates out of fold. Keep kick-free bass passages in every evaluation set. Measure attack error in the first 30 ms, tail leakage in the next 250 ms and false output during kick-free regions. Listen to the replacement with the original bass playing.

The generated pilot scored 25.05 dB on clean drums and 3.61 dB when using estimated drums. This makes improving the upstream estimate a higher priority than enlarging the kick specialist. The direct path remains the simplest first DAW option.

### Synth — learn an actual patch

[S4 Morph](CL1_Synth_S4.md) is a separate formula-trained oscillator. Its reference cycles are generated inside the external CLI. Rebuild them from source with the training command. No WAV files, DAW connection or dataset import are needed.

The existing [2,466-parameter controller](../src/music/synth_model.zig) approximates a programmed function of eight controls. Its 34 outputs describe 32 harmonics, noise and level. Its benchmark measures approximation of that function. The [S3 instrument loader](CL1_Synth_S3.md) now trains from isolated WAV files and a patch.tsv manifest. Use its five-column format for the first external export.

[S2](CL1_Synth_S2.md) now learns a causal correction from generated control sequences entirely in the external CLI. It requires no DAW data. For the first rendered instrument, prepare one owned patch outside Symbiosis. Pair dry mono 48 kHz renders with sample-indexed controls and patch version. Include isolated attacks and 500 ms of release. Reserve held-note changes and retriggers for future sequence models. Split by performance before slicing so neighboring windows stay together.

Fit one patch. Estimate harmonic envelopes using known pitch and derive the residual noise level. Keep overall gain separate from normalized spectral shape. Compare a lookup table and the current network on held-out notes and articulations. Retrain S2 on the same targets and compare against S1 with explicit control smoothing. Compare audible attack quality, aliasing, controller response and worst callback duration before adding voices.

## 7. New models in priority order

Each row is a proposed experiment. Parameter ranges are planning budgets, subject to profiling. Reuse the smallest existing baseline that can answer the question.

| Order | Model and producer action | First architecture and target | Data and promotion test |
|---|---|---|---|
| 1 | **Bass to MIDI** for slides and low notes | Pitch plus a longer low-frequency analysis branch and a small attack head, 0.1–0.4M | Direct bass takes and rendered bends. Beat ordinary Pitch on octave errors and edits while retaining glides |
| 2 | **Drums to MIDI** for kick, snare and hat replacement | Short-window spectral flux plus a dilated temporal network with independent hit and velocity heads, 0.2–1M | Kit renders with humanized timing and reviewed hits. Compare to Starling Hits with 20 ms onset tolerance, including simultaneous hits |
| 3 | **Bass separation** for auditioning a new bass line | Reuse the drum network with a low-frequency branch and a bass-specific head, 1–5M | Bass buses with and without kick. Measure bass retention, kick leakage and downstream MIDI quality |
| 4 | **Live pitch follower** for playing a rack instrument | Past-only multirate features, voicing and continuous pitch, 0.05–0.3M | Microphone attacks and noise. Compare onset-to-note delay, wrong notes, stuck notes and low-note stability with Starling Live |
| 5 | **Vocal isolation** for a guide track | Spectral encoder with longer temporal context and stereo residual masks, 3–12M | Dry and wet vocal definitions kept separate. Measure consonants, room tails, backing bleed and downstream transcription |
| 6 | **Polyphonic MIDI** for chord sketches | Log-frequency encoder with independent pitch, onset and release outputs per key, 2–6M | Voiced chord renders and real keyboard performances. Score overlapping notes, sustain pedal and repeated attacks |
| 7 | **Four-part separation** for complete remixing | Shared encoder and four task heads with mixture projection, 8–30M | Require aligned voice, drums, bass and remaining music. Compare against the existing Watershed option on identical clips |
| 8 | **Neural sampler and effects** for playable sound design | Conditional envelope model for multisamples, then a separate causal residual model for one effect | Held-out key ranges or aligned dry/wet prints. Check bypass, tails, automation and worst-case render cost |

For four heads with raw outputs $y_i$, enforce a sum with $y'_i=y_i+w_i(x-\sum_j y_j)$ and nonnegative weights summing to one. Start with uniform weights. Compare against putting the full residual into the remainder. A perfect sum can still conceal poor isolation.

For the live follower, measure the observation delay independently of CPU time. At 40 Hz a single cycle takes 25 ms. A short host buffer does not make a low-frequency estimate instantaneous. Consider an early low-confidence event only if the instrument can correct it without an audible retrigger.

## 8. How we decide whether a model improved

Report results separately for generated diagnostics, verified unseen sessions, personal adaptation and weak-reference probes. Compare on the same audio, label revision, evaluator and preprocessing. Publish per-family changes and the number of wins, ties and losses. Do not compare across different scoring protocols.

| Task | Primary measurement | Failure checks |
|---|---|---|
| Pitch | Median and 95th percentile absolute cents error | Voicing precision and recall, coverage, octave mistakes and silence false positives |
| Voice | One-to-one note F1, then actual correction time per minute | Offset accuracy, same-pitch retriggers, bend contour, breaths and manual splits or merges |
| Separation | Per-song target and remainder signal-to-error ratios | Silence leakage, mono fold-down, transients, phase, worst intervals and listening preference |
| Synth | Blind patch matching and event response | p99.9 and maximum render time, deadline misses, output discontinuity and memory |
| Product | Time from selection to usable result | Cancellation, undo, save/reopen, model availability and repeated processing |

Use maximum-cardinality one-to-one matching within 50 ms and 50 cents for pitched notes. Break ties by minimum onset distance. Also report matches requiring release within the larger of 50 ms or 20% of note duration. Keep unmatched-event rate separate from measured human edits. For pitch report both a shared comparison subset and each method's own coverage.

For a reference $s$ and estimate $y$, use $10\log_{10}(\sum s^2/(\sum(s-y)^2+\epsilon))$ on active material with no gain fitting. Report RMS and peak leakage separately on silent targets. Check stereo length, channel order, zero lag and peak recombination error below $10^{-5}$ on unit-scale f32 fixtures. Compute source scores before any loudness matching.

**Listening protocol.** Randomize A and B order by reviewer and example. Compare the target solo, the removal and a replacement inside the mix. Let the reviewer choose a tie. Store timestamps for pumping, bass loss, pre-echo, doubled notes or missing releases. For MIDI, use the same destination patch, tempo and bend range. Compare correction time on the same tasks with counterbalanced order.

**Provisional decision rules for the pilot**

- Pitch must improve recorded cents error without losing more than one percentage point of voiced recall or worsening octave errors. Report changes by range.
- Voice should cut median correction time by 20% against the better of Starling and the current CL1 decoder. Reject a candidate that increases false notes on breath-only takes.
- A general drum candidate should improve the median unseen-family drum score by at least 1 dB, keep remainder quality and avoid a synthetic regression above 0.5 dB. Document exceptions for personal models and keep them opt-in.
- Reproduce finalists with three seeds, showing the spread. Small pilots guide engineering choices. They do not establish general production quality.

**Run record.** Save the exact CL1 revision, Zig version, machine, thread count, numeric mode, parents, architecture, data and split hashes, label revisions, augmentation recipe, optimizer state, normalizers, decoder settings, seeds, wall time, peak memory, processed audio seconds and checkpoint digest. Record the worst five validation intervals per task. Resume from an interruption and verify that the next batch IDs and parameter update match an uninterrupted run. An inference `.cl1m` alone cannot resume training.

## 9. Release handoff

1. Review permissions and frozen dataset lineage on the development machine. Block unresolved or withdrawn sources.
2. Run the generated probes and independent validation. Track Voice together with its Pitch dependency. Reject a package with missing or mismatched files.
3. Stage only the allowlisted inference files, checksums, compatibility information, release notes and required notices. Never copy a training directory wholesale.
4. Verify the candidate using the [release checklist](CL1_Symbiosis_Integration.md#release-check). Roll back by choosing the last reviewed bundle in the product build. The catalog cannot activate a model in a DAW.
