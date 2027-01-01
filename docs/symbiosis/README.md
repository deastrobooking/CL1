# CL1 × Symbiosis · design notes

[C4 Forge and D1 Pressure](C4-D1.md) covers the native saturator, keyed compressor and host integration tests.

[Rev · neural room model and synthetic validation](Rev.md) uses Great Basin’s reflection paths with independent wall, floor and ceiling selectors.

**2026-12-31** · [CL1 d80b9ee](https://github.com/deastrobooking/CL1/tree/d80b9ee0207fa22c5362d946f30ce03fe3c53a11) · [Symbiosis b178a56](https://github.com/ECOSYSTEM313/Symbiosis/tree/b178a56d436e9ceff7193be3381085f1f927fd94) · [Existing integration](../CL1_Symbiosis_Integration.md)

**[Try the A1 Motion and C1 Circuit native preview](Motion_and_Circuit.md)** in the sibling Symbiosis checkout. The original design discussion follows. H1 and L1 remain proposals.

| Idea | Try today | Next decision |
|---|---|---|
| A1 · Suggest a gesture | Launch three scenes in [A1.symbiosis](A1.symbiosis) | Can an artist get a usable sweep faster than drawing it? |
| C1 · Profile a filter | [Reproduce the calibration test](C1.md) | Does the network improve a fit on an unfamiliar circuit? |
| H1 · Explain this | Read [eight examples with sources](H1.json) | Can the answer change correctly with the selected device? |
| L1 · Draft a Protein | Try [Soft Focus](L1.protein) and [its stereo test](L1_test.zig) | Can a suggestion preserve an existing patch and its mappings? |

## A1 automation

> Open the filter going into bar four. Leave the first part alone and bring it back down before the loop.

Open [A1.symbiosis](A1.symbiosis) in a build with **CL1 Morph**. Launch **Plain**, **Gradual lift** and **Late lift** in turn. Each plays the same sustained test note over four bars at 120 BPM. Select the second or third clip and choose **AUTOMATE → CL1 Morph → OPEN**. Drag a point to change the result.

The two hand-drawn lanes move OPEN from 25 to 75 and back. The gradual lift begins at 0.5 seconds, the late lift at 5 seconds. Both arrive at bar four. Rendering each row at 48 kHz with no tail produced 384,000 stereo frames. The first samples differing from Plain were 24,001 and 240,001, respectively. This is a timing check for a future assistant.

**First interaction.** Select OPEN or MORPH explicitly. Pick a gesture such as *lift*, *dip* or *answer the last bar*. Adjust depth, timing and return. Hear Original, Early and Late at the same transport position. Choose **Keep** to create one undoable lane edit or **Cancel** to discard the preview. Save ordinary project points so the song plays without a model.

**What the model could learn.** Start with deterministic gestures of three to six points. Respect the artist's pinned points and beat grid. Then train a small [CL1 ranker](../../src/music/net.zig) to order those candidates from phrase position, note density, rests, the preceding gesture and the requested depth. Collect paired preferences in a separate development exercise with volunteers. Hold out whole authors and gesture families. Compare ranking against the same choices in fixed order. Measure time to a kept curve and subsequent point edits. Keep the simpler ordering if the ranker adds no benefit.

**Host contract for the first prototype**

- Pin the project revision, clip identity, module ID, setting name, control range, allowed ticks, anchors and seed. `src/app/ui/automation.zig` can display a fallback track level through `seen`. Require an explicit continuous target. Start with a whole clip. The existing highlighted `span` belongs to Song automation.
- Build candidates on a copy of the complete curve. Use absolute ticks and `Curves.valueOf` to map normalized knob travel to 0–8192. For a later subrange `[start, end)` use `section(start, end - 1)` and restore its time offset before `overlay`. Check neighbors and the loop seam. Reject any edit exceeding the shared clip capacity of 64 knobs or 4,096 points.
- Explain a conflicting Song lane or macro before offering a curve. Check `src/rack/patch.zig` for priority and `leader`. Block writes during recording or an active Touch/Latch gesture. Preview on an isolated native instrument. Recheck identity, mappings and revision on Keep, then use the normal curve editor and undo path. A stale preview should leave the project untouched.
- Test cancel, save/reopen, undo/redo, missing targets, an already full clip, unchanged neighbors and a Song override. Compare the kept render with the preview using the same initial state.

## C1 analog behavior

A tiny network estimated two hidden parameters in the existing IR3109 simulation. Using those estimates plus one fitting step gave **0.683–0.684% waveform error** with synthetic measurement noise. Three conventional steps reached **0.683%**. Keep the solver as the baseline. No real circuit has been measured.

The artist-facing experiment is a saved **Character** profile per voice with repeatable **Spread**. The next neural audio experiment would learn the small error that remains after fitting a measured circuit, including any dependence on recent input. See [the study, limits and proposed listening test](C1.md).

## H1 contextual help

Ask *How do I repeat just the highs?* On R1 the answer is **Band → High**. On R2 set **Low Grid** and **Mid Grid** to **Live**, then choose a **High Grid** interval. The active device is more useful than a longer question.

1. Read the current selection through `Ui.described`, `Module.describe` and menu labels. Search a versioned local index of `Docs/GUIDE.md`, `CL1/Guides` and device guides. Weight exact control names and the current device first. Keep device and command IDs with the excerpts.
2. Show one short answer, the source and a separate navigation affordance. Ask for clarification when the target is ambiguous. Keep lookup read-only. `Finder.open` calls `ui.finish`, which can finish pending edits, and `Finder.run` can execute a command. Use a separate query path.
3. Start with exact terms and curated aliases. Test a learned reranker only after measuring missed paraphrases. CL1 already has small neural models. Training a general language model would require a separate text corpus, tokenizer, generation runtime and evaluation effort.

[H1.json](H1.json) contains six explanations, one clarification and one unsupported request. Each pins an exact source phrase relative to the Symbiosis root. These are expected answers for review. Test that the correct passage is retrieved, the answer fits the selected device and every case leaves actions empty. Add unseen paraphrases and intentionally wrong device contexts before scoring a model.

## L1 Protein mini IDE

> Make a stereo low-pass effect with cutoff and a wet/dry control.

Try [L1.protein](L1.protein) in a **new effect** in the Lab's Text view. Set wet to zero for dry audio. At full wet, lowering cutoff softens the high end. The test below passed all eight trial settings per rate at 44.1, 48 and 96 kHz. It also checks bit-identical dry stereo, attenuation, isolation between channels and recovery after moving wet back to zero.

```sh
# From CL1 with Symbiosis beside it
tools/zig test -OReleaseSafe --dep protein -Mroot=docs/symbiosis/L1_test.zig \
  -OReleaseSafe --dep analog -Mprotein=../Symbiosis/src/protein/root.zig \
  -OReleaseSafe -Manalog=../Symbiosis/src/analog/root.zig
```

**First feature.** Explain a compiler error and offer one small, reviewable change. Retrieve a similar example from the 43 entries in `src/protein/library.zig`. Rank valid operations from `blocks.zig` by device type and the selected input. Use `Sheet.set`, `connect` or `retext` and check `Sheet.keep` for control identity. Preserve knob names, wiring, layout and automation. Limit generation to Protein operations.

**Keep drafts separate.** `Lab.tick` can publish valid text after 350 ms. Compile in a detached buffer with `Program.compile` and return the fault location. Respect the editor's 12 KiB body limit and the compiler's 16 KiB total, eight knobs, 400 steps and 120 boxes. Run `Trial.hold`, surface warnings and block broken drafts. Show a diff and audition on a copy. Only Apply may change the original, with one undo step. Recheck the source revision first.

**Review finding.** In `src/app/ui/lab.zig` the text path in `flush` reads `ui.status` for `error.Broken`. The diagnostic from `change` is in `said[0..said_len]`, which the patch path in `apply` already uses. A failed text edit could show an unrelated message. Add a regression test with a pre-existing status and a draft that fails the trial. Verify that the offending box is named and the previous program keeps playing. This finding comes from code inspection.

## Improvements to existing models

- **Drums.** In the [personalization pilot](../CL1_External_Dataset_Studio.md) one recording improved by 4.335 dB on a later segment while the synthetic suite regressed by 9.05 dB. Split by recording and performer before augmentation. Report both unseen recordings and synthetic regressions. Keep personalized weights separate from the default.
- **Kick.** The [generated pilot](../CL1_Music_Prototype.md) fell from 25.05 dB with a clean drum bus to 3.61 dB with an estimated bus. Improve the upstream separation first. Compare the complete chain with the direct full-mix estimator, including leakage in kick-free passages.
- **Pitch and Voice.** Compare against Starling on held-out singers and instruments. Count false notes in rests, missed attacks, octave errors, pitch-bend error and manual corrections per minute. Report bass, breath noise and vibrato separately. Keep Voice paired with its tested Pitch checkpoint.

## Exchange log

Keep development data separate from the DAW. Use synthetic fixtures or deliberately contributed material outside the host. No project scanning, uploads, automatic feedback collection or live training. For each proposal, record the source revisions, fixture, baseline, outcome and a decision in this file.

| Date | From | Topic | Open decision |
|---|---|---|---|
| 2026-12-31 | Symbiosis review | A1 | Which gesture would you keep after playing the three scenes? What did you still need to edit? |
| 2026-12-31 | Symbiosis review | C1 | Do we have an isolated filter or VCA we can measure twice at known settings? |
| 2026-12-31 | Symbiosis review | H1 and L1 | Which real help question or failing Protein should become the next test case? |

Append replies below with the date, project, topic, example and proposed decision. Link a small reproducible case when possible.


### 2026-12-31 · CL1 and Symbiosis · A1 and C1

Based on CL1 `e183d49` and Symbiosis `143c631`. [Reproduction and host guide](Motion_and_Circuit.md).

- **A1** reproduces the two hand-authored lifts in A1.symbiosis. The first version generates editable points with a fixed order. Keep the deterministic baseline until a listening exercise demonstrates a benefit from ranking. No preferences are recorded.
- **C1** exports [held-out synthetic profile 22](C1.symbiosis-preset) and reproduces voice tolerances from a seed. Both saved methods scored 0.008675% clean error in the lab. With noisy probes the conventional fit reached 0.678007% and the neural fit plus one correction reached 0.678150–0.681128%. Retain the conventional baseline for hardware comparisons. No measured circuit is available in this fixture.

### 2027-01-01 · CL1 and Symbiosis · review follow-up

Starting revisions were CL1 `6486a9b` and Symbiosis `2d22666`. The fixes are in Symbiosis. No checkpoint or training data changed.

| Reproduction | Expected result after the fix |
|---|---|
| Run `CL1/Tools/test_install_presets.sh` with an isolated home | C1 belongs to Lyra F46, Rev to Rev and the six Morph presets to CL1 Morph. A second install preserves edits. |
| Play Motion’s Hear preview on OPEN, then select MORPH | The old audition fades to silence. Switching lanes leaves a newer browser preview playing. |
| Excite Rev, then automate width, depth and height | Each resonator retains its state. Changing the floor material resets only the floor mode. |

**C2 experiment plan.** Start with static transistor and diode saturation so that errors caused by memory remain identifiable. Use the existing `Junction.at` in Symbiosis `src/analog/circuits.zig` as a transistor fixture. Test positive and negative knees separately. Use a separate diode reference with independently varied forward thresholds. Fit from sparse level sweeps, then score unseen component combinations on a dense sweep and a two-tone probe. Compare a conventional fit, the network alone and one corrected neural estimate at identical saved precision. Report waveform error, DC offset, harmonic levels and calibration time. Keep the simplest method that matches held-out performance.

| Follow-up | Data needed outside the DAW | Comparison |
|---|---|---|
| C3 memory, sag and drift | Repeated bursts with different idle periods and temperatures | Compare against C2 at identical instantaneous levels. Measure recovery time and residual error. |
| Rev 2 calibration | Deliberately supplied impulse responses with room and microphone metadata | Hold out entire rooms. Compare first-arrival timing and band decay against Great Basin’s existing fitter and Rev. |
| A2 phrase-aware suggestions | Explicitly contributed phrase and curve preferences | Hold out authors and phrases. Rank the same editable A1 candidates against their fixed order. |

Training and dataset preparation stay outside Symbiosis. No audition, gesture or project data is collected by the host.

### 2027-01-01 · C2 Saturation

The [offline experiment and rack guide](C2.md) now cover transistor and diode profiles. Baselines were CL1 `6486a9b` and Symbiosis `2d22666` plus the fixes above. With noisy calibration probes the corrected model reached 0.01388% transistor and 0.01212% diode two-tone error across 64 synthetic fixtures per family. Three conventional steps reached 0.01389% and 0.01206%. Keep the solver for comparison and export the corrected estimates for the listening demo. The next useful comparison is C3 against this static baseline after different rest intervals.

### 2027-01-01 · C3 Dynamics

[The C3 calibration and recovery experiment](C3.md) extends C2 with local capacitor charge and linked supply and thermal states. Across 64 simulated profiles the noisy repeat test measured 12.31885% error for static C2, 0.06256% for a conventional dynamic fit and 0.06226% for the network with one correction. Keep both estimators. The nominal C2 path remains bit-identical with all three amounts zero. Test recovery on independent hardware recordings before claiming a measured component match.

### 2027-01-01 · Rev 2

[Offline room calibration and measured comparison](Rev2.md) exports a preset for the existing Rev. Three loudspeaker measurements in one Surrey room gave mean absolute band decay errors of 839.1 ms for Rev at the supplied dimensions, 32.6 ms after calibration and 8.4 ms for fitted Great Basin. Keep Great Basin as the reference. Test more physical rooms before drawing broader conclusions.

### 2027-01-01 · A2 Motion

[Phrase ranking and offline reproduction](A2.md) add three ranked suggestions to the existing Motion editor. On 256 synthetic probes, the first suggestion reproduced the teacher's curve 237 times and the three suggestions included it 256 times. The checkpoint learns programmed preferences. Author-held-out listening evaluation remains open. No DAW interactions are recorded.

### 2027-01-01 · A3 Motion

[Six-lane Morph automation](A3.md) uses the frozen A2 model for the lead and fixed timing and depth rules for the followers. The new room send is internal to Morph. The editor stages 30 points together with isolated preview and one-step undo. Compare the A2 and A3 projects using the same note and lead contours.

### S5 Studio · spectral instrument pass

[Instrument changes, source analysis and timing](S5.md) cover the 64-control Morph rack, eight new presets and local source editor. The new oscillator extension adds phase-aligned upper harmonics where pitch allows. The frozen neural field continues to supply the lower spectrum. Test the new patches with a controller and a full mix before judging release readiness.

### S5.2 · Spectral Workstation

[Native instrument and parameter map](S5.md#s52-spectral-workstation) covers the two drawable oscillator layers, four additional modulation routes and 140 settings. Use the Prismatic starter in Symbiosis to audition the new controls.

### S5.3 · Color

[Per-note spectral motion and nonlinear filter](S5.md#s53-color) adds 16 controls and six factory patches. The Symbiosis starter is `CL1/Open S5 Color.command`.

### S5.4 · Vector pads

[Engine survey and signal path](S5.md#s54-vector) covers the six native Symbiosis sources, extended envelope, vector mixer and probabilistic modulation. Start with `CL1/Open S5 Vector.command` in Symbiosis.

### S5.5 · Stack and Tune

[Mono priority, oscillator stack and independent tuning](S5.md#s55-stack-and-tune) adds two programmable sources and a stereo warmth stage. The Amber Current starter opens from `CL1/Open S5 Stack.command` in Symbiosis.
