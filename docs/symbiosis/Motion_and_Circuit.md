# A1 Motion and C1 Circuit · native preview

The two prototypes share one held note so you can hear what changes. The source baselines are CL1 `e183d49` and Symbiosis `143c631`. The updated DAW lives in the sibling Symbiosis checkout. This preview runs locally. No training, audio capture, project indexing, uploads or feedback collection occur in the DAW.

## Five-minute listening test

In Symbiosis double-click **CL1 → Open Motion and Circuit.command**. To build the preview from that repository, run `CL1/Tools/zig build install -p zig-out/cl1-motion`.

1. Launch **Plain**, **Gradual lift** and **Late lift** in turn. All three play the same A3 through Morph and an IR3109 VCF. The filter stays at stock Character. The second and third clips open Morph by 50 percentage points starting at 0.5 and 5 seconds.
2. Stop playback, select **Plain**, then choose **Automate → CL1 Morph → OPEN → A1**. Use READ mode and the 1/16 grid. Click the shape to cycle through Lift, Dip and Answer. Click depth for 25, 50 or 75 points. Choose Early or Late and Return or Short. Short comes home sooner.
3. **Original** and **Hear** each start a fresh, isolated Morph at clip zero. This makes phrase timing comparable. The audition omits the downstream IR3109, other devices, transport changes and mixer. Stop the transport first to hear it alone. Use the four scenes to compare the complete rack.
4. **Keep** writes five ordinary editable corners in one undo step. Drag a point, save a copy and reopen it. **Cancel** leaves the project alone. MORPH works the same way.
5. Compare the unedited Plain scene with **C1 fitted**. The fourth scene sets Character to 100 through automation. To move it freely, use Plain on a copy. Increase Spread on a polyphonic source feeding the filter, then change Seed to choose another stable set of component differences. A stereo mix arriving on a single voice only exercises slot zero.

The IR3109 preset can also be loaded from **CL1/Presets/C1.symbiosis-preset**. The separate **C1.protein** effect explores saturation, capacitor memory and drift. Turn Character up from dry. Its single-pole circuit has its own sound and uses no fitted IR3109 parameters.

## Scope and safeguards

A1 is deterministic. The entire selected clip is the allowed interval. [The generator](../../src/music/gesture.zig) snaps five points to grid ticks, rejects duplicates and returns to the initial value before the loop. Answer concentrates the reply in the last quarter. At the ends of knob travel only gestures with room to move are available. A coarse grid can reject a shape. Pick a finer grid before starting again.

Only explicitly selected, empty, continuous OPEN or MORPH lanes on the current track qualify. Existing points are protected as a group. The host checks clip identity, length, grid, history revision, knob identity, fixed linear range, baseline, capacity, writing state, Song overrides and macro control. Preview uses temporary points. Keep rechecks the target before using the normal editor. The synthetic gesture needs no seed.

Audition is a bounded synchronous render on the control thread, so the interface can pause while preparing it. It accepts up to 12 seconds and 256 straightforward MIDI notes at the current tempo. Use ordinary notes without repeats, conditions, chance, swing or expression for comparison. The preview follows Morph clip lanes, ignores external modulation and applies a short end fade. The comparison is between two isolated renders from the same initial state. It does not predict the complete mix. A future worker can prepare longer previews.

## Component transfer

The [offline calibration](C1.zig) can export a native preset for held-out synthetic circuit 22 using seed 7 and a single correction after the neural estimate. The [profile](../../src/music/circuit.zig) stores capacitance and input divider deviations in basis points. The checked-in example has CAP BP +1250 and DIV BP −937. One basis point equals 0.01%. Character scales both deviations from stock. Spread adds a deterministic offset of up to four percentage points per component and voice slot before Character scaling, with hard limits of ±20% and ±25%. Channels share a slot. One fitted profile plus seed reconstructs a bank of voices. These are simulated tolerances, not independent measurements of eight devices.

For relative capacitance c and divider d, the rack uses a stage increment g tanh(d ΔV)/(c d). Its Newton derivative is g (1 − tanh²(d ΔV))/c. The divider changes saturation while preserving the small-signal slope. The real-time solver retains its own approximations, feedback and gain staging. At Character zero both ratios are one. Missing or invalid CL1 profiles return neutral ratios.

The reference simulator scored 64 held-out circuits with the same probes and evaluation waveform for both estimators. Each saved control uses integer basis points. The ranges cover neural training seeds 7, 19 and 43.

| Estimator | Clean waveform error | Noisy waveform error |
|---|---:|---:|
| Three solver steps, full precision | 0.000063% | 0.682580% |
| Three solver steps, saved profile | 0.008675% | 0.678007% |
| Neural estimate and one correction, saved profile | 0.008675% | 0.678150–0.681128% |

Both saved methods tie on clean data to the reported precision. The conventional fit has slightly lower error on these noisy examples. This single synthetic noise realization gives no reason to prefer the neural fit for accuracy. The shipped preset demonstrates the neural path. No neural inference is needed during playback. These errors apply only to the offline simulator.

A useful next experiment would repeat measurements on a physical filter across levels, temperatures and days, compare both estimators at identical precision and reserve complete devices for testing.

## Reproduce from CL1

Use Zig 0.17.1 and the updated sibling checkout. The export refuses to overwrite an existing file.

```sh
tools/zig build test --summary all
work=$(mktemp -d)
tools/zig run -OReleaseSafe --dep cl1 --dep ir3109 \
  -Mroot=docs/symbiosis/C1.zig -OReleaseSafe -Mcl1=src/root.zig \
  -OReleaseSafe -Mir3109=../Symbiosis/src/analog/ir3109.zig \
  -- "$work/C1.symbiosis-preset"
cmp "$work/C1.symbiosis-preset" docs/symbiosis/C1.symbiosis-preset
tools/zig test -OReleaseSafe --dep protein -Mroot=docs/symbiosis/C1_test.zig \
  -OReleaseSafe --dep analog -Mprotein=../Symbiosis/src/protein/root.zig \
  -OReleaseSafe -Manalog=../Symbiosis/src/analog/root.zig
python3 docs/symbiosis/starter.py > "$work/demo.symbiosis"
cmp "$work/demo.symbiosis" "../Symbiosis/CL1/Motion and Circuit.symbiosis"
cmp src/music/gesture.zig ../Symbiosis/src/cl1/gesture.zig
cmp src/music/circuit.zig ../Symbiosis/src/cl1/circuit.zig
cd ../Symbiosis
CL1/Tools/zig build test-app -Doptimize=Debug -- 'A1 Motion'
CL1/Tools/zig build test-app -Doptimize=Debug -- 'C1 Circuit'
```

The [starter packager](starter.py) reads only the provided test project and exported preset. It writes JSON to standard output. Both rack adapters use vendored copies of the two CL1 modules. Keep those copies identical when updating the host.
