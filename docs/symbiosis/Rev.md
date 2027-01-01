# Rev · one neural room device

Use **Rev** for independent surfaces and geometry-driven decay. **Great Basin**, displayed as **Basin R03**, remains the existing manually tuned reverb. The sibling Symbiosis checkout contains the rack adapter in `src/fx/rev.zig`, the listening project in `CL1/Rev and Great Basin.symbiosis` and the launcher in `CL1/Open Rev and Great Basin.command`.

The Rev rack instance owns a private Great Basin tank. Its 24 first- and second-order stereo image paths supply the early reflections. Each bounce multiplies amplitude by the square root of the remaining mid-band energy for the surface struck. A double vertical reflection hits both floor and ceiling. A shared high cut reflects aggregate treble absorption. Six first arrivals separately drive three bandpass resonators outside the feedback loop. Resonance changes the audible surface tone without raising feedback gain.

[The frozen controller](../../src/music/rev.zig) reads three dimensions and three material choices. Nine synthetic profiles describe absorption in three bands plus a designed frequency, Q and resonance level. The 49-parameter network adjusts the three decay times only when the room changes. The 16-line feedback network renders the tail. The audio thread needs no training graph, file access or session data.

## What was trained

For a band, let W, D and H denote dimensions in metres and a denote energy absorption. Define axis losses per metre

```text
x = −ln(1 − a_wall) / W
y = −ln(1 − a_wall) / D
z = −ln((1 − a_floor)(1 − a_ceiling)) / (2 H)
S = x + y + z
T_mean = 12 ln(10) / (343 S)
```

The simple estimate averages directional energy loss before computing the time to −60 dB. The [training simulator](Rev.zig) averages energy over 256 directions instead. In units of the mean rate, each direction u has rate 0.35 + 1.3 dot(abs(u), [x,y,z])/S. The 35% diffuse component is an assumed mixing fraction. Binary search finds the time at which mean energy falls to one millionth of initial energy. Training used 512 synthetic mixtures, seed 73 for examples and seed 49 for the network.

A 2 → 12 tanh → 1 network reads the normalized smallest and largest loss shares. The middle share follows from their sum. Its correction multiplies T_mean by a bounded factor of 1–3. Predicted times are limited to 0.1–30 seconds before the user’s Decay scale. The analytical estimate alone is a test baseline. Rev has no second operating mode.

## Validation

The [check](Rev_check.zig) enumerates 1,215 band cases per room, counting floor and ceiling swaps once because the late model treats them symmetrically. It compares **mean absolute relative error of the predicted correction** to the directional simulation before clamping the time.

| Dimensions in metres | Single mean rate | Rev | Worst Rev case |
|---|---:|---:|---:|
| 4 × 5 × 2.7 | 22.831% | 0.602% | 4.529% |
| 9 × 16 × 6 | 25.258% | 0.701% | 4.606% |
| 4 × 38 × 3 | 36.972% | 0.619% | 4.647% |

These are surrogate-model errors on synthetic configurations. They do not score Great Basin, measure acoustic realism or establish a listening preference. Real impulse responses and measured output decay remain separate validation work. The native effect test checks independent surface changes, the resonance control, pre-delay, dry bypass, finite output and late energy.

## Reproduce

Run from CL1 using the bundled Zig toolchain. The trainer writes a new source file and refuses to overwrite an existing file.

```sh
work=$(mktemp -d)
tools/zig run -OReleaseFast --dep cl1 -Mroot=docs/symbiosis/Rev.zig \
  -OReleaseFast -Mcl1=src/root.zig -- "$work/rev_weights.zig"
cmp "$work/rev_weights.zig" src/music/rev_weights.zig
tools/zig run -OReleaseFast --dep cl1 -Mroot=docs/symbiosis/Rev_check.zig \
  -OReleaseFast -Mcl1=src/root.zig
cmp src/music/rev.zig ../Symbiosis/src/fx/rev_room.zig
cmp src/music/rev_weights.zig ../Symbiosis/src/fx/rev_weights.zig
```
