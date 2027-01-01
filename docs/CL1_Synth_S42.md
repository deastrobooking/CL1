# S4.2 Morph · Expressive polyphony

## Play the instrument

Open `data/releases/synth-preview-042/S4.2.html` in desktop Chrome. Start at low volume. Click **Hold chord** and **Play path**, then sweep **Spread**. Toggle **Per note** off and on to compare a shared clock with six independent clocks. The small note labels show sounding voices. The white cursor shows the shared reference position. The scope still displays a reference A3.

- Drag a key horizontally to bend up to an octave either way. Moving up adds pressure and shifts toward analog. Moving down shifts toward FM. The initial vertical position controls velocity. A pressure-sensitive pen also supplies pressure.
- Loop and ping-pong use pitch, velocity, pressure, slide and bend to offset each note along the same drawn route. Spread controls the size of the offset and velocity's influence on Color. Each new note starts its own clock. At zero spread, staggered attacks can still be out of phase.
- Once runs the entire path from its starting point for each note. It stays armed for subsequent notes in Per note mode. Click Freeze to stop it. Turning Per note off restores shared transport. Space stops all voices.
- Save patch & path stores the path, parameters and expression settings on explicit request. Loading an S4.1 patch starts in shared mode. No MIDI events, device identities, audio or performances are saved.

**S4.2-expression.wav** is an eight-second held chord plus release. Listen for the switch at 2 seconds from shared motion to independent positions. From 4 seconds the top note bends up and back, the second voice receives pressure and the third voice moves with slide. One oscillator model is used throughout.

## Optional MPE input

Click **Connect MIDI**, grant access if prompted, and choose one input. If the browser blocks MIDI on a local file, the onscreen keyboard and computer keys still work. Disconnect clears held voices. No MIDI output, SysEx, device configuration or automatic reconnection is required. Use a controller configured for a lower zone with the following fixed profile.

| Message | S4.2 response |
|---|---|
| Channel 1 pitch bend and pressure | Shared across MIDI voices, ±2 semitones and additive pressure |
| Channels 2–16 | Member notes with 14-bit pitch bend at ±48 semitones, channel pressure and CC74 slide centered on 64 |
| CC64 on channel 1 | Sustain until pedal release |
| CC120 / CC123 | Panic on channel 1, otherwise silence or release that member channel |
| CC121 | Reset channel controls and release the manager pedal where applicable |

The mapping follows the [MIDI Association overview, page 12](https://midi.org/wp-content/uploads/2025/04/CCRMA-OH24-presentation.pdf#page=12) and [pitch bend guidance](https://midi.org/community/midi-specifications/how-midi-mpe-pitch-bend-works). This is a fixed subset. Upper zones, dynamic RPN negotiation, release velocity and MIDI 2.0 are outside this preview. Configure matching ranges on the controller. Channel expression can arrive before note-on and persists until changed or reset. The synth caps the upper oscillator pitch at MIDI 127.

## Implementation and checks

The [Zig rack](../src/music/poly.zig) shares the S4 model and optional cache across six voices. S4.2 adds deterministic control and voice management to the existing weights. Each voice owns its oscillator, envelope and path clock. Velocity affects gain. Pressure adds Color. Slide blends toward the analog or FM corner. Independent motion adds a phase offset in cycles, scaled by Spread.

```text
(pitch − 60)/48 + 0.35(velocity − 0.5) + bend/96 + 0.15 pressure + 0.30 slide
```

The rack identifies notes by channel and pitch. The same key on two member channels can bend independently. Repeated note-on for one channel and key reuses its slot. Use one channel per held note for independent expression. Allocation prefers idle slots, then release tails, sustained notes and finally the oldest held note. Local keys use a separate channel. A stolen voice can change pitch abruptly. The master mix has a hard safety ceiling, so leave headroom when playing dense chords.

The [browser bridge](../src/morph_web.zig) applies incoming messages at worklet boundaries. For sample-timed DAW events use the [Symbiosis integration guide](CL1_Symbiosis_Integration.md#play-s42-with-per-note-expression). Native tests cover unisons, pedal release, stolen voices, isolation and odd blocks. The embedded renderer produced identical output across 1, 37, 64, 128 and 257 frames. Chrome tests used a simulated MIDI input. Physical controllers, operating-system permission behavior and real DAW callback deadlines still need verification.

## Rebuild locally

The original S4.2 preview is preserved. The current packer builds [S4.3](CL1_Synth_S43.md).

Use a fresh directory for the WAV print. The original S4 checkpoint is sufficient.

```sh
mkdir -p data/studio/try-poly
cp data/releases/synth-preview-04/synth4.cl1m data/studio/try-poly/
python3 tools/morph_preview.py data/studio/try-poly/synth4.cl1m data/studio/try-poly/S4.3.html
node tools/check_morph_preview.mjs data/studio/try-poly/S4.3.html
tools/zig build music -- poly-probe data/studio/try-poly
```
