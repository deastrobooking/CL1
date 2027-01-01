# S4.1 Morph · Motion Designer

## First listen

Open `data/releases/synth-preview-041/S4.1.html` locally in desktop Chrome. Select **Bell current**, click **Hold A3**, then **Play path**. Try **Figure 8** at 120 BPM with four beats per cycle. A full traversal takes two seconds. Lower **FM mix** to hear more of the original neural oscillator.

1. Select **Draw path** and trace a line through the triangle. Release to finish. **Undo** restores the previous route.
2. Choose **Loop** to close the path along the dashed segment, **Ping-pong** to travel out and back, or **Once** to hold the last position. **Reverse** swaps direction. A one-shot stops the motion while a held note continues to sound.
3. Hit **Play path**. **Freeze** holds the current sound. Playing again starts at the beginning. Manual movement takes over from the path. Space or **Stop** silences everything.
4. **Save patch & path** downloads a local JSON file. **Load patch** restores the oscillator settings, position, route, tempo, length and playback mode. The output volume is left at the listener's current level. No audio, MIDI performance or account data is in the file. There is no automatic save or upload.

The preview includes Orbit, Triangle, Figure 8 and Shuttle routes. Custom paths hold up to 256 points. Drawing is spatial. Moving the pointer slowly over one portion does not create a timed pause there.

**S4.1-motion.wav** uses one sustained A3 across four two-second passes. At 0 s the triangle loops normally. At 2 s the loop reverses with resonance. At 4 s a 3:1 FM operator joins the forward loop. At 6 s the operator changes to 5:1 and the path goes out and back. The note releases at 8 s.

## Synthesis

The [S4 neural model](CL1_Synth_S4.md) remains unchanged. The new controls are deterministic Zig DSP. Existing patches default to zero extra resonance and zero FM mix.

* **FM ratio** sets the modulator to an integer multiple of the carrier from 1 through 8. **FM index** runs from 0 to 5. **FM mix** blends this additional oscillator with the learned spectrum. At 100% mix only the new operator remains audible, so moving the triangle has no effect. Try 20–60% for moving hybrid sounds.
* **Resonance** boosts the spectral region around the Brightness cutoff. At relative frequency r and resonance R the gain multiplier is 1 + 5R/(1 + 36(r−1)²). The existing level and Nyquist guards follow. This is a spectral peak without time-domain filter feedback.

For carrier phase θ, ratio r and index β, the operator is sin(θ + β sin(rθ)). The Jacobi–Anger expansion gives signed partials Jₙ(β) at harmonic 1 + nr. The [Zig renderer](../src/music/morph.zig) sums orders −20 through 20, folds negative frequencies with sign inversion, drops DC and keeps harmonics 1–32. The unit test compares this expansion to direct numerical projection at five ratios and four index values. The instrument remains harmonic. Modulating any spectrum rapidly can introduce sidebands.

## Timing

The [motion engine](../src/music/motion.zig) normalizes each point to three nonnegative weights. It interpolates by cumulative Euclidean distance in barycentric coordinates, equivalent up to scale to an equilateral triangle. The diagram is slightly wider than an equilateral triangle. The control clock advances from an integer frame count. One cycle lasts 60 × beats / BPM seconds. A ping-pong cycle includes both legs.

Every 64 samples the renderer samples the path and ramps the spectrum while preserving oscillator phase. At 48 kHz this is a 1.33 ms control interval. The [preview bridge](../src/morph_web.zig) runs in an AudioWorklet. The display follows the worklet at roughly 40 updates per second. The browser uses its own BPM. Live host transport integration requires a [Symbiosis adapter](CL1_Symbiosis_Integration.md#sync-s41-motion).

## Reproduce

The staged S4.1 page is preserved. The current packer builds [S4.3](CL1_Synth_S43.md) with the same model.

Choose a fresh working directory. The existing S4 checkpoint is sufficient.

```sh
mkdir -p data/studio/try-motion
cp data/releases/synth-preview-04/synth4.cl1m data/studio/try-motion/
python3 tools/morph_preview.py data/studio/try-motion/synth4.cl1m data/studio/try-motion/S4.3.html
node tools/check_morph_preview.mjs data/studio/try-motion/S4.3.html
tools/zig build music -- motion-probe data/studio/try-motion
```

The embedded renderer check compares reverse loop, ping-pong and one-shot output at 1, 37, 64, 128 and 257 frames per block. Browser checks covered a drawn path, undo, in-memory JSON round trip, malformed input, reverse half-beat endpoint, FM sound output and silence after Stop. The developer checks do not certify live host deadlines or musical quality.
