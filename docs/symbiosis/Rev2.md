# Rev 2 • Offline room calibration

Rev still runs the original frozen room controller. The new solver works backwards from a measured response to a set of controls musicians can edit. Symbiosis exposes it through `CL1/Calibrate Rev.command` and `fit-rev`. There is no new device, parameter, real-time allocation or weight update. Great Basin remains independently usable.

## From a capture to a preset

1. Supply one response with direct sound and a tail, plus width, depth and height. The integration rounds dimensions to the same 0.1 m resolution used by automation.
2. Great Basin's fitter removes the direct arrival, estimates decay by backward energy integration and fits the slope between −5 and −25 dB where possible, falling back to −15 dB. It measures seven bands from 125 Hz through 8 kHz. It needs three or more usable bands.
3. Use the fitted tank's low, middle and high decay **settings** as targets. This accounts for some of the difference between the filter controls and the measured response of the feedback network. The tank is common to both devices.
4. For each of 405 material combinations, predict three times with the existing network. The decay model is symmetric under floor and ceiling exchange. Try one orientation per pair. Given positive target times T and predictions P, the common continuous scale minimizing squared log error before saturation is

   $$s = \exp\left(\frac{1}{3}\sum_{b=1}^3 (\ln T_b - \ln P_b)\right).$$

   Score the neighbouring integer percentages and the two endpoints within 25–200%, including the tank's 0.1–60 s clamp. This is a bounded search. It does not recover the unique construction materials of a room.
5. Render Rev at the supplied dimensions with default controls. Then test the candidate at default Early and Great Basin's fitted Early. Probe each at zero pre-delay, subtract its own first echo time from the measurement, round and clamp the remaining delay to 0–250 ms. Render each complete candidate with the real DSP.
6. Keep the lowest mean squared octave error across measurable bands plus squared echo error in units of 20 ms. A candidate missing a required band cannot win. Ties keep the baseline. The complete preset preserves the normal 13 controls including Mix at 35%. Nothing from the input waveform is embedded.

The portable solver is `src/music/rev_fit.zig`, exported as `music.rev_fit` and `inference.rev_fit`. The Symbiosis copy is `src/fx/rev_calibration.zig` with the model import renamed to `rev_room.zig`. The analysis and native render loop are in Symbiosis `src/fx/rev_fit.zig` and `src/fx/basin_fit.zig`.

## Reproduce a measured check

Jon Francombe (2017), [IoSR Listening Room Multichannel BRIR dataset](https://doi.org/10.15126/surreydata.00813511), Institute of Sound Recording, University of Surrey, UK. [Dataset and documentation](https://github.com/IoSR-Surrey/IoSR_ListeningRoom_BRIRs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository contains no captured audio. For this check the first three loudspeaker responses at 0° were independently extracted as float32 stereo WAVs with no gain change. They use the left and right ears of a Cortex MKII head and torso simulator, 48 kHz, 65,536 samples each. Supply 5.70 m width, 7.35 m depth and 2.50 m height.

Use the source file `IoSR_ListeningRoom_BRIRs_MATLAB/angle_0.0.mat` with SHA-256 `d944089e3c872b27dc9dcbf9112978b7fa170c483c3b240a8a3d62a3293c994a`. The optional extraction uses SciPy outside Symbiosis. The fitter itself is native Zig.

```python
from scipy.io import loadmat, wavfile
x = loadmat("angle_0.0.mat")["brir"]
for i in range(3):
    wavfile.write(f"{i}.wav", 48000, x[:, :, i].astype("float32"))
```

Run in the Symbiosis checkout with those temporary WAV files available.

```sh
CL1/Tools/zig build install -p zig-out/cl1-rev2
CL1/Tools/test_calibrate_rev.sh 0.wav 5.7 7.35 2.5
for i in 0 1 2; do
    zig-out/cl1-rev2/Symbiosis.app/Contents/MacOS/Symbiosis fit-rev \
      "$i.wav" "$i.symbiosis-preset" 5.7 7.35 2.5
done
```

These are three in-sample fits in one physical room. A microphone, source position or head rotation from the same room cannot be counted as an independent room. Before claiming generalization, freeze the search settings and evaluate unseen rooms grouped by physical location, reporting per-room decay, echo timing and failed fits. Keep all recordings and metadata outside the DAW.

## Results on the Surrey room

The signed native build produced the following mean absolute RT60 errors in milliseconds. Each row averages seven bands from the CLI report rounded to 0.001 s. Each fit uses its own capture.

| Source index, zero-based | Rev at supplied dimensions | Calibrated Rev | Fitted Great Basin |
|---|---:|---:|---:|
| 0 | 842.0 | 37.6 | 9.1 |
| 1 | 827.4 | 19.4 | 6.9 |
| 2 | 848.0 | 40.7 | 9.3 |
| Mean | 839.1 | 32.6 | 8.4 |

All three captures hit the detector's 2.5 ms exclusion boundary. The estimated arrivals were 9 ms for default Rev, 3 ms for calibrated Rev and 5 ms for fitted Basin. The boundary makes sub-millisecond accuracy impossible to establish here. For source 0, Rev's largest remaining decay error was 115 ms at 250 Hz. Great Basin had the closest overall decay. A useful next experiment is to rerank several material combinations using rendered low-band residuals on separate development rooms, then compare on withheld rooms.
