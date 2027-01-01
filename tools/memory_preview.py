"""Build the R2 editor from CL1 source. Optional read-only comparison with Symbiosis."""
import argparse
import base64
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
example = root / "examples/memory"
src = root / "src/music/repeat"


def dry_signal():
    """Same 48 kHz diagnostic sources as the R2 CLAP probe, no input files."""
    out = bytearray(4 * 48000 * 4)
    seed = 82
    for i in range(48000 * 4):
        seed = (seed * 1664525 + 1013904223) & 0xffffffff
        noise = (seed >> 8) / 8388608 - 1
        segment, sample = divmod(i, 24000)
        t = sample / 48000
        low = .28 * math.exp(-9*t) * math.sin(math.tau*80*t) if segment % 4 == 0 else 0
        mid = .22 * math.exp(-25*(t-.047)) * math.sin(math.tau*680*t) if segment % 3 != 1 and t > .047 else 0
        high = .33 * math.exp(-60*(t-.078)) * noise if t > .078 else 0
        left = low + mid + .65*high
        right = low + .65*mid + high
        struct.pack_into("<hh", out, i*4, int(left*32767), int(right*32767))
    return out


def check_host(host, bank):
    for name in ("cl1_repeat.zig", "cl1_memory.zig"):
        if (src / name).read_bytes() != (host / "src/fx" / name).read_bytes():
            raise SystemExit(f"Engine differs from Symbiosis: {name}")
    other = host / "CL1/Memory"
    for name in ("preview.html", "preview.zig"):
        if (example / name).read_bytes() != (other / name).read_bytes():
            raise SystemExit(f"Preview differs from Symbiosis: {name}")
    presets = {}
    for file in (other / "Presets").glob("*.symbiosis-preset"):
        device = json.loads(file.read_text())["device"]
        if device["kind"] != "cl1_memory":
            raise SystemExit(f"Unexpected preset kind: {file}")
        presets[file.stem] = [p["value"] for p in device["settings"]]
    if presets != bank:
        raise SystemExit("R2 factory presets differ from Symbiosis")
    print("Symbiosis engines, editor sources and factory settings match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-host", type=Path, help="Optional Symbiosis checkout")
    parser.add_argument("--output", type=Path, default=root / "zig-out/R2.html")
    args = parser.parse_args()
    bank = json.loads((example / "presets.json").read_text())
    if args.check_host:
        check_host(args.check_host, bank)
    with tempfile.TemporaryDirectory() as tmp:
        wasm = Path(tmp) / "memory.wasm"
        subprocess.run([root / "tools/zig", "build-exe", "-target", "wasm32-freestanding",
                        "-O", "ReleaseSmall", "-fno-entry", "-rdynamic", "--dep", "memory",
                        "-Mroot=examples/memory/preview.zig", "-Mmemory=src/music/repeat/cl1_memory.zig",
                        f"-femit-bin={wasm}"], cwd=root, check=True)
        page = (example / "preview.html").read_text().replace("@@BANK@@", json.dumps(bank))
        for tag, data in [("@@DSP@@", wasm.read_bytes()), ("@@DRY@@", dry_signal())]:
            page = page.replace(tag, base64.b64encode(data).decode())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page)
    print(args.output)


if __name__ == "__main__":
    main()
