"""Build an offline audition page using the native S4 source and a local CL1M."""
import base64
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

root = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1]).read_bytes()
dest = Path(sys.argv[2])
if (len(data) != 56788 or struct.unpack_from("<4sIII", data) != (b"CL1M", 0x53594E04, 0, 14192)
        or zlib.crc32(data[:-4]) != int.from_bytes(data[-4:], "little")
        or not all(abs(x) <= 64 for x, in struct.iter_unpack("<f", data[16:-4]))):
    raise ValueError("Invalid S4 checkpoint")
with tempfile.TemporaryDirectory() as tmp:
    wasm = Path(tmp) / "s4.wasm"
    subprocess.run([root / "tools/zig", "build-exe", "src/morph_web.zig", "-target",
                    "wasm32-freestanding", "-O", "ReleaseSmall", "-fno-entry", "-rdynamic",
                    f"-femit-bin={wasm}"], cwd=root, check=True)
    page = (root / "examples/morph.html").read_text()
    for tag, payload in (("WASM", wasm.read_bytes()), ("MODEL", data[16:-4])):
        page = page.replace("@@" + tag + "@@", base64.b64encode(payload).decode())
    dest.write_text(page)
