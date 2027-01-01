"""Stage only the standalone inference sources and pinned CL1M in an existing rack."""
import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rack = Path(sys.argv[1]) / 'src/rack'
assert (rack / 'module.zig').is_file()
dest = rack / 'cl1'
dest.mkdir(exist_ok=True)
model = root / 'data/releases/synth-preview-043/synth4.cl1m'
if hashlib.sha256(model.read_bytes()).hexdigest() != '04051276a99f9f387d153da37fdf16c2579f3bd05498a2ab8408e67f2e5191e4':
    sys.exit('Unexpected checkpoint')
files = [root / f'src/music/{name}.zig' for name in 'flagship character poly morph motion duo space'.split()] + [model]
manifest = dest / 'SHA256SUMS'
prior = {line.split()[1]: line.split()[0] for line in manifest.read_text().splitlines()} if manifest.exists() else {}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for src in files:
    p = dest / src.name
    if p.exists() and digest(p) not in (digest(src), prior.get(src.name)):
        sys.exit(f'Local changes in {p}')
for src in files:
    (dest / src.name).write_bytes(src.read_bytes())
manifest.write_text(''.join(f'{digest(src)}  {src.name}\n' for src in files))
