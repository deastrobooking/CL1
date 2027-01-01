#!/bin/sh
# Developer-only local preview. Never copy the rest of a training directory.
set -eu
cd "$(dirname "$0")/.."
src=data/music
root=data/releases
name=music-preview-01
dst=$root/$name
mkdir -p "$root"
if [ -e "$dst" ] || [ -L "$dst" ]; then
    echo "Already staged at $dst. Use check-music to recheck it." >&2
    exit 1
fi
work=$(mktemp -d "$root/.stage.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp "tools/$name.sha256" "$work/SHA256SUMS"
for file in pitch.cl1m voice.cl1m drums.cl1m; do
    cp "$src/$file" "$work/$file"
done
(cd "$work" && shasum -a 256 -c SHA256SUMS)
tools/zig build check-music -Doptimize=ReleaseSafe -- "$work"
mv "$work" "$dst"
echo "Local preview staged at $dst"
