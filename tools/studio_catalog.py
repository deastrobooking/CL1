#!/usr/bin/env python3
"""Build a local review queue from metadata. Never reads or downloads audio."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

REV = "46ee7c70056c7517f6844e4e051bf76e590926db"
INDEXES = {
    "songs": "7297fce53875713c8cd79444f1d8e055803cd118f1bec3494f41d2c127f1dcd1",
    "stems": "ce0a5fe37d433a0b6621bfd715ca90e3d4350ff323123c258a1e7a56c94c03da",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def indexes(folder, fetch):
    for name, expected in INDEXES.items():
        path = folder / (name + ".csv.gz")
        if not path.exists() and fetch:
            url = f"https://raw.githubusercontent.com/pnlong/SPDMX/{REV}/indexes/{path.name}"
            with urlopen(url, timeout=60) as response:
                data = response.read(24 << 20)
            if digest(data) != expected:
                raise ValueError(f"unexpected index content for {name}")
            save(path, data)
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"index mismatch: {path}")


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def spdmx(folder, seed, limit):
    songs = multi = stems = 0
    seconds = multi_seconds = 0.0
    candidates = {}
    for row in rows(folder / "songs.csv.gz"):
        songs += 1
        duration = float(row["song_length"])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("invalid duration")
        seconds += duration
        if row["subset:multitrack"] == "True":
            multi += 1
            multi_seconds += duration
        if row["subset:bdgp"] != "True":
            continue
        key = row["song_id"]
        if key in candidates:
            raise ValueError(f"duplicate song: {key}")
        candidates[key] = dict(song_id=key, chunk=int(row["chunk"]), seconds=duration,
                               expected=int(row["n_stems_on_disk"]), drums=[], rest=[])
    for row in rows(folder / "stems.csv.gz"):
        stems += 1
        song = candidates.get(row["song_id"])
        if song is None:
            continue
        if row["is_drum"] not in ("True", "False") or int(row["chunk"]) != song["chunk"]:
            raise ValueError("inconsistent stem metadata")
        song["drums" if row["is_drum"] == "True" else "rest"].append(int(row["track"]))
    eligible = []
    for song in candidates.values():
        song["drums"].sort()
        song["rest"].sort()
        tracks = song["drums"] + song["rest"]
        if sorted(tracks) != list(range(song.pop("expected"))):
            raise ValueError(f"incomplete or duplicate tracks: {song['song_id']}")
        if song["drums"] and song["rest"] and song["seconds"] >= 2:
            eligible.append(song)
    eligible.sort(key=lambda s: digest(f"{seed}:{s['song_id']}".encode()))
    return dict(source="https://pnlong.github.io/SPDMX/", revision=REV, sha256=INDEXES,
                creators="Phillip Long, Eduardo Escoto, Julian McAuley, Zachary Novack",
                summary=dict(songs=songs, stems=stems, multitrack=multi,
                             song_hours=round(seconds / 3600, 2),
                             multitrack_hours=round(multi_seconds / 3600, 2),
                             bdgp=len(candidates), eligible=len(eligible)),
                candidates=eligible[:limit])


def nsynth(path, seed, limit):
    # Only the explicitly supplied validation metadata is read.
    data = path.read_bytes()
    instruments = {}
    notes = json.loads(data)
    for key, item in notes.items():
        pitch = int(item["pitch"])
        if not 24 <= pitch <= 96:
            continue
        instrument = int(item["instrument"])
        group = instruments.setdefault(instrument, dict(
            instrument=instrument, family=item["instrument_family_str"],
            source=item["instrument_source_str"], notes=[]))
        group["notes"].append(dict(id=key, pitch=pitch, velocity=int(item["velocity"])))
    order = sorted(instruments.values(), key=lambda g: digest(f"{seed}:{g['instrument']}".encode()))
    for group in order:
        group["notes"].sort(key=lambda n: (n["pitch"], n["velocity"], n["id"]))
    return dict(source="https://magenta.withgoogle.com/datasets/nsynth", creators="Google Magenta",
                sha256=digest(data), supplied_partition="validation",
                summary=dict(notes_in_file=len(notes), in_range_instruments=len(order)),
                candidates=order[:limit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/studio/spdmx"))
    parser.add_argument("--seed", type=int, default=28017)
    parser.add_argument("--limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch-indexes", action="store_true", help="fetch pinned SPDMX CSV metadata")
    mode.add_argument("--nsynth-valid", type=Path, help="local NSynth validation examples.json")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.nsynth_valid:
        result = nsynth(args.nsynth_valid, args.seed, args.limit or 32)
        name = "nsynth"
    else:
        indexes(args.folder, args.fetch_indexes)
        result = spdmx(args.folder, args.seed, args.limit or 64)
        name = "spdmx"
    result.update(schema=1, status="metadata_only", training_approved=False,
                  seed=args.seed, publisher_license="CC BY 4.0")
    path = args.folder / (name + "-review.json")
    save(path, (json.dumps(result, sort_keys=True, indent=2) + "\n").encode())
    print(path, result["summary"], "queued", len(result["candidates"]))


if __name__ == "__main__":
    main()
