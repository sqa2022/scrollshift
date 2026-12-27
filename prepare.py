"""Prepare exact 20260918 T2 inputs from the public Vesuvius Challenge bucket."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
from numcodecs import blosc
from labels import SparseMask
from geometry import Geometry

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "segments.json").read_text())
HASHES = json.loads((HERE / "checksums.json").read_text())


def choose(path):
    a = SparseMask(path)
    z = np.array(json.loads((path / "t2_array.json").read_text())["shape"][1:])
    candidates = []
    for y, x in a.active:
        tile = a.get(y, x)
        parts = (tile.reshape(4, 128, 4, 128) > 0).sum(axis=(1, 3))
        for i, j in np.argwhere(parts > 100):
            src = np.array([y * 4 + i, x * 4 + j])
            dest = (src + 0.5) * z / a.shape
            if np.max(np.abs(dest - np.floor(dest) - 0.5)) > 0.36:
                continue
            if np.any((src + 1) * 128 > a.shape) or np.any(
                (np.floor(dest) + 1) * 128 > z
            ):
                continue
            candidates.append(
                (int(parts[i, j]), int(src[0]), int(src[1]), int(dest[0]), int(dest[1]))
            )
    selected = []
    for entry in sorted(candidates, reverse=True):
        if all(abs(entry[1] - e[1]) + abs(entry[2] - e[2]) >= 5 for e in selected):
            selected.append(entry)
            if len(selected) == 6:
                break
    # Second sample: varied boundaries, held apart from the first set.
    candidates.sort(key=lambda t: (abs(t[0] - 8192), t))
    limit = len(selected) + 6
    for entry in candidates:
        if all(abs(entry[1] - e[1]) + abs(entry[2] - e[2]) >= 5 for e in selected):
            selected.append(entry)
            if len(selected) == limit:
                break
    return selected


def sources(record):
    for side in ("old", "new"):
        for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
            yield side + "_" + name, record[side] + name
    for side in ("raw", "t2"):
        yield side + "_array.json", record[side] + "0/.zarray"
    for kind in record["arrays"]:
        for suffix in ("zarr.json", "c/0/0"):
            key = kind + ".zarr/0/" + suffix
            yield "mask_" + key.replace("/", "_"), record["labels"] + key


def download(path, filename, key, cut=None, compressed=False):
    dest = path / filename
    expected = HASHES[path.name][filename]
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Unexpected local file at {dest}. Check it before re-downloading."
            )
        return
    if not key.startswith("PHerc") or ".." in key:
        raise ValueError("Bad key")
    headers = {}
    if cut and not compressed:
        headers["Range"] = f"bytes={cut[0]}-{cut[1] - 1}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(BASE + key, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as r:
                raw = r.read(80000001)
                if len(raw) > 80000000:
                    raise ValueError("Unexpected object size")
                if compressed:
                    raw = blosc.decompress(raw)
                if cut and r.status == 200:
                    raw = raw[slice(*cut)]
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError(f"Data changed at {key} or incomplete response")
            dest.write_bytes(raw)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def prepare(root, name, ct=False):
    record = MANIFEST[name]
    path = root / name
    path.mkdir(exist_ok=True, parents=True)
    (path / "arrays.json").write_text(json.dumps(record["arrays"]))
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [
            pool.submit(download, path, file, key) for file, key in sources(record)
        ]
        for task in tasks:
            task.result()
        Geometry.read(path).compile().save(path / "field.npz")
        if not ct:
            return
        entries = choose(path)
        (path / "windows.json").write_text(json.dumps(entries))
        tasks = []
        for i, (_, r, c, y, x) in enumerate(entries):
            for side, u, v in [("raw", r, c), ("t2", y, x)]:
                m = json.loads((path / (side + "_array.json")).read_text())
                depth = m["shape"][0]
                if (
                    m["chunks"] != [depth, 128, 128]
                    or m["dtype"] != "|u1"
                    or m["order"] != "C"
                ):
                    raise ValueError("Unsupported volume geometry")
                key = m["dimension_separator"].join(["0", str(u), str(v)])
                radius = 13 if side == "raw" else 3
                filename = "ct_%02d_%s.bin" % (i, "depth" if side == "raw" else "t2")
                start = (depth // 2 - radius) * 16384
                cut = start, start + (2 * radius + 1) * 16384
                tasks.append(
                    pool.submit(
                        download,
                        path,
                        filename,
                        record[side] + "0/" + key,
                        cut,
                        m["compressor"] is not None,
                    )
                )
        for task in tasks:
            task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("segment", choices=["all"] + list(MANIFEST))
    parser.add_argument("--ct", action="store_true", help="include evaluation crops")
    args = parser.parse_args()
    for name in MANIFEST if args.segment == "all" else [args.segment]:
        prepare(args.cache, name, args.ct)
        print("prepared", name, flush=True)
