"""Benchmark coordinates and sampled ink masks against CT-only translations."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from labels import Labels
from measure import pairs


def dist(v):
    return float(np.linalg.norm(v))


def comparison(path):
    reader = Labels(path)
    warp = reader.warp
    windows = json.loads((path / "windows.json").read_text())
    motion = json.loads((path / "motion.json").read_text())
    if len(windows) != len(motion):
        raise ValueError("Mismatched samples")
    for i, ((_, r, c, y, x), row) in enumerate(zip(windows, motion)):
        if i != row["i"] or row["origin"] != [128 * y, 128 * x]:
            raise ValueError("CT location mismatch")
        crop = reader.crop(y * 128, x * 128)
        data = dict(
            segment=path.name,
            index=i,
            subset="dense" if i < 6 else "boundary",
            y_t2=y * 128,
            x_t2=x * 128,
            y_old=r * 128,
            x_old=c * 128,
            valid=int(crop["valid"].sum()),
            supervised=int((crop["supervision"] > 0).sum()),
            validation=int((crop["validation"] > 0).sum())
            if "validation" in crop
            else "",
        )
        for method in ["fixed", "search"]:
            ref = row[method]
            center = np.array(ref["center"])
            truth = center + ref["delta"]
            estimate, ok = warp.lookup(center)
            data.update(
                {
                    method + "_zncc": ref["score"],
                    method + "_z": ref["depth"],
                    method + "_dy": ref["delta"][0],
                    method + "_dx": ref["delta"][1],
                    method + "_overlap": ref["overlap"],
                    method + "_copy": dist(truth - center),
                    method + "_resize": dist(
                        truth - ((center + 0.5) * warp.src / warp.dst - 0.5)
                    ),
                    method + "_map": dist(truth - estimate) if ok else None,
                }
            )
        # Limit pixel-level evaluation to the actual CT overlap and annotated source.
        q = np.indices((128, 128)).transpose(1, 2, 0) + row["origin"]
        old = np.floor(q + row["search"]["delta"] + 0.5).astype(np.int64)
        rel = old - [r * 128, c * 128]
        overlap = crop["valid"] & ((rel >= 0) & (rel < 128)).all(2)
        mask = reader.masks["inklabels"]
        ref_ij = old[overlap]
        supervised = reader.masks["supervision"].gather(ref_ij) > 0
        ref_labels = mask.gather(ref_ij)[supervised]
        resized = np.floor((q[overlap] + 0.5) * warp.src / warp.dst).astype(np.int64)
        resize_labels = mask.gather(resized)[supervised]
        pred = crop["inklabels"][overlap][supervised]
        data.update(
            pixels=len(pred),
            ink=int((ref_labels > 0).sum()),
            resize_wrong=int((ref_labels != resize_labels).sum()),
            map_wrong=int((ref_labels != pred).sum()),
        )
        yield data


def report(rows):
    for label, sub in [("all", rows)] + [
        (name, [r for r in rows if r["subset"] == name])
        for name in ["dense", "boundary"]
    ]:
        if not sub:
            continue
        print(
            label, len(sub), "windows", len(set(r["segment"] for r in sub)), "segments"
        )
        for method in ["fixed", "search"]:
            stats = np.array(
                [
                    [r[method + "_" + m] for m in ("copy", "resize", "map")]
                    for r in sub
                    if r[method + "_map"] is not None
                ]
            )
            if len(stats):
                print(method, len(stats), "p50 / p95 / max (copy, resize, mapped)")
                print(np.percentile(stats, [50, 95, 100], axis=0).round(4))
        n = sum(d["pixels"] for d in sub)
        print(
            "supervised overlap",
            n,
            "mismatches resize / map",
            *[sum(d[k] for d in sub) for k in ["resize_wrong", "map_wrong"]],
        )
        print("valid", sum(d["valid"] for d in sub), "of", 16384 * len(sub))
        print("min ZNCC", min(d["search_zncc"] for d in sub))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--reuse-motion", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results.csv"))
    opt = p.parse_args()
    rows = []
    for folder in sorted(opt.cache.glob("PHerc*")):
        if not (folder / "windows.json").exists():
            continue
        if not opt.reuse_motion:
            (folder / "motion.json").write_text(
                json.dumps(list(pairs(folder)), indent=2)
            )
        rows.extend(comparison(folder))
    if not rows:
        raise SystemExit("No CT windows. Run prepare.py with --ct first.")
    with opt.out.open("w", newline="", encoding="utf8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )
    report(rows)
