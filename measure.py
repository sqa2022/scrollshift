"""Estimate displacements only from the two CT crops, with no mesh input."""

import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


def motion(a, b):
    def prep(s):
        gray = s.astype("f8").mean(0)
        return gray - gaussian_filter(gray, 3)

    x, y = prep(a), prep(b)

    def corr(a, b):
        return fftconvolve(a, b[::-1, ::-1], "full")

    m = np.ones_like(x)
    n = corr(m, m)
    sum_x, sum_y = corr(x, m), corr(m, y)
    xy = corr(x, y) - sum_x * sum_y / n
    xx = corr(x * x, m) - sum_x * sum_x / n
    yy = corr(m, y * y) - sum_y * sum_y / n
    z = xy / np.sqrt(np.maximum(xx * yy, 1e-12))
    z[n < 0.21 * x.size] = -np.inf
    if z.max() <= 0:
        return np.zeros(2), 0.0, 1.0
    i, j = np.unravel_index(np.argmax(z), z.shape)

    def offset(a, b, c):
        return (
            0.5 * (a - c) / (a - 2 * b + c)
            if np.isfinite(a + c) and 2 * b > a + c
            else 0.0
        )

    lag = (
        np.array([i + offset(*z[i - 1 : i + 2, j]), j + offset(*z[i, j - 1 : j + 2])])
        + 1
        - x.shape
    )
    return lag, z[i, j], n[i, j] / x.size


def pairs(path):
    for i, (_, r, c, y, x) in enumerate(
        json.loads((path / "windows.json").read_text())
    ):
        a, b = [
            np.fromfile(path / f"ct_{i:02d}_{k}.bin", "u1").reshape(-1, 128, 128)
            for k in ["depth", "t2"]
        ]
        if len(a) != 27 or len(b) != 7:
            raise ValueError("missing CT slices")

        def probe(k):
            lag, score, overlap = motion(a[10 + k : 17 + k], b)
            return score, lag, overlap, k

        fixed = probe(0)
        # The same depth search is used for both samples. Neither input depends on mesh fitting.
        best = max(
            [fixed] + [probe(k) for k in range(-10, 11, 2) if k], key=lambda z: z[0]
        )
        origin = np.array([y, x]) * 128
        estimate = []
        for score, lag, overlap, k in [fixed, best]:
            truth = np.array([r - y, c - x]) * 128 + lag
            center = origin + 63.5 - lag / 2
            estimate.append(
                dict(
                    center=center.tolist(),
                    delta=truth.tolist(),
                    score=float(score),
                    overlap=float(overlap),
                    depth=k,
                )
            )
        yield dict(i=i, origin=origin.tolist(), fixed=estimate[0], search=estimate[1])


if __name__ == "__main__":
    from pathlib import Path
    import sys

    for folder in sys.argv[1:]:
        path = Path(folder)
        pairs_out = list(pairs(path))
        (path / "motion.json").write_text(json.dumps(pairs_out, indent=2))
        print(
            path.name,
            len(pairs_out),
            min(round(r["search"]["score"], 3) for r in pairs_out),
            flush=True,
        )
