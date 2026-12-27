"""Map T2 pixel centers to source pixels through two tifxyz surfaces."""

from pathlib import Path
import json
import numpy as np
import tifffile


def surface(path, name):
    meta = json.loads((path / f"{name}_meta.json").read_text())
    if (
        meta["format"] != "tifxyz"
        or meta["scale"][0] != meta["scale"][1]
        or not (meta["scale"][0] > 0)
    ):
        raise ValueError("Requires equal positive tifxyz scales on both axes")
    xyz = np.stack([tifffile.imread(path / f"{name}_{a}.tif") for a in "xyz"], axis=-1)
    return xyz, float(meta["scale"][0])


def sample(a, p):
    """Bilinear location and partial derivatives on a grid at [row,column]."""
    lim = np.array(a.shape[:2]) - 1
    q = np.clip(p, 0, lim)
    i = np.minimum(q.astype(np.intp), lim - 1)
    y, x = i.T
    fy, fx = (q - i).T[..., None]
    v00, v01, v10, v11 = a[y, x], a[y, x + 1], a[y + 1, x], a[y + 1, x + 1]
    valid = ((p >= 0) & (p <= lim)).all(1)
    for v in [v00, v01, v10, v11]:
        valid &= (v >= 0).all(1) & np.isfinite(v).all(1)
    by, bx = v10 - v00, v01 - v00
    cross = v11 - v10 - bx
    return (
        v00 + by * fy + (bx + fy * cross) * fx,
        by + fx * cross,
        bx + fy * cross,
        valid,
    )


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


class Geometry:
    def __init__(self, old, new, source_shape, target_shape):
        self.old, self.so = old
        self.new, self.sn = new
        self.src = np.asarray(source_shape)
        self.dst = np.asarray(target_shape)

    @classmethod
    def read(cls, path):
        path = Path(path)
        dims = [
            json.loads((path / (k + "_array.json")).read_text())["shape"][1:]
            for k in ("raw", "t2")
        ]
        return cls(surface(path, "old"), surface(path, "new"), *dims)

    def project(self, pixels):
        """Return source coordinates, mapping validity and 3-D residual in voxels."""
        q = np.asarray(pixels, float).reshape(-1, 2)
        seed = (q + 0.5) * self.src / self.dst - 0.5
        t, _, _, valid = sample(self.new, q * self.sn)
        return self._solve(t, seed, valid)

    def _solve(self, t, seed, valid):
        p = seed * self.so
        t = np.where(valid[:, None], t, 0)
        for _ in range(5):
            a, gy, gx, ok = sample(self.old, p)
            yy, yx, xx = dot(gy, gy), dot(gy, gx), dot(gx, gx)
            dy, dx = dot(t - a, gy), dot(t - a, gx)
            det = yy * xx - yx * yx
            ok &= (det > 1.0e-8) & (det > 0.01 * xx * yy)
            valid &= ok
            step = np.column_stack([xx * dy - yx * dx, yy * dx - yx * dy])
            step[~valid] = 0
            p += np.clip(step / np.where(valid, det, 1)[:, None], -3, 3)
        a, _, _, ok = sample(self.old, p)
        residual = np.linalg.norm(t - a, axis=1)
        src = p / self.so
        valid &= ok & (residual <= 12.0) & (np.max(np.abs(src - seed), axis=1) < 100)
        return src, valid, residual

    def compile(self, batch=65536):
        """Encode backward offsets at the destination mesh vertices."""
        from warp import Warp, SENTINEL, UNIT

        h, w = self.new.shape[:2]
        grid = np.full((h * w, 2), SENTINEL, dtype="<i2")
        for start in range(0, h * w, batch):
            idx = np.arange(start, min(start + batch, h * w))
            q = np.column_stack([idx // w, idx % w]) / self.sn
            seed = (q + 0.5) * self.src / self.dst - 0.5
            t = self.new.reshape(-1, 3)[idx]
            ok = np.isfinite(t).all(1) & (t >= 0).all(1)
            src, ok, _ = self._solve(t, seed, ok)
            grid[idx[ok]] = np.rint((src[ok] - seed[ok]) * UNIT).astype("<i2")
        return Warp(grid.reshape(h, w, 2), self.sn, self.src, self.dst)


if __name__ == "__main__":
    import sys
    import time

    for name in sys.argv[1:]:
        path = Path(name)
        start = time.perf_counter()
        warp = Geometry.read(path).compile()
        warp.save(path / "field.npz")
        print(
            path.name,
            warp.grid.shape,
            (path / "field.npz").stat().st_size,
            round(time.perf_counter() - start, 2),
            flush=True,
        )
