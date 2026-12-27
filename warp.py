"""Compact backward fields on native T2 knots. Pixel coordinates are (row, column)."""

import numpy as np

SENTINEL = -32768
UNIT = 256


class Warp:
    def __init__(self, grid, scale, src, dst):
        self.grid = grid
        self.scale = float(scale)
        self.src = np.asarray(src, dtype=np.int64)
        self.dst = np.asarray(dst, dtype=np.int64)

    def save(self, path):
        np.savez_compressed(
            path, shift_v1=self.grid, scale=self.scale, src=self.src, dst=self.dst
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["shift_v1"], f["scale"].item(), f["src"], f["dst"])

    def lookup(self, pixels):
        """Return source yx and a mandatory validity bit. Invalid coordinates contain zeros."""
        p = np.asarray(pixels, float)
        if p.ndim == 0 or p.shape[-1] != 2 or not np.isfinite(p).all():
            raise ValueError("expected finite (...,2) coordinates")
        q = p.reshape(-1, 2)
        g = q * self.scale
        limit = np.array(self.grid.shape[:2]) - 1
        valid = ((g >= 0) & (g <= limit) & (q < self.dst)).all(1)
        i = np.clip(g, 0, limit - 1).astype(np.intp)
        y, x = i.T
        fy, fx = (g - i).T
        o = (q + 0.5) * self.src / self.dst - 0.5
        for dy, wy in [(0, 1 - fy), (1, fy)]:
            for dx, wx in [(0, 1 - fx), (1, fx)]:
                v = self.grid[y + dy, x + dx]
                valid &= v[:, 0] != SENTINEL
                o += v * (wy * wx / UNIT)[:, None]
        valid &= ((o >= 0) & (o <= self.src - 1)).all(1)
        o[~valid] = 0
        return o.reshape(p.shape), valid.reshape(p.shape[:-1])

    def crop(self, arrays, y, x, h=128, w=128):
        """Sample a dict of 2D Zarr / NumPy arrays with one basic slice per source."""
        if "valid" in arrays or h < 1 or w < 1:
            raise ValueError("reserved key or bad size")
        q = np.indices((h, w)).transpose(1, 2, 0) + [y, x]
        p, valid = self.lookup(q)
        ij = np.floor(p[valid] + 0.5).astype(np.int64)
        out = {"valid": valid}
        if len(ij):
            top, left = ij.min(axis=0)
            bottom, right = ij.max(axis=0) + 1
            iy, ix = (ij - [top, left]).T
        for key, src in arrays.items():
            if not np.array_equal(src.shape, self.src):
                raise ValueError(f"{key} has wrong shape")
            dest = np.zeros((h, w), dtype=src.dtype)
            if len(ij):
                dest[valid] = np.asarray(src[top:bottom, left:right])[iy, ix]
            out[key] = dest
        return out
