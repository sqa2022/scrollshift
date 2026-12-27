"""Crop-aligned categorical labels on the T2 coordinate system."""

from functools import lru_cache
from pathlib import Path
import json

import google_crc32c
import numpy as np
from numcodecs import blosc
from warp import Warp


class SparseMask:
    """Read the single level-0 shard format used in the 20260918 release."""

    def __init__(self, path, kind="inklabels"):
        prefix = "mask_" + kind + ".zarr_0_"
        meta = json.loads((path / (prefix + "zarr.json")).read_text())
        self.shape = np.array(meta["shape"])
        codec = meta["codecs"][0]
        cfg = codec["configuration"]
        outer = np.array(meta["chunk_grid"]["configuration"]["chunk_shape"])
        sh = outer // 512
        if not (
            meta["zarr_format"] == 3
            and codec["name"] == "sharding_indexed"
            and meta["data_type"] == "uint8"
            and meta["fill_value"] == 0
            and cfg["chunk_shape"] == [512, 512]
            and cfg["index_location"] == "end"
            and [v["name"] for v in cfg["codecs"]] == ["bytes", "blosc"]
            and [v["name"] for v in cfg["index_codecs"]] == ["bytes", "crc32c"]
            and cfg["index_codecs"][0]["configuration"]["endian"] == "little"
            and (outer == sh * 512).all()
            and (outer >= self.shape).all()
        ):
            raise ValueError(f"Unsupported layout for {path}/{kind}")
        self.blob = (path / (prefix + "c_0_0")).read_bytes()
        self.data_end = len(self.blob) - 4 - int(np.prod(sh)) * 16
        index = self.blob[self.data_end : -4]
        if self.data_end < 0 or google_crc32c.value(index) != int.from_bytes(
            self.blob[-4:], "little"
        ):
            raise ValueError("Invalid shard index checksum")
        self.index = np.frombuffer(index, "<u8").reshape(*sh, 2)
        self.active = np.argwhere(self.index[..., 1] != (1 << 64) - 1)
        self.get = lru_cache(maxsize=12)(self._get)

    def _get(self, y, x):
        if y < 0 or x < 0 or y >= self.index.shape[0] or x >= self.index.shape[1]:
            return None
        start, size = map(int, self.index[y, x])
        if size == (1 << 64) - 1:
            return None
        if start + size > self.data_end:
            raise ValueError("Bad subchunk range")
        return np.frombuffer(
            blosc.decompress(self.blob[start : start + size]), "u1"
        ).reshape(512, 512)

    def gather(self, p):
        y, x = p.T
        if ((p < 0) | (p >= self.shape)).any():
            raise IndexError("coordinate outside label raster")
        width = int(self.index.shape[1])
        tiles = (y // 512) * width + x // 512
        out = np.zeros(len(p), dtype="u1")
        for key in np.unique(tiles):
            block = self.get(*divmod(int(key), width))
            if block is not None:
                where = tiles == key
                out[where] = block[y[where] % 512, x[where] % 512]
        return out


class Labels:
    """Reuse an open reader per segment. A missing validation array stays absent."""

    def __init__(self, path):
        path = Path(path)
        self.warp = Warp.load(path / "field.npz")
        names = json.loads((path / "arrays.json").read_text())
        self.masks = {name: SparseMask(path, name) for name in names}
        if not {"inklabels", "supervision"} <= self.masks.keys():
            raise ValueError("inklabels and supervision required")
        if any(not np.array_equal(a.shape, self.warp.src) for a in self.masks.values()):
            raise ValueError("source shape mismatch")

    def crop(self, y, x, h=128, w=128):
        if min(h, w) <= 0:
            raise ValueError("positive crop size required")
        q = np.indices((h, w)).transpose(1, 2, 0) + [y, x]
        p, valid = self.warp.lookup(q)
        ij = np.floor(p[valid] + 0.5).astype(np.int64)
        result = {"valid": valid}
        for name, mask in self.masks.items():
            a = np.zeros((h, w), dtype="u1")
            a[valid] = mask.gather(ij)
            result[name] = a
        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("row", type=int)
    parser.add_argument("col", type=int)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    data = Labels(opt.segment).crop(opt.row, opt.col, opt.size, opt.size)
    print({k: int(np.count_nonzero(v)) for k, v in data.items()})
    if opt.out:
        np.savez_compressed(opt.out, **data)
