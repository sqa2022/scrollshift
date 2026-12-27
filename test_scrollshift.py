import json
from pathlib import Path
import tempfile
import unittest

import google_crc32c
import numpy as np
from numcodecs import blosc

from geometry import Geometry
from labels import Labels, SparseMask
from warp import Warp, SENTINEL
from measure import motion


def plane():
    r, c = np.indices((11, 13))
    return np.stack([10 + c, 5 + r, 20 + 0.2 * r + 0.3 * c], axis=-1).astype(np.float32)


def write_mask(path, kind, tiles):
    prefix = path / ("mask_" + kind + ".zarr_0_zarr.json")
    cfg = dict(
        chunk_shape=[512, 512],
        index_location="end",
        codecs=[dict(name="bytes"), dict(name="blosc")],
        index_codecs=[
            dict(name="bytes", configuration=dict(endian="little")),
            dict(name="crc32c"),
        ],
    )
    meta = dict(
        zarr_format=3,
        shape=[1024, 1024],
        chunk_grid=dict(configuration=dict(chunk_shape=[1024, 1024])),
        codecs=[dict(name="sharding_indexed", configuration=cfg)],
        data_type="uint8",
        fill_value=0,
    )
    prefix.write_text(json.dumps(meta))
    index = np.full((2, 2, 2), np.iinfo("u8").max, dtype="<u8")
    blob = bytearray()
    for y, x, v in tiles:
        block = blosc.compress(np.full((512, 512), v, "u1").tobytes(), b"zstd", 1)
        index[y, x] = len(blob), len(block)
        blob.extend(block)
    buf = index.tobytes()
    file = path / ("mask_" + kind + ".zarr_0_c_0_0")
    file.write_bytes(blob + buf + google_crc32c.value(buf).to_bytes(4, "little"))
    return file


class GeometryTests(unittest.TestCase):
    def test_non_integer_shift(self):
        old = plane()
        new = old.copy()
        new += [1.5, 0.25, 0.5]
        g = Geometry((old, 1.0), (new, 1.0), [11, 13], [11, 13])
        q = np.array([[1.0, 2.0], [5.7, 8.1]])
        raw, v, _ = g.project(q)
        np.testing.assert_allclose(raw, q + [0.25, 1.5], atol=1e-4)
        self.assertTrue(v.all())
        p, valid = g.compile(batch=13).lookup(q)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(p, raw, atol=0.002)

    def test_holes_edges_and_nan(self):
        a = plane()
        b = a.copy()
        b[3, 4] = -1
        w = Geometry((a, 1.0), (b, 1.0), [11, 13], [11, 13]).compile()
        _, v = w.lookup([[3.25, 4.5], [5, 6], [-1, 3], [10, 12], [4, 13]])
        self.assertEqual(v.tolist(), [False, True, False, True, False])
        with self.assertRaises(ValueError):
            w.lookup([np.nan, 0])

    def test_degenerate_surface(self):
        a = np.ones((4, 6, 3))
        w = Geometry((a, 1.0), (a, 1.0), [4, 6], [4, 6]).compile()
        self.assertTrue(np.all(w.grid == SENTINEL))

    def test_normal_gap(self):
        a = plane()
        b = a.copy()
        b[:, :, 2] += 25
        w = Geometry((a, 1.0), (b, 1.0), [11, 13], [11, 13]).compile()
        self.assertFalse(w.lookup([2, 4])[1])

    def test_pixel_center_resize(self):
        w = Warp(np.zeros((3, 3, 2), dtype="<i2"), 0.5, [8, 10], [4, 4])
        p, v = w.lookup([[1.0, 2.0]])
        np.testing.assert_allclose(p, [[2.5, 5.75]])
        self.assertTrue(v[0])

    def test_array_loader_only_fetches_overlap(self):
        w = Warp(np.zeros((3, 3, 2), dtype="<i2"), 0.5, [4, 4], [4, 4])

        class Array:
            shape = (4, 4)
            dtype = "u1"

            def __getitem__(self, key):
                self.key = key
                return np.arange(16).reshape(self.shape)[key]

        a = Array()
        out = w.crop({"other": a}, 2, -1, 3, 3)
        self.assertEqual(a.key, (slice(2, 4), slice(0, 2)))
        self.assertEqual(out["other"].tolist(), [[0, 8, 9], [0, 12, 13], [0, 0, 0]])
        self.assertEqual(out["valid"].sum(), 4)
        self.assertFalse(w.crop({"other": a}, -10, -10, 3, 3)["valid"].any())
        with self.assertRaises(ValueError):
            w.crop({"bad": np.zeros((1, 4))}, 0, 0)

    def test_image_only_shift(self):
        f = np.random.default_rng(5).normal(size=(1, 160, 160))
        lag, s, _ = motion(f[:, 10:138, 19:147], f[:, 18:146, 8:136])
        self.assertGreater(s, 0.98)
        np.testing.assert_allclose(lag, [8, -11], atol=0.05)


class ReaderTests(unittest.TestCase):
    def test_joint_crop_at_tile_seam(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            Warp(
                np.zeros((3, 3, 2), dtype="<i2"), 1 / 512, [1024, 1024], [1024, 1024]
            ).save(p / "field.npz")
            names = ["inklabels", "supervision", "validation"]
            (p / "arrays.json").write_text(json.dumps(names))
            write_mask(p, names[0], [(0, 0, 255), (1, 1, 64)])
            write_mask(p, names[1], [(0, 1, 255)])
            write_mask(p, names[2], [(1, 0, 255)])
            read = Labels(p)
            out = read.crop(511, 511, 2, 2)
            self.assertEqual(out["inklabels"].tolist(), [[255, 0], [0, 64]])
            self.assertEqual(out["supervision"].tolist(), [[0, 255], [0, 0]])
            self.assertEqual(out["validation"].tolist(), [[0, 0], [255, 0]])
            self.assertTrue(out["valid"].all())
            padded = read.crop(-1, 0, 2, 1)
            self.assertEqual(padded["valid"].tolist(), [[False], [True]])
            self.assertEqual(padded["inklabels"].tolist(), [[0], [255]])
            (p / "arrays.json").write_text(json.dumps(names[:2]))
            self.assertNotIn("validation", Labels(p).crop(511, 511, 2, 2))

    def test_index_crc(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            file = write_mask(p, "inklabels", [])
            b = bytearray(file.read_bytes())
            b[-5] ^= 1
            file.write_bytes(b)
            with self.assertRaisesRegex(ValueError, "checksum"):
                SparseMask(p)


if __name__ == "__main__":
    unittest.main()
