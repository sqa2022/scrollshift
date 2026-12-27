# Scrollshift

Read ink labels at the position of a crop in a Vesuvius Challenge **T2** render. Give the reader a segment, a row and a column. It returns the ink, supervision and optional validation masks on the same pixel grid as that T2 crop.

The [September 2026 labels](segments.json) for 16 segments refer to earlier renders. Across 170 paired CT windows, resizing the masks to the new canvas left a median displacement of **28.55 pixels** against image registration. Scrollshift reduced it to **0.23 pixels**. The [experiment](EVALUATION.md) measures alignment, with the CT images serving as a reference independent of the mapping code.

![Median displacement by papyrus, measured against CT image registration](comparison.svg)

## A small example

From the root of this checkout, use Python 3.10 in a virtual environment. The example downloads public meshes and masks. Reading labels requires no CT data.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python prepare.py cache PHerc0139_20260108000000
python labels.py cache/PHerc0139_20260108000000 5248 4352 --out sample.npz
```

This 128 × 128 crop contains 16,384 valid pixels, 14,992 nonzero ink pixels and 16,384 nonzero supervision pixels. This particular segment has no validation array.

```python
from labels import Labels

reader = Labels("cache/PHerc0139_20260108000000")
batch = reader.crop(5248, 4352, h=128, w=128)
ink = batch["inklabels"]
usable = batch["valid"] & (batch["supervision"] > 0)
```

Coordinates are zero-based, level 0, in **row, column** order. To pair these labels with a T2 Zarr array, read `volume[:, 5248:5376, 4352:4480]`. Preserve the `valid` flag throughout augmentation. A zero outside valid support has no label meaning. Use the original validation mask where supplied and apply your own split policy before training. The reader neither chooses a split nor infers one from the absence of a mask.

## Working with existing datasets

For any 2D NumPy or Zarr mask on exactly the source grid, use the same field with one rectangular read per array. This path only needs NumPy. The integer sampler preserves the mask dtype and class values.

```python
from warp import Warp

field = Warp.load("cache/PHerc0139_20260108000000/field.npz")
# my_mask is an open level-0 array on the old render.
patch = field.crop({"region": my_mask}, 5248, 4352)
source_yx, valid = field.lookup([[5248, 4352], [5375, 4479]])
```

For the published labels, `Labels` uses the original level-0 Zarr v3 shards. It checks the sharding index CRC32C and decodes just the touched 512 × 512 chunks, caching up to twelve per mask. The adapter expects the single-shard, zero-fill, uint8 Blosc layout pinned in [segments.json](segments.json). A missing shard is an error. A missing inner chunk means the published fill value.

Run `python prepare.py cache all` to compile every field. The 16 T2 canvases cover 17.52 billion pixels. On the test machine the compressed fields totaled **12,574,810 bytes**. For a portable label reader, keep each segment's `field.npz`, `arrays.json` and `mask_*` files together. Those files are enough to read the labels after the old meshes and renders are no longer accessible. Preserve the source files separately if you need to rebuild the fields.

## Geometry

1. At each vertex of the T2 surface, seed an old pixel coordinate by scaling the canvas with pixel centers aligned.
2. Use the two tifxyz surfaces in their common CT frame. Solve for the old row and column whose bilinearly interpolated 3D position is closest to the T2 vertex. Five Gauss–Newton updates use the local surface tangents.
3. Store the correction to the seed in signed 16-bit units of 1/256 pixel on the T2 knot grid. Reject missing vertices, ill-conditioned tangents, final distances above 12 voxels and corrections reaching 100 pixels on either axis.
4. At read time, interpolate the corrections, then round the resulting coordinates once for all categorical arrays. Require four valid corners and in-bounds source and target positions. This conservative rule masks some edge pixels.

This local search assumes near-corresponding surfaces and the paired acquisition in the manifest. Reordered sheets, flips and unrelated meshes need a different registration. The thresholds are specific to these data. No CT intensities or ink values are used to fit the field.

## Related work and data

The mismatch was reported in [villa #3159](https://github.com/ScrollPrize/villa/issues/3159), which also describes pixel maps. The community has full-raster transfer tools, including `tifxyz_label_transfer` in [villa](https://github.com/ScrollPrize/villa), and [InkRelay](https://github.com/Artriai/InkRelay) speeds up sparse transfers. This implementation offers a reusable crop reader with a compact inverse field and joint sampling of all mask channels. See [evaluation and limitations](EVALUATION.md) for the baselines tested here.

Data source: Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. See the [dataset citation and terms](https://scrollprize.org/data#how-to-cite) and [public catalogue](https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.json). Source data are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless otherwise indicated by the provider. Downloaded scans, masks and derived fields are excluded from this repository.

[MIT license for the code](LICENSE)
