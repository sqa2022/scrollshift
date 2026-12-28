# Scrollshift

Read ink labels at the position of a crop in a Vesuvius Challenge **T2** render. Give the reader a segment, a row and a column. It returns the ink, supervision and optional validation masks on the same pixel grid as that T2 crop.

The [September 2026 labels](segments.json) for 16 segments refer to earlier renders. Across 170 paired CT windows, resizing the masks to the new canvas left a median displacement of **28.55 pixels** against image registration. Scrollshift reduced it to **0.23 pixels**. On 1,647,974 supervised pixels, [disagreement with CT-aligned ink labels](EVALUATION.md#label-disagreement) fell from 9.54% to 0.13%.

![Median displacement by papyrus, measured against CT image registration](comparison.svg)

## A small example

Use Python 3.10. The example downloads the paired meshes and masks.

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

Coordinates are zero-based level-0 pixels in **row, column** order. Pair this example with `volume[:, 5248:5376, 4352:4480]`. Keep `valid` during augmentation so that missing labels remain distinguishable from blank paper. Apply your training split and any supplied validation mask.

## Working with existing datasets

For any 2D NumPy or Zarr mask on exactly the source grid, use the same field with one rectangular read per array. This path only needs NumPy. The integer sampler preserves the mask dtype and class values.

```python
from warp import Warp

field = Warp.load("cache/PHerc0139_20260108000000/field.npz")
# my_mask is an open level-0 array on the old render.
patch = field.crop({"region": my_mask}, 5248, 4352)
source_yx, valid = field.lookup([[5248, 4352], [5375, 4479]])
```

Run `python prepare.py cache all` to build fields for all 16 segments. The compressed fields occupy about 12 MiB for 17.52 billion target pixels. Keep each segment’s `field.npz`, `arrays.json` and `mask_*` files together for offline use.

## Geometry

The reader finds the same 3D location on the two surfaces and stores the shift from the resized pixel position. Each crop reuses this field for all label channels. [Mapping and sampling details](EVALUATION.md#geometry)

## Related work and data

[Villa #3159](https://github.com/ScrollPrize/villa/issues/3159) describes the mismatch and pixel maps. [Villa](https://github.com/ScrollPrize/villa) provides full-raster transfer with `tifxyz_label_transfer`. [InkRelay](https://github.com/Artriai/InkRelay) accelerates sparse transfers. Scrollshift samples all requested masks together for a single crop.

Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. See the [dataset citation and terms](https://scrollprize.org/data#how-to-cite) and [public catalogue](https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.json). Source data are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless otherwise indicated by the provider.

[MIT license for the code](LICENSE)
