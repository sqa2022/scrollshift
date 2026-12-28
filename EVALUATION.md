# Alignment of ink labels on T2 renders

Scrollshift reduced median displacement from **28.553 to 0.226 pixels** relative to resizing. We compared both methods with CT image registration in 170 windows on 16 segments.

## Reproduce

```sh
python prepare.py cache all --ct
python benchmark.py cache --out reproduced.csv
python figure.py
```

The [manifest](segments.json) lists the 16 old/T2 pairs and [checksums](checksums.json) cover the 584 inputs, including decoded CT slices. The full cache takes about 700 MB. Use separate cache paths for the full benchmark and individual segments.

The [window table](results.csv) records all 170 pairs in level-0 pixels. `figure.py` reads the checked-in table. The two baselines copy the pixel coordinates or resize the canvas with pixel centres aligned.

## Sampling and reference

The two samples use disjoint windows. The first takes up to six high-ink 128 × 128 source tiles per segment. The second prioritizes tiles with close to half the pixels marked as ink. Source tiles require over 100 nonzero ink pixels. Their scaled centers must fall within 0.36 tile of the paired target tile center on both axes. Tile centers must be separated by at least five tiles in Manhattan distance within a segment. These rules select **92 dense** and **78 boundary** windows. Several small segments have few candidates. Two segments have no second sample.

[Image matching](measure.py) only reads intensities and tile origins. Subtract a Gaussian-smoothed image (sigma 3 pixels) from the mean of seven adjacent slices. Compute normalized cross-correlation over translations with at least 21% overlap. Fit a parabola through the peak and each pair of axial neighbors for a subpixel displacement. Compare the three coordinate predictions at the overlap center against this local translation. Rows and columns are in one common level-0 pixel unit.

Weak correlations at fixed depth on PHerc0009B prompted a second reference. It searches the old stack at offsets −10, −8, …, +10 slices and keeps the highest correlation with the central seven T2 slices. Both references cover all 170 pairs. Only the reference calculation uses CT intensities.

| Reference | Statistic | Copy | Resize | Scrollshift |
|---|---|---:|---:|---:|
| Fixed depth | Median | 49.148 | 28.600 | 0.280 |
| Fixed depth | 95th percentile | 368.740 | 39.566 | 1.386 |
| Fixed depth | Maximum | 782.253 | 83.802 | 56.508 |
| Depth search | Median | 49.191 | 28.553 | 0.226 |
| Depth search | 95th percentile | 368.589 | 39.384 | 0.569 |
| Depth search | Maximum | 782.312 | 48.745 | 1.110 |

Scrollshift was closer to the depth-search reference in 168 of 170 pairs. Both exceptions were on PHerc0139, where the resize errors were 0.259 and 0.308 pixels and field errors were 0.350 and 0.330. The largest fixed-depth difference was on PHerc0009B, window 11. Its correlation rose from 0.253 to 0.959 at +10 slices. The corresponding distance fell from 56.508 to 0.189 pixels.

## Label disagreement

For each crop, use the CT translation to sample the old ink mask at nearest pixels. Compare that reference against the actual reader output and a resized mask. Count only pixels inside the observed overlap, valid under the field and supervised at the reference coordinate. The same pixels are used for both methods. Of 2,785,280 requested target positions, the field returned 2,784,664 valid positions. Nine windows had no supervised pixels in the common overlap and still contribute to the position statistics.

| Sample | Pairs | Supervised pixels | Resize disagreements | Scrollshift disagreements |
|---|---:|---:|---:|---:|
| Dense | 92 | 966,706 | 4,316 | 864 |
| Boundary | 78 | 681,268 | 152,860 | 1,268 |
| Combined | 170 | 1,647,974 | 157,176 (9.54%) | 2,132 (0.13%) |

For example, in PHerc1667 segment 20240304161941 at T2 row 30080, column 47872, 14,136 pixels qualified. Resizing disagreed with the reference on 4,191 pixels and the reader on zero. Run `python labels.py cache/PHerc1667_20240304161941 30080 47872` to extract this example.

The reference approximates local deformation by a translation. The results describe ink-rich regions, weighted towards segments with more qualifying windows. The boundary sample tests shifts that can leave labels unchanged in solid ink.

## Geometry

1. At each vertex of the T2 surface, seed an old pixel coordinate by scaling the canvas with pixel centers aligned.
2. Use the two tifxyz surfaces in their common CT frame. Solve for the old row and column whose bilinearly interpolated 3D position is closest to the T2 vertex. Five Gauss–Newton updates use the local surface tangents.
3. Store the correction to the seed in signed 16-bit units of 1/256 pixel on the T2 knot grid. Reject missing vertices, ill-conditioned tangents, final distances above 12 voxels and corrections reaching 100 pixels on either axis.
4. At read time, interpolate the corrections, then round the resulting coordinates once for all categorical arrays. Require four valid corners and in-bounds source and target positions.

The fit uses only the paired surface coordinates. It assumes the same acquisition and approximately aligned surfaces, with the thresholds set for the pairs in [segments.json](segments.json).

## Reading the masks

For the published labels, `Labels` uses the original level-0 Zarr v3 shards. It checks the sharding index CRC32C and decodes just the touched 512 × 512 chunks, caching up to twelve per mask. The adapter expects the single-shard, zero-fill, uint8 Blosc layout pinned in [segments.json](segments.json). A missing shard is an error. A missing inner chunk means the published fill value.
