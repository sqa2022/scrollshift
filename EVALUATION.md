# CT registration check

## Reproduce

```sh
python prepare.py cache all --ct
python benchmark.py cache --out reproduced.csv
python figure.py
```

Use a separate cache for a single-segment run. The [manifest](segments.json) pins 16 old/T2 pairs from the public S3 catalogue and [checksums](checksums.json) cover the 584 cached input files, including decoded CT slices. The full cache needs roughly 700 MB of disk. Readers can use already compiled fields if the superseded assets are retired. Rebuilding and repeating the CT checks require those assets.

The [window table](results.csv) gives every pair, including poor image matches. Its coordinates are level-0 pixels. The figure reads the checked-in table. All reported comparisons are against identity and center-aligned canvas resizing. No speed or accuracy comparison with the native villa rasterizer or prior grid maps was performed.

## Sampling and reference

The two samples use disjoint windows. The first takes up to six high-ink 128 × 128 source tiles per segment. The second prioritizes tiles with close to half the pixels marked as ink. Source tiles require over 100 nonzero ink pixels. Their scaled centers must fall within 0.36 tile of the paired target tile center on both axes. Tile centers must be separated by at least five tiles in Manhattan distance within a segment. These rules select **92 dense** and **78 boundary** windows. Several small segments have few candidates. Two segments have no second sample.

[Image matching](measure.py) only reads intensities and tile origins. Subtract a Gaussian-smoothed image (sigma 3 pixels) from the mean of seven adjacent slices. Compute normalized cross-correlation over translations with at least 21% overlap. Fit a parabola through the peak and each pair of axial neighbors for a subpixel displacement. Compare the three coordinate predictions at the overlap center against this local translation. Rows and columns are in one common level-0 pixel unit.

A fixed central slice index produced weak correlations on PHerc0009B in the first sample. The second analysis searches the old stack at offsets −10, −8, …, +10 slices, keeping the highest correlation with the central seven T2 slices. Both analyses are reported for all 170 pairs. Depth search changes the reference only. Neither the compiled field nor the crop loader takes CT input.

| Reference | Statistic | Copy | Resize | Scrollshift |
|---|---|---:|---:|---:|
| Fixed depth | Median | 49.148 | 28.600 | 0.280 |
| Fixed depth | 95th percentile | 368.740 | 39.566 | 1.386 |
| Fixed depth | Maximum | 782.253 | 83.802 | 56.508 |
| Depth search | Median | 49.191 | 28.553 | 0.226 |
| Depth search | 95th percentile | 368.589 | 39.384 | 0.569 |
| Depth search | Maximum | 782.312 | 48.745 | 1.110 |

Scrollshift was closer to the depth-search reference in 168 of 170 pairs. Both exceptions were on PHerc0139, where the resize errors were 0.259 and 0.308 pixels and field errors were 0.350 and 0.330. The largest fixed-depth difference was on PHerc0009B, window 11. Its correlation rose from 0.253 to 0.959 at +10 slices. The corresponding distance fell from 56.508 to 0.189 pixels. Both measurements remain in the CSV.

## Label disagreement

For each crop, use the CT translation to sample the old ink mask at nearest pixels. Compare that reference against the actual reader output and a resized mask. Count only pixels inside the observed overlap, valid under the field and supervised at the reference coordinate. The same pixels are used for both methods. Of 2,785,280 requested target positions, the field returned 2,784,664 valid positions. Nine windows had no supervised pixels in the common overlap and still contribute to the position statistics.

| Sample | Pairs | Supervised pixels | Resize disagreements | Scrollshift disagreements |
|---|---:|---:|---:|---:|
| Dense | 92 | 966,706 | 4,316 | 864 |
| Boundary | 78 | 681,268 | 152,860 | 1,268 |
| Combined | 170 | 1,647,974 | 157,176 (9.54%) | 2,132 (0.13%) |

For example, in PHerc1667 segment 20240304161941 at T2 row 30080, column 47872, 14,136 pixels qualified. Resizing disagreed with the reference on 4,191 pixels and the reader on zero. Run `python labels.py cache/PHerc1667_20240304161941 30080 47872` to extract this example.

The image reference approximates a locally deforming surface by a translation. Dense ink interiors can agree despite a poor alignment. The sampling targets ink-rich regions and gives segments with more candidates more weight. These measurements describe agreement with image registration in this sample. Manual ink correctness, downstream model accuracy and full-canvas performance remain untested.
