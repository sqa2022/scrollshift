"""Rebuild the figure from the per-window CSV only."""

from pathlib import Path
import csv
from math import log10
import numpy as np


def make(rows):
    g = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="970" height="380" viewBox="0 0 970 380" role="img">',
        "<title>Median displacement from CT registration in pixels by papyrus</title>",
        '<rect width="970" height="380" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="black" font-size="16">',
    ]

    def label(x, y, s, extra=""):
        g.append(f'<text x="{x}" y="{y}" {extra}>{s}</text>')

    def line(x, y, u, v, extra=""):
        g.append(f'<path d="M{x} {y}L{u} {v}" stroke="black" fill="none" {extra}/>')

    def dot(x, y, fill):
        g.append(
            f'<circle cx="{x}" cy="{y}" r="6" fill="{fill}" stroke="black" stroke-width="2"/>'
        )

    def axis(v):
        return round(226 + 369 * (log10(v) + 1) / 3, 2)

    label(24, 35, "Distance from CT registration", 'font-size="22" font-weight="bold"')
    label(24, 62, "Median over each papyrus, in full-resolution pixels (log scale)")
    dot(680, 32, "black")
    label(697, 38, "Scrollshift")
    dot(817, 32, "white")
    label(834, 38, "Resize")
    for value in (0.1, 1, 10, 100):
        x = axis(value)
        line(x, 104, x, 326, 'stroke-dasharray="2,4"')
        label(x, 94, str(value), 'text-anchor="middle"')
    for x, s in [
        (24, "Papyrus"),
        (180, "Pairs"),
        (738, "Scrollshift"),
        (900, "Resize"),
    ]:
        label(
            x,
            94,
            s,
            'font-weight="bold" text-anchor="' + ("start" if x == 24 else "end") + '"',
        )
    line(24, 104, 940, 104)
    for i, name in enumerate(sorted({row["segment"].split("_")[0] for row in rows})):
        sub = [r for r in rows if r["segment"].startswith(name + "_")]
        a, b = [
            np.median([float(r["search_" + m]) for r in sub]) for m in ["map", "resize"]
        ]
        y = 128 + 43 * i
        label(24, y + 5, name)
        for x, s in [(180, len(sub)), (738, f"{a:.3f}"), (900, f"{b:.3f}")]:
            label(x, y + 5, s, 'text-anchor="end"')
        line(axis(a), y, axis(b), y, 'stroke-width="2"')
        dot(axis(a), y, "black")
        dot(axis(b), y, "white")
    line(24, 326, 940, 326)
    label(
        24,
        354,
        "Reference: peak image correlation across depths. Lower values indicate closer agreement.",
        'font-size="15"',
    )
    g.append("</g></svg>")
    return "\n".join(g) + "\n"


if __name__ == "__main__":
    with open("results.csv", newline="") as f:
        Path("comparison.svg").write_text(
            make(list(csv.DictReader(f))), encoding="utf8"
        )
