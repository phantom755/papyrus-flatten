"""Write SVG comparison plots from scalar aggregate statistics only."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean, median

from .tables import load, ratio, result_set

INK = "#1b3232"
RED = "#b45032"
BLUE = "#58699a"
GREEN = "#087568"
MUTED = "#4d6263"


class Plot:
    def __init__(self, height, title, subtitle):
        self.h = height
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{title}</title><desc id="desc">{subtitle}</desc>',
            f'<rect width="1200" height="{height}" fill="#f5f2ea" rx="14"/>',
            f'<g font-family="Segoe UI, Arial, sans-serif" fill="{INK}">',
        ]
        self.text(35, 52, title, 30, bold=True)
        self.text(35, 86, subtitle, 18, MUTED)

    def text(self, x, y, words, size=18, fill=INK, anchor="start", bold=False):
        w = 600 if bold else 400
        self.lines.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{w}">{words}</text>'
        )

    def line(self, x, y, x1, y1, c="#c2c9bd", width=1):
        self.lines.append(
            f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{c}" stroke-width="{width}"/>'
        )

    def dot(self, x, y, color, r):
        self.lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')

    def save(self, file):
        file.write_text("\n".join([*self.lines, "</g></svg>"]) + "\n", encoding="utf-8")


def paired_chart(rows, out):
    p = Plot(
        710,
        "Length error on 31 matched mesh cases",
        "Each row averages the per-mesh 95th percentile on the same source faces. Lower values are better.",
    )
    colors = [RED, BLUE, GREEN]
    keys = ["input", "slim10", "flatten"]
    names = ["Source", "SLIM 10", "Flatten"]
    p.line(36, 110, 1164, 110)
    p.text(36, 149, "PHerc.", 17, MUTED, bold=True)
    p.text(164, 149, "Cases", 17, MUTED, anchor="end", bold=True)
    for i, label in enumerate(names):
        p.text(828 + i * 103, 149, label, 17, colors[i], anchor="end", bold=True)
    p.text(1163, 149, "Time ratio", 17, MUTED, anchor="end", bold=True)
    codes = sorted({r["id"].split("-")[0] for r in rows})
    groups = [[r for r in rows if r["id"].startswith(code + "-")] for code in codes]
    top = 5 * math.ceil(
        max(100 * mean(r[k]["p95"] for r in g) for g in groups for k in keys) / 5
    )
    for j in range(0, top + 1, 5):
        x = 198 + 524 * j / top
        p.text(x, 149, str(j) + "%", 15, MUTED, anchor="middle")
        p.line(x, 165, x, 593, "#d5dacf")
    for i, (code, group) in enumerate(zip(codes, groups, strict=True)):
        y = 193 + i * 62
        p.text(36, y + 6, code, 19, bold=True)
        p.text(164, y + 6, str(len(group)), 17, MUTED, anchor="end")
        for j, key in enumerate(keys):
            score = 100 * mean(r[key]["p95"] for r in group)
            x = 198 + 524 * score / top
            h = y + (j - 1) * 12
            p.line(198, h, x, h, colors[j], 6)
            p.dot(x, h, colors[j], 3.5)
            p.text(
                828 + j * 103,
                y + 6,
                f"{score:.2f}%",
                18,
                colors[j],
                anchor="end",
                bold=j == 2,
            )
        p.text(1163, y + 6, f"{median(map(ratio, group)):.1f}×", 18, anchor="end")
    p.line(36, 606, 1164, 606)
    p.text(
        36,
        643,
        "Time ratio is the median of paired libigl SLIM 10 / Papyrus Flatten map times. Export is excluded.",
        18,
        MUTED,
    )
    p.text(
        36,
        676,
        "The seven PHerc. 0172 comparisons use 240 × 240 windows. The other 24 use complete grids.",
        18,
        MUTED,
    )
    p.save(out)


def screened_chart(rows, out):
    p = Plot(
        465,
        "What the optional CT screen omits",
        "Lengths along 28 XY sections on four scrolls, measured in native voxel units. Short bars mean less was omitted.",
    )
    p.line(36, 110, 1164, 110)
    p.text(36, 151, "Local CT maximum", 17, MUTED, bold=True)
    p.text(264, 151, "Fraction of contour length omitted", 17, MUTED, bold=True)
    for x, name in ((870, "Before"), (1002, "After"), (1162, "Omitted")):
        p.text(x, 151, name, 17, MUTED, "end", True)
    for i, (title, k, col) in enumerate(
        [("Below 75", 1, RED), ("At least 120", 2, GREEN), ("All intensities", 0, BLUE)]
    ):
        old, new = [
            sum(s[name][k] for r in rows for s in r["sections"])
            for name in ("filtered", "screened")
        ]
        gap = 1.0 - new / old
        y = 199 + i * 66
        p.text(36, y + 6, title, 20, bold=True)
        p.line(264, y, 726, y, "#dfe2d8", 18)
        p.line(264, y, 264 + 462 * gap, y, col, 18)
        for x, n in [(870, old), (1002, new)]:
            p.text(x, y + 6, f"{n:,.1f}", 18, anchor="end")
        p.text(1162, y + 6, f"{gap * 100:.2f}%", 20, col, "end", True)
    p.line(36, 369, 1164, 369)
    p.text(
        36,
        406,
        "A low CT response can indicate air or damaged material. Use CT intensity as a screening signal only.",
        18,
        MUTED,
    )
    p.text(
        36,
        437,
        "The screen is off by default. Inspect both surfaces against the original scan.",
        18,
        MUTED,
    )
    p.save(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--sections-only", action="store_true")
    args = cli.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    screened_chart(load(args.results, "sections"), args.destination / "sections.svg")
    if not args.sections_only:
        paired_chart(result_set(args.results)[0], args.destination / "paired.svg")


if __name__ == "__main__":
    main()
