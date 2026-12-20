"""Build comparison tables from aggregate JSON, with no CT pixels or mesh coordinates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .data import manifest
from .scan import scans


def load(path, name):
    return json.loads((path / (name + ".json")).read_text(encoding="utf-8"))


def review_data(views):
    entries = []
    for row in scans():
        folder = views / row["id"]
        case = load(folder, "review")
        case.pop("limits")
        entries.append(case)
    return entries


def ratio(case, key="slim10"):
    t = case["seconds"]
    return median(t[key]) / median(t["flatten"])


def macro(data, name, stat="p95"):
    return 100 * mean(c[name][stat] for c in data)


def result_set(path):
    paired = load(path, "paired")
    large = load(path, "large")
    inputs = manifest()
    ids = [c["id"] for c in inputs]
    pairs = paired["cases"]
    if [r["id"] for r in pairs] != ids:
        raise ValueError("The paired run is incomplete")
    extras = large["cases"]
    selected = [
        r["id"]
        for r in pairs
        if r["bounds"] != [0, r["source_shape"][0], 0, r["source_shape"][1]]
    ]
    if [r["id"] for r in extras] != selected:
        raise ValueError("Missing full-size runs")
    guarded = load(path, "guard")
    coarse = load(path, "retention")
    for a, b, c in zip(pairs, guarded, coarse, strict=True):
        if not (
            a["id"] == b["id"] == c["id"] and a["bounds"] == b["bounds"] == c["bounds"]
        ):
            raise ValueError("The comparisons do not share the same support")
        if (
            len(
                {a[key]["triangles"] for key in ("input", "slim1", "slim10", "flatten")}
            )
            != 1
        ):
            raise ValueError("Different triangle counts")
        if min(a["layout"]["final_margin"], 1.0) < 0.03:
            raise ValueError("Positive margin required")
        for pitch in ("native", "fine"):
            if (
                b[pitch]["peak_after"] > b[pitch]["limit_voxels"]
                or b[pitch]["roundtrip_max_steps"] > 1e-4
            ):
                raise ValueError("Failed export checks")
        for value in a["seconds"].values():
            if len(value) != paired["run"]["repeats"] or min(value) <= 0:
                raise ValueError("Invalid timing series")
    return pairs, extras, guarded, coarse


def make_table(path):
    pairs, extras, guarded, _coarse = result_set(path)
    lines = [
        "# Results by mesh",
        "",
        "The main comparison uses the same supported faces for the input, libigl SLIM and Papyrus Flatten. Errors are percentages. The two timing columns give median seconds for map construction only. See [the protocol](../docs/VALIDATION.md) for definitions, exclusions and limitations.",
        "",
        "## Matched inputs",
        "",
        "| PHerc. and mesh ID | Scope | Triangles | Input p95 | SLIM 1 | SLIM 10 | Flatten | SLIM 10 s | Flatten s | Ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in pairs:
        scope = (
            "240²"
            if c["bounds"][1] - c["bounds"][0] == 240
            and c["bounds"][3] - c["bounds"][2] == 240
            else "Full"
        )
        vals = " | ".join(
            f"{100 * c[k]['p95']:.3f}" for k in ("input", "slim1", "slim10", "flatten")
        )
        lines.append(
            f"| {c['id']} | {scope} | {c['input']['triangles']:,} | {vals} | {median(c['seconds']['slim10']):.3f} | {median(c['seconds']['flatten']):.3f} | {ratio(c):.1f}× |"
        )
    lines += [
        "",
        "## Breakdown",
        "",
        "Each mesh has equal weight within its group. The time ratio is the median of paired ratios. The last column counts lower p95 errors than SLIM 10. Small differences can reverse under a different metric.",
        "",
        "| Group | N | Input p95 | SLIM 1 | SLIM 10 | Flatten | Time ratio | Lower p95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = [("All", pairs)] + [
        (g.title(), [p for p in pairs if p["group"] == g])
        for g in ("development", "additional")
    ]
    groups += [
        ("PHerc. " + code, [p for p in pairs if p["id"].startswith(code + "-")])
        for code in sorted({p["id"].split("-")[0] for p in pairs})
    ]
    for label, group in groups:
        vals = " | ".join(
            f"{macro(group, k):.3f}" for k in ("input", "slim1", "slim10", "flatten")
        )
        lines.append(
            f"| {label} | {len(group)} | {vals} | {median(map(ratio, group)):.1f}× | {sum(c['flatten']['p95'] < c['slim10']['p95'] for c in group)} |"
        )
    lines += [
        "",
        "## Other measures on those same faces",
        "",
        "The two rightmost columns count faces. Each of the first five numerical columns averages the per-case percentage.",
        "",
        "| Method | p50 | p95 | p99 | Bidirectional p95 | Above 10% | Inverted | Degenerate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, name in (
        ("input", "Input"),
        ("slim1", "SLIM 1"),
        ("slim10", "SLIM 10"),
        ("flatten", "Flatten"),
    ):
        vals = " | ".join(
            f"{macro(pairs, key, k):.3f}"
            for k in ("p50", "p95", "p99", "p95_bidirectional", "fraction_above_10pct")
        )
        lines.append(
            f"| {name} | {vals} | {sum(c[key]['negative_orientation'] for c in pairs):,} | {sum(c[key]['degenerate'] for c in pairs):,} |"
        )
    lines += [
        "",
        "## Export to TIFXYZ",
        "",
        "Half pitch doubles linear grid density. Area is output 3D triangle area divided by input 3D triangle area, in percent. Error is the maximum pointwise XYZ displacement in voxels over the retained faces at half pitch. The last column gives the maximum error with the displacement filter disabled. The filter omits nodes and may also drop neighboring good faces.",
        "",
        "| ID | Original pitch area | Half pitch area | Half pitch faces | Peak after | Peak before |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in guarded:
        n, f = c["native"], c["fine"]
        lines.append(
            f"| {c['id']} | {100 * n['retained_area_ratio']:.2f} | {100 * f['retained_area_ratio']:.2f} | {f['triangles']:,} | {f['peak_after']:.4f} | {f['peak_before']:.4f} |"
        )
    lines += [
        "",
        "## Full-size PHerc. 0172 runs",
        "",
        "These additional measurements use all the original faces. No full-size SLIM timings were taken on these seven cases. Grid sampling seconds exclude displacement screening, statistics and disk access.",
        "",
        "| ID | Grid | Faces | Input p95 | Flatten p95 | Fit s | Sampling s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in extras:
        h, w = c["source_shape"]
        lines.append(
            f"| {c['id']} | {h} × {w} | {c['input']['triangles']:,} | {100 * c['input']['p95']:.3f} | {100 * c['flatten']['p95']:.3f} | {median(c['seconds']['flatten']):.3f} | {median(c['seconds']['resample']):.3f} |"
        )
    lines += [
        "",
        "## CT review patches",
        "",
        "The first three scores use a common subset of triangles extracted after fitting the full surface. Export error uses the retained triangles after converting to half pitch and applying the displacement filter. The last column is the area left by the optional CT screen as a fraction of the already filtered export, in percent.",
        "",
        "| ID | Z slice | Input p95 | SLIM 10 | Flatten | Export | CT area |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c, a in zip(load(path, "review"), load(path, "sections"), strict=True):
        if c["id"] != a["id"]:
            raise ValueError("Mismatched local region")
        vals = " | ".join(
            f"{100 * c['stats'][k]['p95']:.3f}"
            for k in ("input", "slim", "layout", "export")
        )
        lines.append(
            f"| {c['id']} | {c['center'][0]} | {vals} | {100 * a['area_ratio_to_filtered']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument(
        "--views", type=Path, help="Produce review.json from the locally rendered cases"
    )
    cli.add_argument("--table", type=Path, help="Write Markdown comparison")
    a = cli.parse_args()
    if a.views:
        with (a.results / "review.json").open("x", encoding="utf-8") as stream:
            json.dump(review_data(a.views), stream, indent=2, allow_nan=False)
            stream.write("\n")
    if a.table:
        data = make_table(a.results)
        with a.table.open("x", encoding="utf-8") as stream:
            stream.write(data)


if __name__ == "__main__":
    main()
