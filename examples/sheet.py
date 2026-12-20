"""Make a known developable cylinder, curl its sampling grid, and flatten it again."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from papyrus_flatten import export, flatten, grid, transfer

H, W = 76, 112
STEP = 10.0


def sampled_sheet():
    r, c = np.indices((H + 1, W + 1), dtype="d")
    u = c + 7 * np.sin(2 * np.pi * r / H)
    v = r + 3 * np.sin(2 * np.pi * u / 54)
    radius = 32
    theta = (u - W / 2) / radius
    p = (
        np.stack((78 + radius * np.sin(theta), v + 20, 100 + radius * np.cos(theta)), 2)
        * STEP
    )
    damaged = ((u - 75) / 7) ** 2 + ((v - 38) / 5) ** 2 < 1
    damaged |= (u < 35) & (np.abs(v - 46 - 0.15 * u) < 1.2)
    p[damaged] = -1
    return p.astype("f")


def physical_to_rc(u, v):
    r = v - 3 * np.sin(2 * np.pi * u / 54)
    c = u - 7 * np.sin(2 * np.pi * r / H)
    return np.stack([r, c], axis=-1)


def curves(p, uv, scale, origin):
    # Trace physical contours from the known inverse. Gaps stay blank.
    valid = grid.vertices(p).astype(float)

    def path(u, v, major):
        rc = physical_to_rc(u, v)
        outside = ((rc < 0) | (rc > [H, W])).any(-1)
        rc[outside] = -1
        ok = transfer(valid, rc) > 0.999999
        values = transfer(uv, rc)
        xy = (values[:, ::-1] - origin) * scale
        new = ok & ~np.r_[False, ok[:-1]]
        commands = " ".join(
            f"{'M' if start else 'L'}{x:.1f} {y:.1f}"
            for start, (x, y) in zip(new[ok], xy[ok], strict=True)
        )
        return f'<path d="{commands}" stroke-width="{1.65 if major else 0.9}"/>'

    curves = []
    for k in range(-4, H + 5, 4):
        t = np.linspace(-8, W + 8, 460)
        curves.append(path(t, np.full_like(t, k), k % 16 == 0))
    for k in range(-8, W + 9, 4):
        t = np.linspace(-4, H + 4, 320)
        curves.append(path(np.full_like(t, k), t, k % 16 == 0))
    return "\n".join(curves)


def illustration(p, stats):
    uv = flatten(p, STEP).uv
    raw = grid.lattice(p.shape[:2])
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="584" viewBox="0 0 1200 584" role="img" aria-labelledby="name desc">',
        '<title id="name">Unrolling a synthetic sheet</title>',
        '<desc id="desc">The same equally spaced physical curves look wavy in the original coordinates and nearly straight after metric fitting. A tear and a hole remain empty.</desc>',
        '<rect width="1200" height="584" fill="#f5f2ea" rx="16"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#182e2d">',
        '<text x="36" y="43" font-size="16" letter-spacing="2.5" font-weight="bold">PAPYRUS FLATTEN   /   SYNTHETIC CYLINDER</text>',
        '<path d="M36 64 H1164" stroke="#c9cdc2"/>',
    ]
    for offset, label, k, coords, color in [
        (36, "Source grid", "input", raw, "#ab4a32"),
        (620, "Fitted grid", "layout", uv, "#086a62"),
    ]:
        a = coords[grid.vertices(p)][:, ::-1]
        origin = (a.min(0) + a.max(0)) / 2 - np.array([67, 46])
        body.extend(
            [
                f'<text x="{offset}" y="102" font-size="24" font-weight="600">{label}</text>',
                f'<text x="{offset + 544}" y="102" font-size="18" text-anchor="end" fill="{color}">{stats[k]["p95"] * 100:.2f}% p95 error</text>',
                f'<g transform="translate({offset + 4},130)" stroke="{color}" fill="none" stroke-linejoin="round">',
                curves(p, coords, 4.0, origin),
                "</g>",
            ]
        )
    body.extend(
        [
            '<path d="M36 524 H1164" stroke="#c9cdc2"/>',
            '<text x="36" y="558" font-size="18">The lines are evenly spaced on the curved sheet. Both views leave the tear and the hole open.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(body)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="New folder for example files")
    out = cli.parse_args().directory
    out.mkdir(parents=True, exist_ok=False)
    source = out / "sheet.tifxyz"
    source.mkdir()
    p = sampled_sheet()
    for i, name in enumerate("xyz"):
        tifffile.imwrite(source / (name + ".tif"), p[..., i], metadata=None)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": "sheet",
        "scale": [1 / STEP, 1 / STEP],
    }
    (source / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    report = export(source, out / "flat.tifxyz", output_step=STEP / 2)
    (out / "sheet.svg").write_text(illustration(p, report) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
