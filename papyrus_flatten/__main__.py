"""Flatten a TIFXYZ mesh into a new directory and record both coordinate maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .tifxyz import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--input-step", type=float, help="Override the input metadata pitch in voxels"
    )
    parser.add_argument(
        "--output-step",
        type=float,
        help="Output voxels per grid step, default matches input",
    )
    parser.add_argument(
        "--iterations", type=int, default=16, help="Number of local/global fits"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Threads for each cosine transform"
    )
    parser.add_argument(
        "--max-nodes", type=int, default=8_000_000, help="Output grid allocation limit"
    )
    parser.add_argument(
        "--no-map",
        action="store_false",
        dest="save_mapping",
        help="Omit correspondence.npz",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--max-drift",
        type=float,
        default=3.0,
        help="Maximum allowed per-face displacement in native voxels (default 3)",
    )
    options.add_argument(
        "--no-drift-limit",
        action="store_const",
        dest="max_drift",
        const=None,
        help="Skip the piecewise 3D comparison and drift filter",
    )
    parser.add_argument(
        "--ct-npy",
        type=Path,
        help="Opt in to a low-signal screen using a co-registered, native uint8 ZYX .npy volume",
    )
    parser.add_argument(
        "--ct-origin",
        nargs=3,
        type=int,
        metavar=("Z", "Y", "X"),
        default=(0, 0, 0),
        help="Native ZYX index of the first voxel in a local CT subvolume",
    )
    args = parser.parse_args()
    try:
        report = export(**vars(args))
    except (ValueError, ArithmeticError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
