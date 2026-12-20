"""Obtain and verify the four files per published test surface."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

SOURCE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MANIFEST = Path(__file__).with_name("meshes.json")
NAMES = {"x.tif", "y.tif", "z.tif", "meta.json"}


def manifest():
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for row in rows:
        if not re.fullmatch(r"\d{4}[A-Z]?-\d{14}", row["id"]):
            raise ValueError("Invalid mesh identifier")
        prefix = row["prefix"]
        if (
            not prefix.startswith("PHerc" + row["id"].split("-")[0] + "/segments/")
            or not prefix.endswith(".tifxyz/")
            or ".." in prefix
        ):
            raise ValueError("Unexpected S3 prefix")
        if set(row["files"]) != NAMES:
            raise ValueError("Unexpected mesh contents")
    if len({m["id"] for m in rows}) != len(rows):
        raise ValueError("Mesh identifiers must be unique")
    return rows


def check(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected file size for {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"SHA256 mismatch for {path}")


def fetch_file(url, path, spec):
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        temp = None
        try:
            with (
                urlopen(url, timeout=60) as response,
                tempfile.NamedTemporaryFile(dir=folder, delete=False) as sink,
            ):
                temp = Path(sink.name)
                while block := response.read(524288):
                    sink.write(block)
                    if sink.tell() > spec["bytes"]:
                        raise ValueError(f"Oversized response for {url}")
            check(temp, spec)
            os.replace(temp, path)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def get_mesh(root, row, download=False):
    folder = Path(root) / row["id"]
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, spec in row["files"].items():
        path = folder / name
        if download and not path.exists():
            url = SOURCE + quote(row["prefix"] + name, safe="/")
            fetch_file(url, path, spec)
        check(path, spec)
    if (folder / "mask.tif").exists():
        raise ValueError(f"Unexpected local mask in {folder}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="After reviewing the Vesuvius Challenge data terms",
    )
    parser.add_argument("--ids", nargs="+")
    a = parser.parse_args()
    rows = manifest()
    if a.ids:
        rows = [r for r in rows if r["id"] in a.ids]
        if len(rows) != len(set(a.ids)):
            parser.error("Unknown mesh")
    with ThreadPoolExecutor(3) as executor:
        for path in executor.map(lambda row: get_mesh(a.root, row, a.download), rows):
            print("Verified", path.name, flush=True)
