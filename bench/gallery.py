"""Create a standalone, offline comparison page from local CT renders."""

import argparse
import base64
import json
from pathlib import Path

from .scan import scans


def make(folder):
    items = []
    for row in scans():
        case = folder / row["id"]
        if not (case / "review.json").is_file():
            continue
        entry = json.loads((case / "review.json").read_text(encoding="utf-8"))
        entries = {}
        for title in ("fibers", "raw", "xy"):
            for key in ("input", "slim", "layout", "export", "screen"):
                name = key + "_" + title
                if title == "xy" and key in ("slim", "layout"):
                    continue
                entries[name] = (
                    "data:image/png;base64,"
                    + base64.b64encode((case / (name + ".png")).read_bytes()).decode()
                )
        entries["section"] = (
            "data:image/png;base64,"
            + base64.b64encode((case / "section.png").read_bytes()).decode()
        )
        entry["screen"] = json.loads((case / "screen.json").read_text(encoding="utf-8"))
        entry["images"] = entries
        items.append(entry)
    if not items:
        raise ValueError("Run python -m bench.render first")
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    return template.replace(
        "/*REPORT*/[]", json.dumps(items, allow_nan=False).replace("<", "\\u003c")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("page", type=Path)
    args = parser.parse_args()
    args.page.parent.mkdir(parents=True, exist_ok=True)
    html = make(args.views)
    with args.page.open("x", encoding="utf-8") as stream:
        stream.write(html)
    print("Wrote", args.page, "for private review")


if __name__ == "__main__":
    main()
