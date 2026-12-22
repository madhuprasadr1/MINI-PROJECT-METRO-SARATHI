"""Export offline FIDTM teacher peaks for density student training."""
import argparse
import csv
import json
from pathlib import Path
import re

from .prepare import IMAGE_EXTS


def load_items(args):
    if args.counts_csv:
        csv_path = Path(args.counts_csv).resolve()
        items = []
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if args.split and row.get("split") != args.split:
                    continue
                img = Path(row["image"])
                img = (csv_path.parent / img).resolve() if not img.is_absolute() else img.resolve()
                if not img.is_file():
                    raise FileNotFoundError(img)
                items.append((img, row.get("group") or re.sub(r"_\d+$", "", img.stem)))
        return items
    items = []
    for x in sorted(Path(args.images).rglob("*")):
        if x.is_file() and x.suffix.lower() in IMAGE_EXTS and "drawn" not in x.parts:
            items.append((x.resolve(), re.sub(r"_\d+$", "", x.stem) if "_" in x.stem else x.stem))
    return items


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="Folder of clean images (drawn/ is skipped)")
    src.add_argument("--counts-csv", help="CSV with image,group,split columns (e.g. data/processed/metro/counts.csv)")
    p.add_argument("--split", help="Optional split filter when using --counts-csv (train/val/test)")
    p.add_argument("--weights", default="models/fidtm/ShanghaiA/model_best_57.pth")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--tile-size", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.size < 1 or a.tile_size < 0 or a.limit < 0:
        p.error("Invalid size, tile-size, or limit")
    from .models import FIDTM
    from .density_train import read_image
    items = load_items(a)
    if a.limit > 0:
        items = items[:a.limit]
    if not items:
        raise ValueError("No images found")
    model = FIDTM(a.weights, a.device, a.size, a.tile_size)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if a.overwrite else "x"
    total_pts = 0
    with out.open(mode, encoding="utf-8") as f:
        for i, (image, group) in enumerate(items, 1):
            points = model.predict(read_image(image))
            total_pts += len(points)
            f.write(json.dumps({"image": str(image), "points": points, "group": group, "source": "fidtm_teacher"})+"\n")
            if i % 200 == 0 or i == len(items):
                print(f"[{i}/{len(items)}] teacher points so far: {total_pts}", flush=True)
    print("Wrote", len(items), "teacher-labeled images to", out)


if __name__ == "__main__":
    main()
