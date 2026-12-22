"""Prepare independent one-class detector datasets and head-point manifests."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import shutil
import xml.etree.ElementTree as ET

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOXES = {"full": "fbox", "visible": "vbox", "head": "hbox"}


def empty_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(p.name != ".gitkeep" for p in path.iterdir()):
        raise ValueError(f"Output must be empty: {path}")
    return path


def image_index(root):
    result = {}
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "drawn" not in p.parts:
            if p.stem in result:
                raise ValueError(f"Duplicate image stem: {p.stem}")
            result[p.stem] = p.resolve()
    if not result:
        raise ValueError(f"No images under {root}")
    return result


def link_image(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def clipped_box(x, y, w, h, width, height):
    if min(w, h, width, height) <= 0:
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x+w), min(float(height), y+h)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def yolo_line(box, width, height):
    x1, y1, x2, y2 = box
    return f"0 {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}"


def write_yaml(root, splits):
    lines = ["path: " + json.dumps(root.as_posix()), "names:", "  0: person"]
    for split in splits:
        lines.append(f"{split}: images/{split}")
    (root / "data.yaml").write_text("\n".join(lines)+"\n", encoding="utf-8")


def save_sample(root, split, image, lines):
    link_image(image, root / "images" / split / image.name)
    label = root / "labels" / split / (image.stem+".txt")
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text("\n".join(lines)+("\n" if lines else ""), encoding="utf-8")


def prepare_crowd(args):
    from PIL import Image
    splits = {"train": args.train_odgt, "val": args.val_odgt}
    if args.test_odgt:
        splits["test"] = args.test_odgt
    for split, annotation in splits.items():
        if not Path(annotation).is_file():
            raise FileNotFoundError(f"ODGT annotation file not found for {split}: {annotation}")
    images = image_index(args.images)
    root = empty_output(args.output)
    seen = set()
    for split, annotation in splits.items():
        n = skipped = 0
        with open(annotation, encoding="utf-8-sig") as f, (root / f"heads_{split}.jsonl").open("w", encoding="utf-8") as points:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                key = Path(str(item["ID"])).stem
                if key in seen:
                    raise ValueError(f"Duplicate ID across annotations: {key}")
                seen.add(key)
                if key not in images:
                    raise FileNotFoundError(f"Image for {key} not found (line {line_number})")
                image = images[key]
                with Image.open(image) as im:
                    width, height = im.size
                boxes = {k: [] for k in BOXES}
                heads = []
                ignored = False
                for obj in item.get("gtboxes", []):
                    if obj.get("tag") != "person" or obj.get("extra", {}).get("ignore", 0):
                        ignored = True
                        continue
                    for kind, field in BOXES.items():
                        if kind == "head" and obj.get("head_attr", {}).get("ignore", 0):
                            ignored = True
                            continue
                        if field not in obj:
                            continue
                        box = clipped_box(*map(float, obj[field]), width, height)
                        if box:
                            boxes[kind].append(yolo_line(box, width, height))
                            if kind == "head":
                                x1, y1, x2, y2 = box
                                heads.append([(x1+x2)/2, (y1+y2)/2])
                if ignored and args.drop_ignored_images:
                    skipped += 1
                    continue
                for kind in BOXES:
                    save_sample(root / kind, split, image, boxes[kind])
                record = {"image": str(image), "points": heads, "group": key}
                points.write(json.dumps(record)+"\n")
                n += 1
        print(f"{split}: {n} images, {skipped} dropped for ignored annotations")
    for kind in BOXES:
        write_yaml(root / kind, splits)


def prepare_metro(args):
    images = image_index(args.images)
    records = []
    missing = []
    for xml in sorted(Path(args.annotations).rglob("*.xml")):
        tree = ET.parse(xml).getroot()
        name = Path(tree.findtext("filename") or xml.stem).stem
        if name not in images:
            if args.strict:
                raise FileNotFoundError(f"Image for {name} not found")
            missing.append(name)
            continue
        width = int(tree.findtext("size/width"))
        height = int(tree.findtext("size/height"))
        lines = []
        for obj in tree.findall("object"):
            if obj.findtext("name") != "person" or obj.findtext("difficult", "0") == "1":
                continue
            x1, y1, x2, y2 = [float(obj.findtext("bndbox/"+k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            box = clipped_box(x1-1, y1-1, x2-x1+1, y2-y1+1, width, height)
            if box:
                lines.append(yolo_line(box, width, height))
        group = re.sub(r"_\d+$", "", name)
        category = images[name].parent.name
        records.append((group, category, images[name], lines))
    groups = sorted({r[0] for r in records})
    if missing:
        print(f"Skipped {len(missing)} annotations without matching images: {missing[:10]}")
    if len(groups) < 3:
        raise ValueError("At least three independent camera/sequence groups are required")
    rng = random.Random(args.seed)
    by_category = {}
    for group, category, _, _ in records:
        by_category.setdefault(category, set()).add(group)
    stratify = not getattr(args, "no_stratify", False) and len(by_category) > 1 and all(
        len(gs) >= 3 for gs in by_category.values())
    assignments = {}
    if stratify:
        for category in sorted(by_category):
            cat_groups = sorted(by_category[category])
            rng.shuffle(cat_groups)
            nval = max(1, round(len(cat_groups)*0.15))
            ntest = max(1, round(len(cat_groups)*0.15))
            for i, g in enumerate(cat_groups):
                assignments[g] = "val" if i < nval else "test" if i < nval+ntest else "train"
    else:
        rng.shuffle(groups)
        nval = max(1, round(len(groups)*0.15))
        ntest = max(1, round(len(groups)*0.15))
        assignments = {g: ("val" if i < nval else "test" if i < nval+ntest else "train") for i, g in enumerate(groups)}
    root = empty_output(args.output)
    split_counts = {"train": 0, "val": 0, "test": 0}
    with (root / "counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "group", "split", "count", "category"])
        for group, category, image, lines in records:
            split = assignments[group]
            save_sample(root, split, image, lines)
            writer.writerow([str(image), group, split, len(lines), category])
            split_counts[split] += 1
    write_yaml(root, ["train", "val", "test"])
    print("Sequence split:", {s: [g for g in groups if assignments[g] == s] for s in ("train", "val", "test")})
    print("Image counts:", split_counts, "stratified=" + str(stratify))


def import_yolo(args):
    """Select one explicitly verified class from an existing YOLO export."""
    source = Path(args.source)
    root = empty_output(args.output)
    splits = []
    drop_empty = getattr(args, "drop_empty", False)
    for split in ("train", "val", "test"):
        idir, ldir = source / split / "images", source / split / "labels"
        if not idir.is_dir() or not ldir.is_dir():
            if split != "test":
                raise FileNotFoundError(f"Expected {idir} and {ldir}")
            continue
        splits.append(split)
        n = dropped = 0
        for image in sorted(idir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTS:
                continue
            label = ldir / (image.stem+".txt")
            if not label.is_file():
                raise FileNotFoundError(f"Missing label: {label}")
            lines = []
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid row in {label}")
                cls = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if cls != args.class_id:
                    continue
                box = clipped_box(x-w/2, y-h/2, w, h, 1, 1)
                if box:
                    lines.append(yolo_line(box, 1, 1))
            if drop_empty and not lines:
                dropped += 1
                continue
            save_sample(root, split, image, lines)
            n += 1
        if not n:
            raise ValueError(f"No images in {idir}")
        print(f"{split}: {n} kept, {dropped} empty dropped")
    write_yaml(root, splits)
    print(f"Imported class {args.class_id} as one person class. Verify its meaning before training.")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("crowd")
    for name in ("images", "train-odgt", "val-odgt", "output"):
        c.add_argument("--"+name, required=True)
    c.add_argument("--test-odgt")
    c.add_argument("--drop-ignored-images", action="store_true")
    c.set_defaults(func=prepare_crowd)
    m = sub.add_parser("metro")
    for name in ("images", "annotations", "output"):
        m.add_argument("--"+name, required=True)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--strict", action="store_true", help="Fail on missing image matches")
    m.add_argument("--no-stratify", action="store_true", help="Disable category-stratified group splitting")
    m.set_defaults(func=prepare_metro)
    y = sub.add_parser("import-yolo")
    y.add_argument("--source", required=True)
    y.add_argument("--output", required=True)
    y.add_argument("--class-id", type=int, required=True)
    y.add_argument("--drop-empty", action="store_true", help="Skip images with zero matching boxes")
    y.set_defaults(func=import_yolo)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
