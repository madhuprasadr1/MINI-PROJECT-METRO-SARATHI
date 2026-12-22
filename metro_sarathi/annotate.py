"""Extract video frames, label heads locally and create held-out manifests."""
import argparse
import json
from pathlib import Path
import random
import re

from .prepare import IMAGE_EXTS, empty_output


def extract(a):
    import cv2
    if a.every <= 0 or a.limit < 0:
        raise ValueError("every must be positive and limit cannot be negative")
    root = empty_output(a.out)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or a.every <= 0:
        cap.release()
        raise ValueError("Valid frame rate and positive interval required")
    index, next_time, saved = 0, 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = index/fps
            if t+1e-6 >= next_time:
                ok, data = cv2.imencode(".jpg", frame)
                if not ok:
                    raise ValueError("Frame encoding failed")
                data.tofile(str(root/f"frame_{index:08d}.jpg"))
                saved += 1
                next_time = t+a.every
                if a.limit and saved >= a.limit:
                    break
            index += 1
    finally:
        cap.release()
    print("Extracted", saved, "frames")


def label(a):
    import cv2
    import numpy as np
    from .density_train import read_image
    images = sorted(p.resolve() for p in Path(a.images).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["image"])
    with out.open("a", encoding="utf-8") as f:
        for path in images:
            if str(path) in done:
                continue
            image = read_image(path)
            h, w = image.shape[:2]
            scale = min(1.0, 1200/max(w, h))
            size = (round(w*scale), round(h*scale))
            points = []
            window = "Head points: click add | right undo | N save | S skip | Q quit"
            def mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    points.append([max(0.0, min(w-1, x/scale)), max(0.0, min(h-1, y/scale))])
                elif event == cv2.EVENT_RBUTTONDOWN and points:
                    points.pop()
            cv2.namedWindow(window)
            cv2.setMouseCallback(window, mouse)
            while True:
                view = cv2.resize(image, size)
                for x, y in points:
                    cv2.circle(view, (round(x*scale), round(y*scale)), 4, (0, 255, 0), -1)
                cv2.putText(view, f"{path.name}  heads: {len(points)}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                cv2.imshow(window, view)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("n"), ord("N")):
                    f.write(json.dumps({"image": str(path), "points": points, "group": a.group})+"\n")
                    f.flush()
                    break
                if key in (ord("s"), ord("S")):
                    break
                if key in (ord("q"), ord("Q"), 27):
                    cv2.destroyAllWindows()
                    return
    cv2.destroyAllWindows()


def boxes(a):
    """Interactive YOLO bounding-box editor and reviewer."""
    import cv2
    from .density_train import read_image
    from .prepare import clipped_box, yolo_line
    images = sorted(p.resolve() for p in Path(a.images).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    in_dir = Path(a.labels) if a.labels else None
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in images:
        out_lbl = out_dir / (path.stem + ".txt")
        if out_lbl.exists() and not a.overwrite:
            continue
        image = read_image(path)
        h, w = image.shape[:2]
        scale = min(1.0, 1200/max(w, h))
        size = (round(w*scale), round(h*scale))
        rects = []
        src_lbl = out_lbl if out_lbl.exists() else (in_dir / (path.stem + ".txt") if in_dir else None)
        if src_lbl and src_lbl.is_file():
            for line in src_lbl.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) == a.class_id:
                    cx, cy, bw, bh = map(float, parts[1:])
                    rects.append([(cx - bw/2)*w, (cy - bh/2)*h, (cx + bw/2)*w, (cy + bh/2)*h])
        drag = {"active": False, "start": None, "curr": None}
        window = "Boxes: drag add | right-click delete | C clear | N save | S skip | Q quit"

        def mouse(event, x, y, flags, param):
            px, py = max(0.0, min(w-1, x/scale)), max(0.0, min(h-1, y/scale))
            if event == cv2.EVENT_LBUTTONDOWN:
                drag["active"], drag["start"], drag["curr"] = True, (px, py), (px, py)
            elif event == cv2.EVENT_MOUSEMOVE and drag["active"]:
                drag["curr"] = (px, py)
            elif event == cv2.EVENT_LBUTTONUP and drag["active"]:
                drag["active"] = False
                x1, y1 = drag["start"]
                x2, y2 = px, py
                bx1, bx2 = min(x1, x2), max(x1, x2)
                by1, by2 = min(y1, y2), max(y1, y2)
                if bx2 - bx1 >= 4 and by2 - by1 >= 4:
                    rects.append([bx1, by1, bx2, by2])
            elif event == cv2.EVENT_RBUTTONDOWN and rects:
                hit = [i for i, (x1, y1, x2, y2) in enumerate(rects) if x1 <= px <= x2 and y1 <= py <= y2]
                if hit:
                    # Remove the smallest matching box around the cursor.
                    idx = min(hit, key=lambda i: (rects[i][2]-rects[i][0])*(rects[i][3]-rects[i][1]))
                    rects.pop(idx)
                else:
                    rects.pop()

        cv2.namedWindow(window)
        cv2.setMouseCallback(window, mouse)
        while True:
            view = cv2.resize(image, size)
            for x1, y1, x2, y2 in rects:
                cv2.rectangle(view, (round(x1*scale), round(y1*scale)), (round(x2*scale), round(y2*scale)), (0, 230, 100), 2)
            if drag["active"] and drag["start"] and drag["curr"]:
                cv2.rectangle(view, (round(drag["start"][0]*scale), round(drag["start"][1]*scale)),
                              (round(drag["curr"][0]*scale), round(drag["curr"][1]*scale)), (0, 220, 255), 2)
            cv2.putText(view, f"{path.name}  boxes: {len(rects)}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("c"), ord("C")):
                rects.clear()
            elif key in (ord("n"), ord("N")):
                lines = []
                for x1, y1, x2, y2 in rects:
                    box = clipped_box(x1, y1, x2-x1, y2-y1, w, h)
                    if box:
                        lines.append(yolo_line(box, w, h))
                out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                break
            elif key in (ord("s"), ord("S")):
                break
            elif key in (ord("q"), ord("Q"), 27):
                cv2.destroyAllWindows()
                return
    cv2.destroyAllWindows()


def labelme(a):
    records = []
    for p in sorted(Path(a.json_dir).rglob("*.json")):
        item = json.loads(p.read_text(encoding="utf-8-sig"))
        image = (p.parent/item["imagePath"]).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        pts = [s["points"][0] for s in item.get("shapes", [])
               if s.get("shape_type") == "point" and s.get("label") in ("head", "person_head")]
        records.append({"image": str(image), "points": pts, "group": a.group})
    if not records:
        raise ValueError("No LabelMe JSON files")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r)+"\n")


def split(a):
    from .density_train import read_manifest
    records = [r for p in a.input for r in read_manifest(p)]
    if len({r["image"] for r in records}) != len(records):
        raise ValueError("Duplicate images across manifests")
    if a.by == "group":
        groups = sorted({r["group"] for r in records})
        if len(groups) < 3:
            raise ValueError("Three independent groups are required")
        random.Random(a.seed).shuffle(groups)
        n = max(1, round(len(groups)*.15))
        assignment = {g: "val" if i < n else "test" if i < 2*n else "train" for i, g in enumerate(groups)}
        splits = {s: [r for r in records if assignment[r["group"]] == s] for s in ("train", "val", "test")}
    else:
        if len({r["group"] for r in records}) != 1:
            raise ValueError("Time split requires one group")
        def frame_num(r):
            m = re.search(r"(\d+)$", Path(r["image"]).stem)
            if not m:
                raise ValueError("Time split requires numbered frame filenames")
            return int(m[1])
        records.sort(key=frame_num)
        if a.gap < 0:
            raise ValueError("Gap cannot be negative")
        n = max(1, round(len(records)*.15))
        k = len(records)-2*n
        if k <= a.gap or n <= a.gap:
            raise ValueError("Too few frames for the requested gap")
        splits = {"train": records[:k-a.gap], "val": records[k:k+n-a.gap], "test": records[k+n:]}
    if any(not rs for rs in splits.values()):
        raise ValueError("Empty split")
    root = empty_output(a.out)
    for s, rs in splits.items():
        with (root/f"{s}.jsonl").open("w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r)+"\n")
    print({s: len(rs) for s, rs in splits.items()})


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--video", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--every", type=float, default=2)
    e.add_argument("--limit", type=int, default=0)
    e.set_defaults(func=extract)
    l = sub.add_parser("label")
    l.add_argument("--images", required=True)
    l.add_argument("--out", required=True)
    l.add_argument("--group", required=True)
    l.set_defaults(func=label)
    b = sub.add_parser("boxes")
    b.add_argument("--images", required=True)
    b.add_argument("--out", required=True, help="Output directory for YOLO .txt label files")
    b.add_argument("--labels", help="Optional existing YOLO labels directory to inspect and edit")
    b.add_argument("--class-id", type=int, default=0)
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=boxes)
    m = sub.add_parser("labelme")
    m.add_argument("--json-dir", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--group", required=True)
    m.set_defaults(func=labelme)
    s = sub.add_parser("split")
    s.add_argument("--input", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--by", choices=("group", "time"), default="group")
    s.add_argument("--gap", type=int, default=2)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=split)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
