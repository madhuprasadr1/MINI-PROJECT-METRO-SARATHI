"""Re-annotate CrowdHuman images cleanly with high-res tiled YOLO26 + FIDTM verification."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .density_train import read_image
from .prepare import IMAGE_EXTS, clipped_box, link_image, write_yaml, yolo_line


def box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
    areas_b = np.maximum(1e-9, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / np.maximum(1e-9, area_a + areas_b - inter)


def nms_boxes(boxes, scores, iou_thresh=0.60):
    if not boxes:
        return [], []
    arr = np.asarray(boxes, dtype=np.float32)
    sc = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-sc)
    keep = []
    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)
        if len(order) == 1:
            break
        ious = box_iou(arr[idx], arr[order[1:]])
        order = order[1:][ious < iou_thresh]
    return [tuple(map(float, arr[i])) for i in keep], [float(sc[i]) for i in keep]


def tile_grid(w, h, overlap=0.2):
    tw = min(w, max(1, round(w * (0.5 + overlap / 2))))
    th = min(h, max(1, round(h * (0.5 + overlap / 2))))
    xs = [0] if tw >= w else [0, w - tw]
    ys = [0] if th >= h else [0, h - th]
    tiles = []
    for y0 in ys:
        for x0 in xs:
            x1, y1 = x0 + tw, y0 + th
            tiles.append((x0, y0, x1, y1, (x0 > 0, y0 > 0, x1 < w, y1 < h)))
    return tiles


def predict_person_boxes(model, frame, imgsz=960, conf=0.25, device="0", tiled=True, min_tile_side=800, half=False):
    h, w = frame.shape[:2]
    use_fp16 = half and str(device) != "cpu"
    extra = {"quantize": 16} if use_fp16 else {}
    full_res = model.predict(source=frame, imgsz=imgsz, conf=conf, classes=[0],
                             max_det=1000, device=device, verbose=False, **extra)[0]
    full_boxes, full_scores = [], []
    if full_res.boxes is not None and len(full_res.boxes):
        for b, s in zip(full_res.boxes.xyxy.cpu().tolist(), full_res.boxes.conf.cpu().tolist()):
            clipped = clipped_box(b[0], b[1], b[2] - b[0], b[3] - b[1], w, h)
            if clipped:
                full_boxes.append(clipped)
                full_scores.append(float(s))

    if not tiled or max(w, h) < min_tile_side:
        return nms_boxes(full_boxes, full_scores)

    tiles = tile_grid(w, h)
    crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1, _ in tiles]
    tile_res = model.predict(source=crops, imgsz=imgsz, conf=conf, classes=[0],
                             max_det=1000, device=device, verbose=False, **extra)
    all_boxes = list(full_boxes)
    all_scores = list(full_scores)
    full_arr = np.asarray(full_boxes, dtype=np.float32) if full_boxes else None
    margin = 24.0
    for (x0, y0, x1, y1, cuts), res in zip(tiles, tile_res):
        if res.boxes is None or not len(res.boxes):
            continue
        tw, th = x1 - x0, y1 - y0
        cut_l, cut_t, cut_r, cut_b = cuts
        for b, s in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
            bx1, by1, bx2, by2 = b
            touches_cut = ((cut_l and bx1 <= margin) or (cut_t and by1 <= margin) or
                           (cut_r and bx2 >= tw - margin) or (cut_b and by2 >= th - margin))
            gbox = clipped_box(bx1 + x0, by1 + y0, bx2 - bx1, by2 - by1, w, h)
            if not gbox:
                continue
            if full_arr is not None:
                # Drop clipped or truncated tile boxes already covered by a full-frame person box.
                ix1 = np.maximum(gbox[0], full_arr[:, 0])
                iy1 = np.maximum(gbox[1], full_arr[:, 1])
                ix2 = np.minimum(gbox[2], full_arr[:, 2])
                iy2 = np.minimum(gbox[3], full_arr[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                g_area = max(1e-9, (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]))
                ios = inter / g_area
                best = int(np.argmax(ios))
                if ios[best] >= 0.70:
                    fh = max(1.0, float(full_arr[best, 3] - full_arr[best, 1]))
                    same_head = abs(gbox[1] - float(full_arr[best, 1])) <= 0.15 * fh
                    if touches_cut or same_head:
                        continue
            all_boxes.append(gbox)
            all_scores.append(float(s))
    return nms_boxes(all_boxes, all_scores)


def filter_boxes(boxes, scores, heads, w, h, verify_conf=0.50, max_area_frac=0.35):
    if not boxes:
        return [], [], 0
    img_area = max(1.0, float(w * h))
    pts = np.asarray(heads, dtype=np.float32) if heads else None
    kept_boxes, kept_scores = [], []
    dropped_fp = 0
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 10:
            dropped_fp += 1
            continue
        area_frac = (bw * bh) / img_area
        if pts is None:
            if area_frac > max_area_frac and score < max(verify_conf, 0.55):
                dropped_fp += 1
                continue
            kept_boxes.append(box)
            kept_scores.append(score)
            continue
        has_head = False
        if len(pts):
            ux1, ux2 = x1 - 0.1 * bw, x2 + 0.1 * bw
            uy1, uy2 = y1 - 0.1 * bh, y1 + 0.65 * bh
            has_head = bool(np.any((pts[:, 0] >= ux1) & (pts[:, 0] <= ux2) &
                                   (pts[:, 1] >= uy1) & (pts[:, 1] <= uy2)))
        if area_frac > max_area_frac:
            if score >= max(verify_conf, 0.55) and has_head:
                kept_boxes.append(box)
                kept_scores.append(score)
            else:
                dropped_fp += 1
        elif score >= verify_conf or has_head:
            kept_boxes.append(box)
            kept_scores.append(score)
        else:
            dropped_fp += 1
    return kept_boxes, kept_scores, dropped_fp


def draw_preview(frame, boxes, scores, heads, out_path):
    view = frame.copy()
    for (x1, y1, x2, y2), s in zip(boxes, scores):
        cv2.rectangle(view, (round(x1), round(y1)), (round(x2), round(y2)), (0, 220, 90), 2)
        cv2.putText(view, f"{s:.2f}", (round(x1), max(12, round(y1) - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 90), 1)
    for hx, hy in (heads or []):
        cv2.circle(view, (round(hx), round(hy)), 3, (0, 200, 255), -1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", view)
    if ok:
        encoded.tofile(str(out_path))


def reannotate_dataset(args):
    from ultralytics import YOLO
    from .models import FIDTM

    src = Path(args.source)
    out = Path(args.output).resolve()
    if out.exists() and not args.resume and any(p.name != ".gitkeep" for p in out.iterdir()):
        raise ValueError(f"Output must be empty (or pass --resume): {out}")
    out.mkdir(parents=True, exist_ok=True)

    detector = YOLO(args.weights)
    fidtm = None if args.no_fidtm else FIDTM(args.fidtm_weights, args.device, args.fidtm_size, args.fidtm_tile)
    splits = []
    report = {}

    for split in ("train", "val", "test"):
        idir = src / split / "images"
        if not idir.is_dir():
            if split != "test":
                raise FileNotFoundError(f"Expected image folder: {idir}")
            continue
        splits.append(split)
        images = sorted(p for p in idir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if args.limit > 0:
            images = images[:args.limit]

        status_path = out / f".status_{split}.jsonl"
        done = {}
        if args.resume and status_path.is_file():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["stem"]] = rec

        heads_path = out / f"heads_{split}.jsonl"
        if not args.resume and heads_path.exists():
            heads_path.unlink()

        stats = {
            "total_images": len(images),
            "kept_detector": 0,
            "skipped_empty": 0,
            "skipped_low_coverage": 0,
            "total_boxes": 0,
            "dropped_fp": 0,
            "total_heads": 0,
        }
        for rec in done.values():
            stats["kept_detector"] += int(rec["kept"])
            stats["skipped_empty"] += int(rec["reason"] == "empty")
            stats["skipped_low_coverage"] += int(rec["reason"] == "low_coverage")
            stats["total_boxes"] += rec["boxes"]
            stats["dropped_fp"] += rec["dropped_fp"]
            stats["total_heads"] += rec["heads"]

        previews_left = max(0, args.preview_n - len(done))
        with status_path.open("a", encoding="utf-8") as sf, heads_path.open("a", encoding="utf-8") as hf:
            for idx, img_path in enumerate(images, 1):
                if img_path.stem in done:
                    continue
                frame = read_image(img_path)
                h, w = frame.shape[:2]
                heads = fidtm.predict(frame) if fidtm is not None else None
                raw_boxes, raw_scores = predict_person_boxes(
                    detector, frame, imgsz=args.size, conf=args.conf,
                    device=args.device, tiled=not args.no_tiles, half=not args.fp32,
                )
                boxes, scores, dropped_fp = filter_boxes(
                    raw_boxes, raw_scores, heads, w, h, verify_conf=args.verify_conf
                )
                n_heads = len(heads) if heads is not None else 0
                if heads is not None:
                    hf.write(json.dumps({
                        "image": str(img_path.resolve()),
                        "points": [[float(x), float(y)] for x, y in heads],
                        "group": img_path.stem,
                        "source": "fidtm_teacher",
                    }) + "\n")

                reason = "kept"
                keep_det = True
                if not boxes:
                    keep_det, reason = False, "empty"
                elif (heads is not None and n_heads >= args.coverage_min_heads
                      and (len(boxes) / n_heads) < args.min_coverage):
                    keep_det, reason = False, "low_coverage"

                if keep_det:
                    lines = [yolo_line(b, w, h) for b in boxes]
                    link_image(img_path.resolve(), out / "images" / split / img_path.name)
                    lbl_path = out / "labels" / split / (img_path.stem + ".txt")
                    lbl_path.parent.mkdir(parents=True, exist_ok=True)
                    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    if previews_left > 0:
                        draw_preview(frame, boxes, scores, heads, out / "preview" / split / img_path.name)
                        previews_left -= 1

                stats["kept_detector"] += int(keep_det)
                stats["skipped_empty"] += int(reason == "empty")
                stats["skipped_low_coverage"] += int(reason == "low_coverage")
                stats["total_boxes"] += len(boxes) if keep_det else 0
                stats["dropped_fp"] += dropped_fp
                stats["total_heads"] += n_heads
                sf.write(json.dumps({
                    "stem": img_path.stem, "kept": keep_det, "reason": reason,
                    "boxes": len(boxes) if keep_det else 0, "dropped_fp": dropped_fp, "heads": n_heads,
                }) + "\n")

                if idx % 100 == 0 or idx == len(images):
                    sf.flush()
                    hf.flush()
                    avg_b = stats["total_boxes"] / max(1, stats["kept_detector"])
                    print(f"[{split} {idx}/{len(images)}] kept={stats['kept_detector']} "
                          f"low_cov={stats['skipped_low_coverage']} avg_boxes={avg_b:.2f}", flush=True)

        stats["mean_boxes_per_kept_image"] = stats["total_boxes"] / max(1, stats["kept_detector"])
        stats["mean_heads_per_image"] = stats["total_heads"] / max(1, stats["total_images"])
        report[split] = stats

    write_yaml(out, splits)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/raw/crowdhuman/dataset")
    p.add_argument("--output", default="data/processed/crowdhuman_clean")
    p.add_argument("--weights", default="yolo26x.pt", help="High-capacity teacher detector weights")
    p.add_argument("--fidtm-weights", default="models/fidtm/ShanghaiB/model_best.pth")
    p.add_argument("--no-fidtm", action="store_true", help="Skip FIDTM head-peak verification and head manifest export")
    p.add_argument("--size", type=int, default=960, help="Detector inference size per pass/tile")
    p.add_argument("--fidtm-size", type=int, default=960)
    p.add_argument("--fidtm-tile", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--verify-conf", type=float, default=0.50, help="Confidence above which boxes are kept without a matching FIDTM head")
    p.add_argument("--min-coverage", type=float, default=0.30, help="Drop dense images from YOLO when boxes/heads falls below this ratio")
    p.add_argument("--coverage-min-heads", type=int, default=15)
    p.add_argument("--no-tiles", action="store_true", help="Disable 2x2 overlapping tile pass")
    p.add_argument("--fp32", action="store_true", help="Disable FP16 inference on GPU")
    p.add_argument("--device", default="0")
    p.add_argument("--preview-n", type=int, default=20, help="Save N drawn preview images per split")
    p.add_argument("--limit", type=int, default=0, help="Optional cap per split for testing")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.size < 32 or a.fidtm_size < 32 or not 0 < a.conf <= 1 or not 0 <= a.min_coverage <= 1 or a.limit < 0:
        p.error("Invalid reannotation parameters")
    reannotate_dataset(a)


if __name__ == "__main__":
    main()
