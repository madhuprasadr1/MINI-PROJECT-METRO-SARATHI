"""Compare detector, density and routed counts on a labelled manifest or counts CSV."""
import argparse
import csv
import json
from pathlib import Path
import time

from .core import error_metrics, Router


def percentile(values, fraction):
    vals = sorted(values)
    return vals[min(len(vals)-1, round((len(vals)-1)*fraction))]


def load_eval_records(manifest=None, counts_csv=None, split="test"):
    if manifest:
        from .density_train import read_manifest
        return [{"image": r["image"], "truth": len(r["points"]), "category": r.get("category")}
                for r in read_manifest(manifest)]
    csv_path = Path(counts_csv).resolve()
    records = []
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if split and row.get("split") != split:
                continue
            img = Path(row["image"])
            img = (csv_path.parent / img).resolve() if not img.is_absolute() else img.resolve()
            if not img.is_file():
                raise FileNotFoundError(img)
            records.append({"image": str(img), "truth": float(row["count"]),
                            "category": row.get("category") or row.get("group")})
    if not records:
        raise ValueError(f"No evaluation rows in {csv_path} for split={split!r}")
    return records


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="Head-point JSONL manifest")
    src.add_argument("--counts-csv", help="CSV with image,split,count columns (e.g. data/processed/metro/counts.csv)")
    p.add_argument("--split", default="test", help="Split filter when using --counts-csv")
    p.add_argument("--detector", help="Optional YOLO detector checkpoint")
    p.add_argument("--anchor", choices=("auto", "foot", "center"), default="auto")
    p.add_argument("--density-weights", required=True)
    p.add_argument("--density-kind", choices=("fidtm", "student"), default="fidtm")
    p.add_argument("--ort-provider", choices=("auto", "cpu", "cuda", "tensorrt"), default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--density-size", type=int, default=0, help="Optional density input size (defaults to --size)")
    p.add_argument("--tile-size", type=int, default=0, help="Optional overlapping FIDTM tiles")
    p.add_argument("--area-m2", type=float, required=True, help="Assumed area per image for router experiment")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="runs/evaluation")
    a = p.parse_args()
    if a.area_m2 <= 0 or a.size < 1 or a.tile_size < 0 or a.limit < 0:
        p.error("Invalid evaluation parameters")
    from .models import Detector, FIDTM, StudentPredictor
    from .density_train import read_image
    anchor = ("foot" if a.counts_csv else "center") if a.anchor == "auto" else a.anchor
    detector = Detector(a.detector, a.device, a.size, anchor=anchor) if a.detector else None
    den_size = a.density_size or a.size
    if a.density_kind == "fidtm":
        density = FIDTM(a.density_weights, a.device, den_size, a.tile_size)
    else:
        density = StudentPredictor(a.density_weights, a.device, den_size, a.ort_provider)
    records = load_eval_records(a.manifest, a.counts_csv, a.split)
    if a.limit > 0:
        records = records[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        frame = read_image(r["image"])
        det = det_ms = None
        if detector is not None:
            start = time.perf_counter()
            det = len(detector.predict(frame, track=False))
            det_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        prediction = density.predict(frame)
        den = len(prediction) if a.density_kind == "fidtm" else float(prediction.sum())
        den_ms = (time.perf_counter()-start)*1000
        row = {"image": r["image"], "category": r["category"] or "", "truth": r["truth"],
               "density": den, "density_ms": den_ms}
        if det is not None:
            # Independent images start with the detector state.
            mode = Router(a.threshold, a.margin).update(max(det, den)/a.area_m2)
            row.update({"detector": det, "routed": den if mode == "density" else det,
                        "mode": mode, "detector_ms": det_ms})
        rows.append(row)
    with (out/"counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    keys = ("detector", "density", "routed") if detector is not None else ("density",)
    subsets = [("all", rows)]
    for name, subset in [("sparse", [r for r in rows if r["truth"] < 50]),
                         ("medium", [r for r in rows if 50 <= r["truth"] < 200]),
                         ("dense", [r for r in rows if r["truth"] >= 200])]:
        subsets.append((name, subset))
    categories = sorted({r["category"] for r in rows if r["category"]})
    if len(categories) > 1 and len(categories) <= 20:
        for cat in categories:
            subsets.append((f"cat:{cat}", [r for r in rows if r["category"] == cat]))
    report = {}
    for name, subset in subsets:
        if not subset:
            continue
        actual = [r["truth"] for r in subset]
        report[name] = {"n": len(subset), **{
            key: error_metrics(actual, [r[key] for r in subset]) for key in keys}}
    timing_keys = ("detector_ms", "density_ms") if detector is not None else ("density_ms",)
    report["timing_ms"] = {key: {"p50": percentile([r[key] for r in rows], .5),
                                 "p95": percentile([r[key] for r in rows], .95)}
                           for key in timing_keys}
    (out/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
