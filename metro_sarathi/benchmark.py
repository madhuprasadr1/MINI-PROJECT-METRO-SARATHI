"""Measure count accuracy and inference time for multiple local runtimes."""
import argparse
import gc
import json
from pathlib import Path
import time

from .core import error_metrics
from .evaluate import load_eval_records, percentile


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="Head-point JSONL manifest")
    src.add_argument("--counts-csv", help="CSV with image,split,count columns (e.g. data/processed/metro/counts.csv)")
    p.add_argument("--split", default="test", help="Split filter when using --counts-csv")
    p.add_argument("--kind", choices=("detector", "fidtm", "student"), required=True)
    p.add_argument("--anchor", choices=("auto", "foot", "center"), default="auto")
    p.add_argument("--variant", action="append", required=True, help="name=checkpoint_path")
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--tile-size", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="runs/benchmark.json")
    a = p.parse_args()
    from .density_train import read_image
    from .models import Detector, FIDTM, StudentPredictor
    if a.limit < 0 or a.size < 1 or a.tile_size < 0:
        p.error("Invalid limit, size, or tile-size")
    records = load_eval_records(a.manifest, a.counts_csv, a.split)
    if a.limit > 0:
        records = records[:a.limit]
    anchor = ("foot" if a.counts_csv else "center") if a.anchor == "auto" else a.anchor
    report = {}
    for variant in a.variant:
        if "=" not in variant:
            p.error(f"Variant must be name=checkpoint_path: {variant}")
        name, path = variant.split("=", 1)
        if name in report:
            raise ValueError("Duplicate variant name")
        if a.kind == "detector":
            model = Detector(path, a.device, a.size, anchor=anchor)
        elif a.kind == "fidtm":
            model = FIDTM(path, a.device, a.size, a.tile_size)
        else:
            provider = "tensorrt" if name == "trt" else "auto"
            model = StudentPredictor(path, a.device, a.size, provider)
        def predict(frame):
            result = model.predict(frame, track=False) if a.kind == "detector" else model.predict(frame)
            return float(result.sum()) if a.kind == "student" else len(result)
        predict(read_image(records[0]["image"]))
        actual, counts, times = [], [], []
        for r in records:
            image = read_image(r["image"])
            start = time.perf_counter()
            count = predict(image)
            times.append((time.perf_counter()-start)*1000)
            actual.append(r["truth"])
            counts.append(count)
        report[name] = {**error_metrics(actual, counts), "images": len(actual),
                        "p50_ms": percentile(times, .5), "p95_ms": percentile(times, .95)}
        del model
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
