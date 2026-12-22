"""Collect per-zone model features and truth from a held-out manifest or counts CSV."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="Held-out head-point JSONL manifest")
    src.add_argument("--counts-csv", help="CSV with image,group,split,count (requires a 1-zone config)")
    p.add_argument("--split", default="val", help="Split filter when using --counts-csv")
    p.add_argument("--config", default="config/station.json")
    p.add_argument("--detector", required=True)
    p.add_argument("--density-weights", required=True)
    p.add_argument("--density-kind", choices=("fidtm", "student"), default="fidtm")
    p.add_argument("--anchor", choices=("foot", "center"), default="center")
    p.add_argument("--device", default="auto")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--density-size", type=int, default=0)
    p.add_argument("--tile-size", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from .core import load_station
    from .density_train import read_image, read_manifest
    from .run import Pipeline, point_zone
    a.mode, a.detector_size, a.density_size = "auto", a.size, a.density_size or a.size
    a.density_device, a.calibration = None, None
    a.threshold, a.margin, a.alpha, a.probe_interval = .8, .15, 1.0, 1.0
    config = load_station(a.config)
    if a.counts_csv and len(config["zones"]) != 1:
        p.error("--counts-csv provides one whole-image count and requires a single-zone config (e.g. config/full_frame.json)")
    pipe = Pipeline(a, config)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.manifest:
        rows_iter = read_manifest(a.manifest)
    else:
        csv_path = Path(a.counts_csv).resolve()
        rows_iter = []
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if a.split and r.get("split") != a.split:
                    continue
                img = Path(r["image"])
                img = (csv_path.parent / img).resolve() if not img.is_absolute() else img.resolve()
                rows_iter.append({"image": str(img), "group": r.get("group") or str(img),
                                  "count": float(r["count"])})
        if not rows_iter:
            raise ValueError(f"No calibration rows in {csv_path} for split={a.split!r}")
    with out.open("w" if a.overwrite else "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["station", "zone", "group", "image",
                                              "raw_det", "raw_density", "foreground", "truth"])
        writer.writeheader()
        for r in rows_iter:
            frame = read_image(r["image"])
            h, w = frame.shape[:2]
            events, _, _ = pipe.process(frame, 0, still=True)
            if "points" in r:
                truth = {z["id"]: 0 for z in config["zones"]}
                for x, y in r["points"]:
                    zone = point_zone(pipe.masks, x, y, h, w)
                    if zone:
                        truth[zone] += 1
            else:
                truth = {config["zones"][0]["id"]: r["count"]}
            for e in events:
                writer.writerow({"station": e["station"], "zone": e["zone"],
                    "group": r.get("group", r["image"]), "image": r["image"],
                    "raw_det": e["raw_det"], "raw_density": e["raw_density"],
                    "foreground": e["foreground"], "truth": truth[e["zone"]]})
    print("Wrote", out)


if __name__ == "__main__":
    main()
