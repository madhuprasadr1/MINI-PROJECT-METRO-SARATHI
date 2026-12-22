import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from metro_sarathi.annotate import split as annotate_split
from metro_sarathi.core import load_station
from metro_sarathi.density_train import density_target, PointDataset
from metro_sarathi.evaluate import load_eval_records
from metro_sarathi.models import BoxTracker, DensityStudent, Detector, peak_points, point_density
from metro_sarathi.prepare import clipped_box, yolo_line
from metro_sarathi.pseudo_points import load_items
from metro_sarathi.reannotate import filter_boxes, nms_boxes, tile_grid
from metro_sarathi.run import LineCounter, Pipeline, point_zone, zone_masks


class PipelineTests(unittest.TestCase):
    def test_boxes_and_mass(self):
        box = clipped_box(-2, 1, 6, 8, 10, 10)
        self.assertEqual(box, (0, 1, 4, 9))
        self.assertEqual(len(yolo_line(box, 10, 10).split()), 5)
        target = density_target(64, 64, [(0, 0), (63, 63), (32, 32)])
        self.assertAlmostEqual(float(target.sum()), 3, places=5)
        self.assertAlmostEqual(float(point_density((64, 64), [(0, 0), (63, 63)]).sum()), 2, places=5)

    def test_peak_and_student(self):
        a = np.zeros((10, 10), np.float32)
        a[2, 3], a[7, 8] = .8, .9
        self.assertEqual(len(peak_points(a)), 2)
        with torch.inference_mode():
            output = DensityStudent().eval()(torch.zeros(1, 3, 64, 96))
        self.assertEqual(tuple(output.shape), (1, 1, 16, 24))
        self.assertTrue(bool((output >= 0).all()))

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"image.jpg"
            Image.new("RGB", (90, 70)).save(path)
            ds = PointDataset([{"image": str(path), "points": [[20, 20], [40, 30]]}], 64, train=False)
            image, target, mask, count, weight = ds[0]
            self.assertEqual(count, 2)
            self.assertAlmostEqual(float(target.sum()), 2, places=5)
            self.assertEqual(image.shape[1] % 32, 0)

    def test_zone_and_flow(self):
        zones = [{"id": "a", "polygon": [[0,0],[.5,0],[.5,1],[0,1]]},
                 {"id": "b", "polygon": [[.5,0],[1,0],[1,1],[.5,1]]}]
        masks = zone_masks(zones, 100, 100)
        self.assertEqual(point_zone(masks, 75, 20, 100, 100), "b")
        lines = LineCounter([{"id": "l", "a": [.1, .5], "b": [.9, .5]}])
        lines.update([{"id": 1, "anchor": (50, 35)}], 100, 100, 0)
        lines.update([{"id": 1, "anchor": (50, 65)}], 100, 100, 1)
        self.assertEqual(sum(lines.counts["l"]), 1)

    def test_auto_transition_runs_density_lazily(self):
        class FakeDetector:
            def __init__(self, n):
                self.n = n

            def predict(self, frame, track=True):
                return [{"box": (10, 10, 20, 20), "score": 0.9, "id": i, "anchor": (50, 50)}
                        for i in range(self.n)]

        class FakeDensity:
            def __init__(self):
                self.calls = 0

            def predict(self, frame):
                self.calls += 1
                return [(50.0, 50.0)] * 25

        cfg = {"station": "TEST", "zones": [
            {"id": "z1", "capacity": 50, "area_m2": 10, "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}
        ]}
        args = argparse.Namespace(
            mode="auto", detector="unused", density_kind="fidtm", density_weights="unused",
            device="cpu", density_device="cpu", detector_size=64, density_size=64,
            conf=0.25, anchor="foot", threshold=0.8, margin=0.15, alpha=1.0,
            probe_interval=5.0, calibration=None, density_overlay=False)
        pipe = Pipeline.__new__(Pipeline)
        pipe.args, pipe.config = args, cfg
        pipe.detector = FakeDetector(2)
        pipe.density = FakeDensity()
        pipe.calibration = {}
        from metro_sarathi.core import Router, ZoneState
        pipe.states = {"z1": ZoneState()}
        pipe.routers = {"z1": Router(0.8, 0.15)}
        pipe.lines = LineCounter([])
        pipe.shape, pipe.masks, pipe.last_probe = None, {}, -float("inf")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        # First frame probes density (count=25 -> density 2.5 -> mode=density).
        e1, _, _ = pipe.process(frame, 0.0)
        self.assertEqual(e1[0]["mode"], "density")
        self.assertEqual(pipe.density.calls, 1)
        # Simulate router back in detector mode with recent probe, then sudden spike.
        pipe.routers["z1"].mode = "detector"
        pipe.detector.n = 20  # 20 / 10 = 2.0 > 0.95 triggers switch to density
        e2, _, _ = pipe.process(frame, 0.2)
        self.assertEqual(e2[0]["mode"], "density")
        self.assertEqual(e2[0]["raw_count"], 25.0)
        self.assertEqual(pipe.density.calls, 2)

    def test_time_split_gap_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            img_dir = root / "imgs"
            img_dir.mkdir()
            rows = []
            for i in range(15):
                p = img_dir / f"frame_{i:04d}.jpg"
                Image.new("RGB", (32, 32)).save(p)
                rows.append(json.dumps({"image": str(p), "points": [], "group": "g1"}))
            manifest = root / "m.jsonl"
            manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Too few frames for the requested gap"):
                annotate_split(argparse.Namespace(input=[str(manifest)], out=str(root / "out"),
                                                  by="time", gap=2, seed=42))

    def test_eval_and_pseudo_counts_csv_and_full_frame_config(self):
        cfg = load_station(Path(__file__).resolve().parents[1] / "config" / "full_frame.json")
        self.assertEqual(len(cfg["zones"]), 1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            img = root / "cam1_0001.jpg"
            Image.new("RGB", (32, 32)).save(img)
            drawn = root / "drawn"
            drawn.mkdir()
            Image.new("RGB", (32, 32)).save(drawn / "cam1_0001.jpg")
            csv_path = root / "counts.csv"
            csv_path.write_text(f"image,group,split,count,category\n{img},cam1,test,4,Platform\n", encoding="utf-8")
            recs = load_eval_records(counts_csv=csv_path, split="test")
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["truth"], 4.0)
            self.assertEqual(recs[0]["category"], "Platform")
            items_csv = load_items(argparse.Namespace(counts_csv=str(csv_path), split="test", images=None))
            self.assertEqual(items_csv, [(img.resolve(), "cam1")])
            items_dir = load_items(argparse.Namespace(counts_csv=None, split=None, images=str(root)))
            self.assertEqual(items_dir, [(img.resolve(), "cam1")])

    def test_reannotate_nms_tiling_and_fidtm_filter(self):
        boxes, scores = nms_boxes([(10, 10, 100, 200), (12, 12, 98, 198), (200, 50, 260, 190)],
                                  [0.9, 0.7, 0.8], iou_thresh=0.6)
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(scores[0], 0.9, places=5)
        tiles = tile_grid(1200, 800, overlap=0.2)
        self.assertEqual(len(tiles), 4)
        # Keep high-conf box without head, keep low-conf box with head, drop low-conf/oversized hallucination without head.
        kept, kept_scores, dropped = filter_boxes(
            [(10, 10, 80, 150), (100, 20, 180, 180), (200, 20, 280, 180), (300, 300, 950, 950)],
            [0.85, 0.35, 0.35, 0.65],
            [(140.0, 45.0)],
            w=1000, h=1000, verify_conf=0.50,
        )
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept_scores[0], 0.85, places=5)
        self.assertAlmostEqual(kept_scores[1], 0.35, places=5)
        self.assertEqual(dropped, 2)

    def test_detector_iou_tracker_preserves_all_boxes(self):
        trk = BoxTracker()
        ids1 = trk.assign([(10, 10, 50, 90), (100, 10, 140, 90)])
        self.assertEqual(ids1, [1, 2])
        # Second frame: box 1 shifted slightly, box 2 unchanged, box 3 newly entered.
        ids2 = trk.assign([(12, 12, 52, 92), (100, 10, 140, 90), (200, 20, 240, 100)])
        self.assertEqual(ids2, [1, 2, 3])
        trk.reset()
        self.assertEqual(trk._next_id, 1)
        self.assertEqual(trk._tracks, {})


if __name__ == "__main__":
    unittest.main()
