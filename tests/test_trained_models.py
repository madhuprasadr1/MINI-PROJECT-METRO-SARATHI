"""Integration & output-verification test suite covering all trained checkpoints and output types."""
import csv
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from metro_sarathi.bmrcl import evaluate_passenger_journey, forecast_station_horizons, load_bmrcl_artifact
from metro_sarathi.calibrate import apply_calibration
from metro_sarathi.core import load_station
from metro_sarathi.density_train import read_image
from metro_sarathi.forecast import forecast_latest, load_forecaster
from metro_sarathi.models import Detector, FIDTM, StudentPredictor, point_density
from metro_sarathi.network import read_csv
from metro_sarathi.run import Pipeline, draw
from metro_sarathi.service import Core, Event, Store

ROOT = Path(__file__).resolve().parents[1]


class TrainedModelArtifactsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_sparse = read_image(ROOT / "data/demo-input/coach2.jpeg")
        cls.sample_platform = read_image(ROOT / "data/demo-input/platform2.jpg")
        cls.sample_packed = read_image(ROOT / "data/demo-input/coach5.jpg")
        cls.sample_empty = read_image(ROOT / "data/demo-input/coach6.png")
        cap = cv2.VideoCapture(str(ROOT / "data/demo-input/stairs1.mp4"))
        ok, fr = cap.read()
        cap.release()
        if not ok or fr is None:
            raise RuntimeError("Could not read dense sample frame from data/demo-input/stairs1.mp4")
        cls.sample_dense = fr

    def test_all_trained_detectors_pt_and_onnx(self):
        det_specs = [
            ("crowd_s_best.pt", ROOT / "models/detector/crowd_s_best.pt"),
            ("metro_best.pt", ROOT / "models/detector/metro_best.pt"),
            ("metro_best.onnx", ROOT / "runs/export/detector/onnx_fp32/metro_best.onnx"),
        ]
        for label, wpath in det_specs:
            self.assertTrue(wpath.is_file(), f"Missing trained detector artifact: {wpath}")
            det = Detector(wpath, device="auto", size=640, confidence=0.20, anchor="foot")
            items = det.predict(self.sample_platform, track=False)
            h, w = self.sample_platform.shape[:2]
            self.assertGreaterEqual(len(items), 5, f"{label} expected detections on platform2.jpg")
            for item in items:
                x1, y1, x2, y2 = item["box"]
                self.assertTrue(0.0 <= x1 < x2 <= w + 1.0)
                self.assertTrue(0.0 <= y1 < y2 <= h + 1.0)
                self.assertTrue(0.0 < item["score"] <= 1.0)

        # CrowdHuman dense-recall detector must catch dense crowds and avoid false alarms on empty coaches.
        dense_det = Detector(ROOT / "models/detector/crowd_s_best.pt", device="auto", size=640, confidence=0.20)
        packed_items = dense_det.predict(self.sample_dense, track=False)
        empty_items = dense_det.predict(self.sample_empty, track=False)
        self.assertGreaterEqual(len(packed_items), 35)
        self.assertLessEqual(len(empty_items), 1)

    def test_trained_density_students_pth_onnx_and_parity(self):
        stu_crowd_p = ROOT / "models/student_crowd/best.pth"
        stu_metro_p = ROOT / "models/student/best.pth"
        stu_onnx_p = ROOT / "models/student/best.onnx"
        for p in (stu_crowd_p, stu_metro_p, stu_onnx_p):
            self.assertTrue(p.is_file(), f"Missing trained student artifact: {p}")

        stu_crowd = StudentPredictor(stu_crowd_p, device="auto", max_side=640)
        stu_metro = StudentPredictor(stu_metro_p, device="auto", max_side=640)
        stu_onnx = StudentPredictor(stu_onnx_p, device="auto", max_side=640)

        map_empty = stu_crowd.predict(self.sample_empty)
        map_sparse = stu_crowd.predict(self.sample_sparse)
        map_packed = stu_crowd.predict(self.sample_packed)
        map_dense = stu_crowd.predict(self.sample_dense)
        for m in (map_empty, map_sparse, map_packed, map_dense):
            self.assertTrue(np.isfinite(m).all())
            self.assertGreaterEqual(float(m.min()), 0.0)
        self.assertLess(float(map_empty.sum()), 1.0)
        self.assertGreater(float(map_packed.sum()), float(map_sparse.sum()))
        self.assertGreater(float(map_dense.sum()), float(map_packed.sum()) * 3.0)

        # PyTorch vs ONNX numerical parity check on trained metro student
        m_pth = stu_metro.predict(self.sample_packed)
        m_onnx = stu_onnx.predict(self.sample_packed)
        self.assertEqual(m_pth.shape, m_onnx.shape)
        self.assertLess(abs(float(m_pth.sum()) - float(m_onnx.sum())), 0.25)

    def test_supplied_fidtm_checkpoints_when_available(self):
        fidtm_paths = [
            ROOT / "models/fidtm/ShanghaiB/model_best.pth",
            ROOT / "models/fidtm/ShanghaiA/model_best_57.pth",
            ROOT / "models/fidtm/JHU/model_best_jhu.pth",
            ROOT / "models/fidtm/NWPU/model_best_nwpu.pth",
            ROOT / "models/fidtm/QNRF/model_best_qnrf.pth",
        ]
        available = [p for p in fidtm_paths if p.is_file()]
        if not available:
            self.skipTest("Large optional FIDTM HRNet checkpoints absent on lightweight checkout")
        for wpath in available:
            model = FIDTM(wpath, device="auto", max_side=640)
            pts = model.predict(self.sample_packed)
            self.assertGreater(len(pts), 0, f"FIDTM checkpoint produced zero heads on coach5.jpg: {wpath.name}")
            dmap = point_density(self.sample_packed.shape[:2], pts)
            self.assertAlmostEqual(float(dmap.sum()), float(len(pts)), delta=1.5)

    def test_trained_calibrations(self):
        for rel in ("models/calibration_metro.json", "models/calibration_metro_student.json"):
            cpath = ROOT / rel
            self.assertTrue(cpath.is_file(), f"Missing calibration file: {rel}")
            cal = json.loads(cpath.read_text(encoding="utf-8"))
            v_low = apply_calibration(cal, "DEMO", "scene", 5.0, 4.0, 0.05)
            v_high = apply_calibration(cal, "DEMO", "scene", 35.0, 80.0, 0.35)
            self.assertIsNotNone(v_low)
            self.assertIsNotNone(v_high)
            self.assertGreaterEqual(v_low, 0.0)
            self.assertGreater(v_high, v_low)

    def test_trained_bmrcl_and_minute_forecasters(self):
        bmrcl_p = ROOT / "models/forecast/bmrcl_forecast.joblib"
        syn_p = ROOT / "models/forecast/synthetic_demo.joblib"
        self.assertTrue(bmrcl_p.is_file())
        self.assertTrue(syn_p.is_file())

        art = load_bmrcl_artifact(bmrcl_p)
        self.assertIsNotNone(art)
        self.assertGreaterEqual(len(art["station_meta"]), 80)

        t_peak = datetime(2025, 9, 25, 9, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        hs = forecast_station_horizons(art, "Indiranagar", t_peak)
        self.assertEqual(len(hs), 4)
        for h in hs:
            self.assertGreaterEqual(h["pred_entries_hr"], 0.0)
            self.assertGreaterEqual(h["pred_exits_hr"], 0.0)
            self.assertTrue(0.10 <= h["alight_rate"] <= 0.65)

        cfg = load_station(ROOT / "config/station_channels.json")
        nodes = read_csv(ROOT / "data/raw/network/bengaluru_metro_nodes.csv")
        edges = read_csv(ROOT / "data/raw/network/bengaluru_metro_edges.csv")
        snap = {
            "station": "METRO_MAIN",
            "zones": [
                {"id": "platform_1", "kind": "platform", "capacity": 60, "stale": False, "event": {"count": 48, "level": "Crowded"}, "held_event": None},
                {"id": "platform_2", "kind": "platform", "capacity": 60, "stale": False, "event": {"count": 18, "level": "Less crowded"}, "held_event": None},
            ],
            "coaches": [
                {"id": f"coach_{i}", "capacity": 40, "load": (65 if i == 6 else 12 + i), "alight_rate": 0.25, "source": "camera"}
                for i in range(1, 7)
            ],
            "alerts": [],
        }
        pj = evaluate_passenger_journey(art, nodes, edges, cfg, snap, "Whitefield", "Majestic", hour=9, day_type="weekday")
        self.assertTrue(pj["bmrcl_model_trained"])
        self.assertEqual(len(pj["route"]["stations"]), 23)
        probs = pj["ebc_and_guidance"]["probabilities"]
        self.assertEqual(probs[0][-1], 0.0)  # overloaded coach_6 excluded
        self.assertAlmostEqual(sum(probs[0]), 1.0, places=4)

        s_art = load_forecaster(syn_p)
        start = datetime(2026, 1, 10, 8, 0, tzinfo=timezone.utc)
        series = {(start + timedelta(minutes=i)): (float(20 + i), 5.0) for i in range(12)}
        fc = forecast_latest(series, s_art)
        self.assertEqual(set(fc.keys()), {"5", "10", "15"})
        for h_k in ("5", "10", "15"):
            self.assertEqual(fc[h_k]["method"], "gradient_boosting")
            self.assertGreaterEqual(fc[h_k]["count"], 0.0)

    def test_all_output_modalities_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            cfg = load_station(ROOT / "config/station_channels.json")
            det = Detector(ROOT / "models/detector/crowd_s_best.pt", device="auto", size=640, confidence=0.20)
            den = StudentPredictor(ROOT / "models/student_crowd/best.pth", device="auto", max_side=640)
            zone_cfg = {"station": "METRO_MAIN", "zones": [dict(cfg["zones"][4])], "lines": []}
            args = SimpleNamespace(
                mode="auto", detector="models/detector/crowd_s_best.pt", density_kind="student",
                density_weights="models/student_crowd/best.pth", device="auto", density_device=None,
                detector_size=640, density_size=640, tile_size=0, ort_provider="auto", trt_cache=None,
                conf=0.20, anchor="foot", threshold=0.45, margin=0.10, alpha=0.45,
                probe_interval=1.0, calibration=None, density_overlay=True, headway=6.0,
            )
            pipe = Pipeline(args, zone_cfg, detector_model=det, density_model=den)

            # 1. Image + Heatmap + Event JSONL + Video MP4
            mp4_out = out_dir / "coach1_test.mp4"
            jpg_out = out_dir / "coach5_annotated.jpg"
            png_out = out_dir / "coach5_heat.png"
            jsonl_out = out_dir / "events.jsonl"
            json_out = out_dir / "snapshot.json"
            db_out = out_dir / "core.sqlite3"
            csv_out = out_dir / "counts.csv"

            evs_still, dets_still, heat_still = pipe.process(self.sample_packed, 0.0, still=True)
            vis_img = draw(self.sample_packed, zone_cfg, evs_still, dets_still, heat_still, True)
            ok_j, enc_j = cv2.imencode(".jpg", vis_img)
            self.assertTrue(ok_j)
            enc_j.tofile(str(jpg_out))
            self.assertTrue(jpg_out.read_bytes().startswith(b"\xff\xd8"))

            norm_h = np.uint8(np.clip(heat_still * (255.0 / max(1e-6, float(heat_still.max()))), 0, 255))
            ok_p, enc_p = cv2.imencode(".png", cv2.applyColorMap(norm_h, cv2.COLORMAP_TURBO))
            self.assertTrue(ok_p)
            enc_p.tofile(str(png_out))
            self.assertTrue(png_out.read_bytes().startswith(b"\x89PNG"))

            cap = cv2.VideoCapture(str(ROOT / "data/demo-input/coach1.mp4"))
            writer = None
            jsonl_lines = []
            store = Store(db_out)
            core = Core(cfg, store)
            try:
                for i in range(4):
                    ok, fr = cap.read()
                    self.assertTrue(ok)
                    evs, dets, heat = pipe.process(fr, i * 0.2)
                    core.ingest_many([Event(**e) for e in evs])
                    jsonl_lines.append(json.dumps(evs[0]))
                    out_fr = draw(fr, zone_cfg, evs, dets, heat, True)
                    if writer is None:
                        writer = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (out_fr.shape[1], out_fr.shape[0]))
                    writer.write(out_fr)
            finally:
                cap.release()
                if writer is not None:
                    writer.release()

            jsonl_out.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
            snap = core.snapshot()
            json_out.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            with closing(sqlite3.connect(db_out)) as db, csv_out.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["station", "zone", "count"])
                for r in db.execute("SELECT station, zone, count FROM events"):
                    w.writerow(r)
            store.close()

            # Verify every saved output modality
            vcheck = cv2.VideoCapture(str(mp4_out))
            self.assertTrue(vcheck.isOpened())
            self.assertGreaterEqual(int(vcheck.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            vcheck.release()
            self.assertEqual(len(jsonl_out.read_text(encoding="utf-8").splitlines()), 4)
            self.assertEqual(len(json.loads(json_out.read_text(encoding="utf-8"))["coaches"]), 6)
            self.assertGreaterEqual(len(csv_out.read_text(encoding="utf-8").splitlines()), 5)


if __name__ == "__main__":
    unittest.main()
