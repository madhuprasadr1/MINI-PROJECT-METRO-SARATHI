from datetime import datetime, timezone
from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from metro_sarathi.core import load_station
from metro_sarathi.service import Core, create_app, Event, Store

ROOT = Path(__file__).resolve().parents[1]


class ServiceTests(unittest.TestCase):
    def test_ingestion_alerts_and_stale(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d)/"test.db")
            core = Core(load_station(ROOT/"config/station.json"), store)
            event = Event(station="DEMO", zone="stairs", ts=datetime.now(timezone.utc),
                          count=30, capacity=30, occupancy=100, level="Crowded",
                          confidence=.7, mode="detector")
            core.ingest(event)
            core.ingest(event)
            alerts = store.alerts("DEMO")
            self.assertEqual(len(alerts), 1)
            self.assertTrue(store.acknowledge(alerts[0]["id"], "DEMO"))
            self.assertEqual(len(store.rows("DEMO")), 1)
            self.assertEqual(core.snapshot()["zones"][6]["event"]["count"], 30)
            core.stale_seconds = -1
            core.snapshot_at = 0
            self.assertTrue(core.snapshot()["zones"][6]["stale"])
            store.close()

    def test_web_api_upload_stream_benchmarks_and_route(self):
        from PIL import Image
        import io
        with tempfile.TemporaryDirectory() as d:
            app = create_app(ROOT/"config/station.json", Path(d)/"web.db")
            with TestClient(app) as client:
                ws = client.get("/api/workspace")
                self.assertEqual(ws.status_code, 200)
                wjson = ws.json()
                self.assertTrue(wjson["detectors"])
                self.assertTrue(wjson["densities"])
                self.assertTrue(wjson["videos"])

                bm = client.get("/api/benchmarks")
                self.assertEqual(bm.status_code, 200)
                self.assertIsNotNone(bm.json()["detector_metro_test"])

                st = client.get("/api/network/stations")
                self.assertEqual(st.status_code, 200)
                self.assertGreater(len(st.json()), 10)
                rt = client.get("/api/network/route", params={"start": "Whitefield", "end": "Majestic"})
                self.assertEqual(rt.status_code, 200)
                self.assertGreater(rt.json()["minutes"], 10)

                sim = client.post("/api/simulate", json={"runs": 2, "passengers": 60, "beta": 1.0, "eta": 0.3, "follow": 0.6})
                self.assertEqual(sim.status_code, 200)
                self.assertEqual(len(sim.json()), 3)

                # Upload a still image, run inference through /api/video/start, verify JPEG + Core ingestion.
                buf = io.BytesIO()
                Image.new("RGB", (320, 240), (200, 200, 200)).save(buf, format="JPEG")
                up = client.post("/api/video/upload?filename=test_upload.jpg", content=buf.getvalue())
                self.assertEqual(up.status_code, 200)
                up_path = Path(up.json()["path"])
                try:
                    start = client.post("/api/video/start", json={
                        "source": str(up_path), "mode": "auto", "density_kind": "student",
                        "anchor": "foot", "loop": False, "realtime": False
                    })
                    self.assertEqual(start.status_code, 200)
                    for _ in range(40):
                        vs = client.get("/api/video/status").json()
                        if not vs["running"] and vs["seq"] > 0:
                            break
                        time.sleep(0.1)
                    self.assertEqual(vs["state"], "completed")
                    jpg = client.get("/api/video/frame.jpg")
                    self.assertEqual(jpg.status_code, 200)
                    self.assertTrue(jpg.content.startswith(b"\xff\xd8"))
                    state = client.get("/api/state").json()
                    self.assertTrue(any(z["event"] is not None for z in state["zones"]))
                finally:
                    up_path.unlink(missing_ok=True)

                # Preset switching works cleanly.
                sw = client.post("/api/config/preset", json={"preset": "full_frame"})
                self.assertEqual(sw.status_code, 200)
                self.assertEqual(sw.json()["zones"], ["scene"])


if __name__ == "__main__":
    unittest.main()
