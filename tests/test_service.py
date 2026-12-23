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

    def test_twelve_channel_batch_and_ws_live(self):
        from PIL import Image
        import io
        expected_channels = [
            "platform_1", "platform_2",
            "staircase_1", "staircase_2",
            "coach_1", "coach_2", "coach_3", "coach_4", "coach_5", "coach_6",
            "exit_1", "exit_2",
        ]
        with tempfile.TemporaryDirectory() as d:
            tmp_img = Path(d) / "cam.jpg"
            Image.new("RGB", (320, 240), (190, 200, 210)).save(tmp_img, format="JPEG")
            app = create_app(ROOT/"config/station_channels.json", Path(d)/"channels.db")
            with TestClient(app) as client:
                sw = client.post("/api/config/preset", json={"preset": "channels"})
                self.assertEqual(sw.status_code, 200)
                self.assertEqual(sw.json()["station"], "METRO_MAIN")
                self.assertEqual(sw.json()["zones"], expected_channels)

                bad_up = client.post("/api/channels/platform_3/upload?filename=bad.jpg", content=tmp_img.read_bytes())
                self.assertEqual(bad_up.status_code, 404)

                buf = io.BytesIO()
                Image.new("RGB", (320, 240), (210, 215, 220)).save(buf, format="JPEG")
                up1 = client.post("/api/channels/coach_1/upload?filename=coach1.jpg", content=buf.getvalue())
                up2 = client.post("/api/channels/exit_1/upload?filename=exit1.jpg", content=buf.getvalue())
                self.assertEqual(up1.status_code, 200)
                self.assertEqual(up2.status_code, 200)
                self.assertEqual(up1.json()["channel_id"], "coach_1")
                self.assertEqual(up2.json()["channel_id"], "exit_1")
                up1_path = Path(up1.json()["path"])
                up2_path = Path(up2.json()["path"])
                try:
                    batch_sources = {
                        cid: (str(up1_path) if cid == "coach_1" else (str(up2_path) if cid == "exit_1" else str(tmp_img)))
                        for cid in expected_channels
                    }
                    started = client.post("/api/channels/start-batch", json={
                        "channels": batch_sources,
                        "mode": "auto",
                        "density_kind": "student",
                        "sample_fps": 8.0,
                        "realtime": False,
                        "loop": False,
                    })
                    self.assertEqual(started.status_code, 200)
                    self.assertEqual(set(started.json().keys()), set(expected_channels))

                    seen_frames = set()
                    last_state = None
                    with client.websocket_connect("/ws/live") as ws:
                        for _ in range(180):
                            msg = ws.receive_json()
                            seen_frames.update(msg.get("frames", {}).keys())
                            if "state" in msg:
                                last_state = msg["state"]
                            channels_status = msg.get("channels", {})
                            all_done = all(
                                cid in channels_status and not channels_status[cid]["running"] and channels_status[cid]["seq"] > 0
                                for cid in expected_channels
                            )
                            if (
                                len(seen_frames) == len(expected_channels)
                                and all_done
                                and last_state
                                and all(z["event"] is not None for z in last_state["zones"])
                            ):
                                break

                    self.assertEqual(seen_frames, set(expected_channels))
                    self.assertIsNotNone(last_state)
                    self.assertEqual([z["id"] for z in last_state["zones"]], expected_channels)
                    self.assertTrue(all(z["event"] is not None for z in last_state["zones"]))
                    self.assertEqual(len(last_state["coaches"]), 6)
                    self.assertTrue(all(c["source"] == "camera" for c in last_state["coaches"]))
                    self.assertEqual(last_state["platform_zones"], ["platform_1", "platform_2"])
                    self.assertIsNotNone(last_state["guidance"])
                    probs = last_state["guidance"]["probabilities"]
                    self.assertEqual(len(probs), 2)
                    self.assertEqual([len(r) for r in probs], [6, 6])

                    for cid in expected_channels:
                        jpg = client.get(f"/api/channels/{cid}/frame.jpg")
                        self.assertEqual(jpg.status_code, 200)
                        self.assertTrue(jpg.content.startswith(b"\xff\xd8"))

                    stopped = client.post("/api/channels/stop-all")
                    self.assertEqual(stopped.status_code, 200)
                    self.assertTrue(all(not v["running"] for v in stopped.json().values()))
                finally:
                    up1_path.unlink(missing_ok=True)
                    up2_path.unlink(missing_ok=True)

    def test_held_coach_and_zone_counts_persist_until_new_run(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d)/"held.db")
            core = Core(load_station(ROOT/"config/station_channels.json"), store)
            now = datetime.now(timezone.utc)
            core.ingest(Event(station="METRO_MAIN", zone="platform_1", ts=now,
                              count=44, capacity=60, occupancy=73.3, level="Moderate",
                              confidence=0.9, mode="detector"))
            core.ingest(Event(station="METRO_MAIN", zone="coach_1", ts=now,
                              count=29, capacity=40, occupancy=72.5, level="Moderate",
                              confidence=0.9, mode="detector"))
            core.ingest(Event(station="METRO_MAIN", zone="coach_4", ts=now,
                              count=6, capacity=40, occupancy=15.0, level="Less crowded",
                              confidence=0.9, mode="detector"))

            # Force stale threshold expiration: held counts MUST persist (not revert to 15/38%).
            core.stale_seconds = -1
            core.snapshot_at = 0
            snap = core.snapshot()
            p1 = next(z for z in snap["zones"] if z["id"] == "platform_1")
            self.assertTrue(p1["stale"])
            self.assertIsNotNone(p1["held_event"])
            self.assertEqual(p1["held_event"]["count"], 44)
            self.assertEqual(snap["coaches"][0]["load"], 29)
            self.assertEqual(snap["coaches"][0]["source"], "camera")
            self.assertEqual(snap["coaches"][3]["load"], 6)
            self.assertIsNotNone(snap["guidance"])

            # Starting a new run for coach_1 clears only coach_1 while keeping coach_4 held.
            core.clear_zone("coach_1")
            snap2 = core.snapshot()
            self.assertEqual(snap2["coaches"][0]["load"], 15)
            self.assertEqual(snap2["coaches"][0]["source"], "illustrative scenario")
            self.assertEqual(snap2["coaches"][3]["load"], 6)
            self.assertEqual(snap2["coaches"][3]["source"], "camera")
            store.close()


if __name__ == "__main__":
    unittest.main()
