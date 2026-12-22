import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from metro_sarathi.bmrcl import build_station_catalog, load_bmrcl_artifact, norm_station, train_bmrcl
from metro_sarathi.service import create_app

ROOT = Path(__file__).resolve().parents[1]


class BMRCLForecastTests(unittest.TestCase):
    def test_station_alias_alignment(self):
        nodes_p = ROOT / "data/raw/network/bengaluru_metro_nodes.csv"
        if not nodes_p.is_file():
            self.skipTest("Network nodes CSV unavailable")
        alias_map, meta = build_station_catalog(nodes_p)
        self.assertGreaterEqual(len(meta), 80)
        for sample in (
            "Dr. B. R. Ambedkar Station, Vidhana Soudha",
            "Jaya Prakash Nagar",
            "Nadaprabhu Kempegowda Station, Majestic",
            "Pantharapalya - Nayandahalli",
            "Sir M. Visvesvaraya Stn., Central College",
            "Sri Balagangadharanatha Swamiji Station, Hosahalli",
            "Yeshwantpur",
        ):
            self.assertIn(norm_station(sample), alias_map)

    def test_train_bmrcl_and_passenger_route_forecast_api(self):
        nodes_p = ROOT / "data/raw/network/bengaluru_metro_nodes.csv"
        if not nodes_p.is_file():
            self.skipTest("Network nodes CSV unavailable")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data_dir = root / "bmrcl" / "data"
            data_dir.mkdir(parents=True)

            ent_path = data_dir / "station-hourly.csv"
            ext_path = data_dir / "station-hourly-exits.csv"
            od_path = data_dir / "stationpair-hourly-enhanced.csv"

            stations = ["Whitefield (Kadugodi)", "Nadaprabhu Kempegowda Station, Majestic", "Yeshwantpur"]
            start_day = datetime(2025, 8, 1)

            with ent_path.open("w", newline="", encoding="utf-8") as fe, \
                 ext_path.open("w", newline="", encoding="utf-8") as fx, \
                 od_path.open("w", newline="", encoding="utf-8") as fo:
                we = csv.writer(fe, delimiter=";")
                wx = csv.writer(fx, delimiter=";")
                wo = csv.writer(fo, delimiter=";")
                we.writerow(["Date", "Hour", "Station", "Ridership"])
                wx.writerow(["Date", "Hour", "Station", "Ridership"])
                wo.writerow(["Date", "Hour", "Origin Station", "Destination Station", "Ridership", "Travelled Stations", "Fare Slab", "Fare", "Revenue"])

                for day_off in range(10):
                    dt = (start_day + timedelta(days=day_off)).strftime("%Y-%m-%d")
                    for h in range(24):
                        for s_idx, st in enumerate(stations):
                            base_ent = 80 + 25 * s_idx + (120 if h in (8, 9, 18, 19) else 20)
                            base_ext = 60 + 40 * (s_idx == 1) + (140 if h in (8, 9, 18, 19) else 15)
                            we.writerow([dt, h, st, base_ent])
                            wx.writerow([dt, h, st, base_ext])
                        if h == 9:
                            wo.writerow([dt, h, "Whitefield (Kadugodi)", "Yeshwantpur", 42, 24, 6, 60, 2520])

            model_out = root / "models" / "bmrcl_test.joblib"
            metrics = train_bmrcl(root / "bmrcl", nodes_p, model_out, engine="hgbr", include_od=True)
            self.assertEqual(metrics["engine"], "HistGradientBoosting")
            self.assertEqual(metrics["stations"], 3)
            self.assertTrue(model_out.is_file())
            self.assertIsNotNone(load_bmrcl_artifact(model_out))

            app = create_app(ROOT / "config/station_channels.json", root / "core.db", bmrcl_path=model_out)
            with TestClient(app) as client:
                now_iso = datetime.now(timezone.utc).isoformat()
                for z, cnt, lvl in [
                    ("platform_1", 55, "Crowded"),
                    ("platform_2", 20, "Less crowded"),
                    ("coach_1", 68, "Crowded"),
                    ("coach_2", 66, "Crowded"),
                    ("coach_3", 65, "Crowded"),
                    ("coach_4", 6, "Less crowded"),
                    ("coach_5", 65, "Crowded"),
                    ("coach_6", 68, "Crowded"),
                ]:
                    res = client.post("/api/events", json={
                        "station": "METRO_MAIN", "zone": z, "ts": now_iso,
                        "count": cnt, "capacity": 60 if "platform" in z else 40,
                        "occupancy": 50.0, "level": lvl, "confidence": 0.9, "mode": "detector",
                    })
                    self.assertEqual(res.status_code, 200)

                r = client.get("/api/passenger/route-forecast", params={
                    "start": "Whitefield", "end": "Yeshwantpur", "hour": 9, "day_type": "weekday"
                })
                self.assertEqual(r.status_code, 200, r.text)
                data = r.json()
                self.assertTrue(data["bmrcl_model_trained"])
                self.assertEqual(data["route"]["stations"][0], "Whitefield (Kadugodi)")
                self.assertEqual(data["route"]["stations"][-1], "Yeshwanthpur")
                self.assertGreaterEqual(len(data["route"]["interchanges"]), 1)
                self.assertEqual(data["live_inputs"]["active_camera_coaches"], 6)
                self.assertEqual(len(data["bmrcl_forecast"]["origin"]["horizons"]), 4)
                self.assertIsNotNone(data["bmrcl_forecast"]["od_pair"])
                self.assertEqual(data["ebc_and_guidance"]["recommendations"][0]["recommended_coach"], "coach_4")


if __name__ == "__main__":
    unittest.main()
