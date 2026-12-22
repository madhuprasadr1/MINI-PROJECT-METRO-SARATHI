"""Local counts-only core, history, forecasts and three display views."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import threading
import time

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core import guidance, load_station
from .forecast import aggregate, forecast_latest, load_forecaster, parse_time
from .prepare import IMAGE_EXTS


class Event(BaseModel):
    station: str
    zone: str
    ts: datetime
    count: float = Field(ge=0, allow_inf_nan=False)
    capacity: float = Field(gt=0, allow_inf_nan=False)
    occupancy: float = Field(ge=0, allow_inf_nan=False)
    level: str
    confidence: float = Field(ge=0, le=1)
    mode: str
    raw_count: float | None = None
    raw_det: float | None = None
    raw_density: float | None = None
    foreground: float | None = None
    calibrated: bool = False
    latency_ms: float | None = None
    flow: list[dict] | None = None
    headway: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Coach(BaseModel):
    id: str
    capacity: float = Field(gt=0)
    load: float = Field(ge=0)
    alight_rate: float = Field(ge=0, le=1)


class Store:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.db:
            self.db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS events (
                    station TEXT, zone TEXT, ts TEXT, epoch REAL, received REAL,
                    count REAL, payload TEXT, PRIMARY KEY(station, zone, ts));
                CREATE INDEX IF NOT EXISTS events_recent ON events(station, zone, epoch);
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, station TEXT, zone TEXT,
                    opened REAL, closed REAL, acknowledged REAL);
            """)

    def _add_one(self, event, received):
        payload = event.model_dump(mode="json")
        epoch = parse_time(payload["ts"]).timestamp()
        latest = self.db.execute("SELECT MAX(epoch) FROM events WHERE station=? AND zone=?",
                                 (event.station, event.zone)).fetchone()[0]
        cur = self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?)",
                              (event.station, event.zone, payload["ts"], epoch, received, event.count, json.dumps(payload)))
        if cur.rowcount == 0 or (latest is not None and epoch < latest):
            return
        active = self.db.execute("SELECT id FROM alerts WHERE station=? AND zone=? AND closed IS NULL",
                                 (event.station, event.zone)).fetchone()
        if event.level == "Crowded" and not active:
            self.db.execute("INSERT INTO alerts(station,zone,opened) VALUES (?,?,?)",
                            (event.station, event.zone, received))
        elif event.level != "Crowded" and active:
            self.db.execute("UPDATE alerts SET closed=? WHERE id=?", (received, active["id"]))

    def add(self, event):
        received = time.time()
        with self.lock, self.db:
            self._add_one(event, received)

    def add_many(self, events):
        if not events:
            return
        received = time.time()
        with self.lock, self.db:
            for event in events:
                self._add_one(event, received)

    def latest(self, station, zone):
        with self.lock:
            row = self.db.execute("SELECT payload,received FROM events WHERE station=? AND zone=? ORDER BY epoch DESC LIMIT 1",
                                  (station, zone)).fetchone()
        return (json.loads(row["payload"]), row["received"]) if row else (None, None)

    def rows(self, station, zone=None, limit=1000):
        with self.lock:
            if zone:
                rows = self.db.execute("SELECT ts,station,zone,count FROM events WHERE station=? AND zone=? ORDER BY epoch DESC LIMIT ?",
                                       (station, zone, limit)).fetchall()
            else:
                rows = self.db.execute("SELECT ts,station,zone,count FROM events WHERE station=? ORDER BY epoch DESC LIMIT ?",
                                       (station, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def minute_series(self, station, zone):
        with self.lock:
            rows = self.db.execute("""
                SELECT strftime('%Y-%m-%dT%H:%M:00+00:00', epoch, 'unixepoch') AS ts, AVG(count) AS count,
                       AVG(json_extract(payload, '$.headway')) AS headway
                FROM events WHERE station=? AND zone=? AND epoch>?
                GROUP BY CAST(epoch/60 AS INTEGER) ORDER BY MIN(epoch)
            """, (station, zone, time.time()-3*3600)).fetchall()
        return aggregate([(parse_time(r["ts"]), station, zone, r["count"], r["headway"]) for r in rows]).get((station, zone), {})

    def historical_average(self, station, zone, now):
        with self.lock:
            values = []
            for week in range(1, 5):
                center = now-week*7*86400
                row = self.db.execute(
                    "SELECT AVG(count) FROM events WHERE station=? AND zone=? AND epoch BETWEEN ? AND ?",
                    (station, zone, center-600, center+600)).fetchone()[0]
                if row is not None:
                    values.append(row)
        return sum(values)/len(values) if values else None

    def alerts(self, station):
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM alerts WHERE station=? AND closed IS NULL ORDER BY opened DESC", (station,))]

    def acknowledge(self, alert_id, station):
        with self.lock, self.db:
            cur = self.db.execute("UPDATE alerts SET acknowledged=? WHERE id=? AND station=? AND closed IS NULL",
                                  (time.time(), alert_id, station))
            return cur.rowcount > 0

    def close(self):
        self.db.close()


class Core:
    def __init__(self, config, store, artifact=None, stale_seconds=10):
        self.config, self.store, self.artifact, self.stale_seconds = config, store, artifact, stale_seconds
        self.station = config["station"]
        self.zones = {z["id"]: z for z in config["zones"]}
        self.coaches = [dict(c) for c in config.get("guidance", {}).get("coaches", [])]
        self.train_source = "illustrative scenario"
        self.previous, self.last_guidance, self.cached = None, 0, None
        self.lock = threading.RLock()
        self.snapshot_at, self.snapshot_cache = 0, None
        self.forecast_cache = {}

    def ingest(self, event):
        with self.lock:
            if event.station != self.station or event.zone not in self.zones:
                raise ValueError("Unknown station or zone")
            if event.level not in ("Less crowded", "Moderate", "Crowded"):
                raise ValueError("Unknown occupancy level")
        self.store.add(event)

    def ingest_many(self, events):
        valid = []
        with self.lock:
            for event in events:
                if event.station == self.station and event.zone in self.zones and event.level in ("Less crowded", "Moderate", "Crowded"):
                    valid.append(event)
        self.store.add_many(valid)

    def update_train(self, coaches):
        expected = [c["id"] for c in self.coaches]
        if [c.id for c in coaches] != expected:
            raise ValueError("Coach IDs and order must match the station configuration")
        with self.lock:
            self.coaches = [c.model_dump() for c in coaches]
            self.train_source = "operator input"
            self.last_guidance = 0
            self.snapshot_at = 0

    def set_config(self, config):
        with self.lock:
            self.config = config
            self.station = config["station"]
            self.zones = {z["id"]: z for z in config["zones"]}
            self.coaches = [dict(c) for c in config.get("guidance", {}).get("coaches", [])]
            self.train_source = "illustrative scenario"
            self.previous = None
            self.last_guidance = 0
            self.cached = None
            self.snapshot_at = 0
            self.snapshot_cache = None
            self.forecast_cache = {}

    def snapshot(self):
        with self.lock:
            if self.snapshot_cache is not None and time.time()-self.snapshot_at < 0.5:
                return self.snapshot_cache
            result = self._snapshot()
            self.snapshot_cache, self.snapshot_at = result, time.time()
            return result

    def _snapshot(self):
        now = time.time()
        zones = []
        for z in self.config["zones"]:
            event, received = self.store.latest(self.station, z["id"])
            age = now-parse_time(event["ts"]).timestamp() if event else float("inf")
            fresh = received is not None and now-received <= self.stale_seconds and -5 <= age <= self.stale_seconds
            series = self.store.minute_series(self.station, z["id"])
            recent = [v[0] for v in series.values()]
            fallback = self.store.historical_average(self.station, z["id"], now) if not fresh else None
            fallback_kind = "Weekly historical average" if fallback is not None else None
            if fallback is None and recent and not fresh:
                fallback = sum(recent[-15:])/len(recent[-15:])
                fallback_kind = "Recent historical mean"
            forecast = {}
            if series and fresh:
                cached_at, forecast = self.forecast_cache.get(z["id"], (0, {}))
                if now-cached_at >= 10:
                    forecast = forecast_latest(series, self.artifact)
                    self.forecast_cache[z["id"]] = (now, forecast)
            zones.append({"id": z["id"], "kind": z.get("kind", "zone"), "capacity": z["capacity"],
                          "polygon": z["polygon"],
                          "event": event, "stale": not fresh, "fallback_count": fallback,
                          "fallback_kind": fallback_kind,
                          "forecast": forecast})
        by_id = {z["id"]: z for z in zones}
        with self.lock:
            coaches = [dict(c) for c in self.coaches]
            for c in coaches:
                z = by_id.get(c["id"])
                c["source"] = self.train_source
                if z and z["event"] and not z["stale"]:
                    c["load"] = z["event"]["count"]
                    c["source"] = "camera"
            g = self.config.get("guidance", {})
            platforms = g.get("platform_zones", [])
            if coaches and platforms:
                valid = all(z in by_id and by_id[z]["event"] and not by_id[z]["stale"] for z in platforms)
                if valid and (self.cached is None or now-self.last_guidance >= 1):
                    waiting = [by_id[z]["event"]["count"] for z in platforms]
                    self.cached = guidance(coaches, waiting, g["distances"], self.previous,
                                           g.get("beta", 1), g.get("distance_weight", 0.5), g.get("eta", 0.3))
                    self.previous = self.cached["probabilities"]
                    self.last_guidance = now
                advice = self.cached if valid else None
            else:
                advice = None
        alerts = self.store.alerts(self.station)
        for alert in alerts:
            candidates = [by_id[k] for k in self.config.get("alternatives", {}).get(alert["zone"], [])
                          if k in by_id and by_id[k]["event"] and not by_id[k]["stale"]]
            candidates = [z for z in candidates if z["event"]["level"] != "Crowded"]
            alert["suggested_zone"] = min(candidates, key=lambda z: z["event"]["occupancy"])["id"] if candidates else None
        return {"station": self.station, "server_time": datetime.now(timezone.utc).isoformat(),
                "zones": zones, "coaches": coaches, "platform_zones": platforms,
                "guidance": advice, "alerts": alerts}


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


class VideoJobRequest(BaseModel):
    source: str
    mode: str = "auto"
    detector: str | None = None
    density_kind: str = "student"
    density_weights: str | None = None
    anchor: str = "foot"
    sample_fps: float = Field(default=10.0, gt=0, le=60)
    realtime: bool = True
    loop: bool = True
    density_overlay: bool = True
    show_boxes: bool = True
    use_calibration: bool = True


class ConfigPresetRequest(BaseModel):
    preset: str


class SimulateRequest(BaseModel):
    runs: int = Field(default=15, ge=1, le=50)
    passengers: int = Field(default=240, ge=20, le=600)
    beta: float = Field(default=1.0, gt=0, le=10)
    eta: float = Field(default=0.3, gt=0, le=1)
    follow: float = Field(default=0.6, ge=0, le=1)


def _read_json_if(path):
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class VideoRunner:
    """Thread-safe background inference worker streaming live annotated frames into Core."""

    def __init__(self, core, root_dir=None):
        self.core = core
        self.root = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parents[1]
        self.upload_dir = self.root / "runs" / "uploads"
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.model_cache = {}
        self.stop_event = threading.Event()
        self.thread = None
        self.seq = 0
        self.latest_jpeg = None
        self.status = {
            "running": False,
            "state": "idle",
            "source": None,
            "source_name": None,
            "kind": None,
            "frame": 0,
            "total_frames": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "total_count": 0.0,
            "mode": "auto",
            "density_kind": "student",
            "error": None,
            "seq": 0,
        }

    def resolve_defaults(self):
        det_candidates = [
            ("MetroStation YOLO26s (trained)", "models/detector/metro_best.pt"),
            ("CrowdHuman YOLO26s (re-annotated)", "models/detector/crowd_s_best.pt"),
            ("MetroStation YOLO26s ONNX", "runs/export/detector/onnx_fp32/metro_best.onnx"),
        ]
        den_candidates = [
            ("Density Student ResNet-18 (.pth)", "student", "models/student/best.pth"),
            ("Density Student ResNet-18 (.onnx)", "student", "models/student/best.onnx"),
            ("FIDTM HRNet ShanghaiB", "fidtm", "models/fidtm/ShanghaiB/model_best.pth"),
            ("FIDTM HRNet NWPU", "fidtm", "models/fidtm/NWPU/model_best_nwpu.pth"),
            ("FIDTM HRNet JHU", "fidtm", "models/fidtm/JHU/model_best_jhu.pth"),
            ("FIDTM HRNet QNRF", "fidtm", "models/fidtm/QNRF/model_best_qnrf.pth"),
            ("FIDTM HRNet ShanghaiA", "fidtm", "models/fidtm/ShanghaiA/model_best_57.pth"),
        ]
        detectors = [{"label": lbl, "path": p} for lbl, p in det_candidates if (self.root / p).is_file()]
        densities = [{"label": lbl, "kind": k, "path": p} for lbl, k, p in den_candidates if (self.root / p).is_file()]
        videos = []
        for folder, group in ((self.root / "data" / "videos", "sample"), (self.upload_dir, "uploaded")):
            if folder.is_dir():
                for f in sorted(folder.iterdir()):
                    if f.is_file() and f.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS):
                        videos.append({
                            "name": f.name,
                            "path": str(f),
                            "group": group,
                            "kind": "image" if f.suffix.lower() in IMAGE_EXTS else "video",
                            "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                        })
        presets = []
        for pid, lbl, rel in (
            ("station", "9-Zone Station (Platform + Stairs/Lift/Exit)", "config/station.json"),
            ("camera_a", "Homography Calibrated Camera A", "config/camera_a.json"),
            ("full_frame", "Whole-Frame Metro Calibrated", "config/full_frame.json"),
        ):
            if (self.root / rel).is_file():
                presets.append({"id": pid, "label": lbl, "path": rel})
        calibs = {
            "fidtm": "models/calibration_metro.json" if (self.root / "models/calibration_metro.json").is_file() else None,
            "student": "models/calibration_metro_student.json" if (self.root / "models/calibration_metro_student.json").is_file() else None,
        }
        return {
            "detectors": detectors,
            "densities": densities,
            "videos": videos,
            "presets": presets,
            "calibrations": calibs,
        }

    def _resolve_source(self, source):
        if source.isdecimal():
            return source, f"Webcam #{source}", False
        p = Path(source)
        if not p.is_absolute():
            p = (self.root / p).resolve()
        else:
            p = p.resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        if p.suffix.lower() not in (VIDEO_EXTS | IMAGE_EXTS):
            raise ValueError(f"Unsupported media extension: {p.suffix}")
        return str(p), p.name, p.suffix.lower() in IMAGE_EXTS

    def _get_detector(self, weights, size, conf, anchor):
        from .models import Detector
        w_path = str((self.root / weights).resolve() if not Path(weights).is_absolute() else weights)
        if not Path(w_path).is_file():
            raise FileNotFoundError(f"Detector checkpoint not found: {weights}")
        key = ("detector", w_path)
        with self.lock:
            det = self.model_cache.get(key)
        if det is None:
            det = Detector(w_path, "auto", size, conf, anchor)
            with self.lock:
                self.model_cache[key] = det
        det.size, det.confidence, det.anchor = size, conf, anchor
        det.reset_tracker()
        return det

    def _get_density(self, kind, weights, size):
        from .models import FIDTM, StudentPredictor
        w_path = str((self.root / weights).resolve() if not Path(weights).is_absolute() else weights)
        if not Path(w_path).is_file():
            raise FileNotFoundError(f"Density checkpoint not found: {weights}")
        key = (kind, w_path, size)
        with self.lock:
            model = self.model_cache.get(key)
        if model is None:
            model = FIDTM(w_path, "auto", size) if kind == "fidtm" else StudentPredictor(w_path, "auto", size)
            with self.lock:
                self.model_cache[key] = model
        return model

    def _publish_frame(self, out_bgr, updates):
        import cv2
        ok, encoded = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return
        jpg = encoded.tobytes()
        with self.cond:
            self.latest_jpeg = jpg
            self.seq += 1
            self.status.update(updates)
            self.status["seq"] = self.seq
            self.cond.notify_all()

    def snapshot_status(self):
        with self.lock:
            return dict(self.status)

    def wait_frame(self, last_seq, timeout=0.5):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout=timeout)
            return self.seq, self.latest_jpeg, bool(self.status["running"])

    def stop(self):
        thread = None
        with self.cond:
            self.stop_event.set()
            thread = self.thread
            self.cond.notify_all()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self.cond:
            self.thread = None
            self.status["running"] = False
            if self.status["state"] == "running":
                self.status["state"] = "stopped"
            self.cond.notify_all()

    def start(self, job: VideoJobRequest):
        from types import SimpleNamespace
        from .run import Pipeline

        self.stop()
        defaults = self.resolve_defaults()
        src_val, src_name, is_image = self._resolve_source(job.source)
        mode = job.mode if job.mode in ("auto", "detector", "density") else "auto"
        det_path = job.detector or (defaults["detectors"][0]["path"] if defaults["detectors"] else None)
        den_kind = job.density_kind if job.density_kind in ("student", "fidtm") else "student"
        den_path = job.density_weights
        if not den_path:
            matching = [d for d in defaults["densities"] if d["kind"] == den_kind]
            den_path = matching[0]["path"] if matching else (defaults["densities"][0]["path"] if defaults["densities"] else None)
            if matching:
                den_kind = matching[0]["kind"]
            elif defaults["densities"]:
                den_kind = defaults["densities"][0]["kind"]

        if mode != "density" and not det_path:
            raise ValueError("No detector weights found on disk")
        if mode != "detector" and not den_path:
            raise ValueError("No density weights found on disk")

        calib_path = None
        if job.use_calibration:
            cand = defaults["calibrations"].get(den_kind)
            if cand:
                calib_data = _read_json_if(self.root / cand)
                with self.core.lock:
                    station_zones = set(self.core.zones)
                    station_id = self.core.station
                if calib_data and set(calib_data.get(station_id, {})) & station_zones:
                    calib_path = str((self.root / cand).resolve())

        with self.core.lock:
            active_config = json.loads(json.dumps(self.core.config))

        args = SimpleNamespace(
            mode=mode,
            detector=det_path,
            density_kind=den_kind,
            density_weights=den_path,
            device="auto",
            density_device=None,
            detector_size=640,
            density_size=640,
            tile_size=0,
            ort_provider="auto",
            trt_cache=None,
            conf=0.25,
            anchor=job.anchor if job.anchor in ("foot", "center") else "foot",
            threshold=0.8,
            margin=0.15,
            alpha=0.35,
            probe_interval=1.5,
            calibration=calib_path,
            density_overlay=job.density_overlay and mode != "detector",
            headway=None,
        )

        det_model = self._get_detector(det_path, 640, 0.25, args.anchor) if mode != "density" else None
        den_model = self._get_density(den_kind, den_path, 640) if mode != "detector" else None
        pipe = Pipeline(args, active_config, detector_model=det_model, density_model=den_model)

        self.stop_event.clear()
        with self.cond:
            self.status.update({
                "running": True,
                "state": "starting",
                "source": src_val,
                "source_name": src_name,
                "kind": "image" if is_image else "video",
                "frame": 0,
                "total_frames": 1 if is_image else 0,
                "fps": 0.0,
                "latency_ms": 0.0,
                "total_count": 0.0,
                "mode": mode,
                "density_kind": den_kind,
                "error": None,
            })
            self.cond.notify_all()

        def worker():
            import cv2
            from .density_train import read_image
            from .run import draw

            cap = None
            try:
                if is_image:
                    frame = read_image(src_val)
                    events, dets, heat = pipe.process(frame, 0.0, still=True)
                    self.core.ingest_many([Event(**ev) for ev in events])
                    out = draw(frame, active_config, events, dets, heat, job.show_boxes)
                    lat = events[0]["latency_ms"] if events else 0.0
                    total_c = round(sum(e["count"] for e in events), 1)
                    self._publish_frame(out, {
                        "running": False, "state": "completed", "frame": 1, "total_frames": 1,
                        "fps": round(1000.0 / max(1.0, lat), 1), "latency_ms": lat, "total_count": total_c,
                    })
                    return

                is_cam = src_val.isdecimal()
                cap = cv2.VideoCapture(int(src_val) if is_cam else src_val)
                if not cap.isOpened():
                    raise ValueError(f"Could not open video source: {src_name}")
                src_fps = cap.get(cv2.CAP_PROP_FPS)
                src_fps = src_fps if 0 < src_fps < 240 else 25.0
                total_frames = 0 if is_cam else max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                sample_fps = min(src_fps, job.sample_fps) if not is_cam else job.sample_fps
                start_t = time.monotonic()
                index = 0
                next_sample = 0.0
                last_ingest = -1e9
                ema_fps = 0.0

                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        if job.loop and not is_cam and total_frames > 0:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            index = 0
                            next_sample = 0.0
                            start_t = time.monotonic()
                            if det_model is not None:
                                det_model.reset_tracker()
                            continue
                        break
                    clock = (time.monotonic() - start_t) if is_cam else (index / src_fps)
                    index += 1
                    if clock + 1e-6 < next_sample:
                        continue
                    next_sample = clock + 1.0 / sample_fps
                    if job.realtime and not is_cam:
                        wait_s = (start_t + clock) - time.monotonic()
                        if wait_s > 0 and self.stop_event.wait(min(wait_s, 0.25)):
                            break
                    t0 = time.perf_counter()
                    events, dets, heat = pipe.process(frame, clock)
                    now_m = time.monotonic()
                    if now_m - last_ingest >= 0.5:
                        self.core.ingest_many([Event(**ev) for ev in events])
                        last_ingest = now_m
                    out = draw(frame, active_config, events, dets, heat, job.show_boxes)
                    dt = max(1e-4, time.perf_counter() - t0)
                    inst_fps = 1.0 / dt
                    ema_fps = inst_fps if ema_fps == 0 else 0.7 * ema_fps + 0.3 * inst_fps
                    lat = events[0]["latency_ms"] if events else round(dt * 1000, 1)
                    total_c = round(sum(e["count"] for e in events), 1)
                    self._publish_frame(out, {
                        "running": True,
                        "state": "running",
                        "frame": index,
                        "total_frames": total_frames,
                        "fps": round(ema_fps, 1),
                        "latency_ms": lat,
                        "total_count": total_c,
                    })

                with self.cond:
                    self.status["running"] = False
                    if self.status["state"] in ("running", "starting"):
                        self.status["state"] = "stopped" if self.stop_event.is_set() else "completed"
                    self.cond.notify_all()
            except Exception as exc:
                with self.cond:
                    self.status["running"] = False
                    self.status["state"] = "error"
                    self.status["error"] = str(exc)
                    self.cond.notify_all()
            finally:
                if cap is not None:
                    cap.release()

        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()
        return self.snapshot_status()


def create_app(config_path, db_path, forecast_path=None, mqtt_host=None, mqtt_port=1883):
    config = load_station(config_path)
    artifact = load_forecaster(forecast_path) if forecast_path else None
    store = Store(db_path)
    core = Core(config, store, artifact)
    runner = VideoRunner(core)
    web = Path(__file__).parent/"web"

    @asynccontextmanager
    async def lifespan(app):
        client = None
        if mqtt_host:
            import paho.mqtt.client as mqtt
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            def connected(c, userdata, flags, reason, properties):
                if not reason.is_failure:
                    c.subscribe("metro/+/+/state", qos=1)
            def message(c, userdata, msg):
                try:
                    core.ingest(Event.model_validate_json(msg.payload))
                except (ValueError, TypeError) as exc:
                    print("Ignored invalid event:", exc, flush=True)
            client.on_connect, client.on_message = connected, message
            client.connect_async(mqtt_host, mqtt_port, 30)
            client.loop_start()
        yield
        runner.stop()
        if client:
            client.loop_stop()
            client.disconnect()
        store.close()

    app = FastAPI(title="Metro Sarathi", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=web), name="assets")

    @app.get("/")
    def index():
        return FileResponse(web/"index.html")

    @app.get("/sw.js")
    def worker():
        return FileResponse(web/"sw.js", media_type="application/javascript")

    @app.get("/api/workspace")
    def workspace():
        with core.lock:
            station_info = {
                "station": core.station,
                "zone_ids": list(core.zones),
                "description": core.config.get("description", ""),
            }
        return {
            **runner.resolve_defaults(),
            "active_config": station_info,
            "video": runner.snapshot_status(),
        }

    @app.post("/api/config/preset")
    def switch_preset(req: ConfigPresetRequest):
        mapping = {
            "station": runner.root / "config" / "station.json",
            "camera_a": runner.root / "config" / "camera_a.json",
            "full_frame": runner.root / "config" / "full_frame.json",
        }
        target = mapping.get(req.preset)
        if target is None or not target.is_file():
            raise HTTPException(404, "Unknown station preset")
        runner.stop()
        core.set_config(load_station(target))
        return {"preset": req.preset, "station": core.station, "zones": list(core.zones)}

    @app.post("/api/video/upload")
    async def upload_video(request: Request, filename: str = "upload.mp4"):
        import re
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or "upload.mp4"
        ext = Path(safe).suffix.lower()
        if ext not in (VIDEO_EXTS | IMAGE_EXTS):
            raise HTTPException(400, f"Unsupported media type: {ext}")
        runner.upload_dir.mkdir(parents=True, exist_ok=True)
        target = runner.upload_dir / f"{int(time.time())}_{safe}"
        total = 0
        limit = 512 * 1024 * 1024
        try:
            with target.open("wb") as f:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > limit:
                        raise HTTPException(413, "File exceeds 512 MB limit")
                    f.write(chunk)
        except Exception:
            if target.exists():
                target.unlink(missing_ok=True)
            raise
        if total == 0:
            target.unlink(missing_ok=True)
            raise HTTPException(400, "Empty upload")
        return {"name": target.name, "path": str(target), "size_mb": round(total / (1024 * 1024), 2)}

    @app.post("/api/video/start")
    def start_video(req: VideoJobRequest):
        try:
            return runner.start(req)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/video/stop")
    def stop_video():
        runner.stop()
        return runner.snapshot_status()

    @app.get("/api/video/status")
    def video_status():
        return runner.snapshot_status()

    @app.get("/api/video/frame.jpg")
    def video_frame():
        _, jpg, _ = runner.wait_frame(-1, timeout=0.01)
        if not jpg:
            raise HTTPException(404, "No processed frame available yet")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/video/stream")
    async def video_stream():
        async def generate():
            prev_seq = -1
            while True:
                new_seq, jpg, running = await asyncio.to_thread(runner.wait_frame, prev_seq, 0.5)
                if jpg and new_seq != prev_seq:
                    prev_seq = new_seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                           str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                elif not running:
                    await asyncio.sleep(0.2)
        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/benchmarks")
    def benchmarks():
        root = runner.root
        fidtm_val = {}
        fdir = root / "runs" / "fidtm_val"
        if fdir.is_dir():
            for sub in sorted(fdir.iterdir()):
                m = _read_json_if(sub / "metrics.json")
                if m:
                    fidtm_val[sub.name] = m
        forecast_metrics = None
        for fp in ("models/forecast/forecast.metrics.json", "models/forecast/synthetic_demo.metrics.json"):
            forecast_metrics = _read_json_if(root / fp)
            if forecast_metrics:
                break
        return {
            "crowdhuman_reannotated": _read_json_if(root / "data/processed/crowdhuman_clean/report.json"),
            "detector_crowd_test": _read_json_if(root / "runs/detector/crowd_clean_s/test_metrics.json"),
            "detector_metro_test": _read_json_if(root / "runs/detector/metro_s/test_metrics.json"),
            "fidtm_val": fidtm_val,
            "eval_metro_fidtm": _read_json_if(root / "runs/eval_metro_fidtm/metrics.json"),
            "eval_metro_student": _read_json_if(root / "runs/eval_metro_student/metrics.json"),
            "detector_benchmark": _read_json_if(root / "runs/detector_benchmark.json"),
            "student_benchmark": _read_json_if(root / "runs/student_benchmark.json"),
            "calibration_fidtm": _read_json_if(root / "models/calibration_metro.metrics.json"),
            "calibration_student": _read_json_if(root / "models/calibration_metro_student.metrics.json"),
            "forecast": forecast_metrics,
            "simulation": _read_json_if(root / "runs/simulation.json"),
        }

    @app.get("/api/network/stations")
    def network_stations():
        from .network import read_csv
        nodes_p = runner.root / "data/raw/network/bengaluru_metro_nodes.csv"
        if not nodes_p.is_file():
            return []
        rows = read_csv(nodes_p)
        seen = {}
        for r in rows:
            name = r["station_name"]
            if name not in seen:
                seen[name] = {"name": name, "code": r["station_code"], "line": r["line"]}
        return sorted(seen.values(), key=lambda x: x["name"])

    @app.get("/api/network/route")
    def network_route(start: str, end: str):
        from .network import read_csv, route
        nodes_p = runner.root / "data/raw/network/bengaluru_metro_nodes.csv"
        edges_p = runner.root / "data/raw/network/bengaluru_metro_edges.csv"
        if not nodes_p.is_file() or not edges_p.is_file():
            raise HTTPException(404, "Network CSV files not found")
        try:
            return route(read_csv(nodes_p), read_csv(edges_p), start, end)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/simulate")
    def run_sim(req: SimulateRequest):
        from .simulate import simulate, summarize
        out = []
        for strategy in ("none", "emptiest", "herding_aware"):
            rows = [simulate(42 + i, strategy, req.passengers, req.beta, req.eta, req.follow)
                    for i in range(req.runs)]
            out.append({"strategy": strategy, "metrics": summarize(rows)})
        return out

    @app.post("/api/events")
    def ingest(event: Event):
        try:
            core.ingest(event)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"accepted": True}

    @app.get("/api/state")
    def state():
        return core.snapshot()

    @app.post("/api/train")
    def train(coaches: list[Coach]):
        try:
            core.update_train(coaches)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"updated": True}

    @app.post("/api/alerts/{alert_id}/ack")
    def ack(alert_id: int):
        if not store.acknowledge(alert_id, core.station):
            raise HTTPException(404, "Active alert not found")
        return {"acknowledged": True}

    @app.get("/api/history")
    def history(zone: str | None = None, limit: int = 1000):
        return store.rows(core.station, zone, max(1, min(limit, 100000)))

    @app.get("/api/history.csv")
    def export():
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=["ts", "station", "zone", "count"])
        writer.writeheader()
        writer.writerows(store.rows(core.station, limit=100000))
        return Response(out.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="counts.csv"'})

    @app.get("/api/series/{zone}")
    def series(zone: str):
        if zone not in core.zones:
            raise HTTPException(404, "Unknown zone")
        return [{"ts": dt.isoformat(), "count": value[0]}
                for dt, value in sorted(store.minute_series(core.station, zone).items())]

    @app.websocket("/ws")
    async def websocket(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await ws.send_json(core.snapshot())
                await asyncio.sleep(1)
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app


def main():
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/station.json")
    p.add_argument("--db", default="runs/core.sqlite3")
    p.add_argument("--forecast")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mqtt-host")
    p.add_argument("--mqtt-port", type=int, default=1883)
    a = p.parse_args()
    forecast = a.forecast
    if not forecast:
        for cand in ("models/forecast/forecast.joblib", "models/forecast/synthetic_demo.joblib"):
            if Path(cand).is_file():
                forecast = cand
                break
    uvicorn.run(create_app(a.config, a.db, forecast, a.mqtt_host, a.mqtt_port),
                host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
