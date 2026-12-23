"""Local counts-only core, history, forecasts and three display views."""
import argparse
import asyncio
import base64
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
    def __init__(self, config, store, artifact=None, stale_seconds=30):
        self.config, self.store, self.artifact, self.stale_seconds = config, store, artifact, stale_seconds
        self.station = config["station"]
        self.zones = {z["id"]: z for z in config["zones"]}
        self.coaches = [dict(c) for c in config.get("guidance", {}).get("coaches", [])]
        self.train_source = "illustrative scenario"
        self.previous, self.last_guidance, self.cached = None, 0, None
        self.held_events = {}
        self.lock = threading.RLock()
        self.snapshot_at, self.snapshot_cache = 0, None
        self.forecast_cache = {}

    def ingest(self, event):
        with self.lock:
            if event.station != self.station or event.zone not in self.zones:
                raise ValueError("Unknown station or zone")
            if event.level not in ("Less crowded", "Moderate", "Crowded"):
                raise ValueError("Unknown occupancy level")
            self.held_events[event.zone] = event.model_dump(mode="json")
            self.snapshot_at = 0
        self.store.add(event)

    def ingest_many(self, events):
        valid = []
        with self.lock:
            for event in events:
                if event.station == self.station and event.zone in self.zones and event.level in ("Less crowded", "Moderate", "Crowded"):
                    valid.append(event)
                    self.held_events[event.zone] = event.model_dump(mode="json")
            if valid:
                self.snapshot_at = 0
        self.store.add_many(valid)

    def clear_zone(self, zone_id):
        with self.lock:
            self.held_events.pop(zone_id, None)
            self.snapshot_at = 0

    def clear_held(self):
        with self.lock:
            self.held_events.clear()
            self.previous = None
            self.last_guidance = 0
            self.cached = None
            self.snapshot_at = 0

    def update_train(self, coaches):
        expected = [c["id"] for c in self.coaches]
        if [c.id for c in coaches] != expected:
            raise ValueError("Coach IDs and order must match the station configuration")
        with self.lock:
            self.coaches = [c.model_dump() for c in coaches]
            for c in coaches:
                self.held_events.pop(c.id, None)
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
            self.held_events = {}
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
            held = self.held_events.get(z["id"])
            series = self.store.minute_series(self.station, z["id"])
            recent = [v[0] for v in series.values()]
            fallback = self.store.historical_average(self.station, z["id"], now) if not fresh else None
            fallback_kind = "Weekly historical average" if fallback is not None else None
            if fallback is None and recent and not fresh:
                fallback = sum(recent[-15:])/len(recent[-15:])
                fallback_kind = "Recent historical mean"
            forecast = {}
            if series and (fresh or held is not None):
                cached_at, forecast = self.forecast_cache.get(z["id"], (0, {}))
                if now-cached_at >= 10:
                    forecast = forecast_latest(series, self.artifact)
                    self.forecast_cache[z["id"]] = (now, forecast)
            zones.append({"id": z["id"], "kind": z.get("kind", "zone"), "capacity": z["capacity"],
                          "polygon": z["polygon"],
                          "event": event, "held_event": held, "stale": not fresh, "fallback_count": fallback,
                          "fallback_kind": fallback_kind,
                          "forecast": forecast})
        by_id = {z["id"]: z for z in zones}
        def _effective(z):
            if not z:
                return None
            if z["event"] and not z["stale"]:
                return z["event"]
            return z.get("held_event")
        with self.lock:
            coaches = [dict(c) for c in self.coaches]
            for c in coaches:
                eff = _effective(by_id.get(c["id"]))
                c["source"] = self.train_source
                if eff is not None:
                    c["load"] = eff["count"]
                    c["source"] = "camera"
            g = self.config.get("guidance", {})
            platforms = g.get("platform_zones", [])
            if coaches and platforms:
                valid = any(_effective(by_id.get(z)) is not None for z in platforms)
                if valid and (self.cached is None or now-self.last_guidance >= 1):
                    waiting = [(_effective(by_id.get(z)) or {}).get("count", 0.0) for z in platforms]
                    self.cached = guidance(coaches, waiting, g["distances"], self.previous,
                                           g.get("beta", 1), g.get("distance_weight", 0.5), g.get("eta", 0.3))
                    self.previous = self.cached["probabilities"]
                    self.last_guidance = now
                advice = self.cached if valid else None
            else:
                advice = None
        alerts = self.store.alerts(self.station)
        for alert in alerts:
            candidates = []
            for k in self.config.get("alternatives", {}).get(alert["zone"], []):
                eff = _effective(by_id.get(k))
                if eff is not None and eff["level"] != "Crowded":
                    candidates.append((k, eff))
            alert["suggested_zone"] = min(candidates, key=lambda item: item[1]["occupancy"])[0] if candidates else None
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
    conf: float = Field(default=0.20, gt=0.01, le=1.0)
    detector_size: int = Field(default=640, ge=320, le=1280)
    threshold: float = Field(default=0.35, gt=0.05, le=5.0)
    sample_fps: float = Field(default=12.0, gt=0, le=60)
    realtime: bool = True
    loop: bool = True
    density_overlay: bool = True
    show_boxes: bool = True
    use_calibration: bool = True


class BatchVideoRequest(BaseModel):
    channels: dict[str, str]
    mode: str = "auto"
    detector: str | None = None
    density_kind: str = "student"
    density_weights: str | None = None
    anchor: str = "foot"
    conf: float = Field(default=0.20, gt=0.01, le=1.0)
    detector_size: int = Field(default=640, ge=320, le=1280)
    threshold: float = Field(default=0.45, gt=0.05, le=5.0)
    sample_fps: float = Field(default=6.0, gt=0, le=60)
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


class ChannelState:
    def __init__(self, zone_id, kind, capacity, area_m2):
        self.id = zone_id
        self.kind = kind
        self.capacity = capacity
        self.area_m2 = area_m2
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self.thread = None
        self.seq = 0
        self.latest_jpeg = None
        self.thumb_b64 = None
        self.status = {
            "id": zone_id,
            "kind": kind,
            "capacity": capacity,
            "running": False,
            "state": "idle",
            "source": None,
            "source_name": None,
            "media_kind": None,
            "frame": 0,
            "total_frames": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "det_count": 0,
            "density_count": 0.0,
            "total_count": 0.0,
            "occupancy": 0.0,
            "level": "Less crowded",
            "active_mode": "detector",
            "mode": "auto",
            "density_kind": "student",
            "error": None,
            "seq": 0,
            "job_seq": 0,
        }


class MultiChannelRunner:
    """Thread-safe multi-camera runner sharing one GPU model pool across all station channels."""

    def __init__(self, core, root_dir=None):
        self.core = core
        self.root = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parents[1]
        self.upload_dir = self.root / "runs" / "uploads"
        self.model_lock = threading.RLock()
        self.infer_lock = threading.Lock()
        self.model_cache = {}
        self.channels = {}
        self.sync_channels()

    def sync_channels(self):
        self.stop_all()
        with self.core.lock:
            zones = list(self.core.config["zones"])
        self.channels = {
            z["id"]: ChannelState(z["id"], z.get("kind", "zone"), z["capacity"], z["area_m2"])
            for z in zones
        }

    def resolve_defaults(self):
        det_candidates = [
            ("CrowdHuman Dense YOLO26s (Best General Recall)", "models/detector/crowd_s_best.pt"),
            ("MetroStation YOLO26s (Station Sparse Fine-Tuned)", "models/detector/metro_best.pt"),
            ("MetroStation YOLO26s ONNX", "runs/export/detector/onnx_fp32/metro_best.onnx"),
        ]
        den_candidates = [
            ("CrowdHuman Density Student (Dense Recall, ~17ms)", "student", "models/student_crowd/best.pth"),
            ("FIDTM HRNet ShanghaiB (Highest Head Accuracy)", "fidtm", "models/fidtm/ShanghaiB/model_best.pth"),
            ("MetroStation Density Student (.pth)", "student", "models/student/best.pth"),
            ("MetroStation Density Student (.onnx)", "student", "models/student/best.onnx"),
            ("FIDTM HRNet NWPU", "fidtm", "models/fidtm/NWPU/model_best_nwpu.pth"),
            ("FIDTM HRNet JHU", "fidtm", "models/fidtm/JHU/model_best_jhu.pth"),
            ("FIDTM HRNet QNRF", "fidtm", "models/fidtm/QNRF/model_best_qnrf.pth"),
            ("FIDTM HRNet ShanghaiA", "fidtm", "models/fidtm/ShanghaiA/model_best_57.pth"),
        ]
        detectors = [{"label": lbl, "path": p} for lbl, p in det_candidates if (self.root / p).is_file()]
        densities = [{"label": lbl, "kind": k, "path": p} for lbl, k, p in den_candidates if (self.root / p).is_file()]
        videos = []
        seen_paths = set()
        for folder, group in (
            (self.root / "data" / "demo-input", "sample"),
            (self.root / "data" / "videos", "sample"),
            (self.upload_dir, "uploaded"),
        ):
            if folder.is_dir():
                for f in sorted(folder.iterdir()):
                    if f.is_file() and f.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS):
                        resolved = str(f.resolve())
                        if resolved in seen_paths:
                            continue
                        seen_paths.add(resolved)
                        videos.append({
                            "name": f.name,
                            "path": str(f),
                            "group": group,
                            "kind": "image" if f.suffix.lower() in IMAGE_EXTS else "video",
                            "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                        })
        presets = []
        for pid, lbl, rel in (
            ("channels", "12-Camera Station (2 Platforms · 2 Stairs · 6 Coaches · 2 Exits)", "config/station_channels.json"),
            ("station", "9-Zone Single-Camera Station", "config/station.json"),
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
        p = (self.root / p).resolve() if not p.is_absolute() else p.resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        if p.suffix.lower() not in (VIDEO_EXTS | IMAGE_EXTS):
            raise ValueError(f"Unsupported media extension: {p.suffix}")
        return str(p), p.name, p.suffix.lower() in IMAGE_EXTS

    def _get_detector(self, weights):
        from .models import Detector
        w_path = str((self.root / weights).resolve() if not Path(weights).is_absolute() else weights)
        if not Path(w_path).is_file():
            raise FileNotFoundError(f"Detector checkpoint not found: {weights}")
        key = ("detector", w_path)
        with self.model_lock:
            det = self.model_cache.get(key)
            if det is None:
                det = Detector(w_path, "auto", 640, 0.20, "foot")
                self.model_cache[key] = det
        return det

    def _get_density(self, kind, weights, size=640):
        from .models import FIDTM, StudentPredictor
        w_path = str((self.root / weights).resolve() if not Path(weights).is_absolute() else weights)
        if not Path(w_path).is_file():
            raise FileNotFoundError(f"Density checkpoint not found: {weights}")
        key = (kind, w_path, size)
        with self.model_lock:
            model = self.model_cache.get(key)
            if model is None:
                model = FIDTM(w_path, "auto", size) if kind == "fidtm" else StudentPredictor(w_path, "auto", size)
                self.model_cache[key] = model
        return model

    def _publish_frame(self, ch: ChannelState, out_bgr, updates):
        import cv2
        ok, encoded = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return
        jpg = encoded.tobytes()
        h, w = out_bgr.shape[:2]
        if w > 480:
            tw = 480
            th = max(1, round(h * tw / w))
            thumb = cv2.resize(out_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            ok_t, enc_t = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            tb64 = base64.b64encode(enc_t.tobytes()).decode("ascii") if ok_t else base64.b64encode(jpg).decode("ascii")
        else:
            tb64 = base64.b64encode(jpg).decode("ascii")
        with ch.cond:
            ch.latest_jpeg = jpg
            ch.thumb_b64 = tb64
            ch.seq += 1
            ch.status.update(updates)
            ch.status["seq"] = ch.seq
            ch.status["job_seq"] = ch.status.get("job_seq", 0) + 1
            ch.cond.notify_all()

    def _get_channel(self, channel_id):
        ch = self.channels.get(channel_id)
        if ch is None:
            raise ValueError(f"Unknown channel: {channel_id}")
        return ch

    def default_channel_id(self):
        return next(iter(self.channels))

    def snapshot_statuses(self):
        out = {}
        for cid, ch in self.channels.items():
            with ch.lock:
                out[cid] = dict(ch.status)
        return out

    def snapshot_status(self, channel_id=None):
        cid = channel_id or self.default_channel_id()
        ch = self._get_channel(cid)
        with ch.lock:
            return dict(ch.status)

    def wait_frame(self, channel_id, last_seq, timeout=0.5):
        cid = channel_id or self.default_channel_id()
        ch = self._get_channel(cid)
        with ch.cond:
            if ch.seq == last_seq:
                ch.cond.wait(timeout=timeout)
            return ch.seq, ch.latest_jpeg, bool(ch.status["running"])

    def collect_changed_frames(self, last_seqs):
        frames = {}
        statuses = {}
        for cid, ch in self.channels.items():
            with ch.lock:
                statuses[cid] = dict(ch.status)
                if ch.thumb_b64 is not None and ch.seq != last_seqs.get(cid, -1):
                    frames[cid] = {"seq": ch.seq, "jpg": ch.thumb_b64, "status": statuses[cid]}
                    last_seqs[cid] = ch.seq
        return frames, statuses

    def stop_channel(self, channel_id):
        ch = self._get_channel(channel_id)
        thread = None
        with ch.cond:
            ch.stop_event.set()
            thread = ch.thread
            ch.cond.notify_all()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with ch.cond:
            ch.thread = None
            ch.status["running"] = False
            if ch.status["state"] == "running":
                ch.status["state"] = "stopped"
            ch.cond.notify_all()
        return self.snapshot_status(channel_id)

    def stop_all(self):
        threads = []
        for ch in self.channels.values():
            with ch.cond:
                ch.stop_event.set()
                if ch.thread is not None and ch.thread.is_alive():
                    threads.append((ch, ch.thread))
                ch.cond.notify_all()
        for ch, t in threads:
            t.join(timeout=5.0)
        for ch in self.channels.values():
            with ch.cond:
                ch.thread = None
                ch.status["running"] = False
                if ch.status["state"] == "running":
                    ch.status["state"] = "stopped"
                ch.cond.notify_all()

    def _channel_config(self, channel_id, full_config_mode=False):
        with self.core.lock:
            cfg = json.loads(json.dumps(self.core.config))
        if full_config_mode or len(cfg["zones"]) == 1:
            return cfg
        z = next((item for item in cfg["zones"] if item["id"] == channel_id), None)
        if z is None:
            raise ValueError(f"Zone not found for channel {channel_id}")
        z = dict(z)
        # Each dedicated channel camera observes its full frame.
        z["polygon"] = [[0, 0], [1, 0], [1, 1], [0, 1]]
        lines = [l for l in cfg.get("lines", []) if l.get("zone") == channel_id]
        return {"station": cfg["station"], "zones": [z], "lines": lines}

    def start(self, job: VideoJobRequest, channel_id=None, full_config_mode=False):
        from types import SimpleNamespace
        from .run import Pipeline

        cid = channel_id or self.default_channel_id()
        ch = self._get_channel(cid)
        self.stop_channel(cid)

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

        active_config = self._channel_config(cid, full_config_mode=full_config_mode)

        calib_path = None
        if job.use_calibration:
            cand = defaults["calibrations"].get(den_kind)
            if cand:
                calib_data = _read_json_if(self.root / cand)
                station_id = active_config["station"]
                zone_ids = {z["id"] for z in active_config["zones"]}
                if calib_data and set(calib_data.get(station_id, {})) & zone_ids:
                    calib_path = str((self.root / cand).resolve())

        args = SimpleNamespace(
            mode=mode,
            detector=det_path,
            density_kind=den_kind,
            density_weights=den_path,
            device="auto",
            density_device=None,
            detector_size=job.detector_size,
            density_size=640,
            tile_size=0,
            ort_provider="auto",
            trt_cache=None,
            conf=job.conf,
            anchor=job.anchor if job.anchor in ("foot", "center") else "foot",
            threshold=job.threshold,
            margin=0.10,
            alpha=0.45,
            probe_interval=1.0,
            calibration=calib_path,
            density_overlay=job.density_overlay and mode != "detector",
            headway=None,
        )

        det_model = self._get_detector(det_path) if mode != "density" else None
        den_model = self._get_density(den_kind, den_path, 640) if mode != "detector" else None
        pipe = Pipeline(args, active_config, detector_model=det_model, density_model=den_model)

        if full_config_mode:
            self.core.clear_held()
        else:
            self.core.clear_zone(cid)

        ch.stop_event.clear()
        with ch.cond:
            ch.status.update({
                "running": True,
                "state": "starting",
                "source": src_val,
                "source_name": src_name,
                "media_kind": "image" if is_image else "video",
                "frame": 0,
                "total_frames": 1 if is_image else 0,
                "fps": 0.0,
                "latency_ms": 0.0,
                "det_count": 0,
                "density_count": 0.0,
                "total_count": 0.0,
                "occupancy": 0.0,
                "level": "Less crowded",
                "active_mode": mode,
                "mode": mode,
                "density_kind": den_kind,
                "error": None,
                "job_seq": 0,
            })
            ch.cond.notify_all()

        def worker():
            import cv2
            from .density_train import read_image
            from .run import draw

            cap = None
            try:
                if is_image:
                    frame = read_image(src_val)
                    with self.infer_lock:
                        if det_model is not None:
                            det_model.size, det_model.confidence, det_model.anchor = job.detector_size, job.conf, args.anchor
                        events, dets, heat = pipe.process(frame, 0.0, still=True)
                    self.core.ingest_many([Event(**ev) for ev in events])
                    out = draw(frame, active_config, events, dets, heat, job.show_boxes)
                    lat = events[0]["latency_ms"] if events else 0.0
                    total_c = round(sum(e["count"] for e in events), 1)
                    den_c = round(sum((e.get("raw_density") or 0.0) for e in events), 1)
                    occ = round(max((e["occupancy"] for e in events), default=0.0), 1)
                    lvl = events[0]["level"] if events else "Less crowded"
                    amode = events[0]["mode"] if events else mode
                    self._publish_frame(ch, out, {
                        "running": False, "state": "completed", "frame": 1, "total_frames": 1,
                        "fps": round(1000.0 / max(1.0, lat), 1), "latency_ms": lat,
                        "det_count": len(dets), "density_count": den_c, "total_count": total_c,
                        "occupancy": occ, "level": lvl, "active_mode": amode,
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
                last_den_c = 0.0
                ema_fps = 0.0
                last_events = None
                pending_ingest = False

                while not ch.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        if job.loop and not is_cam and total_frames > 0:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            index = 0
                            next_sample = 0.0
                            start_t = time.monotonic()
                            pipe.tracker.reset()
                            continue
                        break
                    clock = (time.monotonic() - start_t) if is_cam else (index / src_fps)
                    index += 1
                    if clock + 1e-6 < next_sample:
                        continue
                    next_sample = clock + 1.0 / sample_fps
                    if job.realtime and not is_cam:
                        wait_s = (start_t + clock) - time.monotonic()
                        if wait_s > 0 and ch.stop_event.wait(min(wait_s, 0.25)):
                            break
                    t0 = time.perf_counter()
                    with self.infer_lock:
                        if det_model is not None:
                            det_model.size, det_model.confidence, det_model.anchor = job.detector_size, job.conf, args.anchor
                        events, dets, heat = pipe.process(frame, clock)
                    last_events = events
                    pending_ingest = True
                    now_m = time.monotonic()
                    if now_m - last_ingest >= 0.35:
                        self.core.ingest_many([Event(**ev) for ev in events])
                        last_ingest = now_m
                        pending_ingest = False
                    out = draw(frame, active_config, events, dets, heat, job.show_boxes)
                    dt = max(1e-4, time.perf_counter() - t0)
                    inst_fps = 1.0 / dt
                    ema_fps = inst_fps if ema_fps == 0 else 0.7 * ema_fps + 0.3 * inst_fps
                    lat = events[0]["latency_ms"] if events else round(dt * 1000, 1)
                    total_c = round(sum(e["count"] for e in events), 1)
                    if any(e.get("raw_density") is not None for e in events):
                        last_den_c = round(sum((e.get("raw_density") or 0.0) for e in events), 1)
                    occ = round(max((e["occupancy"] for e in events), default=0.0), 1)
                    lvl = events[0]["level"] if events else "Less crowded"
                    amode = events[0]["mode"] if events else mode
                    self._publish_frame(ch, out, {
                        "running": True,
                        "state": "running",
                        "frame": index,
                        "total_frames": total_frames,
                        "fps": round(ema_fps, 1),
                        "latency_ms": lat,
                        "det_count": len(dets),
                        "density_count": last_den_c,
                        "total_count": total_c,
                        "occupancy": occ,
                        "level": lvl,
                        "active_mode": amode,
                    })

                if pending_ingest and last_events:
                    self.core.ingest_many([Event(**ev) for ev in last_events])

                with ch.cond:
                    ch.status["running"] = False
                    if ch.status["state"] in ("running", "starting"):
                        ch.status["state"] = "stopped" if ch.stop_event.is_set() else "completed"
                    ch.cond.notify_all()
            except Exception as exc:
                with ch.cond:
                    ch.status["running"] = False
                    ch.status["state"] = "error"
                    ch.status["error"] = str(exc)
                    ch.cond.notify_all()
            finally:
                if cap is not None:
                    cap.release()

        ch.thread = threading.Thread(target=worker, daemon=True)
        ch.thread.start()
        return self.snapshot_status(cid)

    def start_batch(self, batch: BatchVideoRequest):
        if not batch.channels:
            raise ValueError("No channels specified")
        for cid in batch.channels:
            self._get_channel(cid)
        eff_fps = min(batch.sample_fps, 5.0) if len(batch.channels) >= 4 else batch.sample_fps
        results = {}
        for cid, source in batch.channels.items():
            req = VideoJobRequest(
                source=source,
                mode=batch.mode,
                detector=batch.detector,
                density_kind=batch.density_kind,
                density_weights=batch.density_weights,
                anchor=batch.anchor,
                conf=batch.conf,
                detector_size=batch.detector_size,
                threshold=batch.threshold,
                sample_fps=eff_fps,
                realtime=batch.realtime,
                loop=batch.loop,
                density_overlay=batch.density_overlay,
                show_boxes=batch.show_boxes,
                use_calibration=batch.use_calibration,
            )
            results[cid] = self.start(req, channel_id=cid)
        return results


def create_app(config_path, db_path, forecast_path=None, mqtt_host=None, mqtt_port=1883, bmrcl_path=None):
    config = load_station(config_path)
    artifact = load_forecaster(forecast_path) if forecast_path else None
    store = Store(db_path)
    core = Core(config, store, artifact)
    runner = MultiChannelRunner(core)
    web = Path(__file__).parent/"web"

    bmrcl_target = Path(bmrcl_path) if bmrcl_path else (runner.root / "models/forecast/bmrcl_forecast.joblib")
    bmrcl_cache = {"mtime": None, "artifact": None}
    bmrcl_lock = threading.Lock()

    def get_bmrcl_artifact():
        from .bmrcl import load_bmrcl_artifact
        with bmrcl_lock:
            if not bmrcl_target.is_file():
                bmrcl_cache["mtime"] = None
                bmrcl_cache["artifact"] = None
                return None
            mt = bmrcl_target.stat().st_mtime
            if bmrcl_cache["mtime"] != mt or bmrcl_cache["artifact"] is None:
                bmrcl_cache["artifact"] = load_bmrcl_artifact(bmrcl_target)
                bmrcl_cache["mtime"] = mt
            return bmrcl_cache["artifact"]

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
        runner.stop_all()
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
            "channels": runner.snapshot_statuses(),
            "video": runner.snapshot_status(),
        }

    @app.post("/api/config/preset")
    def switch_preset(req: ConfigPresetRequest):
        mapping = {
            "channels": runner.root / "config" / "station_channels.json",
            "station": runner.root / "config" / "station.json",
            "camera_a": runner.root / "config" / "camera_a.json",
            "full_frame": runner.root / "config" / "full_frame.json",
        }
        target = mapping.get(req.preset)
        if target is None or not target.is_file():
            raise HTTPException(404, "Unknown station preset")
        runner.stop_all()
        core.set_config(load_station(target))
        runner.sync_channels()
        return {"preset": req.preset, "station": core.station, "zones": list(core.zones)}

    async def _save_upload(request: Request, filename: str):
        import re
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or "upload.mp4"
        ext = Path(safe).suffix.lower()
        if ext not in (VIDEO_EXTS | IMAGE_EXTS):
            raise HTTPException(400, f"Unsupported media type: {ext}")
        runner.upload_dir.mkdir(parents=True, exist_ok=True)
        target = runner.upload_dir / f"{int(time.time() * 1000)}_{safe}"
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

    @app.post("/api/video/upload")
    async def upload_video(request: Request, filename: str = "upload.mp4"):
        return await _save_upload(request, filename)

    @app.post("/api/channels/{channel_id}/upload")
    async def upload_channel_video(channel_id: str, request: Request, filename: str = "upload.mp4"):
        if channel_id not in runner.channels:
            raise HTTPException(404, f"Unknown channel: {channel_id}")
        info = await _save_upload(request, filename)
        info["channel_id"] = channel_id
        return info

    @app.post("/api/video/start")
    def start_video(req: VideoJobRequest):
        try:
            return runner.start(req, full_config_mode=True)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/video/stop")
    def stop_video():
        runner.stop_all()
        return runner.snapshot_status()

    @app.get("/api/video/status")
    def video_status():
        return runner.snapshot_status()

    @app.get("/api/video/frame.jpg")
    def video_frame():
        _, jpg, _ = runner.wait_frame(None, -1, timeout=0.01)
        if not jpg:
            raise HTTPException(404, "No processed frame available yet")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/video/stream")
    async def video_stream():
        async def generate():
            prev_seq = -1
            while True:
                new_seq, jpg, running = await asyncio.to_thread(runner.wait_frame, None, prev_seq, 0.5)
                if jpg and new_seq != prev_seq:
                    prev_seq = new_seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                           str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                elif not running:
                    await asyncio.sleep(0.2)
        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/channels/status")
    def channels_status():
        return runner.snapshot_statuses()

    @app.post("/api/channels/start-batch")
    def start_channels_batch(req: BatchVideoRequest):
        try:
            return runner.start_batch(req)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/channels/stop-all")
    def stop_all_channels():
        runner.stop_all()
        return runner.snapshot_statuses()

    @app.post("/api/channels/{channel_id}/start")
    def start_channel(channel_id: str, req: VideoJobRequest):
        try:
            return runner.start(req, channel_id=channel_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/channels/{channel_id}/stop")
    def stop_channel(channel_id: str):
        try:
            return runner.stop_channel(channel_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/channels/{channel_id}/frame.jpg")
    def channel_frame(channel_id: str):
        try:
            _, jpg, _ = runner.wait_frame(channel_id, -1, timeout=0.01)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        if not jpg:
            raise HTTPException(404, "No processed frame available yet")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/channels/{channel_id}/stream")
    async def channel_stream(channel_id: str):
        if channel_id not in runner.channels:
            raise HTTPException(404, f"Unknown channel: {channel_id}")
        async def generate():
            prev_seq = -1
            while True:
                new_seq, jpg, running = await asyncio.to_thread(runner.wait_frame, channel_id, prev_seq, 0.5)
                if jpg and new_seq != prev_seq:
                    prev_seq = new_seq
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                           str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                elif not running:
                    await asyncio.sleep(0.2)
        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        last_seqs = {}
        last_state_at = 0.0
        try:
            while True:
                frames, statuses = runner.collect_changed_frames(last_seqs)
                now = time.monotonic()
                payload = {"frames": frames, "channels": statuses}
                if frames or (now - last_state_at >= 0.6):
                    payload["state"] = core.snapshot()
                    last_state_at = now
                await ws.send_json(payload)
                await asyncio.sleep(0.12)
        except (WebSocketDisconnect, RuntimeError):
            pass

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
            "bmrcl_forecast": _read_json_if(root / "models/forecast/bmrcl_forecast.metrics.json"),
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
        from .bmrcl import norm_station
        from .network import read_csv, route
        nodes_p = runner.root / "data/raw/network/bengaluru_metro_nodes.csv"
        edges_p = runner.root / "data/raw/network/bengaluru_metro_edges.csv"
        if not nodes_p.is_file() or not edges_p.is_file():
            raise HTTPException(404, "Network CSV files not found")
        nodes = read_csv(nodes_p)
        alias_map = {}
        for n in nodes:
            cname = n["station_name"].strip()
            for cand in [cname, n["station_code"], *n.get("alt_names", "").split("|")]:
                if cand.strip():
                    alias_map[norm_station(cand)] = cname
        try:
            return route(nodes, read_csv(edges_p), alias_map.get(norm_station(start), start),
                         alias_map.get(norm_station(end), end))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/passenger/route-forecast")
    def passenger_route_forecast(start: str, end: str, hour: int | None = None,
                                 day_type: str = "auto", headway: float | None = None):
        from .bmrcl import evaluate_passenger_journey
        from .network import read_csv
        if hour is not None and not (0 <= hour <= 23):
            raise HTTPException(400, "hour must be in 0..23")
        if headway is not None and headway <= 0:
            raise HTTPException(400, "headway must be positive")
        if day_type not in ("auto", "weekday", "weekend"):
            raise HTTPException(400, "day_type must be auto, weekday, or weekend")
        nodes_p = runner.root / "data/raw/network/bengaluru_metro_nodes.csv"
        edges_p = runner.root / "data/raw/network/bengaluru_metro_edges.csv"
        if not nodes_p.is_file() or not edges_p.is_file():
            raise HTTPException(404, "Network CSV files not found")
        snap = core.snapshot()
        with core.lock:
            cfg = dict(core.config)
        try:
            return evaluate_passenger_journey(
                get_bmrcl_artifact(),
                read_csv(nodes_p),
                read_csv(edges_p),
                cfg,
                snap,
                start,
                end,
                hour=hour,
                day_type=day_type,
                headway_min=headway,
            )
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


def create_default_app():
    import os
    default_cfg = "config/station_channels.json" if Path("config/station_channels.json").is_file() else "config/station.json"
    cfg = os.environ.get("SARATHI_CONFIG", default_cfg)
    db = os.environ.get("SARATHI_DB", "runs/core.sqlite3")
    forecast = os.environ.get("SARATHI_FORECAST")
    if not forecast:
        for cand in ("models/forecast/forecast.joblib", "models/forecast/synthetic_demo.joblib"):
            if Path(cand).is_file():
                forecast = cand
                break
    return create_app(cfg, db, forecast, os.environ.get("SARATHI_MQTT_HOST"), int(os.environ.get("SARATHI_MQTT_PORT", "1883")))


def main():
    import os
    import uvicorn
    default_cfg = "config/station_channels.json" if Path("config/station_channels.json").is_file() else "config/station.json"
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.environ.get("SARATHI_CONFIG", default_cfg))
    p.add_argument("--db", default=os.environ.get("SARATHI_DB", "runs/core.sqlite3"))
    p.add_argument("--forecast")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    p.add_argument("--mqtt-host", default=os.environ.get("SARATHI_MQTT_HOST"))
    p.add_argument("--mqtt-port", type=int, default=int(os.environ.get("SARATHI_MQTT_PORT", "1883")))
    a = p.parse_args()
    forecast = a.forecast
    if not forecast:
        for cand in ("models/forecast/forecast.joblib", "models/forecast/synthetic_demo.joblib"):
            if Path(cand).is_file():
                forecast = cand
                break
    uvicorn.run(create_app(a.config, a.db, forecast, a.mqtt_host, a.mqtt_port),
                host=a.host, port=a.port)


if __name__ == "__main__":
    main()
