"""Run the edge pipeline on an image, image directory, video or camera."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.request

import cv2
import numpy as np

from .calibrate import apply_calibration
from .core import load_station, Router, ZoneState
from .models import BoxTracker, Detector, FIDTM, StudentPredictor, point_density
from .prepare import IMAGE_EXTS


def zone_masks(zones, h, w):
    masks, used = {}, np.zeros((h, w), np.uint8)
    for z in zones:
        poly = np.array([(round(x*(w-1)), round(y*(h-1))) for x, y in z["polygon"]], np.int32)
        raw = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raw, [poly], 1)
        mask = (raw > 0) & (used == 0)
        if not mask.any():
            raise ValueError(f"Zone {z['id']} has no pixels at this resolution")
        masks[z["id"]] = mask
        used[mask] = 1
    return masks


def point_zone(masks, x, y, h, w):
    if not (0 <= x < w and 0 <= y < h):
        return None
    return next((key for key, mask in masks.items() if mask[int(y), int(x)]), None)


class LineCounter:
    def __init__(self, lines):
        self.lines = lines
        self.tracks = {}
        self.counts = {line["id"]: [0, 0] for line in lines}

    def update(self, detections, h, w, now):
        self.tracks = {k: v for k, v in self.tracks.items() if now-v[1] < 5}
        for det in detections:
            if det["id"] is None:
                continue
            x, y = det["anchor"][0]/w, det["anchor"][1]/h
            for line in self.lines:
                ax, ay = line["a"]
                bx, by = line["b"]
                dx, dy = bx-ax, by-ay
                length = (dx*dx+dy*dy)**0.5
                if not length:
                    continue
                side = ((x-ax)*dy-(y-ay)*dx)/length
                if abs(side) < 0.008:
                    continue
                key = (line["id"], det["id"])
                old = self.tracks.get(key)
                sign = 1 if side > 0 else -1
                if old and old[0] != sign:
                    ox, oy = old[2]
                    old_side = ((ox-ax)*dy-(oy-ay)*dx)/length
                    t = old_side/(old_side-side)
                    ix, iy = ox+t*(x-ox), oy+t*(y-oy)
                    along = ((ix-ax)*dx+(iy-ay)*dy)/(length*length)
                    if 0 <= along <= 1:
                        self.counts[line["id"]][0 if sign > 0 else 1] += 1
                self.tracks[key] = (sign, now, (x, y))


class Sink:
    def __init__(self, args):
        self.file = None
        self.mqtt = None
        self.url = args.core_url
        if args.events:
            path = Path(args.events)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("a", encoding="utf-8")
        if args.mqtt_host:
            import paho.mqtt.client as mqtt
            self.mqtt = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            self.mqtt.connect(args.mqtt_host, args.mqtt_port, 30)
            self.mqtt.loop_start()

    def send(self, events):
        for event in events:
            line = json.dumps(event, allow_nan=False)
            if self.file:
                self.file.write(line+"\n")
            if self.mqtt:
                topic = f"metro/{event['station']}/{event['zone']}/state"
                self.mqtt.publish(topic, line, qos=1)
            if self.url:
                try:
                    req = urllib.request.Request(self.url.rstrip("/")+"/api/events", data=line.encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=1) as response:
                        response.read()
                except (OSError, ValueError) as exc:
                    print("Core delivery failed:", exc, flush=True)
        if self.file:
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
        if self.mqtt:
            self.mqtt.loop_stop()
            self.mqtt.disconnect()


class Pipeline:
    def __init__(self, args, config, detector_model=None, density_model=None):
        self.args, self.config = args, config
        self.detector = detector_model if detector_model is not None else (
            Detector(args.detector, args.device, args.detector_size, args.conf, args.anchor) if args.mode != "density" else None
        )
        if self.detector is not None:
            self.detector.size = args.detector_size
            self.detector.confidence = args.conf
            self.detector.anchor = args.anchor
        self.density = density_model
        if self.density is None and args.mode != "detector":
            if args.density_kind == "fidtm":
                self.density = FIDTM(args.density_weights, args.density_device or args.device,
                                     args.density_size, getattr(args, "tile_size", 0))
            else:
                self.density = StudentPredictor(args.density_weights, args.density_device or args.device, args.density_size,
                    getattr(args, "ort_provider", "auto"), getattr(args, "trt_cache", None))
        self.calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8")) if args.calibration else {}
        self.states = {z["id"]: ZoneState() for z in config["zones"]}
        self.routers = {z["id"]: Router(args.threshold, args.margin) for z in config["zones"]}
        self.lines = LineCounter(config.get("lines", []))
        self.tracker = BoxTracker()
        self.shape, self.masks, self.last_probe = None, {}, -float("inf")

    def process(self, frame, clock, still=False):
        start = time.perf_counter()
        if still:
            self.states = {z["id"]: ZoneState() for z in self.config["zones"]}
            self.routers = {z["id"]: Router(self.args.threshold, self.args.margin) for z in self.config["zones"]}
        h, w = frame.shape[:2]
        if self.shape != (h, w):
            self.masks = zone_masks(self.config["zones"], h, w)
            self.shape = (h, w)
        masks = self.masks
        if self.detector:
            if getattr(self, "tracker", None) is not None:
                dets = self.detector.predict(frame, track=not still, tracker=self.tracker)
            else:
                dets = self.detector.predict(frame, track=not still)
        else:
            dets = []
        if self.detector and not still:
            self.lines.update(dets, h, w, clock)
        det_counts = {key: 0 for key in masks}
        foreground = np.zeros((h, w), np.uint8)
        for d in dets:
            x, y = d["anchor"]
            key = point_zone(masks, min(x, w-1), min(y, h-1), h, w)
            if key:
                det_counts[key] += 1
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(foreground, (x1, y1), (x2, y2), 1, -1)
        probe = self.density is not None and (
            self.args.mode == "density" or still or bool(self.calibration) or
            getattr(self.args, "density_overlay", False) or
            clock-self.last_probe >= self.args.probe_interval or
            any(r.mode == "density" for r in self.routers.values()))
        density_counts = {key: None for key in masks}
        points, density_map = [], None
        def run_density():
            nonlocal probe, points, density_map, density_counts
            prediction = self.density.predict(frame)
            self.last_probe = clock
            probe = True
            if self.args.density_kind == "fidtm":
                points = prediction
                density_counts = {key: 0.0 for key in masks}
                for x, y in points:
                    key = point_zone(masks, x, y, h, w)
                    if key:
                        density_counts[key] += 1
            else:
                density_map = prediction
                density_counts = {key: float(density_map[mask].sum()) for key, mask in masks.items()}
        if probe:
            run_density()
        modes = {}
        for z in self.config["zones"]:
            key = z["id"]
            d = float(det_counts[key]) if self.detector else None
            n = density_counts[key]
            if self.args.mode == "auto":
                coarse = max(d or 0, n or 0)/z["area_m2"]
                # Also engage density when occlusion makes density count far exceed detector boxes.
                if d is not None and n is not None and n >= d + 5 and n >= 1.6 * max(1.0, d):
                    coarse = max(coarse, self.args.threshold + self.args.margin + 1e-3)
                modes[key] = self.routers[key].update(coarse)
            else:
                modes[key] = "density" if self.args.mode == "density" else "detector"
        # A zone can transition from detector to density on an unprobed frame.
        if not probe and self.density is not None and any(m == "density" for m in modes.values()):
            run_density()
        results = []
        heat = np.zeros((h, w), np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        quality = min(1.0, float(gray.mean())/65) * min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var())/80)
        for z in self.config["zones"]:
            key = z["id"]
            d = float(det_counts[key]) if self.detector else None
            n = density_counts[key]
            mode = modes[key]
            raw = n if mode == "density" else d
            if raw is None:
                raise RuntimeError("Selected branch has no current prediction")
            fg = float(foreground[masks[key]].mean()) if self.detector else None
            corrected = apply_calibration(self.calibration, self.config["station"], key, d, n, fg)
            count = corrected if corrected is not None else raw
            smoothed, occupancy, level = self.states[key].update(count, z["capacity"], self.args.alpha)
            agreement = 1/(1+abs(d-n)/max(1.0, (d+n)/2)) if d is not None and n is not None else 0.5
            event = {"station": self.config["station"], "zone": key,
                     "ts": datetime.now(timezone.utc).isoformat(), "count": round(smoothed, 3),
                     "raw_count": round(raw, 3), "capacity": z["capacity"],
                     "occupancy": round(occupancy, 3), "level": level,
                     "confidence": round(quality*agreement, 3), "mode": mode,
                     "raw_det": d, "raw_density": n, "foreground": fg,
                     "calibrated": corrected is not None}
            if getattr(self.args, "headway", None) is not None:
                event["headway"] = self.args.headway
            results.append(event)
        if density_map is None and probe and self.args.density_kind == "fidtm":
            density_map = point_density((h, w), points)
        det_map = point_density((h, w), [d["anchor"] for d in dets]) if dets else np.zeros((h, w), np.float32)
        for event in results:
            mask = masks[event["zone"]]
            use_density = event["mode"] == "density" or getattr(self.args, "density_overlay", False)
            branch = density_map if use_density and density_map is not None else det_map
            heat[mask] = branch[mask]
        elapsed = (time.perf_counter()-start)*1000
        for event in results:
            event["latency_ms"] = round(elapsed, 2)
            flow = [dict(id=l["id"], positive=self.lines.counts[l["id"]][0],
                         negative=self.lines.counts[l["id"]][1]) for l in self.lines.lines
                    if l["zone"] == event["zone"]]
            if flow and self.detector and not still:
                event["flow"] = flow
        return results, dets, heat


def draw(frame, config, events, dets, heat, show_boxes):
    out = frame.copy()
    max_heat = float(heat.max(initial=0))
    if max_heat > 0:
        normalized = np.uint8(np.clip(heat * (255.0 / max_heat), 0, 255))
        colors = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        nz = normalized > 2
        if nz.any():
            alpha = (normalized[nz].astype(np.float32) * (0.60 / 255.0))[:, None]
            out[nz] = np.uint8(out[nz].astype(np.float32) * (1.0 - alpha) + colors[nz].astype(np.float32) * alpha)
    h, w = frame.shape[:2]
    if show_boxes:
        for d in dets:
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(out, (x1, y1), (x2, y2), (80, 230, 100), 1)
            if d["id"] is not None:
                cv2.putText(out, str(d["id"]), (x1, max(12, y1)), cv2.FONT_HERSHEY_SIMPLEX, .4, (80, 230, 100), 1)
    for l in config.get("lines", []):
        ax, ay = round(l["a"][0]*(w-1)), round(l["a"][1]*(h-1))
        bx, by = round(l["b"][0]*(w-1)), round(l["b"][1]*(h-1))
        cv2.line(out, (ax, ay), (bx, by), (255, 210, 60), 2, cv2.LINE_AA)
    for z, e in zip(config["zones"], events):
        poly = np.array([(round(x*(w-1)), round(y*(h-1))) for x, y in z["polygon"]], np.int32)
        color = {"Less crowded": (60, 175, 90), "Moderate": (20, 170, 240), "Crowded": (60, 60, 235)}[e["level"]]
        cv2.polylines(out, [poly], True, color, 2)
        x, y = poly.min(axis=0)
        label = f"{z['id']} {e['count']:.0f} {e['mode'][:3]}"
        lx, ly = int(x)+4, min(h-6, int(y)+18)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        cv2.rectangle(out, (lx-3, ly-th-3), (lx+tw+3, ly+3), (20, 28, 40), -1)
        cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="Image, image folder, video or camera index")
    p.add_argument("--config", default="config/station.json")
    p.add_argument("--mode", choices=("auto", "detector", "density"), default="auto")
    p.add_argument("--detector", default="models/detector/full_best.pt")
    p.add_argument("--density-kind", choices=("fidtm", "student"), default="fidtm")
    p.add_argument("--density-weights", default="models/fidtm/ShanghaiA/model_best_57.pth")
    p.add_argument("--device", default="auto")
    p.add_argument("--density-device")
    p.add_argument("--detector-size", type=int, default=640)
    p.add_argument("--density-size", type=int, default=640)
    p.add_argument("--tile-size", type=int, default=0, help="Optional overlapping FIDTM tiles in source pixels")
    p.add_argument("--ort-provider", choices=("auto", "cpu", "cuda", "tensorrt"), default="auto")
    p.add_argument("--trt-cache", help="Optional TensorRT execution provider engine cache")
    p.add_argument("--zone-ids", nargs="+", help="Process only these camera zones")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--anchor", choices=("foot", "center"), default="foot")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--probe-interval", type=float, default=2.0)
    p.add_argument("--sample-fps", type=float, default=5)
    p.add_argument("--event-interval", type=float, default=1)
    p.add_argument("--headway", type=float, help="Optional current train headway in minutes")
    p.add_argument("--calibration")
    p.add_argument("--events", help="Append counts-only JSONL locally")
    p.add_argument("--core-url", help="Core base URL for HTTP ingestion")
    p.add_argument("--mqtt-host")
    p.add_argument("--mqtt-port", type=int, default=1883)
    p.add_argument("--output", help="Annotated image/video path, or directory for image folders")
    p.add_argument("--show", action="store_true")
    p.add_argument("--hide-boxes", action="store_true")
    p.add_argument("--density-overlay", action="store_true", help="Run the density model every frame and overlay it with boxes")
    p.add_argument("--realtime", action="store_true", help="Pace video replay at source speed")
    a = p.parse_args()
    if min(a.sample_fps, a.event_interval, a.probe_interval) <= 0 or not 0 < a.alpha <= 1:
        p.error("Rates and intervals must be positive and alpha must be in (0, 1]")
    if not 0 < a.conf <= 1:
        p.error("conf must be in (0, 1]")
    if min(a.detector_size, a.density_size) < 1 or a.tile_size < 0:
        p.error("Model sizes must be positive and tile size cannot be negative")
    if a.headway is not None and a.headway <= 0:
        p.error("headway must be positive")
    if a.mode == "detector" and a.density_overlay:
        p.error("density-overlay requires auto or density mode")
    config = load_station(a.config)
    if a.zone_ids:
        available = {z["id"] for z in config["zones"]}
        if not set(a.zone_ids) <= available:
            p.error("Unknown zone ID")
        config["zones"] = [z for z in config["zones"] if z["id"] in a.zone_ids]
        config["lines"] = [l for l in config.get("lines", []) if l["zone"] in a.zone_ids]
    source = Path(a.source)
    camera = a.source.isdecimal()
    if not camera and not source.exists():
        p.error("Source does not exist")
    if a.output and not camera and source.is_file() and Path(a.output).resolve() == source.resolve():
        p.error("Output must differ from input")
    pipeline = Pipeline(a, config)
    sink = Sink(a)
    writer = cap = None
    try:
        if not camera and (source.is_dir() or source.suffix.lower() in IMAGE_EXTS):
            from .density_train import read_image
            images = sorted(x for x in source.iterdir() if x.suffix.lower() in IMAGE_EXTS) if source.is_dir() else [source]
            if not images:
                raise ValueError("No input images")
            for image in images:
                frame = read_image(image)
                events, dets, heat = pipeline.process(frame, 0, still=True)
                sink.send(events)
                out = draw(frame, config, events, dets, heat, not a.hide_boxes)
                if a.output:
                    target = Path(a.output)/image.name if source.is_dir() else Path(a.output)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.resolve() == image.resolve():
                        raise ValueError("Output must differ from input")
                    ok, encoded = cv2.imencode(target.suffix, out)
                    if not ok:
                        raise ValueError("Could not encode output image")
                    encoded.tofile(str(target))
                if a.show:
                    cv2.imshow("Metro Sarathi", out)
                    if cv2.waitKey(0) & 0xFF in (27, ord("q"), ord("Q")):
                        break
            return
        cap = cv2.VideoCapture(int(a.source) if camera else a.source)
        if not cap.isOpened():
            raise ValueError("Could not open source")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 0 < fps < 240 else 30.0
        output_fps = min(fps, a.sample_fps)
        start, index, next_sample, next_event = time.monotonic(), 0, 0.0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            clock = time.monotonic()-start if camera else index/fps
            index += 1
            if clock+1e-6 < next_sample:
                continue
            next_sample = clock + 1/output_fps
            if a.realtime and not camera:
                time.sleep(max(0, start+clock-time.monotonic()))
            events, dets, heat = pipeline.process(frame, clock)
            if clock+1e-6 >= next_event:
                sink.send(events)
                next_event = clock+a.event_interval
            out = draw(frame, config, events, dets, heat, not a.hide_boxes)
            if a.output:
                if writer is None:
                    target = Path(a.output)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (w, h))
                    if not writer.isOpened():
                        raise ValueError("Could not create output video")
                writer.write(out)
            if a.show:
                cv2.imshow("Metro Sarathi", out)
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        sink.close()
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
