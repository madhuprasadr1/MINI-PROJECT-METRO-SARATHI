"""Inference models. FIDTM predicts head peaks, while the student predicts mass."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def device_name(value="auto"):
    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return f"cuda:{value}" if str(value).isdecimal() else value


def image_tensor(bgr, device):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255)
    mean = x.new_tensor(MEAN)[:, None, None]
    std = x.new_tensor(STD)[:, None, None]
    return ((x-mean)/std).unsqueeze(0).to(device)


def resize_input(frame, max_side):
    h, w = frame.shape[:2]
    scale = min(1.0, max_side/max(h, w))
    nh, nw = max(1, round(h*scale)), max(1, round(w*scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA) if (nh, nw) != (h, w) else frame
    padded = cv2.copyMakeBorder(resized, 0, (-nh) % 32, 0, (-nw) % 32, cv2.BORDER_CONSTANT, value=(104, 116, 124))
    return padded, (nh, nw)


def load_state(path):
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"No state dictionary in {path}")
    return {k.removeprefix("module."): v for k, v in obj.items()}


def peak_points(score, relative=100/255, minimum=0.1):
    """FIDTM local maxima, with connected plateaus reduced to one point."""
    score = np.nan_to_num(np.asarray(score, dtype=np.float32), nan=0, posinf=0, neginf=0)
    maximum = float(score.max(initial=0))
    if maximum < minimum:
        return []
    local = (score >= cv2.dilate(score, np.ones((3, 3), np.uint8))) & (score >= relative*maximum)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(local.astype(np.uint8), 8)
    return [(float(centers[i, 0]), float(centers[i, 1])) for i in range(1, n)]


class FIDTM:
    def __init__(self, weights, device="auto", max_side=640, tile=0):
        from .vendor.seg_hrnet import HighResolutionNet
        config_path = Path(__file__).parent / "vendor" / "seg_hrnet_w48.yaml"
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.device = device_name(device)
        self.max_side = max_side
        self.tile = tile
        self.net = HighResolutionNet(SimpleNamespace(MODEL=SimpleNamespace(EXTRA=cfg["MODEL"]["EXTRA"])))
        self.net.load_state_dict(load_state(weights), strict=True)
        self.net.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame):
        h, w = frame.shape[:2]
        if self.tile and max(h, w) > self.tile:
            def windows(length):
                if length <= self.tile:
                    return [(0, 0, length)]
                step = max(1, round(self.tile*0.8))
                starts = sorted(set(list(range(0, length-self.tile+1, step))+[length-self.tile]))
                bounds = [0]+[(a+self.tile+b)/2 for a, b in zip(starts, starts[1:])]+[length]
                return [(start, bounds[i], bounds[i+1]) for i, start in enumerate(starts)]
            points = []
            for y, ymin, ymax in windows(h):
                for x, xmin, xmax in windows(w):
                    crop = frame[y:min(h, y+self.tile), x:min(w, x+self.tile)]
                    for px, py in self._predict(crop):
                        gx, gy = px+x, py+y
                        if xmin <= gx < xmax and ymin <= gy < ymax:
                            points.append((gx, gy))
            return points
        return self._predict(frame)

    def _predict(self, frame):
        padded, (nh, nw) = resize_input(frame, self.max_side)
        score = self.net(image_tensor(padded, self.device))[0, 0, :nh, :nw].float().cpu().numpy()
        h, w = frame.shape[:2]
        points = [(x*w/nw, y*h/nh) for x, y in peak_points(score)]
        return points


class DensityStudent(nn.Module):
    """ResNet-18 encoder and a stride-four positive density decoder."""
    def __init__(self, imagenet=False):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if imagenet else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.l1, self.l2, self.l3, self.l4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        self.d3 = self.block(512+256, 128)
        self.d2 = self.block(128+128, 64)
        self.d1 = self.block(64+64, 32)
        self.out = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.out.bias, -6)

    @staticmethod
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                             nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                             nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        a = self.l1(self.stem(x))
        b = self.l2(a)
        c = self.l3(b)
        d = self.l4(c)
        d = self.d3(torch.cat((F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), c), 1))
        d = self.d2(torch.cat((F.interpolate(d, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        d = self.d1(torch.cat((F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        return F.softplus(self.out(d))


class StudentPredictor:
    def __init__(self, weights, device="auto", max_side=640, ort_provider="auto", trt_cache=None):
        self.device = device_name(device)
        self.max_side = max_side
        self.session = None
        self.net = None
        if Path(weights).suffix.lower() == ".onnx":
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            available = ort.get_available_providers()
            if ort_provider == "tensorrt":
                if "TensorrtExecutionProvider" not in available:
                    raise RuntimeError("TensorRT execution provider is unavailable")
                options = {"trt_fp16_enable": "1"}
                if trt_cache:
                    Path(trt_cache).mkdir(parents=True, exist_ok=True)
                    options.update(trt_engine_cache_enable="1", trt_engine_cache_path=str(Path(trt_cache).resolve()))
                providers.insert(0, ("TensorrtExecutionProvider", options))
                if "CUDAExecutionProvider" in available:
                    providers.insert(1, "CUDAExecutionProvider")
            elif ort_provider == "cuda":
                if "CUDAExecutionProvider" not in available:
                    raise RuntimeError("CUDA execution provider is unavailable")
                providers.insert(0, "CUDAExecutionProvider")
            elif ort_provider == "auto" and str(self.device).startswith("cuda") and "CUDAExecutionProvider" in available:
                providers.insert(0, "CUDAExecutionProvider")
            self.session = ort.InferenceSession(str(weights), providers=providers)
            required = {"cuda": "CUDAExecutionProvider", "tensorrt": "TensorrtExecutionProvider"}.get(ort_provider)
            if required and required not in self.session.get_providers():
                raise RuntimeError(f"Could not initialize {required}")
        else:
            self.net = DensityStudent()
            self.net.load_state_dict(load_state(weights), strict=True)
            self.net.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame):
        padded, (nh, nw) = resize_input(frame, self.max_side)
        if self.session:
            x = image_tensor(padded, "cpu").numpy()
            density = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0, 0]
        else:
            density = self.net(image_tensor(padded, self.device))[0, 0].float().cpu().numpy()
        # Expand each grid cell into a spatial mass map, retaining its sum.
        ph, pw = padded.shape[:2]
        full = cv2.resize(density, (pw, ph), interpolation=cv2.INTER_LINEAR) * (density.shape[0]*density.shape[1]/(ph*pw))
        full = full[:nh, :nw]
        h, w = frame.shape[:2]
        result = cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)
        if result.sum() > 0:
            result *= float(full.sum()/result.sum())
        return result


class BoxTracker:
    """Persistent IoU tracker that assigns IDs without dropping any detection."""

    def __init__(self, iou_thresh=0.20, max_age=15):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self._next_id = 1
        self._tracks = {}

    def reset(self):
        self._next_id = 1
        self._tracks = {}

    def assign(self, boxes):
        if not boxes:
            for tid in list(self._tracks):
                b, miss = self._tracks[tid]
                if miss + 1 >= self.max_age:
                    del self._tracks[tid]
                else:
                    self._tracks[tid] = (b, miss + 1)
            return []
        if not self._tracks:
            ids = []
            for b in boxes:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = (b, 0)
                ids.append(tid)
            return ids

        from scipy.optimize import linear_sum_assignment
        tids = list(self._tracks)
        prev = np.asarray([self._tracks[t][0] for t in tids], dtype=np.float32)
        curr = np.asarray(boxes, dtype=np.float32)
        ix1 = np.maximum(prev[:, None, 0], curr[None, :, 0])
        iy1 = np.maximum(prev[:, None, 1], curr[None, :, 1])
        ix2 = np.minimum(prev[:, None, 2], curr[None, :, 2])
        iy2 = np.minimum(prev[:, None, 3], curr[None, :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        pa = np.maximum(1e-6, (prev[:, 2] - prev[:, 0]) * (prev[:, 3] - prev[:, 1]))[:, None]
        ca = np.maximum(1e-6, (curr[:, 2] - curr[:, 0]) * (curr[:, 3] - curr[:, 1]))[None, :]
        iou = inter / np.maximum(1e-6, pa + ca - inter)
        r_ind, c_ind = linear_sum_assignment(-iou)
        assigned = [None] * len(boxes)
        matched_t = set()
        for r, c in zip(r_ind, c_ind):
            if iou[r, c] >= self.iou_thresh:
                tid = tids[r]
                assigned[c] = tid
                self._tracks[tid] = (boxes[c], 0)
                matched_t.add(tid)
        for tid in tids:
            if tid not in matched_t:
                b, miss = self._tracks[tid]
                if miss + 1 >= self.max_age:
                    del self._tracks[tid]
                else:
                    self._tracks[tid] = (b, miss + 1)
        for i, tid in enumerate(assigned):
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = (boxes[i], 0)
                assigned[i] = tid
        return assigned


class Detector:
    def __init__(self, weights, device="auto", size=640, confidence=0.25, anchor="foot"):
        from ultralytics import YOLO
        self.net = YOLO(str(weights))
        self.device = device_name(device)
        self.size, self.confidence, self.anchor = size, confidence, anchor
        self._tracker = BoxTracker()

    def reset_tracker(self):
        self._tracker.reset()

    def predict(self, frame, track=True, tracker=None):
        # Always run full detector predict() so tracker confirmation lag never drops individuals.
        result = self.net.predict(source=frame, imgsz=self.size, conf=self.confidence,
                                  classes=[0], device=self.device, verbose=False, max_det=1000)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            if track:
                (tracker or self._tracker).assign([])
            return []
        xyxy = [tuple(map(float, b)) for b in boxes.xyxy.cpu().tolist()]
        conf = [float(s) for s in boxes.conf.cpu().tolist()]
        ids = (tracker or self._tracker).assign(xyxy) if track else [None] * len(xyxy)
        items = []
        for (x1, y1, x2, y2), score, track_id in zip(xyxy, conf, ids):
            anchor = ((x1 + x2) / 2, y2 if self.anchor == "foot" else (y1 + y2) / 2)
            items.append({"box": (x1, y1, x2, y2), "score": score,
                          "id": track_id, "anchor": anchor})
        return items


def point_density(shape, points, sigma=8):
    """Build a sum-preserving display map from localized head points."""
    h, w = shape[:2]
    out = np.zeros((h, w), dtype=np.float32)
    radius = max(1, round(3*sigma))
    for x, y in points:
        x, y = int(round(x)), int(round(y))
        if not (0 <= x < w and 0 <= y < h):
            continue
        x1, x2 = max(0, x-radius), min(w, x+radius+1)
        y1, y2 = max(0, y-radius), min(h, y+radius+1)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        kernel = np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma*sigma)).astype(np.float32)
        out[y1:y2, x1:x2] += kernel/kernel.sum()
    return out
