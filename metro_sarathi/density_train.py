"""Train a count-preserving density student from head-point JSONL manifests."""
import argparse
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torch.nn.functional as F

from .core import error_metrics
from .models import DensityStudent, load_state, MEAN, STD, device_name


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def read_manifest(path):
    path = Path(path).resolve()
    records = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        image = Path(item["image"])
        item["image"] = str((path.parent/image).resolve() if not image.is_absolute() else image)
        if not Path(item["image"]).is_file():
            raise FileNotFoundError(item["image"])
        if any(len(p) != 2 or not all(math.isfinite(float(v)) for v in p) for p in item["points"]):
            raise ValueError(f"Invalid points in {path}")
        records.append(item)
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return records


def density_target(height, width, points, sigma=1.5, stride=4):
    """Each point contributes exactly one unit on the output grid, including at edges."""
    gh, gw = math.ceil(height/stride), math.ceil(width/stride)
    out = np.zeros((gh, gw), np.float32)
    radius = math.ceil(3*sigma)
    for x, y in points:
        if not (0 <= x < width and 0 <= y < height):
            continue
        gx, gy = x/stride, y/stride
        x1, x2 = max(0, int(gx)-radius), min(gw, int(gx)+radius+1)
        y1, y2 = max(0, int(gy)-radius), min(gh, int(gy)+radius+1)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        patch = np.exp(-((xx-gx)**2+(yy-gy)**2)/(2*sigma*sigma)).astype(np.float32)
        out[y1:y2, x1:x2] += patch/patch.sum()
    return out


def to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()/255
    return (x-x.new_tensor(MEAN)[:, None, None])/x.new_tensor(STD)[:, None, None]


class PointDataset(Dataset):
    def __init__(self, records, crop=384, train=True, max_side=1280, weight=1.0):
        self.records, self.crop, self.train, self.max_side, self.weight = records, crop, train, max_side, weight
        if crop % 32:
            raise ValueError("Crop must be divisible by 32")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = read_image(row["image"])
        h, w = image.shape[:2]
        points = [(float(x), float(y)) for x, y in row["points"] if 0 <= x < w and 0 <= y < h]
        scale = random.uniform(0.7, 1.3) if self.train else min(1.0, self.max_side/max(h, w))
        nh, nw = max(1, round(h*scale)), max(1, round(w*scale))
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        points = [(x*nw/w, y*nh/h) for x, y in points]
        if self.train:
            ph, pw = max(0, self.crop-nh), max(0, self.crop-nw)
            image = cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(104, 116, 124))
            # Half the crops are centered on a labeled head when possible.
            if points and random.random() < 0.5:
                cx, cy = random.choice(points)
                left = min(max(0, round(cx-random.uniform(0.2, 0.8)*self.crop)), image.shape[1]-self.crop)
                top = min(max(0, round(cy-random.uniform(0.2, 0.8)*self.crop)), image.shape[0]-self.crop)
            else:
                left = random.randint(0, image.shape[1]-self.crop)
                top = random.randint(0, image.shape[0]-self.crop)
            image = image[top:top+self.crop, left:left+self.crop]
            points = [(x-left, y-top) for x, y in points if left <= x < left+self.crop and top <= y < top+self.crop]
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
                points = [(max(0.0, self.crop-1-x), y) for x, y in points]
            if random.random() < 0.5:
                contrast = random.uniform(0.85, 1.15)
                brightness = random.uniform(0.8, 1.2)
                mean_px = image.mean()
                img_f = image.astype(np.float32)*brightness
                img_f = (img_f - mean_px)*contrast + mean_px
                image = np.clip(img_f, 0, 255).astype(np.uint8)
            if random.random() < 0.1:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            valid_h = valid_w = self.crop
        else:
            valid_h, valid_w = nh, nw
            image = cv2.copyMakeBorder(image, 0, (-nh) % 32, 0, (-nw) % 32,
                                       cv2.BORDER_CONSTANT, value=(104, 116, 124))
        target = density_target(valid_h, valid_w, points)
        gh, gw = image.shape[0]//4, image.shape[1]//4
        target = np.pad(target, ((0, gh-target.shape[0]), (0, gw-target.shape[1])))
        mask = np.zeros((gh, gw), np.float32)
        mask[:math.ceil(valid_h/4), :math.ceil(valid_w/4)] = 1
        return to_tensor(image), torch.from_numpy(target)[None], torch.from_numpy(mask)[None], float(len(points)), self.weight


def run_epoch(net, loader, device, optimizer=None, scaler=None, amp=False):
    training = optimizer is not None
    net.train(training)
    actual, predicted = [], []
    total_loss = 0.0
    for images, target, mask, counts, weights in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        counts = counts.float().to(device, non_blocking=True)
        weights = weights.float().to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type="cuda", enabled=amp):
            pred = net(images).float()
            map_loss = (((pred-target)**2)*(1+20*target)*mask).flatten(1).sum(1)
            count_pred = (pred*mask).flatten(1).sum(1)
            count_loss = F.smooth_l1_loss(count_pred, counts, reduction="none") / counts.clamp_min(1).sqrt()
            loss = ((map_loss + 0.1*count_loss)*weights).mean()
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach())*len(counts)
        actual.extend(counts.detach().cpu().tolist())
        predicted.extend(count_pred.detach().cpu().tolist())
    return {"loss": total_loss/len(actual), **error_metrics(actual, predicted)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--pseudo", help="Optional offline teacher point manifest")
    p.add_argument("--pseudo-weight", type=float, default=0.25)
    p.add_argument("--out", default="models/student")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--val-size", type=int, default=1280)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr-scale", type=float, default=0.25)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--weights", help="Optional student checkpoint to initialize/fine-tune from")
    p.add_argument("--resume", action="store_true", help="Resume training from <out>/last.pth")
    p.add_argument("--device", default="auto")
    p.add_argument("--imagenet", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.epochs < 1 or a.batch < 1 or a.patience < 1 or not 0 < a.pseudo_weight <= 1 or a.warmup_epochs < 0 or not 0 < a.backbone_lr_scale <= 1:
        p.error("Invalid training settings")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    train, val = read_manifest(a.train), read_manifest(a.val)
    if {r["image"] for r in train} & {r["image"] for r in val}:
        raise ValueError("Training and validation images overlap")
    datasets = [PointDataset(train, a.crop)]
    if a.pseudo:
        pseudo = read_manifest(a.pseudo)
        if {r["image"] for r in pseudo} & {r["image"] for r in val}:
            raise ValueError("Teacher and validation images overlap")
        datasets.append(PointDataset(pseudo, a.crop, weight=a.pseudo_weight))
    train_set = ConcatDataset(datasets)
    val_set = PointDataset(val, a.crop, train=False, max_side=a.val_size)
    device = device_name(a.device)
    pin = str(device).startswith("cuda")
    train_loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                              pin_memory=pin, persistent_workers=a.workers > 0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=a.workers,
                            pin_memory=pin, persistent_workers=a.workers > 0)
    net = DensityStudent(imagenet=a.imagenet and not a.weights and not a.resume).to(device)
    if a.weights:
        net.load_state_dict(load_state(a.weights), strict=True)
    backbone_params = [p for m in (net.stem, net.l1, net.l2, net.l3, net.l4) for p in m.parameters()]
    decoder_params = [p for m in (net.d3, net.d2, net.d1, net.out) for p in m.parameters()]
    bb_scale = a.backbone_lr_scale if (a.imagenet or a.weights) else 1.0
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": a.lr * bb_scale},
        {"params": decoder_params, "lr": a.lr},
    ], weight_decay=1e-4)

    def lr_lambda(epoch_idx):
        if a.warmup_epochs > 0 and epoch_idx < a.warmup_epochs:
            return (epoch_idx + 1) / a.warmup_epochs
        span = max(1, a.epochs - a.warmup_epochs)
        progress = min(1.0, max(0.0, (epoch_idx - a.warmup_epochs) / span))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    start_epoch, best, stale = 1, float("inf"), 0
    if a.resume:
        ckpt_path = out / "last.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        net.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if amp and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best = float(ckpt["best_mae"])
        stale = int(ckpt["stale"])
    with (out/"metrics.jsonl").open("a", encoding="utf-8") as log:
        for epoch in range(start_epoch, a.epochs+1):
            tr = run_epoch(net, train_loader, device, optimizer, scaler, amp)
            with torch.inference_mode():
                va = run_epoch(net, val_loader, device, amp=amp)
            row = {"epoch": epoch, "lr": optimizer.param_groups[-1]["lr"], "train": tr, "val": va}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+"\n")
            log.flush()
            if va["mae"] < best:
                best, stale = va["mae"], 0
                torch.save({"state_dict": net.state_dict(), "epoch": epoch, "val_mae": best, "val_rmse": va["rmse"]}, out/"best.pth")
            else:
                stale += 1
            scheduler.step()
            torch.save({
                "state_dict": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_mae": best,
                "stale": stale,
            }, out/"last.pth")
            if stale >= a.patience:
                break


if __name__ == "__main__":
    main()
