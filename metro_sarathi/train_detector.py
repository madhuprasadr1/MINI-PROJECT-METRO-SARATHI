"""Fine-tune a YOLO26 detector on one prepared annotation type."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default="yolo26n.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--name", default="full")
    p.add_argument("--project", default="runs/detector")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--optimizer", default="auto")
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--mixup", type=float, default=0.1)
    p.add_argument("--copy-paste", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--hsv-v", type=float, default=0.4)
    p.add_argument("--cache", choices=("false", "ram", "disk"), default="false")
    p.add_argument("--freeze", type=int, default=0)
    p.add_argument("--save-best-to", help="Optional path to copy best.pt after training")
    p.add_argument("--eval-test", action="store_true", help="Evaluate best.pt on the dataset test split after training")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted Ultralytics checkpoint")
    a = p.parse_args()
    from ultralytics import YOLO
    if a.resume:
        if not Path(a.weights).is_file():
            p.error("Checkpoint for --resume does not exist")
    else:
        if not Path(a.data).is_file():
            p.error("Dataset YAML does not exist")
        if a.epochs < 1 or a.batch < 1 or a.size < 32 or a.max_det < 1:
            p.error("epochs, batch, size (>=32), and max-det must be valid positive integers")
    model = YOLO(a.weights)
    if a.resume:
        model.train(resume=True, device=a.device, workers=a.workers)
    else:
        opts = dict(
            data=str(Path(a.data).resolve()), epochs=a.epochs, batch=a.batch,
            imgsz=a.size, device=a.device, workers=a.workers,
            project=str(Path(a.project).resolve()), name=a.name,
            patience=a.patience, seed=42, deterministic=True,
            amp=True, cache=False if a.cache == "false" else a.cache,
            cos_lr=True, optimizer=a.optimizer, lrf=a.lrf,
            warmup_epochs=a.warmup_epochs, weight_decay=a.weight_decay,
            mosaic=a.mosaic, close_mosaic=a.close_mosaic, mixup=a.mixup,
            copy_paste=a.copy_paste, scale=a.scale, hsv_v=a.hsv_v,
            plots=True, max_det=a.max_det,
        )
        if a.lr0 is not None:
            opts["lr0"] = a.lr0
        if a.freeze > 0:
            opts["freeze"] = a.freeze
        model.train(**opts)
    best = Path(model.trainer.best)
    print("Best checkpoint:", best)
    if a.save_best_to and best.is_file():
        target = Path(a.save_best_to)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target)
        print("Copied best checkpoint to:", target)
    if a.eval_test and best.is_file():
        data_path = str(Path(a.data).resolve()) if Path(a.data).is_file() else str(model.trainer.args.data)
        metrics = YOLO(str(best)).val(data=data_path, split="test", imgsz=a.size,
                                      device=a.device, max_det=a.max_det)
        summary = {k: float(v) for k, v in metrics.results_dict.items()}
        out_json = best.parent.parent / "test_metrics.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Test metrics:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
