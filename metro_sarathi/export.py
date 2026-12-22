"""Export trained detectors or density students for local inference."""
import argparse
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="kind", required=True)
    d = sub.add_parser("detector")
    d.add_argument("--weights", required=True)
    d.add_argument("--format", choices=("onnx", "engine"), default="onnx")
    d.add_argument("--size", type=int, default=640)
    d.add_argument("--device", default="0")
    d.add_argument("--half", action="store_true")
    d.add_argument("--int8", action="store_true")
    d.add_argument("--data", help="Representative detector dataset YAML for INT8 calibration")
    d.add_argument("--out-dir", default="runs/export/detector")
    s = sub.add_parser("student")
    s.add_argument("--weights", required=True)
    s.add_argument("--out", default="models/student/best.onnx")
    s.add_argument("--size", type=int, default=640)
    a = p.parse_args()
    if a.kind == "detector":
        from ultralytics import YOLO
        if a.half and a.int8:
            p.error("Choose either FP16 or INT8")
        if a.int8 and not a.data:
            p.error("INT8 requires representative calibration data")
        precision = "int8" if a.int8 else "fp16" if a.half else "fp32"
        directory = Path(a.out_dir)/f"{a.format}_{precision}"
        directory.mkdir(parents=True, exist_ok=True)
        local = directory/Path(a.weights).name
        if local.exists():
            raise FileExistsError(f"Choose a new output directory: {local}")
        shutil.copy2(a.weights, local)
        options = {"format": a.format, "imgsz": a.size, "device": a.device}
        if a.format == "onnx":
            options["simplify"] = False
        if a.half:
            options["quantize"] = 16
        if a.int8:
            options.update(quantize=8, data=str(Path(a.data).resolve()))
        print(YOLO(str(local)).export(**options))
    else:
        import torch
        from .models import DensityStudent, load_state
        if a.size % 32:
            p.error("size must be divisible by 32")
        net = DensityStudent()
        net.load_state_dict(load_state(a.weights), strict=True)
        net.eval()
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            torch.onnx.export(net, torch.zeros(1, 3, a.size, a.size), str(out),
                input_names=["image"], output_names=["density"], opset_version=17, dynamo=False,
                dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"},
                              "density": {0: "batch", 2: "grid_height", 3: "grid_width"}})
        print(out)


if __name__ == "__main__":
    main()
