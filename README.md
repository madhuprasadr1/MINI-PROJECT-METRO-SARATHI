# Metro Sarathi

Local prototype for metro crowd detection, density mapping, zone occupancy, forecasting and boarding guidance. Run all commands from this project directory in the VS Code PowerShell terminal.

## What is included

- YOLO26 training for three independent CrowdHuman annotation types, with MetroStation person-box fine-tuning
- FIDTM HRNet inference using the five supplied checkpoint families, plus a trainable ResNet-18 density student
- Image, folder, video and webcam processing with ByteTrack, zone counts, heat overlays and line crossings
- Density routing, camera-specific calibration, smoothing, occupancy levels and freshness handling
- A local core with SQLite history, HTTP or MQTT ingestion, browser views for staff, platform and passengers
- Minute-based 5, 10 and 15 minute forecasts, a persistence baseline, and a six-coach boarding simulation
- ONNX export, optional TensorRT inference paths, evaluation scripts and tests

The included station layout, capacities, coach loads and distance matrix are illustrative. Replace them with surveyed values before interpreting occupancy as a real station measurement. The default platform scene does not reveal the number of passengers inside a train. Coach values come from configured scenarios, operator input or separately mapped coach camera zones.

## Synopsis implementation map

| Objective | Implementation |
| --- | --- |
| Data preparation | `prepare`, `annotate`, `geometry` |
| Detection and dense counting | `train_detector`, `models`, `density_train`, `pseudo_points` |
| Routing and camera calibration | `run`, `calibration_samples`, `calibrate` |
| Zone occupancy and flow | `core`, `run` |
| Core and three displays | `service`, `metro_sarathi/web` |
| Forecast and boarding guidance | `forecast`, `simulate`, `core` |
| Accuracy and runtime experiments | `evaluate`, `benchmark`, `export` |

The synopsis targets for accuracy, latency and throughput remain experimental targets until measured on the target hardware and footage.

## 1. Install on Windows

Install Python 3.11, the NVIDIA driver for the laptop, and VS Code. Open this directory in VS Code. Use a virtual environment.

```powershell
python --version
nvidia-smi
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
& $py -m unittest discover -s tests -v
```

The CUDA wheel above is one matched PyTorch pair. If the driver cannot run it, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for a compatible pair. For a CPU-only environment, install the same versions from the CPU index in [previous versions](https://pytorch.org/get-started/previous-versions/). Install PyTorch before the project requirements. Select the project .venv interpreter in VS Code.

Start with batch 4 for YOLO26n at 640 and batch 4 with 384-pixel crops for the student. If VRAM runs out, reduce the batch to 2 or 1. Training large datasets may take many hours. Keep enough SSD space for original archives, extracted images and checkpoints.

## 2. Place data and weights

The folder structure is already created. Large data and model files are intentionally excluded.

| Location | Contents |
| --- | --- |
| `data/raw/crowdhuman/` | Clean CrowdHuman images and official train/validation ODGT annotations |
| `data/raw/metrostation/` | Extracted MetroStation JPEGImages and Annotations |
| `data/raw/head_points/` | Manually labelled head-point JSONL files and extracted frame folders |
| `data/videos/` | Your permitted demo videos and still images |
| `data/calibration/` | Calibration CSV files and frame-point correspondences |
| `models/fidtm/` | The five FIDTM .pth checkpoints |
| `models/detector/` | Trained YOLO26 .pt checkpoints |
| `models/student/` | Trained density student .pth or exported .onnx |
| `models/forecast/` | Trained forecast .joblib artifact |
| `data/processed/` | Generated detector datasets and manifests |
| `runs/` | Local outputs, evaluation results and core history |

The [Kaggle Crowd Human archive](https://www.kaggle.com/datasets/menhari/crowd-human-crowd-detection) available locally contains YOLO text labels and pseudo-label data. Its observed class IDs include values outside its one-class YAML. Those labels do not establish which boxes are full, visible or head. For the three supervised training runs, download `annotation_train.odgt` and `annotation_val.odgt` from the [official CrowdHuman page](https://www.crowdhuman.org/download). Use matching clean images from the Kaggle archive when IDs match. Download the official CrowdHuman image archives from the same page if IDs are missing. Keep the official splits intact.

The [MetroStation dataset](https://figshare.com/articles/dataset/MetroStation_Dataset/20521848) supplies person boxes in XML. It does not supply head points or coach occupancy labels. The Bengaluru network archive supplies station and route metadata, not camera counts or train headways.

### Extract the supplied archives

Set the download folder to its actual location. The crowd extractor omits drawn images and cached labels.

```powershell
$src = "C:\Users\divya\Downloads\MINI project"
& $py -m metro_sarathi.unpack --kind crowd --archive "$src\CrowdHuman.zip" --out data/raw/crowdhuman
& $py -m metro_sarathi.unpack --kind metro --archive "$src\MetroStation.zip" --out data/raw/metrostation
foreach ($name in @("ShanghaiA","ShanghaiB","QNRF","JHU","NWPU")) {
    & $py -m metro_sarathi.unpack --kind weights --archive "$src\$name.zip" --out models/fidtm
}
& $py -m metro_sarathi.unpack --kind network --archive "$src\Bengaluru-Metro-Network-Dataset-main.zip" --out data/raw/network
```

If the Kaggle archive has a different name, substitute its filename. Put the two official ODGT files in `data/raw/crowdhuman/`. Keep only one clean image copy per ID under the selected image root. The extracted FIDTM paths from the supplied individual archives are

| Model | Checkpoint |
| --- | --- |
| ShanghaiA | `models/fidtm/ShanghaiA/model_best_57.pth` |
| ShanghaiB | `models/fidtm/ShanghaiB/model_best.pth` |
| UCF-QNRF | `models/fidtm/QNRF/model_best_qnrf.pth` |
| JHU | `models/fidtm/JHU/model_best_jhu.pth` |
| NWPU | `models/fidtm/NWPU/model_best_nwpu.pth` |

The separate checkpoints use the same HRNet architecture. Use one at a time and compare them on held-out metro frames. The source model names alone do not establish performance on this camera. The [FIDTM repository](https://github.com/dk-liang/FIDTM) and its MIT license are credited in `metro_sarathi/vendor/LICENSE.FIDTM`.

## 3. Prepare the detector datasets

Point `--images` at a directory containing the clean CrowdHuman images. The converter searches recursively and matches image IDs to the official ODGT files.

```powershell
& $py -m metro_sarathi.prepare crowd --images data/raw/crowdhuman --train-odgt data/raw/crowdhuman/annotation_train.odgt --val-odgt data/raw/crowdhuman/annotation_val.odgt --output data/processed/crowd --drop-ignored-images
```

This creates separate one-class datasets under `data/processed/crowd/full`, `visible` and `head`. It also writes `heads_train.jsonl` and `heads_val.jsonl`. The optional flag drops images with ignored annotations. Without it, ignored boxes are omitted and their regions can act as background in YOLO training. Review the number of retained images. The official test images have no public training labels.

For a separately verified single-class YOLO export, the following converts a chosen class ID and drops empty-label crowd images. Use this only when you know what that ID represents (in the local Kaggle CrowdHuman YOLO export, `0` is `person`). It cannot recover the three box types from an unlabelled class mapping.

```powershell
& $py -m metro_sarathi.prepare import-yolo --source "data/raw/crowdhuman/dataset" --class-id 0 --drop-empty --output data/processed/verified_yolo
```

When official ODGT files are absent and the supplied CrowdHuman YOLO labels are noisy pseudo-labels, re-annotate the clean images with high-res tiled `yolo26x` + FIDTM verification (which also exports `heads_*.jsonl` and drawn previews, and supports `--resume`):

```powershell
& $py -m metro_sarathi.reannotate --source data/raw/crowdhuman/dataset --output data/processed/crowdhuman_clean --fidtm-weights models/fidtm/ShanghaiB/model_best.pth
```

To inspect or manually edit YOLO boxes on any folder of images, use `& $py -m metro_sarathi.annotate boxes --images <dir> --labels <labels_dir> --out <out_labels_dir>`.

Prepare MetroStation with a category-stratified, sequence-level split to reduce adjacent-frame leakage while keeping `Escalator`, `Gate`, `Platform`, and `Stairs` represented in every split.

```powershell
& $py -m metro_sarathi.prepare metro --images data/raw/metrostation --annotations data/raw/metrostation --output data/processed/metro
```

The supplied archive has one XML filename without a matching image. The converter reports and skips unmatched annotations. Add `--strict` to stop instead. Grouping uses the filename prefix before the final frame number. Check that the resulting groups match the real camera sequences.

## 4. Train YOLO26

These commands train one detector for each annotation type. Each model sees one box per person and avoids double counting head and body boxes.

```powershell
foreach ($kind in @("full","visible","head")) {
    & $py -m metro_sarathi.train_detector --data "data/processed/crowd/$kind/data.yaml" --weights yolo26n.pt --epochs 80 --batch 4 --size 640 --device 0 --name $kind
}
Copy-Item runs/detector/full/weights/best.pt models/detector/full_best.pt
Copy-Item runs/detector/visible/weights/best.pt models/detector/visible_best.pt
Copy-Item runs/detector/head/weights/best.pt models/detector/head_best.pt
```

Ultralytics downloads the initial YOLO26 weights when needed. If a run name already exists, it creates a numbered directory. Use the path printed by the training script in that case. Start with `--epochs 1` to check the setup. The nano model is the recommended starting point for 6 GB VRAM. Try `yolo26s.pt` with a smaller batch after the baseline works.

Fine-tune the full-body detector on the MetroStation person boxes.

```powershell
& $py -m metro_sarathi.train_detector --data data/processed/metro/data.yaml --weights models/detector/full_best.pt --epochs 40 --batch 4 --size 640 --device 0 --name metro_full
Copy-Item runs/detector/metro_full/weights/best.pt models/detector/metro_best.pt
```

To resume an interrupted Ultralytics run, pass its `last.pt` with `--resume`. Keep the original run directory and dataset available. Evaluate the held-out MetroStation test split before selecting the fine-tuned model.

```powershell
& $py -c "from ultralytics import YOLO; YOLO('models/detector/metro_best.pt').val(data='data/processed/metro/data.yaml', split='test', device=0)"
```

## 5. Run detection and density mapping

Start with a still image in `data/videos/`.

```powershell
& $py -m metro_sarathi.run --source data/videos/test.jpg --mode auto --detector models/detector/metro_best.pt --density-weights models/fidtm/ShanghaiA/model_best_57.pth --output runs/test.jpg --show
```

Use a video, or camera index 0 for the laptop camera.

```powershell
& $py -m metro_sarathi.run --source data/videos/demo.mp4 --mode auto --detector models/detector/metro_best.pt --density-weights models/fidtm/ShanghaiA/model_best_57.pth --density-overlay --output runs/demo_annotated.mp4 --events runs/demo_events.jsonl --show --realtime
& $py -m metro_sarathi.run --source 0 --mode auto --detector models/detector/metro_best.pt --density-weights models/fidtm/ShanghaiA/model_best_57.pth --show
```

Press Q or Escape to stop the preview. Use `--mode detector` for the detector alone and `--mode density` for FIDTM alone. The default auto mode runs the detector on sampled frames, probes FIDTM periodically, and runs it on every frame while a zone is routed to density. Both models run on a calibration pass. The heat overlay uses localized FIDTM peaks in dense zones and detector anchors in other zones. Add `--density-overlay` to show the density model and detector boxes together on every sampled frame. This increases inference cost. FIDTM peaks are locations, and the display converts them into unit-mass Gaussian blobs. The FIDTM output itself is not a count-density integral.

Useful options are

- `--anchor center` for the head detector, `--anchor foot` for full-body boxes
- `--density-size 960` for a larger FIDTM input, with higher memory and latency
- `--tile-size 768 --density-size 768` for overlapping FIDTM tiles on high-resolution images
- `--sample-fps 5` for occupancy, or 10–15 for line-crossing experiments
- `--density-device cpu` to move FIDTM off the GPU if memory is limited
- `--threshold 0.8 --margin 0.15` for the initial density routing threshold in persons per square metre
- `--hide-boxes` for a heat-only overlay

Output videos contain local annotated frames. Omit `--output` when those frames should not be saved. Event messages contain counts and aggregate measurements only. FPS depends on camera resolution, model choice and the laptop. Measure it on the target machine.

## 6. Configure the camera and calibrate

Edit a copy of `config/station.json` for each camera. Zone polygons use normalized image coordinates from 0 to 1, with the origin at the top left. Zones are assigned in file order when they overlap. Set measured `area_m2`, rated `capacity`, zone kinds, and line endpoints. A line has an ID and a zone ID. The detector tracks crossing directions within its endpoints.

For a planar floor, record at least four image points and their surveyed floor coordinates in metres. See `config/geometry_points.example.json`. Use more points when available and check the reported residual. Fit the geometry into a new config file.

```powershell
& $py -m metro_sarathi.geometry --config config/station.json --points data/calibration/geometry_points.json --out config/camera_a.json --map data/calibration/camera_a_area.npz
```

The fitted homography updates polygon areas and optionally exports a per-pixel area map. Stairs and nonplanar views need separate geometry or manually measured areas. Avoid projecting zones across the homography horizon. For a multi-camera station, use camera-specific edge configs with the same station ID and unique zone IDs, and a core config containing the union of those zones. `--zone-ids` can select a subset of a camera config.

Extract frames from permitted footage and label the centre of every visible head. Use different clips or camera sessions for independent groups.

```powershell
& $py -m metro_sarathi.annotate extract --video data/videos/demo.mp4 --out data/raw/head_points/clip_a --every 2 --limit 150
& $py -m metro_sarathi.annotate label --images data/raw/head_points/clip_a --out data/raw/head_points/clip_a.jsonl --group camera_a_day_1
```

In the annotation window, left-click to add a head, right-click to undo, N to save and advance, S to skip, and Q to quit. Empty frames can be saved with N. The tool resumes from saved images. A LabelMe alternative accepts point shapes named `head` or `person_head`.

```powershell
& $py -m metro_sarathi.annotate labelme --json-dir data/raw/head_points/labelme_a --out data/raw/head_points/clip_a.jsonl --group camera_a_day_1
```

For at least three independent groups, split the manifests by group. For a single numbered clip, a chronological split with a gap is available for an initial experiment. It remains a weaker test of generalisation.

```powershell
& $py -m metro_sarathi.annotate split --input data/raw/head_points/clip_a.jsonl data/raw/head_points/clip_b.jsonl data/raw/head_points/clip_c.jsonl --by group --out data/processed/metro_heads
& $py -m metro_sarathi.annotate split --input data/raw/head_points/clip_a.jsonl --by time --gap 2 --out data/processed/metro_heads_time
```

Collect calibration features on held-out labelled clips. The input manifest contains `image`, `points` in original pixel coordinates, and `group`. Use at least two independent groups for the calibration fit and its held-out check. Keep a further independent test set for final reporting.

```powershell
Get-Content data/raw/head_points/calib_a.jsonl, data/raw/head_points/calib_b.jsonl | Set-Content -Encoding utf8 data/calibration/heldout.jsonl
& $py -m metro_sarathi.calibration_samples --manifest data/calibration/heldout.jsonl --config config/camera_a.json --detector models/detector/head_best.pt --anchor center --density-weights models/fidtm/ShanghaiA/model_best_57.pth --out data/calibration/samples.csv
& $py -m metro_sarathi.calibrate --csv data/calibration/samples.csv --out models/calibration.json
```

Use the same detector, density model, anchor and geometry at inference time as during calibration. Add `--calibration models/calibration.json` to the run command. The ridge model uses detector count, density count and detector-box area fraction. The displayed quality score combines image quality and model agreement heuristically. It is not a calibrated probability.

## 7. Train the lightweight density student

The student outputs a nonnegative map at stride four. Each labelled head contributes one unit of target mass, including at image boundaries. Training uses random crops, flips, brightness variation, a map loss and a count loss. Validation uses complete images resized to the configured maximum side and selects the checkpoint by count MAE.

```powershell
& $py -m metro_sarathi.density_train --train data/processed/crowd/heads_train.jsonl --val data/processed/crowd/heads_val.jsonl --out models/student --epochs 80 --batch 4 --crop 384 --imagenet
```

`--imagenet` downloads the ResNet-18 initialization when it is not cached. For an optional offline teacher pass, generate pseudo-points on an unlabelled training-only folder. The teacher labels receive a lower loss weight.

```powershell
& $py -m metro_sarathi.pseudo_points --images data/raw/head_points/unlabelled_train --weights models/fidtm/ShanghaiA/model_best_57.pth --out data/raw/head_points/teacher_train.jsonl
& $py -m metro_sarathi.density_train --train data/processed/crowd/heads_train.jsonl --val data/processed/crowd/heads_val.jsonl --pseudo data/raw/head_points/teacher_train.jsonl --pseudo-weight 0.25 --out models/student --batch 4 --crop 384 --imagenet
& $py -m metro_sarathi.run --source data/videos/demo.mp4 --mode auto --detector models/detector/head_best.pt --anchor center --density-kind student --density-weights models/student/best.pth --show --realtime
```

Pseudo-labels are model estimates. Inspect them and keep validation and test images out of the teacher training folder. For a metro-specific student, combine labelled training manifests and keep independent camera groups for validation.

## 8. Compare counting methods

Use the same held-out manifest (or `--counts-csv data/processed/metro/counts.csv --split test` with `--anchor foot`) for detector, density and routed counts. The example area is an assumption for this public-image experiment. Use surveyed areas for camera experiments.

```powershell
& $py -m metro_sarathi.evaluate --manifest data/processed/crowd/heads_val.jsonl --detector models/detector/head_best.pt --density-weights models/fidtm/ShanghaiA/model_best_57.pth --area-m2 60 --out runs/eval_fidtm
& $py -m metro_sarathi.evaluate --manifest data/processed/crowd/heads_val.jsonl --detector models/detector/head_best.pt --density-kind student --density-weights models/student/best.pth --area-m2 60 --out runs/eval_student
```

The reports contain MAE and RMSE overall and by count range, plus p50 and p95 branch timings. Routed results here use both predictions for an offline comparison. The live router maintains hysteresis over time. Use independent metro frames to assess actual deployment accuracy. For occupancy level agreement, compare predicted levels against manually labelled levels on held-out frames.

## 9. Start the live core and displays

Open a second VS Code terminal in the project directory. Start the core in the first terminal.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m metro_sarathi.service --config config/station.json --db runs/core.sqlite3
```

Open these local pages in a browser

- Staff dashboard at [http://127.0.0.1:8000/?view=staff](http://127.0.0.1:8000/?view=staff)
- Platform board at [http://127.0.0.1:8000/?view=platform](http://127.0.0.1:8000/?view=platform)
- Passenger guide at [http://127.0.0.1:8000/?view=passenger](http://127.0.0.1:8000/?view=passenger)

In the second terminal, publish actual model counts during video replay.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m metro_sarathi.run --source data/videos/demo.mp4 --mode auto --detector models/detector/metro_best.pt --density-weights models/fidtm/ShanghaiA/model_best_57.pth --core-url http://127.0.0.1:8000 --show --realtime
```

The views refresh automatically. The staff view shows zone counts, alerts, acknowledgement and forecast history. Suggested diversions use the configured alternatives and require staff review. Platform and passenger views show coach occupancy and boarding guidance. English, Kannada and Hindi display labels are available. The passenger view includes an installable web app shell on supported browsers. Live data requires a connection to the core. After ten seconds without fresh data, the core marks a zone stale and shows a labelled historical average when available.

To check the interface before training, run the synthetic publisher in the second terminal.

```powershell
& $py -m metro_sarathi.demo --seconds 120
```

This publishes synthetic counts and is labelled as such in the staff view. The default coach loads are illustrative. Supply an operator update with `POST /api/train` using a JSON array of coach objects with `id`, `capacity`, `load` and `alight_rate`. IDs and order must match the configuration. A fresh zone named `coach_1` through `coach_6` overrides the corresponding scenario load when those camera zones are configured.

### MQTT option

With a locally running MQTT broker, start the core with `--mqtt-host 127.0.0.1` and publish from the edge with `--mqtt-host 127.0.0.1` in place of `--core-url`. Both default to port 1883. The edge publishes one counts-only JSON message per zone on `metro/{station}/{zone}/state` with QoS 1. The HTTP path is sufficient for the local demonstration.

## 10. Train forecasts

Collect several days of real zone counts. The core stores one record per zone per emitted interval. Export minute means for training.

```powershell
& $py -m metro_sarathi.history_export --db runs/core.sqlite3 --out data/processed/history.csv
& $py -m metro_sarathi.forecast train --csv data/processed/history.csv --out models/forecast/forecast.joblib --timezone Asia/Kolkata
& $py -m metro_sarathi.service --db runs/core.sqlite3 --forecast models/forecast/forecast.joblib
```

Stop the previous core before starting it again. Forecast training uses twelve consecutive minute means, local time, weekday and optional `headway` minutes. The time-ordered holdout compares three gradient-boosted models against persistence. The service uses persistence until a complete twelve-minute window is available. Data must cover enough time for both training and holdout targets. Use multiple days for meaningful evaluation.

To test the forecasting code with explicitly synthetic data, use

```powershell
& $py -m metro_sarathi.forecast demo-data --out data/processed/synthetic_history.csv --days 7
& $py -m metro_sarathi.forecast train --csv data/processed/synthetic_history.csv --out models/forecast/synthetic_demo.joblib
```

Supply current headway in event messages or use `--headway` for a fixed demonstration value.

## 11. Simulate boarding guidance

Effective Boarding Capacity is `max(0, capacity - load + load * alight_rate)`. The guidance uses waiting pressure, walking distance, softmax probabilities and damping. The simulator compares no advice, the emptiest coach and herding-aware advice with shared random scenarios.

```powershell
& $py -m metro_sarathi.simulate --runs 30 --passengers 240 --out runs/simulation.json
& $py -m metro_sarathi.simulate --runs 30 --sweep --out runs/sweep.json
```

The report includes Gini, load standard deviation, boarded fraction, mean boarding time, walking distance and advice change. Confidence intervals use a normal approximation. Boarding time is reported for boarded passengers, so read it alongside boarded fraction. The simulation assumes six equally spaced doors and a fixed walking speed.

## 12. Export and benchmark

```powershell
& $py -m pip install -r requirements-onnx.txt
& $py -m metro_sarathi.export student --weights models/student/best.pth --out models/student/best.onnx
& $py -m metro_sarathi.export detector --weights models/detector/metro_best.pt --format onnx --device 0
& $py -m metro_sarathi.run --source data/videos/demo.mp4 --mode density --density-kind student --density-weights models/student/best.onnx --ort-provider cpu --show
```

For a compatible TensorRT installation on the target GPU, Ultralytics can build a detector engine.

```powershell
& $py -m metro_sarathi.export detector --weights models/detector/metro_best.pt --format engine --device 0 --half
& $py -m metro_sarathi.export detector --weights models/detector/metro_best.pt --format engine --device 0 --int8 --data data/processed/metro/data.yaml
```

Pass the resulting `.engine` file to `--detector`. Detector exports are placed under `runs/export/detector`, in a folder for each format and precision. INT8 needs representative calibration images. For a student ONNX model, an ONNX Runtime build with the matching CUDA and TensorRT execution providers can use `--ort-provider tensorrt --trt-cache runs/trt_cache`. The CPU ONNX Runtime package in `requirements-onnx.txt` does not provide TensorRT. Check the [ONNX Runtime TensorRT provider requirements](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) for the supported versions. Build and benchmark engines on the target GPU. The export and runtime paths are optional.

Compare the same held-out frames across runtimes. Record p50 and p95 latency, throughput and count error. Model inference timing excludes camera capture and browser rendering. Measure the full camera-to-screen delay separately.

```powershell
& $py -m metro_sarathi.benchmark --manifest data/processed/crowd/heads_val.jsonl --kind detector --variant "pytorch=models/detector/metro_best.pt" --variant "onnx=runs/export/detector/onnx_fp32/metro_best.onnx" --device 0 --limit 200 --out runs/detector_benchmark.json
```

Add another `--variant` for each TensorRT engine. For student benchmarking, use `--kind student` and provide its .pth and .onnx paths. Name an ONNX variant `trt` to select the TensorRT execution provider.

## 13. Use the Bengaluru network data

The network archive supplies station and directed edge CSV files. The route utility uses the provided travel and transfer times.

```powershell
& $py -m metro_sarathi.network --nodes "data/raw/network/bengaluru_metro_nodes.csv" --edges "data/raw/network/bengaluru_metro_edges.csv" --from Whitefield --to Majestic
```

Use an exact station name, station code or node ID from the CSV if a name differs. This network is static metadata and does not supply live arrivals.

## Verification and limitations

The test suite covers geometry, routing, count mass, model shapes, history, alerts and simulation. The project was also smoke-tested on CPU with one YOLO26 training epoch, the five supplied FIDTM checkpoints, one student training epoch, ONNX inference, synthetic forecast training and video-to-core delivery. These checks establish execution paths only. Full training, GPU throughput, real metro accuracy and operational guidance require measurements on your data and hardware.

The demo uses a browser UI for all three views and SQLite for local history. It does not include a deployed station installation, a native mobile app or a live BMRCL feed. Real coach occupancy requires camera coverage or operator-provided loads. Counts near zone boundaries can differ between head centres and body-foot anchors. Dense occlusion, camera movement and track ID changes can reduce accuracy. Validate thresholds and capacity values with the station team before any operational use.

## References

- [CrowdHuman official data and annotation format](https://www.crowdhuman.org/download)
- [MetroStation dataset](https://figshare.com/articles/dataset/MetroStation_Dataset/20521848)
- [Bengaluru Metro network dataset](https://doi.org/10.34740/kaggle/dsv/24357362)
- [FIDTM paper](https://arxiv.org/abs/2102.07925) and [implementation](https://github.com/dk-liang/FIDTM)
- [Ultralytics training](https://docs.ultralytics.com/modes/train/), [tracking](https://docs.ultralytics.com/modes/track/) and [export](https://docs.ultralytics.com/modes/export/)

Ultralytics has its own licensing terms. Review dataset and model terms for your intended use.
