# Metro Sarathi

**AI-Based Real-Time Coach-Level Crowd Estimation, Ridership Forecasting, and Anti-Herding Guidance System for Urban Metro Stations**

Metro Sarathi transforms raw station CCTV streams, in-coach feeds, and official ridership archives into real-time zone occupancy estimates, Effective Boarding Capacity (EBC) calculations, congestion alerts, and herding-aware coach recommendations—without transmitting raw video outside the edge node.

---

## Key Capabilities

- **12-Channel Multi-Camera Station Studio:** Monitors **2 Platforms** (`platform_1`, `platform_2`), **2 Staircases** (`staircase_1`, `staircase_2`), **6 Coaches** (`coach_1`–`coach_6`), and **2 Exits/Corridors** (`exit_1`, `exit_2`) simultaneously via drag-and-drop uploads, batch upload, named samples in `data/demo-input/`, or live cameras.
- **Density-Adaptive Edge Vision Cascade:** Combines **YOLO26s** (`crowd_s_best.pt`, `metro_best.pt`, and ONNX FP32) with an IoU **BoxTracker** (preserving 100% of filtered boxes) and a knowledge-distilled **ResNet-18 DensityStudent** (`best.pth` / `best.onnx`, ~12 ms vs. ~87 ms FIDTM HRNet-W48), plus an explicit occlusion guard that escalates to density regression when occluded crowds exceed box detections.
- **Per-Camera Calibration & State Retention:** Applies per-camera Ridge regression, exponential moving average (EMA) smoothing, hysteresis occupancy grading (`Less crowded`, `Moderate`, `Crowded`), and held zone/coach session persistence (`Core.held_events`) until superseded by a new run.
- **BMRCL 83-Station LightGBM Forecaster & O–D Routing:** Learns station-specific hourly boarding/exit demand and EBC alighting fractions (`r ∈ [0.10, 0.65]`) across all **83 Bengaluru Namma Metro stations** paired with shortest-path Dijkstra routing and interactive network mapping.
- **Anti-Herding Softmax Boarding Advice:** Replaces winner-take-all "board the emptiest coach" prompts with pressure-weighted softmax quotas and damping, reducing coach load Gini imbalance while maintaining rapid boarding.
- **4-View White Metro Web Interface:** Staff Control & Live Video (`?view=staff`), Arriving-Train Platform Board (`?view=platform`), Multilingual Passenger Guide (`?view=passenger` in English, Kannada, and Hindi), and Benchmarks & Network (`?view=analytics`).

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
| 1. SENSING LAYER                                                            |
|    2 Platforms · 2 Staircases · 6 Coach Feeds · 2 Exits/Corridors           |
+--------------------------------------+--------------------------------------+
                                       | Frames stay local on edge
+--------------------------------------v--------------------------------------+
| 2. EDGE INFERENCE LAYER (metro_sarathi.run / models.py / calibrate.py)      |
|    YOLO26s + BoxTracker  <-->  Occlusion Hybrid Router  <-->  DensityStudent|
|    Ridge Calibration · EMA Smoothing · Hysteresis Grading · JSONL / MQTT    |
+--------------------------------------+--------------------------------------+
                                       | Compact telemetry JSON / WS
+--------------------------------------v--------------------------------------+
| 3. CORE SERVICE & FORECAST LAYER (service.py / core.py / bmrcl.py / forecast)|
|    FastAPI + Multiplexed /ws/live · SQLite (WAL) · Held Session State       |
|    LightGBM 83-Station EBC Forecaster · Corridor Diversions · Dijkstra Route|
+--------------------------------------+--------------------------------------+
                                       | REST + WebSocket
+--------------------------------------v--------------------------------------+
| 4. PRESENTATION LAYER (metro_sarathi/web/ · EN / KN / HI)                   |
|    Staff Live Studio · Platform Coach Board · Passenger Guide · Analytics   |
+-----------------------------------------------------------------------------+
```

---

## Quickstart

### 1. Environment Setup (Windows PowerShell)

Requires Python 3.11+ (NVIDIA GPU optional; CPU and ONNX Runtime paths supported).

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt
```

Optional packages for ONNX inference and full BMRCL tabular training (`LightGBM` + `pyarrow` are already included in `requirements.txt`):

```powershell
& $py -m pip install -r requirements-onnx.txt
```

### 2. Run the Test Suite

Runs all **31 unit, API, BMRCL forecast, output-modality, and trained-checkpoint tests** across 6 test modules:

```powershell
& $py -m unittest discover -s tests -v
```

### 3. Start the Live 12-Channel Web Application

```powershell
& $py -m metro_sarathi.service --port 8000
```

Open in your browser:

- **Staff Control & Live Video** (`Demo All 12 Channels at Once`): http://127.0.0.1:8000/?view=staff
- **Platform Board** (Arriving Train Green/Amber/Red & EBC): http://127.0.0.1:8000/?view=platform
- **Passenger Guide** (Origin–Destination EBC, BMRCL Forecast & Metro Map): http://127.0.0.1:8000/?view=passenger
- **Benchmarks & Network Analytics**: http://127.0.0.1:8000/?view=analytics

### 4. Run All Trained Models & Save All Output Types

Executes all trained PyTorch, ONNX, FIDTM HRNet-W48, Ridge calibration, LightGBM, HistGradientBoosting, and agent-simulation models against the 12 demo inputs (`data/demo-input/`) and saves every artifact format under `runs/all_models_outputs/`:

```powershell
& $py -m metro_sarathi.run_all_models --out runs/all_models_outputs
```

Generated output modalities under `runs/all_models_outputs/`:

| Folder | Output Type | Contents |
| :--- | :--- | :--- |
| `images/detectors/`, `images/hybrid/` | `.jpg` | Bounding-box, zone-polygon, and hybrid-count renders across models |
| `heatmaps/` | `.png` | JET/TURBO colorized density mass maps across Student and FIDTM models |
| `comparisons/` | `.jpg` | 2×2 multi-model visual comparison grids (`YOLO26s Crowd`, `Metro`, `Student`, `FIDTM`) |
| `videos/` | `.mp4` | Annotated H.264/MP4V streams with BoxTracker IDs and overlays (`platform_1`, `staircase_1`, `coach_1`, `exit_1`) |
| `events/` | `.jsonl` | Per-frame structured telemetry streams across all 12 station channels |
| `tables/` | `.csv` | `all_models_predictions.csv`, `model_inventory.csv`, `bmrcl_83station_predictions.csv`, `exported_counts.csv` |
| `json/` | `.json` | `station_state_snapshot.json`, `bmrcl_passenger_journeys.json`, `boarding_simulation.json`, `synthetic_15min_forecast.json`, `all_models_summary.json` |
| `charts/` | `.png` | Model count comparisons across channels & BMRCL top station peak forecasts |
| `sqlite/` | `.sqlite3` | Local telemetry history database (`core_all_models.sqlite3`) |

---

## Trained Models Inventory

| Model Family | Artifact Path | Purpose | Runtime |
| :--- | :--- | :--- | :--- |
| **YOLO26s (Dense Recall)** | `models/detector/crowd_s_best.pt` | Trained 97 epochs on 11,313 Clean CrowdHuman images | PyTorch (FP32) |
| **YOLO26s (Metro Domain)** | `models/detector/metro_best.pt` | Fine-tuned on MetroStation CCTV person boxes | PyTorch (FP32) |
| **YOLO26s ONNX** | `runs/export/detector/onnx_fp32/metro_best.onnx` | Exported FP32 edge detector for ONNX Runtime CUDA/CPU | ONNX Runtime |
| **DensityStudent (Crowd)** | `models/student_crowd/best.pth` | ResNet-18 FPN distilled from FIDTM on Clean CrowdHuman | PyTorch (FP32) |
| **DensityStudent (Metro)** | `models/student/best.pth`, `best.onnx` | MetroStation domain student & ONNX FP32 export | PyTorch / ONNX |
| **FIDTM HRNet-W48 Teachers** | `models/fidtm/{ShanghaiB,ShanghaiA,JHU,NWPU,QNRF}/*.pth` | High-resolution head-localization teachers (large local checkpoints) | PyTorch (FP32) |
| **Per-Camera Calibration** | `models/calibration_metro.json`, `calibration_metro_student.json` | Ridge regression mapping `(raw_det, raw_density, fg)` -> calibrated count | Ridge JSON |
| **BMRCL Ridership Forecaster** | `models/forecast/bmrcl_forecast.joblib` | LightGBM hourly boardings/exits & EBC alighting rates across 83 stations | LightGBM + Joblib |
| **Short-Horizon Forecaster** | `models/forecast/synthetic_demo.joblib` | HistGradientBoosting 5 / 10 / 15-minute zone forecaster | scikit-learn |

---

## Verified Benchmark Summary

All metrics below are recorded directly in `runs/*.json`, `models/forecast/*.metrics.json`, and `data/processed/crowdhuman_clean/report.json`:

### Vision Detection, Density Estimation & Calibration

| Benchmark | Evaluated Split / Setup | Key Result |
| :--- | :--- | :--- |
| **Clean CrowdHuman Re-Annotation** | `14,090` kept detector images (`402,032` heads) | `15.57` train boxes/img; removed `37,519` noisy pseudo-boxes |
| **YOLO26s CrowdHuman (`crowd_s_best.pt`)** | Clean CrowdHuman held-out test (`n = 1,404`) | **90.49% mAP@50**, `73.65%` mAP@50-95 (`P=87.3%`, `R=82.9%`) |
| **YOLO26s MetroStation (`metro_best.pt`)** | MetroStation unseen test (`n = 468`) | **92.62% mAP@50**, `64.39%` mAP@50-95 (`P=84.9%`, `R=89.2%`) |
| **Counting MAE (MetroStation Test, `n = 468`)** | YOLO26s vs. DensityStudent vs. FIDTM ShanghaiB | Detector **1.06 MAE** (`11.2 ms` p50) · Student **2.68 MAE** (`12.0 ms`) · FIDTM **3.68 MAE** (`86.8 ms`) |
| **ONNX Student Parity (`200` frames)** | `models/student/best.pth` vs. `best.onnx` | **2.046** MAE (PyTorch) vs. **2.046** MAE (ONNX), `12.1 ms` p50 |
| **Per-Camera Ridge Calibration** | Held-out group `zhaji04` | Cuts MAE from `1.73` (detector) / `2.20` (FIDTM) down to **1.32 MAE** |

### Ridership Forecasting & Anti-Herding Simulation

| Model / Experiment | Scope / Split | Key Result |
| :--- | :--- | :--- |
| **BMRCL LightGBM Forecast** | 83 stations, `71,712` train / `19,920` unseen test (`2025-09-21..30`) | **Entries R² = 0.9786** (MAE `35.42` vs `120.85` persistence); **Exits R² = 0.9721**; **EBC Alight MAE = 0.0188** |
| **Minute Horizon Forecast** | 7-day synthetic sequence (`5 / 10 / 15 min` ahead) | **1.71 / 1.72 / 1.71 MAE** vs. `2.30 / 2.43 / 2.60` persistence |
| **Boarding Guidance Simulation** | `30` shared random seeds (`240` passengers, `6` coaches) | **Herding-Aware EBC:** Gini **0.0603**, **99.4%** boarded, `51.3s` vs. `89.1s` / Gini `0.1011` naive emptiest |

---

## Station Topology & API Reference

Default station layout (`config/station_channels.json`, `METRO_MAIN`):

- **Platforms (`platform_1`, `platform_2`):** `capacity = 60`, `area_m2 = 35` (mutual diversion pair)
- **Staircases (`staircase_1`, `staircase_2`):** `capacity = 40`, `area_m2 = 20` (mutual diversion pair)
- **Coaches (`coach_1`..`coach_6`):** `capacity = 40`, `area_m2 = 20` (live camera-driven coach occupancy & EBC)
- **Exits / Corridors (`exit_1`, `exit_2`):** `capacity = 40`, `area_m2 = 20` (mutual diversion pair)

Core HTTP & WebSocket endpoints in `metro_sarathi/service.py`:

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/workspace` | `GET` | Lists detectors, densities, `data/demo-input` + upload media, presets, and active channels |
| `/api/channels/{id}/upload` | `POST` | Upload an MP4/JPG/PNG feed directly to a named station channel |
| `/api/channels/start-batch` | `POST` | Start multiple or all 12 station channels concurrently (`start` / `stop` / `stop-all` per channel too) |
| `/api/channels/{id}/frame.jpg` | `GET` | Latest annotated JPEG frame for any running or completed channel |
| `/ws/live` | `WS` | Multiplexed WebSocket pushing changed channel thumbnails, statuses, and `Core` snapshot |
| `/api/passenger/route-forecast` | `GET` | Origin–destination Dijkstra route + BMRCL LightGBM forecast + live camera EBC advice |
| `/api/benchmarks`, `/api/simulate` | `GET`, `POST` | Returns saved benchmark JSONs and runs interactive 30-seed guidance simulations |

---

## Training, Evaluation & CLI Reference

Single-stream CLI inference (image, directory, video, or webcam `0`):

```powershell
& $py -m metro_sarathi.run --source data/demo-input/platform1.mp4 --config config/station_channels.json --zone-ids platform_1 --detector models/detector/crowd_s_best.pt --density-kind student --density-weights models/student_crowd/best.pth --output runs/platform1_out.mp4 --events runs/platform1_events.jsonl
```

Key training and evaluation entry points:

- **Re-annotate & Prepare Datasets:** `python -m metro_sarathi.reannotate`, `python -m metro_sarathi.prepare {crowd|metro|import-yolo}`
- **Train YOLO26 Detector:** `python -m metro_sarathi.train_detector --data data/processed/metro/data.yaml --weights models/detector/crowd_s_best.pt --name metro_s --epochs 50`
- **Distill ResNet-18 DensityStudent:** `python -m metro_sarathi.density_train --train ... --val ... --out models/student --imagenet`
- **Fit Per-Camera Ridge Calibration:** `python -m metro_sarathi.calibration_samples ...` followed by `python -m metro_sarathi.calibrate ...`
- **Train BMRCL 83-Station Forecaster:** `python -m metro_sarathi.bmrcl train --engine lightgbm`
- **Evaluate & Benchmark ONNX/PyTorch:** `python -m metro_sarathi.evaluate ...` and `python -m metro_sarathi.benchmark ...`
- **Export ONNX / TensorRT:** `python -m metro_sarathi.export {student|detector} ...`
- **Run Agent Boarding Simulation:** `python -m metro_sarathi.simulate --runs 30 --passengers 240 --out runs/simulation.json`

---

## Repository Structure

```text
metro-sarathi/
├── config/                  # Station topologies (station_channels.json, station.json, homography presets)
├── data/
│   ├── demo-input/          # 12 named demo inputs (platform1-2, stairs1-2, coach1-6, exit1-2)
│   ├── raw/network/         # Bengaluru Metro (BMRCL) station node & edge CSV graph
│   └── processed/           # Prepared dataset reports & synthetic history splits
├── metro_sarathi/
│   ├── web/                 # 4-view white metro UI (Times New Roman, index.html, app.js, styles.css, map)
│   ├── bmrcl.py             # 83-station LightGBM ridership & EBC alighting pipeline
│   ├── calibrate.py         # Per-camera Ridge regression calibration
│   ├── core.py              # Zone geometry, EMA smoothing, hysteresis, EBC & softmax guidance
│   ├── density_train.py     # Distilled ResNet-18 DensityStudent training & image IO
│   ├── evaluate.py          # Held-out MAE/RMSE & branch timing evaluation
│   ├── forecast.py          # 5/10/15-min HistGradientBoosting pipeline
│   ├── models.py            # YOLO26 Detector, BoxTracker, FIDTM HRNet-W48, StudentPredictor (PTH/ONNX)
│   ├── network.py           # Bengaluru Metro Dijkstra routing & fare/interchange metadata
│   ├── prepare.py           # CrowdHuman & MetroStation stratified dataset preparation
│   ├── reannotate.py        # High-res tiled YOLO26x + FIDTM CrowdHuman re-annotation
│   ├── run.py               # Edge inference pipeline, heatmaps & Sink publishers (JSONL/HTTP/MQTT)
│   ├── run_all_models.py    # Unified multi-model inference runner exporting all output modalities
│   ├── service.py           # FastAPI Core, MultiChannelRunner & WebSocket server
│   └── simulate.py          # Monte Carlo agent boarding & beta sensitivity simulator
├── models/                  # Trained detectors, students (.pth/.onnx), calibrations & LightGBM forecasters
├── runs/                    # Benchmark JSONs, ONNX exports & all_models_outputs/
├── tests/                   # 6 unittest modules (31 tests across core, pipeline, prepare, bmrcl, service, models)
├── Procfile                 # Cloud ASGI startup (uvicorn metro_sarathi.service:create_default_app --factory)
├── requirements.txt
└── LICENSE
```

---

## Deployment

`Procfile` configures single-command PaaS deployment from GitHub:

```text
web: uvicorn metro_sarathi.service:create_default_app --factory --host 0.0.0.0 --port ${PORT:-8000}
```

All lightweight deployable checkpoints (`crowd_s_best.pt`, `metro_best.pt`, `metro_best.onnx`, `student/best.pth`, `student/best.onnx`, `student_crowd/best.pth`, `bmrcl_forecast.joblib`, `synthetic_demo.joblib`, `calibration_metro*.json`) are tracked alongside `.gitignore` exclusions for 763 MB teacher checkpoints and bulky raw datasets.

---

## Project Context & Acknowledgements

Developed as B.E. Mini Project (`BAIPRJ506`) in the **Department of Artificial Intelligence & Machine Learning, Bapuji Institute of Engineering and Technology (BIET), Davanagere (2026–27)**.

- **Team (Batch No. 50):** Madhu Prasad R (`4BD24AI074`), Manjunath M S (`4BD24AI078`), Kishan R Revankar (`4BD24AI065`), Tarun F Mudalingammanavar (`4BD24AI195`)
- **Guide:** Dr. Puneetha B H · **Project Coordinator:** Dr. Naveen Kumar K R · **HOD:** Dr. Mallikarjuna S B

### Third-Party Credits & Data Sources

- **Ultralytics YOLO26** for detection & export tooling (review Ultralytics licensing before commercial distribution).
- **FIDTM** (`metro_sarathi/vendor/seg_hrnet.py`, MIT License in `metro_sarathi/vendor/LICENSE.FIDTM`).
- **CrowdHuman**, **MetroStation**, and **BMRCL / Vonter `bmrcl-ridership-hourly`** ridership archives.
