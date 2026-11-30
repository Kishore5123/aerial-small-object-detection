# Aerial Small-Object Detection on VisDrone

**How can a drone detect people and vehicles that are only a few pixels wide, fast enough to run on board?**

This project benchmarks YOLO object detectors on drone imagery from the VisDrone dataset. It answers one engineering question with controlled experiments: **with a limited compute budget, should you spend it on a bigger model or on bigger input images?** It then takes the best model through deployment optimisation (ONNX, OpenVINO, INT8 quantisation) to measure what it costs to run on hardware without a powerful GPU.

**Status: complete.** Trained weights: [Release v1.0](https://github.com/Kishore5123/aerial-small-object-detection/releases/tag/v1.0)

---

## Key results

| | Baseline | Bigger model | **Bigger images** |
|---|---|---|---|
| Model | YOLO11n, 640 px | YOLO11s, 640 px | **YOLO11n, 1280 px** |
| Test mAP50 | 0.251 | 0.314 (+25%) | **0.383 (+53%)** |
| Test recall | 0.287 | 0.347 | **0.405** |
| Bicycles detected (mAP50) | 0.057 | 0.097 | **0.166 (2.9×)** |
| GPU speed (T4, one frame at a time) | 89 FPS | 93 FPS | 64 FPS |
| CPU speed (4 cores) | 16.5 FPS | 8.1 FPS | 6.1 FPS |

1. **Bigger images beat a bigger model.** Doubling the input resolution improved test accuracy by 53%, against 25% for a model 3.6× larger, with the largest gains on the smallest objects (bicycles 2.9×, people 2.3×). The main limit was pixels, not model capacity.
2. **The best model depends on the hardware.** On a GPU, the high-resolution model stays real-time (64 FPS). On a CPU, no model reaches real-time video.
3. **INT8 quantisation is almost free in accuracy.** The best model lost only 0.001 mAP50, became 3× smaller (3.7 MB) and its worst-case CPU latency dropped by 32%.

All accuracy figures are on the **held-out test set (1,610 images)**, which played no part in training or model selection.

---

## What I did, step by step

### Step 1: Understand the data

Before training anything, I analysed the 6,471 training images and 343,205 labelled objects:

- **53 objects per image** on average (COCO, the standard everyday-photo dataset, averages about 7): dense, crowded street scenes.
- **60.5% of objects are small** (under 32×32 pixels). Once images are resized to 640 px for training, most become only a few pixels wide.
- **Strong class imbalance:** 144,867 cars against 3,246 awning-tricycles (about 45×).

This analysis predicted the main challenge before any training: tiny objects, crowded scenes, rare classes.

### Step 2: Train a baseline and find out why it fails

I trained **YOLO11n** (the smallest YOLO11 model, 2.6M parameters) at 640 px for 30 epochs as a reference point. Its error analysis showed **two different failure modes**:

1. **Missed small objects:** 42–44% of pedestrians, people and bicycles were never detected. The precision-recall curves showed that half of all bicycles are undetectable at any confidence threshold, so the problem is what the model can see, not how it is tuned.
2. **Confused vehicles:** 58% of vans were predicted as cars, a mix of class imbalance and small visual differences seen from above.

### Step 3: Test two hypotheses with controlled experiments

Each failure mode suggested a different fix, so I tested each one separately, **changing only one variable at a time**:

| Run | Model | Input | Hypothesis |
|---|---|---|---|
| Baseline | YOLO11n (2.6M params) | 640 px | Reference |
| A | YOLO11s (~9.4M params) | 640 px | More **model capacity** fixes the vehicle confusion |
| B | YOLO11n (2.6M params) | 1280 px | More **input resolution** fixes the missed small objects |

All runs: 30 epochs, COCO-pretrained weights, seed 0, Ultralytics 8.4, Kaggle Tesla T4 GPU.

**Outcome:** both helped, but resolution helped far more, and on every class, including the van/car confusion that more capacity was expected to fix.

### Step 4: Evaluate honestly

- **Test set:** all three models were evaluated on 1,610 held-out test images. Scores were lower than on validation (as expected, because the best checkpoint is selected on validation), but the ranking did not change, so the conclusion holds.
- **Visual inspection:** I compared ground-truth boxes with each model's predictions on validation and test images, to see where models fail (distant people, crowded areas).
- **Fair speed benchmark:** all models measured on the same machine, **one frame at a time** (as on a drone), after warm-up, reporting both the median and the 95th-percentile (worst-case) latency, on GPU and CPU.

### Step 5: Optimise for deployment

A drone usually cannot carry a data-centre GPU. I exported the baseline and the best model (Run B) to **ONNX** and **OpenVINO**, and quantised them to **INT8** (8-bit integers, calibrated on real VisDrone images), then measured size, CPU speed and test accuracy for every version.

---

## Detailed results

### Test-set accuracy (1,610 images)

| Model | Input | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLO11n (baseline) | 640 | 0.379 | 0.287 | 0.251 | 0.137 |
| YOLO11s (Run A) | 640 | 0.442 | 0.347 | 0.314 | 0.179 |
| YOLO11n (Run B) | 1280 | **0.487** | **0.405** | **0.383** | **0.221** |

### Per-class test mAP50

| Class | Baseline | Run A (bigger model) | Run B (bigger input) | B vs baseline |
|---|---|---|---|---|
| bicycle | 0.057 | 0.097 | **0.166** | 2.9× |
| people | 0.091 | 0.133 | **0.210** | 2.3× |
| pedestrian | 0.193 | 0.259 | **0.375** | 1.9× |
| motor | 0.201 | 0.279 | **0.382** | 1.9× |
| tricycle | 0.116 | 0.175 | **0.218** | 1.9× |
| van | 0.272 | 0.351 | **0.422** | 1.6× |
| awning-tricycle | 0.136 | 0.180 | **0.204** | 1.5× |
| truck | 0.316 | 0.404 | **0.463** | 1.5× |
| bus | 0.478 | 0.558 | **0.609** | 1.3× |
| car | 0.648 | 0.710 | **0.782** | 1.2× |

The smaller the object class, the larger the gain from resolution.

### Speed (batch size 1, median per frame including pre- and postprocessing)

| Model | Input | GPU T4 (ms) | GPU p95 (ms) | GPU FPS | CPU (ms) | CPU p95 (ms) | CPU FPS |
|---|---|---|---|---|---|---|---|
| YOLO11n (baseline) | 640 | 11.2 | 13.1 | 89 | 60.6 | 69.9 | 16.5 |
| YOLO11s (Run A) | 640 | 10.8 | 13.3 | 93 | 122.9 | 149.0 | 8.1 |
| YOLO11n (Run B) | 1280 | 15.7 | 18.8 | 64 | 164.9 | 208.3 | 6.1 |

- **On a GPU,** the bigger model (A) is no slower than the baseline: small models do not keep a GPU busy, so fixed overheads dominate. Run B costs +4.5 ms per frame and stays real-time.
- **On a CPU,** cost follows computation: A is 2× and B 2.7× slower than the baseline, and nothing reaches real-time video (25–30 FPS).
- **Batch size matters:** training logs reported about 3.5 ms per image because validation runs 16 images at once. One frame at a time, the honest figure is 8–10 ms of inference.

### Deployment optimisation (CPU, 4 cores)

| Model | Version | Size (MB) | CPU median (ms) | CPU p95 (ms) | CPU FPS | Test mAP50 |
|---|---|---|---|---|---|---|
| Baseline n640 | PyTorch FP32 | 5.5 | 54.5 | 66.5 | 18.4 | |
| Baseline n640 | ONNX FP32 | 10.7 | 58.3 | 61.0 | 17.2 | |
| Baseline n640 | OpenVINO FP32 | 10.8 | 48.9 | 50.9 | 20.5 | |
| Baseline n640 | **OpenVINO INT8** | **3.4** | **41.0** | **48.9** | **24.4** | |
| Run B n1280 | PyTorch FP32 | 5.6 | 154.0 | 225.5 | 6.5 | 0.383 |
| Run B n1280 | ONNX FP32 | 11.2 | 234.4 | 241.5 | 4.3 | 0.383 |
| Run B n1280 | OpenVINO FP32 | 11.1 | 185.3 | 192.2 | 5.4 | 0.383 |
| Run B n1280 | **OpenVINO INT8** | **3.7** | **147.7** | **153.6** | **6.8** | **0.382** |

- **INT8 costs almost no accuracy:** −0.001 mAP50 for Run B.
- **3× smaller** than the FP32 exports.
- **More predictable latency:** Run B's worst-case (p95) time fell from 225.5 to 153.6 ms (−32%).
- **Speed gains were modest at 1280 px on this CPU** (4%), larger at 640 px (1.33×, reaching 24.4 FPS). Likely causes are the small shared cloud CPU, default runtime threading, and pre/postprocessing that quantisation does not accelerate; confirming them would need profiling on the target hardware.

**Deployment conclusion:** high-resolution detection needs an accelerator (an embedded GPU or NPU). Because INT8 costs almost nothing in accuracy, the quantised Run B is the right candidate for INT8-oriented hardware. On CPU-only hardware, the quantised baseline is the only near-real-time option, at lower accuracy.

---

## What this project achieved

- A clear, data-backed answer to a real design question for drone perception: **spend compute on resolution before model size** when objects are small.
- A complete workflow from **data analysis → baseline → hypothesis-driven experiments → held-out evaluation → latency benchmarking → deployment optimisation**.
- Honest evaluation practice: a held-out test set, batch-1 latency, tail latency (p95), and stated limitations.

### Skills demonstrated

- **Computer vision:** object detection, bounding-box formats, IoU, NMS, small-object detection, data augmentation (mosaic).
- **Machine learning practice:** transfer learning, controlled experiments, error analysis (confusion matrix, precision-recall curves), precision/recall/mAP.
- **Deployment:** ONNX and OpenVINO export, post-training INT8 quantisation, GPU/CPU benchmarking.
- **Tools:** Python, PyTorch, Ultralytics YOLO11, OpenCV, pandas, matplotlib, CUDA GPUs on Kaggle, Git and GitHub.

### Engineering problems solved along the way

- **Race condition:** two training jobs started in parallel both downloaded and converted the dataset into the same folder and corrupted each other's run. Fix: prepare shared data once, before starting parallel jobs.
- **Environment conflict:** a PyTorch/Triton version mismatch crashed training in deterministic mode. Fix: `deterministic=False` with a fixed seed, documented here.
- **Data sanity check:** a first analysis reported 21 boxes instead of 343,205, caught before training by checking the numbers against the known dataset size (a loop indentation bug).

---

## Limitations and future work

- **30 epochs only.** Training curves had not converged, so all models would likely improve with longer training.
- **No real drone hardware.** Speeds were measured on a cloud T4 GPU and a 4-core CPU. The relative ranking is the useful result; absolute numbers on an embedded board (e.g. Jetson) will differ.
- **Still weak classes:** people, bicycle, tricycle and awning-tricycle remain at or below 0.22 test mAP50.

Next steps:
- [ ] On-device testing on embedded hardware (Jetson with TensorRT, or an NPU)
- [ ] Sliced inference (SAHI) for the smallest objects: accuracy gain vs latency cost
- [ ] Zero-shot comparison with an open-vocabulary foundation model (YOLO-World)
- [ ] Knowledge distillation from a larger teacher into YOLO11n
- [ ] Multi-object tracking on the VisDrone video sequences

---

## Repository structure

| Path | Contents |
|---|---|
| `notebooks/01_data_analysis_baseline.ipynb` | Step 1 and 2: dataset analysis and baseline training |
| `notebooks/02_runA_yolo11s_640.ipynb` | Step 3: Run A, bigger model |
| `notebooks/03_runB_yolo11n_1280.ipynb` | Step 3: Run B, bigger input |
| `notebooks/04_visualise_test_benchmark.ipynb` | Step 4: visual comparison, test-set evaluation, GPU/CPU latency |
| `notebooks/05_optimise_export_int8.ipynb` | Step 5: ONNX and OpenVINO export, INT8 quantisation |
| `results/` | Plots and result tables |
| `requirements.txt` | Python dependencies |

## How to run

**Option 1: Kaggle (recommended, free GPU).** Import any notebook from `notebooks/` into Kaggle (**File → Import Notebook**), set **GPU T4 x2** and **Internet on**, and run the cells in order. VisDrone downloads automatically on first use (about 2 GB).

**Option 2: local machine.**
```bash
git clone https://github.com/Kishore5123/aerial-small-object-detection.git
cd aerial-small-object-detection
pip install -r requirements.txt
```

**Use the trained weights (no training needed).** Download them from [Release v1.0](https://github.com/Kishore5123/aerial-small-object-detection/releases/tag/v1.0), then:
```bash
# Evaluate the best model on the test set
yolo val model=runB_yolo11n_1280.pt data=VisDrone.yaml split=test imgsz=1280

# Detect objects in your own drone image or video
yolo predict model=runB_yolo11n_1280.pt source=your_image.jpg imgsz=1280
```
Use the image size each model was trained with: 640 for the baseline and Run A, 1280 for Run B.

**Retrain a model.**
```bash
yolo detect train data=VisDrone.yaml model=yolo11n.pt epochs=30 imgsz=1280 batch=8 seed=0 deterministic=False
```

## Dataset

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), created by the AISKYEYE team, Lab of Machine Learning and Data Mining, Tianjin University. It is not included in this repository; Ultralytics downloads it automatically through `VisDrone.yaml`. See the official page for its terms of use.

| Split | Images | Use |
|---|---|---|
| Train | 6,471 (343,205 boxes) | Training |
| Validation | 548 (38,759 boxes) | Monitoring training and choosing the best checkpoint |
| Test (test-dev) | 1,610 | Final, held-out evaluation |

## Contact

Kishore Tambi Suddapalli · kishoresuddapalli8@gmail.com
