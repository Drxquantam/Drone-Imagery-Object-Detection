# Feature-Level versus Image-Level Strategies for Tiny Object Detection in UAV Imagery

A compute-matched study of small and tiny object detection in drone images on **VisDrone2019-DET**, using YOLOv8m.

This work compares two ways of helping a detector see tiny objects:

- **Feature level:** adding a high-resolution **stride-4 (P2) detection head** to YOLOv8m.
- **Image level:** enhancing the input images with our **ATEM** module and applying **rare-class oversampling** during training.

All four combinations are trained on the full VisDrone training set with the **same GPU-time budget** (5 hours each on one Tesla T4). They are then evaluated with the size-wise protocol of HR-FPN (Chen et al., IEEE TCSVT 2024).

## Experiments

| Name | Model | Training data |
|---|---|---|
| `baseline` | YOLOv8m | raw images |
| `p2` | YOLOv8m + P2 head | raw images |
| `atem_os` | YOLOv8m | ATEM images + rare-class oversampling |
| `p2_atem_os` | YOLOv8m + P2 head | ATEM images + rare-class oversampling |

## Method

### Stride-4 (P2) detection head

YOLOv8m normally predicts at strides 8, 16 and 32. The P2 variant (`yolov8m-p2.yaml`) adds a fourth head at stride 4. At a 1024×1024 input this gives a 256×256 prediction grid, so objects only a few pixels wide still cover several grid cells. COCO-pretrained YOLOv8m weights are transferred into the P2 model wherever the layers match.

### Adaptive Tone Enhancement Module (ATEM)

Each training and validation image goes through these steps in order:

1. Gamma correction, γ = 1.45
2. CLAHE on the L channel (LAB colour space), clip limit 3.5, 8×8 tiles
3. Unsharp masking, λ = 0.75, σ = 1.1
4. Bilateral filtering, d = 5, σ = 35

### Rare-class oversampling

- For each class, compute the fraction of training images that contain it.
- Classes present in fewer than **30%** of training images are marked as rare.
- Each training image that contains a rare class is duplicated, at most **3** times.
- The validation set is never changed.

On the full dataset this grows the training set from 6,471 to 9,310 images (+43.9%).

## Evaluation protocol (HR-FPN style)

- AP at IoU 0.5, at most 1000 detections per image, NMS IoU 0.5, confidence threshold 0.001
- Object sizes measured after resizing images to 1024×1024
- Size bins:

| Bin | Area (pixels at 1024×1024) |
|---|---|
| tiny, t1 | < 8² |
| tiny, t2 | 8² – 16² |
| small, s1 | 16² – 24² |
| small, s2 | 24² – 32² |
| medium | 32² – 96² |
| large | > 96² |

Object-scale statistics of VisDrone2019-DET at 1024×1024:

| Split | Images | Objects | Tiny % | Small % | Medium % | Large % |
|---|---|---|---|---|---|---|
| train | 6,471 | 343,204 | 33.2 | 35.2 | 28.4 | 3.1 |
| val | 548 | 38,759 | 27.6 | 38.8 | 30.7 | 2.9 |

## Results

Training used the full official train split (6,471 images); results are on the official val split (548 images). All values are AP at IoU 0.5, in %.

| Model | AP50 | AP_t | AP_s | AP_m | AP_l | AP_t1 | AP_t2 | AP_s1 | AP_s2 | Params (M) | GFLOPs | Epochs in 5 h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 51.4 | 24.8 | **50.1** | **66.1** | 68.9 | 12.2 | 27.4 | 44.7 | **56.7** | 25.9 | 202.5 | 34 |
| p2 | **51.5** | **26.2** | 49.3 | 65.3 | 68.8 | 13.2 | **28.8** | 45.8 | 54.4 | 25.1 | 252.2 | 23 |
| atem_os | 50.7 | 24.4 | 49.4 | 64.7 | **72.8** | 10.3 | 27.1 | 43.8 | 56.0 | 25.9 | 202.5 | 26 |
| p2_atem_os | **51.5** | 25.9 | **50.2** | 65.2 | 70.2 | **14.7** | 28.5 | **45.9** | 55.4 | 25.1 | 252.2 | 17 |

**Main findings**

- The P2 head improves tiny-object AP (AP_t 24.8 → 26.2). The combined model gives the largest gain on the smallest objects (AP_t1 12.2 → 14.7).
- Overall AP50 barely changes (51.4 → 51.5). Gains on tiny objects are offset by small losses on medium objects.
- ATEM + oversampling alone does not help under a fixed time budget (50.7 AP50). The extra images mean fewer epochs fit into 5 hours (26 vs 34).
- The P2 head costs about 25% more GFLOPs and trains fewer epochs in the same time.

**Limitations:** each model was trained once (one seed). Differences of about 1 AP point are within normal run-to-run variation, so the results should be read as trends, not definitive gains.

## Repository structure

```
train_kaggle.py           main script: builds datasets, trains the 4 experiments, evaluates, writes tables and figures
model.py                  earlier Colab pipeline (ATEM + oversampling, 20% random val split); kept for reference
requirements.txt
kaggle_results_full/
  tables/                 dataset scales, ablation, small-scale AP and per-class AP (.md and .tex)
  figures/                PR curves and qualitative comparison
  results_summary.csv/json
paper/
  main.tex                paper source (IEEEtran)
  make_figures.py         regenerates all paper figures from paper/data
  data/                   per-experiment results and training curves
  figures/                paper figures
```

## How to run (Kaggle)

The full run needs about 22 GPU-hours, so it is split into two Kaggle commits.

1. Create a Kaggle notebook and paste or import `train_kaggle.py`.
2. Add a VisDrone2019-DET dataset that has **both** the train and val folders as input. The original VisDrone annotations and YOLO-format labels both work.
3. Settings: Accelerator **GPU T4**, Internet **On**, Persistence **Files only**.
4. **Commit 1:** set `RUN_EXPERIMENTS = ["baseline", "p2"]`, then click Save & Run All (Commit).
5. **Commit 2:** add commit 1's output as an input (Add Input → Your Work). Then set `RUN_EXPERIMENTS = ["atem_os", "p2_atem_os"]` and commit again.

Commit 2 reads commit 1's results and writes the final tables and figures for all four models.

Main settings in `train_kaggle.py`:

| Setting | Value |
|---|---|
| Image size | 1024 |
| Batch | 4 |
| Optimizer | AdamW, lr0 = 0.0004, weight decay = 0.0005 |
| Time budget | `TRAIN_HOURS = 5.0` per model |
| Seed | 42 |

**Local smoke test** (CPU, tiny model, 1 epoch):

```bash
pip install -r requirements.txt
SMOKE_TEST=1 DATA_ROOT=<folder with train and val folders> python train_kaggle.py
```

**Regenerate the paper figures:**

```bash
cd paper
python make_figures.py <path to VisDrone2019-DET-val> data
```

## References

- P. Zhu et al., "Detection and Tracking Meet Drones Challenge," IEEE TPAMI, vol. 44, no. 11, 2022 (VisDrone).
- Z. Chen et al., "High-Resolution Feature Pyramid Network for Small Object Detection on Drone View," IEEE TCSVT, vol. 34, no. 1, 2024 (HR-FPN).
- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics

## Authors

- **Dhruv Rai**
- **Krish Bansal**

Department of Computer Science and Engineering,
Netaji Subhas University of Technology, New Delhi
