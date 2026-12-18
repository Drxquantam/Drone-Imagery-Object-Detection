"""
Small-object detection experiments on VisDrone2019-DET (Kaggle-ready, multi-session).

Trains on the official VisDrone2019-DET-train set (6,471 images) and evaluates on the
official VisDrone2019-DET-val set (548 images), with the SAME input size, hyper-parameters
and training-time budget for every experiment. Results are reported the way the HR-FPN
paper (Chen et al., TCSVT 2024) reports them:

  * AP at IoU 0.5, max 1000 detections per image
  * Size-based AP after resizing images to 1024x1024:
        AP_t (<16^2), AP_s (16^2-32^2), AP_m (32^2-96^2), AP_l (>96^2)
        AP_t1 (<8^2), AP_t2 (8^2-16^2), AP_s1 (16^2-24^2), AP_s2 (24^2-32^2)
  * Params (M) and GFLOPs at the training input size

Experiments:
    baseline      YOLOv8m                    raw images
    p2            YOLOv8m + P2 head          raw images
    atem_os       YOLOv8m                    ATEM images + rare-class oversampling
    p2_atem_os    YOLOv8m + P2 head          ATEM images + rare-class oversampling

---------------------------------------------------------------------------------------
KAGGLE: two commits (about 11 GPU-hours each, about 22 h in total)
---------------------------------------------------------------------------------------
  Inputs : a VisDrone2019-DET dataset that contains BOTH the train and val folders, each
           with images/ and annotations/ (original VisDrone .txt format).
  Settings: Accelerator GPU T4, Internet On, Persistence "Files only".

  Commit 1: RUN_EXPERIMENTS = ["baseline", "p2"]          -> Save & Run All (Commit)
  Commit 2: Add Input -> "Your Work" -> this notebook's commit-1 output,
            set RUN_EXPERIMENTS = ["atem_os", "p2_atem_os"] -> Save & Run All (Commit)
            Commit 2 finds commit 1's exp_results/*.json in /kaggle/input and writes the
            final tables and figures with all four experiments.

Outputs (in /kaggle/working):
    tables/table1_dataset_scales.(md|tex)   object-scale statistics       (like HR-FPN Table I)
    tables/table2_ablation.(md|tex)         ablation with size-based AP   (like HR-FPN Table II)
    tables/table3_small_scale.(md|tex)      fine-grained tiny/small AP    (like HR-FPN Table VII)
    tables/table4_per_class.(md|tex)        per-class AP + mAP_t..mAP_l   (like HR-FPN Table VI)
    figures/pr_comparison.png               PR curves of all experiments  (like HR-FPN Fig. 6)
    figures/qualitative.png                 GT vs every experiment        (like HR-FPN Fig. 7)
    results_summary.csv / .json             every number in one place
    exp_results/<experiment>.json           per-experiment results (read by the next commit)
    runs/<experiment>/                      Ultralytics training outputs and weights

Local smoke test (CPU, tiny model, 1 epoch):
    SMOKE_TEST=1 DATA_ROOT=<folder with train and val folders> python train_kaggle.py
"""

import os
import sys
import csv
import json
import random
import shutil
import subprocess
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"


def _ensure(pkg_import, pip_spec):
    """Install a package only if missing. Never pin old versions: on Kaggle (Python 3.13,
    numpy 2.x) an old pin downgrades numpy and breaks the kernel with
    'numpy.dtype size changed, may indicate binary incompatibility'."""
    try:
        __import__(pkg_import)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])


_ensure("ultralytics", "ultralytics")
_ensure("pycocotools", "pycocotools")

import cv2
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

# ============================== settings ==============================
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"   # tiny CPU run to check the pipeline end to end

# Which experiments THIS commit trains. Commit 1: baseline + p2. Commit 2: atem_os + p2_atem_os.
RUN_EXPERIMENTS = ["baseline", "p2"]
# RUN_EXPERIMENTS = ["atem_os", "p2_atem_os"]
if os.environ.get("RUN_EXPERIMENTS"):
    RUN_EXPERIMENTS = os.environ["RUN_EXPERIMENTS"].split(",")

# Every model gets the same wall-clock training budget. Ultralytics fits the number of
# epochs (and the LR schedule) into this time, so a commit with two experiments finishes in
# about 2 x TRAIN_HOURS + ~1 h (dataset build + evaluation), safely under Kaggle's 12 h limit.
TRAIN_HOURS = 5.0
EPOCHS = 1 if SMOKE_TEST else 30         # ignored on Kaggle: TRAIN_HOURS decides the epoch count
IMG_SIZE = 320 if SMOKE_TEST else 1024   # HR-FPN uses 1024; drop to 896 if you hit CUDA out-of-memory
BATCH = 4                                # use 2 if the P2 model runs out of GPU memory
SEED = 42

# Only used if the dataset has a single folder (no separate train/val): split by video sequence.
VAL_RATIO = 0.2
SPLIT_BY_SEQUENCE = True

DROP_OTHERS_CLASS = True     # VisDrone class 11 "others" is not part of the standard 10-class benchmark
FILTER_TINY_TRAIN = False    # True = old behaviour (drop <0.006 boxes) but ONLY in train; val is never filtered
MIN_NORM_WH = 0.006

MAX_OVERSAMPLE_PER_IMAGE = 3
RARE_CLASS_FREQ_THRESHOLD = 0.30   # classes present in fewer than 30% of train images are "rare"

# Evaluation protocol (HR-FPN Sec. IV-B)
EVAL_SIZE = 1024             # object sizes are measured after resizing images to 1024x1024
EVAL_IOU = 0.5
EVAL_MAX_DET = 1000
PRED_CONF_EVAL = 0.001       # low threshold for AP computation
PRED_CONF_VIS = 0.25         # HR-FPN test confidence threshold, used for the qualitative figure
NMS_IOU = 0.5                # HR-FPN NMS IoU threshold

AREA_RANGES = [              # (label, min area, max area) in pixels at EVAL_SIZE x EVAL_SIZE
    ("all", 0, 1e10),
    ("t", 0, 16 ** 2), ("s", 16 ** 2, 32 ** 2), ("m", 32 ** 2, 96 ** 2), ("l", 96 ** 2, 1e10),
    ("t1", 0, 8 ** 2), ("t2", 8 ** 2, 16 ** 2), ("s1", 16 ** 2, 24 ** 2), ("s2", 24 ** 2, 32 ** 2),
]

RUN_SAHI_DEMO = not SMOKE_TEST   # sliced inference on a few val images after training
SAHI_SLICE = 512
SAHI_NUM_IMAGES = 5
QUALITATIVE_IMAGES = 3

# Each experiment: detector config + data variant.
#   model      : "yolov8m.pt" (standard P3-P5 heads) or "yolov8m-p2.yaml" (adds a stride-4 P2 head)
#   atem       : train AND evaluate on ATEM-enhanced images
#   oversample : rare-class oversampling on the train split
#   label      : name used in tables and figures
EXPERIMENTS = [
    dict(name="baseline",   label="YOLOv8m (baseline)",   model="yolov8m.pt",      atem=False, oversample=False),
    dict(name="p2",         label="+ P2 head",            model="yolov8m-p2.yaml", atem=False, oversample=False),
    dict(name="atem_os",    label="+ ATEM + OS",          model="yolov8m.pt",      atem=True,  oversample=True),
    dict(name="p2_atem_os", label="+ P2 + ATEM + OS",     model="yolov8m-p2.yaml", atem=True,  oversample=True),
]
PRETRAINED_WEIGHTS = "yolov8m.pt"   # COCO weights; also transferred into the P2 model

if SMOKE_TEST:  # nano model so a CPU can finish in minutes; numbers are meaningless
    for e in EXPERIMENTS:
        e["model"] = e["model"].replace("yolov8m", "yolov8n")
    PRETRAINED_WEIGHTS = "yolov8n.pt"

VISDRONE_NAMES = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor", 11: "others",
}
KEEP_CLASSES = list(range(1, 11)) if DROP_OTHERS_CLASS else list(range(1, 12))
CLASS_MAP = {old: new for new, old in enumerate(KEEP_CLASSES)}
CLASS_NAMES = [VISDRONE_NAMES[c] for c in KEEP_CLASSES]

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("WORK_DIR", "experiments_out")).resolve()
# Built datasets go to scratch disk, NOT /kaggle/working, so they don't bloat the saved output (20 GB cap).
DATA_WORK = Path("/tmp/visdrone_build") if ON_KAGGLE else WORK / "datasets"
INPUT_DIRS = [Path("/kaggle/input")] + ([Path(os.environ["PREV_RESULTS"])] if os.environ.get("PREV_RESULTS") else [])
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================== dataset ==============================
def _dataset_dirs(base):
    """Every folder under base that has images/ plus annotations/ (original VisDrone .txt)
    or labels/ (VisDrone already converted to YOLO format, e.g. by Ultralytics)."""
    found = []
    for sub in ("annotations", "labels"):
        cands = [base / sub] + sorted(base.rglob(sub))
        for p in cands:
            if p.is_dir() and (p.parent / "images").is_dir() and p.parent not in found:
                found.append(p.parent)
    return found


def _split_of(d):
    """'train' / 'val' / 'test' from the closest path component that names a split."""
    for part in reversed(d.parts):
        s = part.lower()
        for key in ("test", "train", "val"):
            if key in s:
                return key
    return None


def find_dataset_roots():
    """Return (train_root, val_root). val_root is None if only one folder exists."""
    bases = [Path(os.environ["DATA_ROOT"])] if os.environ.get("DATA_ROOT") else []
    bases += [Path("/kaggle/input"), Path.cwd()]
    dirs = []
    for b in bases:
        if b.exists():
            dirs += [d for d in _dataset_dirs(b) if WORK not in d.parents and DATA_WORK not in d.parents]
        if dirs:
            break
    if not dirs:
        raise FileNotFoundError(
            "No folder with images/ and annotations/ found. Add a VisDrone2019-DET dataset "
            "(original format, with VisDrone2019-DET-train and VisDrone2019-DET-val) as input, or set DATA_ROOT.")
    print("Dataset folders found:", *[f"  {d}  [{_split_of(d)}]" for d in dirs], sep="\n")
    dirs = [d for d in dirs if _split_of(d) != "test"]   # never use test-dev / test-challenge
    train = [d for d in dirs if _split_of(d) == "train"]
    val = [d for d in dirs if _split_of(d) == "val"]
    if train and val:
        return train[0], val[0]
    print("WARNING: no separate train and val folders found; splitting one folder by video sequence.")
    return dirs[0], None


def sequence_id(stem):
    # VisDrone names: <sequence>_<frame>_d_<index>, e.g. 0000242_00500_d_0000002
    return stem.split("_")[0]


def split_images(images):
    rng = random.Random(SEED)
    if not SPLIT_BY_SEQUENCE:
        imgs = images[:]
        rng.shuffle(imgs)
        n_val = max(1, int(len(imgs) * VAL_RATIO))
        return imgs[n_val:], imgs[:n_val]
    groups = defaultdict(list)
    for p in images:
        groups[sequence_id(p.stem)].append(p)
    keys = sorted(groups)
    rng.shuffle(keys)
    target = int(len(images) * VAL_RATIO)
    val, train = [], []
    for k in keys:
        (val if len(val) < target else train).extend(groups[k])
    return train, val


def parse_visdrone(ann_path, img_w, img_h, is_train):
    """VisDrone row: x,y,w,h,score,category,truncation,occlusion -> YOLO lines."""
    lines, classes = [], set()
    for row in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [p.strip() for p in row.strip().split(",") if p.strip() != ""]
        if len(parts) < 6:
            continue
        try:
            x, y, w, h = map(float, parts[:4])
            cat = int(float(parts[5]))
        except ValueError:
            continue
        if cat not in CLASS_MAP:          # 0 = ignored region, 11 = others (if dropped)
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)
        bw, bh = x2 - x1, y2 - y1
        if bw < 1 or bh < 1:
            continue
        nw, nh = bw / img_w, bh / img_h
        if is_train and FILTER_TINY_TRAIN and (nw < MIN_NORM_WH or nh < MIN_NORM_WH):
            continue
        cls = CLASS_MAP[cat]
        lines.append(f"{cls} {(x1 + bw / 2) / img_w:.6f} {(y1 + bh / 2) / img_h:.6f} {nw:.6f} {nh:.6f}")
        classes.add(cls)
    return lines, classes


def parse_yolo(label_path, is_train):
    """Already-converted VisDrone (Ultralytics converter: ignored regions dropped,
    class = VisDrone category - 1, so 0 pedestrian ... 9 motor, 10 others)."""
    lines, classes = [], set()
    for row in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = row.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, nw, nh = map(float, parts[1:])
        except ValueError:
            continue
        cat = cls + 1                       # back to the VisDrone category id
        if cat not in CLASS_MAP:
            continue
        x1, y1 = max(0.0, xc - nw / 2), max(0.0, yc - nh / 2)
        x2, y2 = min(1.0, xc + nw / 2), min(1.0, yc + nh / 2)
        nw, nh = x2 - x1, y2 - y1
        if nw <= 0 or nh <= 0:
            continue
        if is_train and FILTER_TINY_TRAIN and (nw < MIN_NORM_WH or nh < MIN_NORM_WH):
            continue
        c = CLASS_MAP[cat]
        lines.append(f"{c} {x1 + nw / 2:.6f} {y1 + nh / 2:.6f} {nw:.6f} {nh:.6f}")
        classes.add(c)
    return lines, classes


def apply_atem_bgr(img_bgr):
    """Adaptive Tone Enhancement Module: gamma -> CLAHE(L) -> unsharp mask -> bilateral."""
    gamma = 1.45
    table = np.array([(i / 255.0) ** (1.0 / gamma) * 255 for i in range(256)]).astype("uint8")
    g = cv2.LUT(img_bgr, table)
    l, a, b = cv2.split(cv2.cvtColor(g, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(l)
    c = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(c, (0, 0), sigmaX=1.1, sigmaY=1.1)
    sharp = cv2.addWeighted(c, 1.75, blur, -0.75, 0)
    return cv2.bilateralFilter(sharp, d=5, sigmaColor=35, sigmaSpace=35)


def _list_images(root):
    return sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)


def prepare_labels(train_root, val_root):
    if val_root is not None:
        splits = {"train": (train_root, _list_images(train_root)), "val": (val_root, _list_images(val_root))}
    else:
        tr, va = split_images(_list_images(train_root))
        splits = {"train": (train_root, tr), "val": (train_root, va)}
    records = {"train": [], "val": []}
    for split, (root, imgs) in splits.items():
        assert imgs, f"No images in {root / 'images'}"
        yolo_fmt = not (root / "annotations").is_dir()
        print(f"[{split}] {root} | label format: {'YOLO labels/' if yolo_fmt else 'original VisDrone annotations/'}")
        for p in imgs:
            ann = root / ("labels" if yolo_fmt else "annotations") / f"{p.stem}.txt"
            if not ann.exists():
                continue
            if yolo_fmt:
                lines, classes = parse_yolo(ann, is_train=(split == "train"))
            else:
                w, h = Image.open(p).size
                lines, classes = parse_visdrone(ann, w, h, is_train=(split == "train"))
            records[split].append(dict(img=p, lines=lines, classes=classes))
    seq_tr = {sequence_id(r["img"].stem) for r in records["train"]}
    seq_va = {sequence_id(r["img"].stem) for r in records["val"]}
    print(f"Images: train {len(records['train'])}, val {len(records['val'])} | "
          f"sequences: train {len(seq_tr)}, val {len(seq_va)}, shared {len(seq_tr & seq_va)}")
    return records


def _link_or_copy(src, dst):
    try:
        os.symlink(src, dst)
    except (OSError, NotImplementedError):   # e.g. Windows without symlink rights
        shutil.copy2(src, dst)


_DATASET_CACHE = {}


def build_dataset(records, atem, oversample):
    key = (atem, oversample)
    if key in _DATASET_CACHE:
        return _DATASET_CACHE[key]
    name = f"ds_{'atem' if atem else 'raw'}{'_os' if oversample else ''}"
    out = DATA_WORK / name
    shutil.rmtree(out, ignore_errors=True)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    def write_one(args):
        split, r = args
        dst = out / "images" / split / r["img"].name
        if atem:
            cv2.imwrite(str(dst), apply_atem_bgr(cv2.imread(str(r["img"]))), [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            _link_or_copy(r["img"], dst)
        (out / "labels" / split / f"{r['img'].stem}.txt").write_text("\n".join(r["lines"]))

    jobs = [(s, r) for s in ("train", "val") for r in records[s]]
    print(f"[{name}] writing {len(jobs)} images{' (ATEM)' if atem else ''} ...")
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:   # OpenCV releases the GIL
        list(ex.map(write_one, jobs))

    if oversample:
        n_train = max(len(records["train"]), 1)
        img_freq = Counter(c for r in records["train"] for c in r["classes"])
        rare = {c for c in range(len(CLASS_NAMES)) if img_freq[c] / n_train < RARE_CLASS_FREQ_THRESHOLD}
        print(f"[{name}] image frequency per class: " +
              ", ".join(f"{CLASS_NAMES[c]} {img_freq[c] / n_train:.2f}" for c in range(len(CLASS_NAMES))))
        if not rare:
            print(f"[{name}] WARNING: no class is below RARE_CLASS_FREQ_THRESHOLD="
                  f"{RARE_CLASS_FREQ_THRESHOLD}, so oversampling adds nothing.")
        added = 0
        for r in records["train"]:
            n_rare = len(r["classes"] & rare)
            if n_rare == 0:
                continue
            stem, suf = r["img"].stem, r["img"].suffix
            src_img = out / "images" / "train" / r["img"].name
            src_lbl = out / "labels" / "train" / f"{stem}.txt"
            for k in range(1, min(MAX_OVERSAMPLE_PER_IMAGE, n_rare) + 1):
                _link_or_copy(src_img.resolve(), out / "images" / "train" / f"{stem}_dup{k}{suf}")
                shutil.copy2(src_lbl, out / "labels" / "train" / f"{stem}_dup{k}.txt")
                added += 1
        print(f"[{name}] rare classes: {[CLASS_NAMES[c] for c in sorted(rare)]}, "
              f"images added: {added} (train set {n_train} -> {n_train + added})")

    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(
        {"path": str(out), "train": "images/train", "val": "images/val",
         "nc": len(CLASS_NAMES), "names": CLASS_NAMES}, sort_keys=False))
    _DATASET_CACHE[key] = data_yaml
    return data_yaml


def val_image_dir(data_yaml):
    return Path(yaml.safe_load(Path(data_yaml).read_text())["path"]) / "images" / "val"


def yolo_line_to_xywh(line, size):
    c, xc, yc, w, h = line.split()
    xc, yc, w, h = (float(v) * size for v in (xc, yc, w, h))
    return int(c), [xc - w / 2, yc - h / 2, w, h]


# ============================== training ==============================
def make_model(model_spec):
    if model_spec.endswith(".yaml"):
        # Build the P2 architecture, then copy every matching COCO-pretrained layer into it.
        return YOLO(model_spec).load(PRETRAINED_WEIGHTS)
    return YOLO(model_spec)


TRAIN_KWARGS = dict(
    epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH, seed=SEED, deterministic=True,
    optimizer="AdamW", lr0=0.0004, lrf=0.01, weight_decay=0.0005, warmup_epochs=3.0,
    workers=0 if SMOKE_TEST else 4, cache=False, amp=True, pretrained=True, close_mosaic=5,
    patience=100, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.08, scale=0.70,
    shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.20,
    copy_paste=0.0, box=7.5, cls=1.0, dfl=1.5, plots=True, verbose=True, exist_ok=True,
    max_det=EVAL_MAX_DET,
)
if not SMOKE_TEST:
    TRAIN_KWARGS["time"] = TRAIN_HOURS   # overrides epochs: same GPU-time budget for every model


def train_experiment(exp, data_yaml, device):
    runs = WORK / "runs"
    best = runs / exp["name"] / "weights" / "best.pt"
    if not best.exists():
        print(f"\n==================== TRAIN {exp['name']} ====================\n")
        model = make_model(exp["model"])
        model.train(data=str(data_yaml), project=str(runs), name=exp["name"], device=device, **TRAIN_KWARGS)
        del model  # release the trainer's GPU memory before evaluation
    free_gpu()
    return best


def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def model_cost(weights):
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    m = YOLO(str(weights)).model
    return get_num_params(m) / 1e6, get_flops(m, imgsz=IMG_SIZE)


def epochs_trained(exp_name):
    f = WORK / "runs" / exp_name / "results.csv"
    return sum(1 for _ in open(f)) - 1 if f.exists() else None


# ============================== evaluation (HR-FPN protocol) ==============================
def build_coco_gt(records, out_json):
    images, anns = [], []
    for i, r in enumerate(records["val"]):
        images.append(dict(id=i, file_name=r["img"].name, width=EVAL_SIZE, height=EVAL_SIZE))
        for line in r["lines"]:
            c, box = yolo_line_to_xywh(line, EVAL_SIZE)
            anns.append(dict(id=len(anns) + 1, image_id=i, category_id=c + 1, bbox=box,
                             area=box[2] * box[3], iscrowd=0))
    cats = [dict(id=i + 1, name=n) for i, n in enumerate(CLASS_NAMES)]
    Path(out_json).write_text(json.dumps(dict(images=images, annotations=anns, categories=cats)))
    return COCO(str(out_json))


def predict(weights, img_dir, device, conf):
    """Return {image file name: [(cls, conf, [x, y, w, h] at EVAL_SIZE scale), ...]}."""
    model = YOLO(str(weights))
    paths = sorted(str(p) for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    out = {}
    # One image per call: passing the whole list makes newer Ultralytics run it as ONE batch,
    # which needs >5 GB extra GPU memory at 1024 px and crashes with CUDA out of memory.
    results = (r for p in paths for r in model.predict(
        source=p, imgsz=IMG_SIZE, conf=conf, iou=NMS_IOU, max_det=EVAL_MAX_DET,
        device=device, batch=1, verbose=False))
    for res in results:
        dets = []
        for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxyn.tolist(), res.boxes.cls.tolist(),
                                          res.boxes.conf.tolist()):
            dets.append((int(c), float(s), [x1 * EVAL_SIZE, y1 * EVAL_SIZE,
                                            (x2 - x1) * EVAL_SIZE, (y2 - y1) * EVAL_SIZE]))
        out[Path(res.path).name] = dets
    del model
    free_gpu()
    return out


def coco_eval(coco_gt, preds):
    name_to_id = {im["file_name"]: im["id"] for im in coco_gt.dataset["images"]}
    dt = [dict(image_id=name_to_id[n], category_id=c + 1, bbox=b, score=s)
          for n, dets in preds.items() if n in name_to_id for c, s, b in dets if c < len(CLASS_NAMES)]
    if not dt:
        return None
    E = COCOeval(coco_gt, coco_gt.loadRes(dt), "bbox")
    p = E.params
    p.iouThrs = np.array([EVAL_IOU])
    p.maxDets = [EVAL_MAX_DET]
    p.areaRng = [[lo, hi] for _, lo, hi in AREA_RANGES]
    p.areaRngLbl = [lbl for lbl, _, _ in AREA_RANGES]
    E.evaluate()
    E.accumulate()
    return E


def ap_from(E, area="all", cls=None):
    a = [lbl for lbl, _, _ in AREA_RANGES].index(area)
    prec = E.eval["precision"][0, :, :, a, 0] if cls is None else E.eval["precision"][0, :, cls, a, 0]
    prec = prec[prec > -1]
    return float(prec.mean()) if prec.size else float("nan")


def pr_curve(E):
    prec = E.eval["precision"][0, :, :, 0, 0]          # [recall points, classes]
    valid = (prec > -1).any(axis=0)
    return E.params.recThrs.tolist(), prec[:, valid].mean(axis=1).tolist()


# ============================== results across commits ==============================
def save_exp_result(r):
    d = WORK / "exp_results"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{r['name']}.json").write_text(json.dumps(r))


def load_all_results():
    """This commit's results plus any exp_results/*.json from earlier commits added as input."""
    found = {}
    for base in INPUT_DIRS:
        if base.exists():
            for f in sorted(base.rglob("exp_results/*.json")):
                try:
                    r = json.loads(f.read_text())
                    found[r["name"]] = r
                    print(f"Loaded earlier result: {r['name']} from {f}")
                except Exception as ex:
                    print(f"Could not read {f}: {ex}")
    for f in sorted((WORK / "exp_results").glob("*.json")):   # this commit wins
        r = json.loads(f.read_text())
        found[r["name"]] = r
    return [found[e["name"]] for e in EXPERIMENTS if e["name"] in found]


# ============================== tables ==============================
def fmt(v, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v * 100:.1f}" if pct else f"{v:.1f}"


def write_table(path_stem, title, header, rows, best_cols=None, lower_better=()):
    """rows: list of lists of strings. best_cols: column indexes where the best value is bolded."""
    best_cols = best_cols or []
    best = {}
    for c in best_cols:
        vals = [float(r[c]) for r in rows if r[c] not in ("-", "")]
        if vals:
            best[c] = min(vals) if c in lower_better else max(vals)

    def mark(r, c, md):
        v = r[c]
        if c in best and v not in ("-", "") and float(v) == best[c]:
            return f"**{v}**" if md else f"\\textbf{{{v}}}"
        return v

    def latex(s):
        for a, b in (("_", "\\_"), ("%", "\\%"), ("²", "$^2$"), ("×", "$\\times$"),
                     ("–", "--"), ("✓", "\\checkmark")):
            s = s.replace(a, b)
        return s

    md = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(mark(r, c, True) for c in range(len(r))) + " |" for r in rows]
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{latex(title)}}}",
           "\\begin{tabular}{" + "l" + "c" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(latex(h) for h in header) + " \\\\", "\\midrule"]
    tex += [" & ".join(latex(mark(r, c, False)) for c in range(len(r))) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (WORK / "tables").mkdir(parents=True, exist_ok=True)
    Path(f"{path_stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(f"{path_stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


def table_dataset_scales(records):
    header = ["Split", "Images", "Objects", "Tiny (<16²) %", "Small (16²–32²) %",
              "Medium (32²–96²) %", "Large (>96²) %"]
    rows = []
    for split in ("train", "val"):
        counts = Counter()
        for r in records[split]:
            for line in r["lines"]:
                _, (_, _, w, h) = yolo_line_to_xywh(line, EVAL_SIZE)
                a = w * h
                counts["t" if a < 16 ** 2 else "s" if a < 32 ** 2 else "m" if a < 96 ** 2 else "l"] += 1
        n = max(sum(counts.values()), 1)
        rows.append([split, str(len(records[split])), str(n)] +
                    [f"{counts[k] / n * 100:.1f}" for k in ("t", "s", "m", "l")])
    write_table(WORK / "tables" / "table1_dataset_scales",
                "Percentage of objects at each scale in VisDrone2019-DET (images resized to 1024×1024)",
                header, rows)


def make_tables(results, n_val):
    tick = lambda b: "✓" if b else ""
    header = ["Method", "P2", "ATEM", "OS", "AP_50", "AP_t", "AP_s", "AP_m", "AP_l",
              "Params (M)", "GFLOPs", "Epochs"]
    rows = [[r["label"], tick("p2" in r["model"]), tick(r["atem"]), tick(r["oversample"]),
             fmt(r["AP"]), fmt(r["AP_t"]), fmt(r["AP_s"]), fmt(r["AP_m"]), fmt(r["AP_l"]),
             fmt(r["params_M"], False), fmt(r["GFLOPs"], False), str(r.get("epochs") or "-")]
            for r in results]
    budget = f"same {TRAIN_HOURS:g} h training budget per model" if not SMOKE_TEST else "smoke test"
    write_table(WORK / "tables" / "table2_ablation",
                f"Ablation study on VisDrone2019-DET val ({n_val} images; AP at IoU 0.5, %). "
                f"Input {IMG_SIZE}×{IMG_SIZE}, {budget}. OS = rare-class oversampling.",
                header, rows, best_cols=list(range(4, 11)), lower_better=(9, 10))

    header = ["Method", "AP_t1", "AP_t2", "AP_t", "AP_s1", "AP_s2", "AP_s", "AP_50"]
    rows = [[r["label"]] + [fmt(r[k]) for k in ("AP_t1", "AP_t2", "AP_t", "AP_s1", "AP_s2", "AP_s", "AP")]
            for r in results]
    write_table(WORK / "tables" / "table3_small_scale",
                "Fine-grained small-object results (%). t1: <8², t2: 8²–16², s1: 16²–24², s2: 24²–32² pixels.",
                header, rows, best_cols=list(range(1, 8)))

    header = ["Method"] + CLASS_NAMES + ["mAP", "mAP_t", "mAP_s", "mAP_m", "mAP_l"]
    rows = [[r["label"]] + [fmt(r[f"AP_{n}"]) for n in CLASS_NAMES] +
            [fmt(r[k]) for k in ("AP", "AP_t", "AP_s", "AP_m", "AP_l")] for r in results]
    write_table(WORK / "tables" / "table4_per_class",
                "Per-class AP and scale-wise mAP on VisDrone2019-DET val (IoU 0.5, %).",
                header, rows, best_cols=list(range(1, len(header))))


# ============================== figures ==============================
def figure_pr(results):
    (WORK / "figures").mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    for r in results:
        if r.get("_pr") is not None:
            rec, prec = r["_pr"]
            plt.plot(rec, prec, lw=2, label=f"{r['label']} (AP {r['AP'] * 100:.1f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend(loc="upper right", fontsize=8)
    plt.title("Precision–Recall (all classes, IoU 0.5)")
    plt.tight_layout()
    plt.savefig(WORK / "figures" / "pr_comparison.png", dpi=200)
    plt.close()


def pick_qualitative_images(records, n):
    """Images with the most tiny objects, one per video sequence."""
    scored = []
    for r in records["val"]:
        tiny = 0
        for line in r["lines"]:
            _, (_, _, w, h) = yolo_line_to_xywh(line, EVAL_SIZE)
            tiny += (w * h) < 16 ** 2
        scored.append((tiny, r["img"]))
    picked, seen = [], set()
    for tiny, img in sorted(scored, key=lambda t: (-t[0], t[1].name)):
        if sequence_id(img.stem) not in seen:
            picked.append(img)
            seen.add(sequence_id(img.stem))
        if len(picked) == n:
            break
    return picked


def draw_boxes(img_rgb, boxes, color_by_class):
    h, w = img_rgb.shape[:2]
    out = img_rgb.copy()
    t = max(1, round(w / 640))
    for c, (x, y, bw, bh) in boxes:
        x1, y1 = int(x / EVAL_SIZE * w), int(y / EVAL_SIZE * h)
        x2, y2 = int((x + bw) / EVAL_SIZE * w), int((y + bh) / EVAL_SIZE * h)
        cv2.rectangle(out, (x1, y1), (x2, y2), color_by_class[c], t)
    return out


def figure_qualitative(records, results):
    imgs = pick_qualitative_images(records, QUALITATIVE_IMAGES)
    if not imgs:
        return
    cmap = plt.get_cmap("tab10")
    colors = {i: tuple(int(v * 255) for v in cmap(i % 10)[:3]) for i in range(len(CLASS_NAMES))}
    gt_by_name = {r["img"].name: [yolo_line_to_xywh(l, EVAL_SIZE) for l in r["lines"]] for r in records["val"]}
    cols = ["Ground truth"] + [r["label"] for r in results]
    fig, axes = plt.subplots(len(imgs), len(cols), figsize=(4 * len(cols), 2.6 * len(imgs)), squeeze=False)
    for i, img_path in enumerate(imgs):
        base = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)  # always draw on the original image
        panels = [(draw_boxes(base, gt_by_name[img_path.name], colors), len(gt_by_name[img_path.name]))]
        for r in results:
            dets = [(c, b) for c, s, b in r.get("_vis", {}).get(img_path.name, []) if s >= PRED_CONF_VIS]
            panels.append((draw_boxes(base, dets, colors), len(dets)))
        for j, (panel, n) in enumerate(panels):
            ax = axes[i][j]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{n} boxes", fontsize=8)
            if i == 0:
                ax.set_title(cols[j], fontsize=10)
    handles = [plt.Line2D([0], [0], color=np.array(colors[k]) / 255, lw=3) for k in range(len(CLASS_NAMES))]
    fig.legend(handles, CLASS_NAMES, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    (WORK / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(WORK / "figures" / "qualitative.png", dpi=200)
    plt.close(fig)


# ============================== SAHI (optional) ==============================
def sahi_demo(exp, weights, data_yaml, device):
    try:
        _ensure("sahi", "sahi")
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction, get_prediction
    except Exception as e:
        print("SAHI unavailable, skipping:", e)
        return
    dev = "cuda:0" if device != "cpu" else "cpu"
    det = None
    for mt in ("ultralytics", "yolov8"):
        try:
            det = AutoDetectionModel.from_pretrained(model_type=mt, model_path=str(weights),
                                                     confidence_threshold=PRED_CONF_VIS, device=dev,
                                                     image_size=IMG_SIZE)
            break
        except Exception:
            continue
    if det is None:
        print("SAHI could not load the model, skipping.")
        return
    out = WORK / "sahi" / exp["name"]
    out.mkdir(parents=True, exist_ok=True)
    for img in sorted(val_image_dir(data_yaml).iterdir())[:SAHI_NUM_IMAGES]:
        full = get_prediction(str(img), det)
        sliced = get_sliced_prediction(str(img), det, slice_height=SAHI_SLICE, slice_width=SAHI_SLICE,
                                       overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
        sliced.export_visuals(export_dir=str(out), file_name=f"{img.stem}_sliced")
        full.export_visuals(export_dir=str(out), file_name=f"{img.stem}_full")
        print(f"[SAHI {exp['name']}] {img.name}: full {len(full.object_prediction_list)} "
              f"vs sliced {len(sliced.object_prediction_list)} detections")


# ============================== main ==============================
def main():
    WORK.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name(0) if device == 0 else "CPU (full training will be extremely slow)")
    unknown = set(RUN_EXPERIMENTS) - {e["name"] for e in EXPERIMENTS}
    assert not unknown, f"Unknown experiment(s) in RUN_EXPERIMENTS: {unknown}"
    to_run = [e for e in EXPERIMENTS if e["name"] in RUN_EXPERIMENTS]
    print("This commit trains:", [e["name"] for e in to_run])

    train_root, val_root = find_dataset_roots()
    print("Train root:", train_root, "| Val root:", val_root)
    records = prepare_labels(train_root, val_root)
    table_dataset_scales(records)
    coco_gt = build_coco_gt(records, WORK / "val_gt_coco.json")
    qual_names = {p.name for p in pick_qualitative_images(records, QUALITATIVE_IMAGES)}

    datasets = {}
    for e in to_run:
        datasets[e["name"]] = build_dataset(records, e["atem"], e["oversample"])
        weights = train_experiment(e, datasets[e["name"]], device)
        preds = predict(weights, val_image_dir(datasets[e["name"]]), device, PRED_CONF_EVAL)
        E = coco_eval(coco_gt, preds)
        params, gflops = model_cost(weights)
        r = dict(name=e["name"], label=e["label"], model=e["model"], atem=e["atem"],
                 oversample=e["oversample"], params_M=params, GFLOPs=gflops,
                 epochs=epochs_trained(e["name"]), weights=str(weights))
        for lbl, _, _ in AREA_RANGES:
            r["AP" if lbl == "all" else f"AP_{lbl}"] = ap_from(E, lbl) if E else float("nan")
        for k, n in enumerate(CLASS_NAMES):
            r[f"AP_{n}"] = ap_from(E, "all", k) if E else float("nan")
        r["_pr"] = pr_curve(E) if E else None
        r["_vis"] = {n: [d for d in preds.get(n, []) if d[1] >= PRED_CONF_VIS] for n in qual_names}
        save_exp_result(r)
        print(f"[{e['name']}] AP50 {r['AP'] * 100:.1f} | AP_t {r['AP_t'] * 100:.1f} | epochs {r['epochs']}")

    results = load_all_results()
    print("Experiments in the final tables:", [r["name"] for r in results])
    public = [{k: v for k, v in x.items() if not k.startswith("_")} for x in results]
    with open(WORK / "results_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(public[0].keys()))
        w.writeheader()
        w.writerows(public)
    (WORK / "results_summary.json").write_text(json.dumps(public, indent=2))
    make_tables(results, len(records["val"]))
    figure_pr(results)
    figure_qualitative(records, results)

    if RUN_SAHI_DEMO:
        for e in to_run:
            sahi_demo(e, WORK / "runs" / e["name"] / "weights" / "best.pt", datasets[e["name"]], device)

    missing = [e["name"] for e in EXPERIMENTS if e["name"] not in {r["name"] for r in results}]
    if missing:
        print(f"\nNot yet trained: {missing}. Next commit: add this notebook's output as input and set "
              f"RUN_EXPERIMENTS = {missing}.")
    print("\nDone. Tables in", WORK / "tables", "| figures in", WORK / "figures")


if __name__ == "__main__":
    main()
