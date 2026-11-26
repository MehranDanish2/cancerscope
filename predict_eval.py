#!/usr/bin/env python3
"""predict_eval.py - run CancerScope at FP32, FP16 and/or INT8 (W8A8) on test images, fully offline.

For every image: cancer/normal classification + probability, predicted cancer mask, boundary overlay.
If true labels (and masks) are available: the full evaluation report (accuracy, precision, recall, specificity,
F1, AUC-ROC, AUC-PR, Dice, IoU, ...), ROC / PR curves and a confusion matrix.

Needs, in the same folder: cancerscope_colab.py, int8_finalize.py and
  for --precision int8      : int8_export/ (from int8_finalize.py; INT8 weights + INT8-tuned cutoff)
  for --precision fp32/fp16 : virchow2/ (config.json + model.safetensors) and feats/ (cls_e2_s*.pkl, seg_e2_s*.pt,
                              val_e2_s*.json; original cutoff 0.762)
Works offline on Colab or a PC (GPU optional; CPU is slower). INT8 uses FPGA-style INT8 x INT8 -> INT32 arithmetic.
FP16 needs a GPU to be real FP16 (on CPU it is emulated and slow).

Examples
  python predict_eval.py --input breast_prepared/fold3_breast.npz --precision fp32 int8   # both + comparison table
  python predict_eval.py --input test_labeled --precision fp32         # folder; labels read from file names
  python predict_eval.py --input my_images                             # INT8 (default), no labels -> predictions only
  python predict_eval.py --input my_folder --masks_dir my_masks        # + true masks (same file name, white = cancer)
  python predict_eval.py --input my_folder --labels labels.csv         # labels from a csv: file,label (cancer/normal or 1/0)

Labels from file names: a name containing the word "cancer" or "normal" (e.g. cancer_3.png, 0012_normal.png).
Images are cut into 256x256 tiles (PanNuke size, ~0.25 um/px, 40x); an image is "cancer" if any tile is.
Research prototype only - not for diagnosis.
"""
import argparse, csv, glob, json, os, re, time
import numpy as np
import torch
from scipy import ndimage as ndi
import cancerscope_colab as cs
import int8_finalize as fin

TILE = 256
EXTS = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
BLUE, ORANGE, INK, INK2, GRIDC, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"


# ------------------------------------------------------------------------------------------ inputs
def load_inputs(a):
    """-> list of dicts: name, image (HxWx3 uint8), label (0/1/None), mask (HxW bool/None), grid (16x16/None)"""
    from PIL import Image
    items = []
    paths = list(a.input) if isinstance(a.input, (list, tuple)) else [a.input]
    if len(paths) == 1 and paths[0].endswith(".npz"):
        d = np.load(paths[0])
        imgs = d["images"]; n = len(imgs) if a.limit is None else min(a.limit, len(imgs))
        for i in range(n):
            items.append({"name": f"{i:04d}", "image": imgs[i],
                          "label": int(d["y_cls"][i]) if "y_cls" in d else None,
                          "mask": (d["neo"][i] > 0) if "neo" in d else None,
                          "grid": d["y_grid"][i].astype(bool) if "y_grid" in d else None})
        return items
    files = []
    for pth in paths:
        if os.path.isdir(pth):
            files += sorted(sum([glob.glob(os.path.join(pth, e)) for e in EXTS], []))
        elif os.path.isfile(pth) and not pth.endswith(".npz"):
            files.append(pth)
    files = [f for f in files if not re.search(r"_(mask|overlay|pred|true)\.", os.path.basename(f))]
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise SystemExit(f"No images found in {a.input}")
    csv_labels = {}
    if a.labels:
        for row in csv.reader(open(a.labels)):
            if len(row) >= 2 and row[0].lower() != "file":
                v = row[1].strip().lower(); csv_labels[os.path.basename(row[0])] = 1 if v in ("1", "cancer", "tumor", "tumour") else 0
    seen = {}
    for f in files:
        b = os.path.basename(f); stem = os.path.splitext(b)[0]
        seen[stem] = seen.get(stem, 0) + 1
        uname = stem if seen[stem] == 1 else f"{stem}_{seen[stem]}"
        lab = csv_labels.get(b)
        if lab is None and not a.labels:
            m = re.findall(r"(?:^|[^a-z])(cancer|normal)(?:[^a-z]|$)", stem.lower())
            lab = None if not m else (1 if m[0] == "cancer" else 0)
        mask = None
        if a.masks_dir:
            for c in (stem + ".png", stem + "_mask.png", b):
                p = os.path.join(a.masks_dir, c)
                if os.path.exists(p):
                    mask = np.array(Image.open(p).convert("L")) > 127; break
        items.append({"name": uname, "path": f, "image": np.array(Image.open(f).convert("RGB")), "label": lab, "mask": mask, "grid": None})
    return items


def tiles_of(img):
    h, w = img.shape[:2]; ph, pw = (-h) % TILE, (-w) % TILE
    p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else img
    return [(y, x, p[y:y + TILE, x:x + TILE]) for y in range(0, p.shape[0], TILE) for x in range(0, p.shape[1], TILE)], p.shape[:2]


# ------------------------------------------------------------------------------------------ inference
LABEL = {"fp32": "FP32", "fp16": "FP16", "int8": "INT8 W8A8"}
SIZE_MB = {"fp32": 2525, "fp16": 1262, "int8": 638}


def backend(prec, a, dev):
    """model + heads + decision rule for one precision"""
    if prec == "int8":
        model, cfg, _ = fin.load_export(a.export, dev, "int")
        heads, C, hj = fin.load_export_heads(a.export, dev)
        taps_used, thr, seg_thr = hj["taps_used"], float(C["threshold"]), float(hj["seg_threshold_ensemble"])
        clf = lambda f: fin.classify_np(f, C)[1]
    else:
        model, cfg = cs.load_virchow(dev)
        c, heads, seg_list, taps_used = fin.load_heads(a.feats, a, dev)
        thr, seg_thr = float(c["thr"]), float(np.mean(seg_list))
        clf = lambda f: cs.sigmoid(c["clf"].decision_function(f) / c["T"])
        if prec == "fp16" and dev == "cpu":
            model = model.half()
        if prec == "fp16" and dev == "cuda" and torch.cuda.get_device_capability(0) < (7, 0):
            print("  note: this GPU has no fast FP16 maths - FP16 runs but is not faster than FP32 here", flush=True)
    taps, cap = fin.attach_taps(model)
    fwd, pre = fin.make_forward(model, cfg, dev)            # FP32 / INT8: autocast off
    if prec == "fp16":
        def fwd(b):
            x = pre(b)
            with torch.no_grad():
                if dev == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        return model(x)
                return model(x.half())
    return {"model": model, "fwd": fwd, "cap": cap, "taps": taps, "heads": heads, "taps_used": taps_used,
            "clf": clf, "thr": thr, "seg_thr": seg_thr}


def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_status():
    """-> (usable, text). usable = this PyTorch build can run on this NVIDIA GPU."""
    if not torch.cuda.is_available():
        if torch.version.cuda is None:
            return False, (f"PyTorch {torch.__version__} is the CPU-only build - it cannot use a GPU "
                           "(for a Quadro M1200 / older GPU install: torch==2.14.* from download.pytorch.org/whl/cu126)")
        return False, "No usable NVIDIA GPU found (check the driver with nvidia-smi)"
    name = torch.cuda.get_device_name(0); cap = torch.cuda.get_device_capability(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    arch = f"sm_{cap[0]}{cap[1]}"
    if arch not in torch.cuda.get_arch_list():
        return False, (f"{name} ({arch}) is not supported by PyTorch {torch.__version__} "
                       f"(supports {', '.join(torch.cuda.get_arch_list())}) - for Maxwell/Pascal/Volta GPUs "
                       "install torch==2.14.* from download.pytorch.org/whl/cu126")
    return True, f"{name}, {mem:.1f} GB, compute capability {cap[0]}.{cap[1]}"


def pick_device(device=None):
    """device: None/'auto' -> GPU if usable else CPU; 'cuda' / 'cpu' forced."""
    ok, txt = gpu_status()
    if device in (None, "auto"):
        device = "cuda" if ok else "cpu"
    if device == "cuda" and not ok:
        raise SystemExit("GPU requested but not usable: " + txt)
    print(f"Device: {'GPU - ' + txt if device == 'cuda' else 'CPU' + ('' if ok else ' (' + txt + ')')}", flush=True)
    return device


def default_batch(device):
    if device != "cuda":
        return 4
    mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    return 4 if mem < 6 else 8 if mem < 12 else 16


def run_model(items, bk, dev, bs=16):
    fwd, cap, taps, heads, clf = bk["fwd"], bk["cap"], bk["taps"], bk["heads"], bk["clf"]
    thr, seg_thr = bk["thr"], bk["seg_thr"]
    jobs = []                                                   # (item index, y, x, tile)
    for k, it in enumerate(items):
        tl, it["padded"] = tiles_of(it["image"]); it["tiles"] = [(y, x) for y, x, _ in tl]
        jobs += [(k, y, x, t) for y, x, t in tl]
    probs = np.zeros(len(jobs)); maps = np.zeros((len(jobs), cs.GRID, cs.GRID), np.float32)
    t0 = time.time(); s = 0
    while s < len(jobs):
        b = np.stack([j[3] for j in jobs[s:s + bs]])
        try:
            o = fwd(b)
            f = torch.cat([o[:, 0].float(), o[:, 5:].float().mean(1)], 1).cpu().numpy().astype(np.float16).astype(np.float32)
            tk = torch.stack([cap[i][:, 5:].float() for i in taps] + [o[:, 5:].float()], 1).half().float()[:, bk["taps_used"]]
            with torch.no_grad(), torch.autocast(device_type=dev, enabled=False):
                m = np.mean([torch.sigmoid(h(tk)).cpu().numpy() for h in heads], 0)
        except torch.cuda.OutOfMemoryError:                     # small GPU: halve the batch and retry
            o = tk = None; cap.clear(); free_gpu()
            if bs == 1:
                raise SystemExit("GPU out of memory even with batch size 1 - choose CPU in the app (Device), "
                                 "or close other programs that use the GPU.")
            bs = max(1, bs // 2)
            print(f"  GPU memory full - batch size lowered to {bs}", flush=True)
            continue
        e = s + len(b); probs[s:e] = clf(f); maps[s:e] = m; s = e
        print(f"  tiles {e}/{len(jobs)}  ({(time.time() - t0) / e:.2f} s/tile)", flush=True)
    sec = time.time() - t0
    pos = 0                                                     # stitch tiles back (jobs are in item order)
    for it in items:
        n = len(it["tiles"]); p, m = probs[pos:pos + n], maps[pos:pos + n]; pos += n
        H, W = it["padded"]; prob = np.zeros((H, W), np.float32)
        for (y, x), mm in zip(it["tiles"], m):
            prob[y:y + TILE, x:x + TILE] = ndi.zoom(mm, TILE // cs.GRID, order=1, mode="nearest")
        h0, w0 = it["image"].shape[:2]
        it.update({"tile_probs": p, "tile_maps": m, "prob_map": prob[:h0, :w0], "pred_mask": prob[:h0, :w0] >= seg_thr,
                   "cancer_prob": float(p.max()), "mean_prob": float(p.mean()), "flagged": int((p >= thr).sum()),
                   "pred": int((p >= thr).any())})
        it["pred_grid"] = (m[0] >= seg_thr) if n == 1 else None
    return {"thr": thr, "seg_thr": seg_thr, "seconds": sec, "n_tiles": len(jobs), "device": dev}


# ------------------------------------------------------------------------------------------ metrics
def dice_iou(p, t):
    inter, tot, uni = (p & t).sum(), p.sum() + t.sum(), (p | t).sum()
    return (1.0, 1.0) if tot == 0 else (float(2 * inter / tot), float(inter / uni))


def compute_metrics(items, info):
    from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
    R = {}
    lab = [it for it in items if it["label"] is not None]
    if lab:
        y = np.array([it["label"] for it in lab]); p = np.array([it["cancer_prob"] for it in lab]); yh = np.array([it["pred"] for it in lab])
        tp, tn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 0)).sum())
        fp, fn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
        both = len(set(y.tolist())) > 1
        R["classification"] = {
            "n_images": len(y), "n_cancer": int(y.sum()), "n_normal": int((1 - y).sum()), "cutoff": info["thr"],
            "accuracy": (tp + tn) / len(y), "precision": prec, "recall_sensitivity": rec, "specificity": spec,
            "f1_score": 2 * prec * rec / max(prec + rec, 1e-12), "auc_roc": float(roc_auc_score(y, p)) if both else None,
            "auc_pr": float(average_precision_score(y, p)) if both else None,
            "balanced_accuracy": (rec + spec) / 2, "npv": tn / max(tn + fn, 1),
            "mcc": float(matthews_corrcoef(y, yh)) if both else None, "ece": cs.ece(p, y), "brier": float(np.mean((p - y) ** 2)),
            "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn}}
    seg = [it for it in items if it["mask"] is not None]
    if seg:
        P = np.concatenate([it["pred_mask"].ravel() for it in seg]); T = np.concatenate([it["mask"].ravel() for it in seg])
        d, j = dice_iou(P, T); tpp = (P & T).sum()
        per = [dice_iou(it["pred_mask"], it["mask"])[0] for it in seg if it["mask"].any()]
        R["segmentation_pixel"] = {"n_images": len(seg), "dice_pooled": d, "iou_pooled": j,
                                   "dice_mean_cancer_images": float(np.mean(per)) if per else None,
                                   "pixel_recall": float(tpp / max(T.sum(), 1)), "pixel_precision": float(tpp / max(P.sum(), 1))}
        g = [it for it in seg if it["pred_grid"] is not None]
        if g:
            GP = np.stack([it["pred_grid"] for it in g])
            GT = np.stack([it["grid"] if it["grid"] is not None else
                           it["mask"].reshape(cs.GRID, TILE // cs.GRID, cs.GRID, TILE // cs.GRID).any((1, 3)) for it in g])
            gm = cs.seg_metrics(GP.astype(np.float32), GT, 0.5)
            R["segmentation_grid"] = {"n_images": len(g), "dice_pooled": gm["dice_pooled"], "iou_pooled": gm["iou_pooled"],
                                      "dice_mean_cancer_images": gm["dice_per_image_mean"],
                                      "grid_recall": gm["grid_sensitivity"], "grid_precision": gm["grid_precision"]}
    for it in items:
        it["pixel_dice"] = dice_iou(it["pred_mask"], it["mask"])[0] if it["mask"] is not None else None
    return R


ROWS = [  # (section, key, name, meaning, ideal, is_percent)
    ("classification", "accuracy", "Accuracy", "Percentage of correct predictions", "Higher", True),
    ("classification", "precision", "Precision", "How many predicted cancer cases are actually cancerous", "Higher", True),
    ("classification", "recall_sensitivity", "Recall (Sensitivity)", "How many actual cancer cases are detected", "Higher", True),
    ("classification", "specificity", "Specificity", "How many normal cases are correctly identified", "Higher", True),
    ("classification", "f1_score", "F1-score", "Harmonic mean of precision and recall", "Higher", True),
    ("classification", "auc_roc", "AUC-ROC", "Ability to distinguish between classes", "Higher", False),
    ("classification", "auc_pr", "AUC-PR", "Precision-recall performance, especially with imbalanced data", "Higher", False),
    ("classification", "balanced_accuracy", "Balanced accuracy", "Mean of sensitivity and specificity", "Higher", True),
    ("classification", "npv", "NPV", "How many predicted normal cases are actually normal", "Higher", True),
    ("classification", "mcc", "MCC", "Correlation of prediction and truth (-1..1), robust to imbalance", "Higher", False),
    ("classification", "ece", "ECE", "Calibration error: gap between probability and real frequency", "Lower", False),
    ("classification", "brier", "Brier score", "Mean squared error of the probabilities", "Lower", False),
    ("segmentation_grid", "dice_pooled", "Dice (16x16 grid)", "Overlap of predicted and true cancer region, as trained (0..1)", "Higher", False),
    ("segmentation_grid", "iou_pooled", "IoU (16x16 grid)", "Intersection over union of the regions (0..1)", "Higher", False),
    ("segmentation_grid", "dice_mean_cancer_images", "Dice per image (grid)", "Average Dice over images that contain cancer", "Higher", False),
    ("segmentation_grid", "grid_recall", "Seg. sensitivity (grid)", "Share of true cancer area that was marked", "Higher", True),
    ("segmentation_grid", "grid_precision", "Seg. precision (grid)", "Share of marked area that is truly cancer", "Higher", True),
    ("segmentation_pixel", "dice_pooled", "Dice (pixel)", "Pixel overlap with the nuclei-level true mask (coarser model -> lower)", "Higher", False),
    ("segmentation_pixel", "iou_pooled", "IoU (pixel)", "Pixel intersection over union", "Higher", False),
]


def report(R, info, out, prec="int8"):
    lines, table = [], []
    for sec, key, name, meaning, ideal, pct in ROWS:
        v = R.get(sec, {}).get(key)
        if v is None:
            continue
        val = f"{100 * v:.2f}%" if pct else f"{v:.4f}"
        table.append({"Parameter": name, "Value": val, "Meaning": meaning, "Ideal direction": ideal})
    if not table:
        print("\nNo labels found -> predictions only (no metrics). Name files with 'cancer'/'normal', or use --labels / an .npz.")
        return
    w = max(len(r["Parameter"]) for r in table)
    hdr = f"{'Parameter':<{w}}  {'Value':>9}  {'Ideal':<6}  Meaning"
    lines += ["", "=" * 110, f"CancerScope {LABEL[prec]} - evaluation report (weights ~{SIZE_MB[prec]} MB)", "=" * 110]
    if "classification" in R:
        c = R["classification"]; cm = c["confusion"]
        lines.append(f"Images: {c['n_images']} ({c['n_cancer']} cancer, {c['n_normal']} normal) | cutoff {c['cutoff']:.4f} | "
                     f"TP {cm['tp']}  FN {cm['fn']} (missed cancers)  FP {cm['fp']} (false alarms)  TN {cm['tn']}")
    lines += [hdr, "-" * 110] + [f"{r['Parameter']:<{w}}  {r['Value']:>9}  {r['Ideal direction']:<6}  {r['Meaning']}" for r in table]
    lines += ["-" * 110, f"Device {info['device']}, {info['n_tiles']} tiles in {info['seconds']:.1f} s "
              f"({info['seconds'] / max(info['n_tiles'], 1):.2f} s/tile, {'INT8 simulated with integer math - ' if prec == 'int8' else ''}not FPGA speed)"]
    txt = "\n".join(lines); print(txt)
    open(os.path.join(out, "metrics_report.txt"), "w").write(txt + "\n")
    with open(os.path.join(out, "metrics_report.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(table[0])); wr.writeheader(); wr.writerows(table)


# ------------------------------------------------------------------------------------------ figures
def curves(items, R, info, out, prec="int8"):
    if not R.get("classification") or R["classification"]["auc_roc"] is None:
        return
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    lab = [it for it in items if it["label"] is not None]
    y = np.array([it["label"] for it in lab]); p = np.array([it["cancer_prob"] for it in lab])
    c = R["classification"]; thr = info["thr"]
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK})
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=SURF); fig.subplots_adjust(wspace=.32)
    for a_ in ax:
        a_.set_facecolor(SURF)
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
    # ROC
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot([0, 1], [0, 1], color=GRIDC, lw=1.5, ls="--")
    ax[0].plot(fpr, tpr, color=BLUE, lw=2)
    ax[0].plot(1 - c["specificity"], c["recall_sensitivity"], "o", ms=9, color=ORANGE, mec=SURF, mew=2)
    ax[0].annotate(f"cutoff {thr:.3f}\nsens {c['recall_sensitivity']:.3f}, spec {c['specificity']:.3f}",
                   (1 - c["specificity"], c["recall_sensitivity"]), xytext=(25, -45), textcoords="offset points", color=INK2, fontsize=10)
    ax[0].set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)", xlim=(0, 1), ylim=(0, 1.02))
    fig.suptitle(f"CancerScope {LABEL[prec]}", x=0.125, ha="left", fontweight="bold", fontsize=13, y=1.02)
    ax[0].set_title(f"ROC curve - AUC-ROC {c['auc_roc']:.4f}", loc="left", fontweight="bold")
    # PR
    pr, rc, _ = precision_recall_curve(y, p); base = y.mean()
    ax[1].axhline(base, color=GRIDC, lw=1.5, ls="--"); ax[1].text(0.02, base - 0.05, f"chance = {base:.2f}", color=INK2, fontsize=10)
    ax[1].plot(rc, pr, color=BLUE, lw=2)
    ax[1].plot(c["recall_sensitivity"], c["precision"], "o", ms=9, color=ORANGE, mec=SURF, mew=2)
    ax[1].annotate(f"cutoff {thr:.3f}\nprec {c['precision']:.3f}, recall {c['recall_sensitivity']:.3f}",
                   (c["recall_sensitivity"], c["precision"]), xytext=(-150, -60), textcoords="offset points", color=INK2, fontsize=10)
    ax[1].set(xlabel="Recall (sensitivity)", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.02))
    ax[1].set_title(f"Precision-recall curve - AUC-PR {c['auc_pr']:.4f}", loc="left", fontweight="bold")
    for a_ in ax[:2]:
        a_.grid(True, color=GRIDC, lw=.8); a_.set_axisbelow(True)
    # confusion matrix
    cm = c["confusion"]; M = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]]); P = M / np.maximum(M.sum(1, keepdims=True), 1)
    ax[2].imshow(P, cmap="Blues", vmin=0, vmax=1.25)
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, f"{M[i, j]}\n{100 * P[i, j]:.1f}%", ha="center", va="center", fontsize=15,
                       color="white" if P[i, j] > .55 else INK)
    ax[2].set_xticks([0, 1], ["Predicted cancer", "Predicted normal"]); ax[2].set_yticks([0, 1], ["True cancer", "True normal"])
    for s in ("left", "bottom"):
        ax[2].spines[s].set_visible(False)
    ax[2].tick_params(length=0)
    ax[2].set_title(f"Confusion matrix - accuracy {100 * c['accuracy']:.1f}%", loc="left", fontweight="bold")
    fig.savefig(os.path.join(out, "metrics_curves.png"), dpi=170, bbox_inches="tight", facecolor=SURF); plt.close(fig)
    print("saved", os.path.join(out, "metrics_curves.png"))


def overlays(items, info, out, border, prec="int8"):
    from PIL import Image, ImageDraw, ImageFont
    for sub in ("overlays", "masks", "errors"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    edge = lambda m, w: m & ~ndi.binary_erosion(m, iterations=w, border_value=1)
    rows = []
    for it in items:
        im = it["image"].astype(np.float32); pm = it["pred_mask"]
        pr = im.copy(); pr[pm] = 0.7 * pr[pm] + 0.3 * np.array([0, 90, 255]); pr[edge(pm, border)] = [0, 255, 0]
        panels, titles = [im], ["image"]
        if it["mask"] is not None:
            gt = im.copy(); tm = it["mask"]; gt[tm] = 0.7 * gt[tm] + 0.3 * np.array([255, 0, 0]); gt[edge(tm, 2)] = [255, 0, 0]
            panels.append(gt); titles.append("ground truth (red)")
        panels.append(pr); titles.append("prediction (green)")
        panel = np.concatenate(panels, 1).astype(np.uint8); W = panel.shape[1]
        canvas = Image.new("RGB", (W, panel.shape[0] + 62), (255, 255, 255)); canvas.paste(Image.fromarray(panel), (0, 62))
        dr = ImageDraw.Draw(canvas)
        pl = "CANCER" if it["pred"] else "NORMAL"
        tl = None if it["label"] is None else ("CANCER" if it["label"] else "NORMAL")
        ok = None if tl is None else (it["pred"] == it["label"])
        dr.text((6, 4), f"{it['name']}  [{LABEL[prec]}]  prediction: {pl}  p={it['cancer_prob']:.3f} (cutoff {info['thr']:.3f})"
                + (f"   truth: {tl}" if tl else ""), fill=(0, 0, 0), font=font)
        l2 = ("" if ok is None else ("CORRECT" if ok else "WRONG")) + \
             (f"   Dice {it['pixel_dice']:.2f}" if it["pixel_dice"] is not None else "") + \
             f"   cancer area {100 * pm.mean():.1f}%" + (f"   tiles flagged {it['flagged']}/{len(it['tiles'])}" if len(it["tiles"]) > 1 else "")
        dr.text((6, 24), l2, fill=(0, 140, 0) if ok in (True, None) else (200, 0, 0), font=font)
        w1 = it["image"].shape[1]
        for k, t in enumerate(titles):
            dr.text((k * w1 + 6, 44), t, fill=(90, 90, 90), font=font)
        tag = "" if tl is None else f"_true-{tl.lower()}_pred-{pl.lower()}"
        po = os.path.join(out, "overlays", f"{it['name']}{tag}.png"); canvas.save(po)
        if ok is False:
            canvas.save(os.path.join(out, "errors", f"{it['name']}{tag}.png"))
        Image.fromarray((pm * 255).astype(np.uint8)).save(os.path.join(out, "masks", f"{it['name']}_pred.png"))
        if it["mask"] is not None:
            Image.fromarray((it["mask"] * 255).astype(np.uint8)).save(os.path.join(out, "masks", f"{it['name']}_true.png"))
        rows.append({"file": it["name"], "tiles": len(it["tiles"]), "cancer_prob": round(it["cancer_prob"], 5),
                     "mean_tile_prob": round(it["mean_prob"], 5), "prediction": pl.lower(),
                     "true_label": "" if tl is None else tl.lower(), "correct": "" if ok is None else int(ok),
                     "dice": "" if it["pixel_dice"] is None else round(it["pixel_dice"], 4),
                     "predicted_cancer_area_pct": round(100 * float(pm.mean()), 2)})
    with open(os.path.join(out, "predictions.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"saved {len(rows)} overlays + masks + predictions.csv in {out}")


def compare_table(results, out):
    precs = list(results)
    rows = []
    for sec, key, name, meaning, ideal, pct in ROWS:
        vals = [results[p].get(sec, {}).get(key) for p in precs]
        if all(v is None for v in vals):
            continue
        rows.append([name] + ["-" if v is None else (f"{100 * v:.2f}%" if pct else f"{v:.4f}") for v in vals] + [ideal])
    cm = [results[p].get("classification", {}).get("confusion") for p in precs]
    if all(cm):
        rows.insert(0, ["Missed cancers (FN)"] + [str(c["fn"]) for c in cm] + ["Lower"])
        rows.insert(1, ["False alarms (FP)"] + [str(c["fp"]) for c in cm] + ["Lower"])
    rows.insert(0, ["Weights size"] + [f"~{SIZE_MB[p]} MB" for p in precs] + ["Lower"])
    hdr = ["Parameter"] + [LABEL[p] for p in precs] + ["Ideal"]
    w0 = max(len(r[0]) for r in rows + [hdr])
    line = lambda r: f"{r[0]:<{w0}}" + "".join(f"{v:>14}" for v in r[1:-1]) + f"   {r[-1]}"
    txt = "\n".join(["", "=" * (w0 + 14 * len(precs) + 10), "Comparison", "=" * (w0 + 14 * len(precs) + 10),
                     line(hdr), "-" * (w0 + 14 * len(precs) + 10)] + [line(r) for r in rows])
    print(txt)
    open(os.path.join(out, "comparison.txt"), "w").write(txt + "\n")
    with open(os.path.join(out, "comparison.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(hdr); wr.writerows(rows)
    print("saved", os.path.join(out, "comparison.csv"))


def comparison_charts(per, results, thr, out):
    """per[prec] = list of (name, prob, pred, label). Saves comparison_chart.png and probability_comparison.png"""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    precs = list(per); colors = {p: c for p, c in zip(precs, (BLUE, ORANGE, "#1baf7a"))}
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK})
    files = []
    has_lab = all(results[p].get("classification") for p in precs)
    # 1) metric comparison
    panels = []
    if has_lab:
        panels.append(("Classification (%)", [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall_sensitivity"),
                                               ("Specificity", "specificity"), ("F1-score", "f1_score")], "classification", 100))
        panels.append(("Ranking quality (0-1)", [("AUC-ROC", "auc_roc"), ("AUC-PR", "auc_pr"), ("MCC", "mcc")], "classification", 1))
    if all(results[p].get("segmentation_grid") for p in precs):
        panels.append(("Segmentation (0-1)", [("Dice (grid)", "dice_pooled"), ("IoU (grid)", "iou_pooled")], "segmentation_grid", 1))
    elif all(results[p].get("segmentation_pixel") for p in precs):
        panels.append(("Segmentation (0-1)", [("Dice (pixel)", "dice_pooled"), ("IoU (pixel)", "iou_pooled")], "segmentation_pixel", 1))
    n_extra = 2 if has_lab else 1
    n_all = len(panels) + n_extra; ncol = min(3, n_all); nrow = int(np.ceil(n_all / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 4.4 * nrow), facecolor=SURF, squeeze=False)
    for ax in axs.ravel()[n_all:]:
        ax.remove()
    axs = axs.ravel()[:n_all]
    h = 0.8 / len(precs)
    for ax, (title, keys, sec, scale) in zip(axs, panels):
        y = np.arange(len(keys))[::-1]
        for k, p in enumerate(precs):
            v = [scale * (results[p][sec].get(key) or 0) for _, key in keys]
            yy = y + (len(precs) - 1) * h / 2 - k * h
            ax.barh(yy, v, h * 0.92, color=colors[p], label=LABEL[p])
            for yv, vv in zip(yy, v):
                ax.text(vv, yv, f" {vv:.1f}" if scale == 100 else f" {vv:.3f}", va="center", fontsize=9, color=INK)
        lo = min(scale * (results[p][sec].get(key) or 0) for p in precs for _, key in keys)
        ax.set_xlim(max(0, lo - 0.15 * scale) if lo > 0.5 * scale else 0, scale * 1.1)
        ax.set_xticks([t for t in ax.get_xticks() if ax.get_xlim()[0] - 1e-9 <= t <= scale + 1e-9])
        ax.set_yticks(y, [n for n, _ in keys]); ax.set_title(title, loc="left", fontweight="bold")
    extra = list(axs[len(panels):])
    if has_lab:
        ax = extra.pop(0); cats = ["Missed cancers (FN)", "False alarms (FP)"]; x = np.arange(2)
        for k, p in enumerate(precs):
            c = results[p]["classification"]["confusion"]; v = [c["fn"], c["fp"]]
            xx = x - 0.4 + h / 2 + k * h
            ax.bar(xx, v, h * 0.92, color=colors[p], label=LABEL[p])
            for xv, vv in zip(xx, v):
                ax.text(xv, vv, f"{vv}", ha="center", va="bottom", fontsize=10, color=INK)
        mx = max(max(results[p]["classification"]["confusion"][k] for k in ("fn", "fp")) for p in precs)
        ax.set_ylim(0, max(mx, 1) * 1.2)
        ax.set_xticks(x, cats); ax.set_title("Errors (count, lower is better)", loc="left", fontweight="bold")
    ax = extra.pop(0); v = [SIZE_MB[p] for p in precs]
    ax.bar(np.arange(len(precs)), v, 0.55, color=[colors[p] for p in precs])
    for i, vv in enumerate(v):
        ax.text(i, vv, f"{vv} MB", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_ylim(0, max(v) * 1.15)
    ax.set_xticks(np.arange(len(precs)), [LABEL[p] for p in precs]); ax.set_title("Model size (MB)", loc="left", fontweight="bold")
    for ax in axs:
        ax.set_facecolor(SURF)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(True, axis="x" if ax in axs[:len(panels)] else "y", color=GRIDC, lw=.8); ax.set_axisbelow(True)
    hd, lb = axs[0].get_legend_handles_labels() if panels else (None, None)
    if hd:
        fig.legend(hd, lb, loc="upper center", ncol=len(precs), frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); p1 = os.path.join(out, "comparison_chart.png")
    fig.savefig(p1, dpi=160, bbox_inches="tight", facecolor=SURF); plt.close(fig); files.append(p1)
    # 2) per-image probability: first precision vs second
    if len(precs) >= 2:
        pa, pb = precs[0], precs[1]
        A = {n: (pr, pd, lb_) for n, pr, pd, lb_ in per[pa]}; B = {n: (pr, pd, lb_) for n, pr, pd, lb_ in per[pb]}
        names = [n for n in A if n in B]
        xa = np.array([A[n][0] for n in names]); xb = np.array([B[n][0] for n in names])
        agree = int(sum(A[n][1] == B[n][1] for n in names)); labs = [A[n][2] for n in names]
        fig, ax = plt.subplots(figsize=(6.6, 6), facecolor=SURF); ax.set_facecolor(SURF)
        ax.plot([0, 1], [0, 1], color=GRIDC, lw=1.5, ls="--")
        ax.axvline(thr[pa], color=INK2, lw=1, ls=":"); ax.axhline(thr[pb], color=INK2, lw=1, ls=":")
        if all(l is not None for l in labs):
            labs = np.array(labs)
            for val, col, nm in ((1, BLUE, "true cancer"), (0, ORANGE, "true normal")):
                m = labs == val
                ax.scatter(xa[m], xb[m], s=40, color=col, edgecolors=SURF, linewidths=1.5, label=nm, zorder=3)
            ax.legend(frameon=False, loc="upper left")
        else:
            ax.scatter(xa, xb, s=40, color=BLUE, edgecolors=SURF, linewidths=1.5, zorder=3)
        ax.text(thr[pa], 0.02, f" {LABEL[pa]} cutoff {thr[pa]:.3f}", color=INK2, fontsize=9, rotation=90, va="bottom")
        ax.text(0.98, thr[pb], f"{LABEL[pb]} cutoff {thr[pb]:.3f} ", color=INK2, fontsize=9, ha="right", va="bottom")
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel=f"{LABEL[pa]} cancer probability", ylabel=f"{LABEL[pb]} cancer probability")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(True, color=GRIDC, lw=.8); ax.set_axisbelow(True)
        ax.set_title(f"Same answer on {agree}/{len(names)} images", loc="left", fontweight="bold")
        p2 = os.path.join(out, "probability_comparison.png")
        fig.savefig(p2, dpi=160, bbox_inches="tight", facecolor=SURF); plt.close(fig); files.append(p2)
    return files


def run_eval(inputs, precisions=("fp32", "int8"), out="predictions_eval", export="int8_export", feats="feats",
             labels=None, masks_dir=None, bs=None, limit=None, border_width=3, mode="e2", seeds=(0, 1, 2), dim=1280,
             device=None):
    """Run the model(s) and save everything in `out`. Returns a summary dict (used by the GUI)."""
    a = argparse.Namespace(input=inputs, precision=list(precisions), out=out, export=export, feats=feats, labels=labels,
                           masks_dir=masks_dir, bs=bs, limit=limit, border_width=border_width, mode=mode, seeds=list(seeds), dim=dim)
    dev = pick_device(device)
    if a.bs is None:
        a.bs = default_batch(dev)
    print(f"Batch size {a.bs}" + ("  (CPU: expect a few seconds per 256x256 tile)" if dev == "cpu" else ""), flush=True)
    os.makedirs(out, exist_ok=True)
    base = load_inputs(a)
    print(f"{len(base)} images, {sum(it['label'] is not None for it in base)} with labels, "
          f"{sum(it['mask'] is not None for it in base)} with true masks")
    results, per, thr, folders, charts = {}, {}, {}, {}, []
    for prec in a.precision:
        print(f"\n########## {LABEL[prec]} ##########")
        o = os.path.join(out, prec); os.makedirs(o, exist_ok=True); folders[prec] = o
        items = [dict(it) for it in base]
        bk = backend(prec, a, dev)
        info = run_model(items, bk, dev, a.bs)
        del bk
        free_gpu()
        R = compute_metrics(items, info)
        overlays(items, info, o, a.border_width, prec)
        json.dump({"precision": prec, "settings": {k: info[k] for k in ("thr", "seg_thr", "device", "n_tiles", "seconds")}, **R},
                  open(os.path.join(o, "metrics.json"), "w"), indent=2)
        report(R, info, o, prec)
        curves(items, R, info, o, prec)
        if os.path.exists(os.path.join(o, "metrics_curves.png")):
            charts.append(os.path.join(o, "metrics_curves.png"))
        results[prec] = R; thr[prec] = info["thr"]
        per[prec] = [(it["name"], it["cancer_prob"], it["pred"], it["label"]) for it in items]
    if len(results) > 1:
        compare_table(results, out)
    charts = comparison_charts(per, results, thr, out) + charts
    # one row per image, all precisions side by side
    rows = []
    for k, it in enumerate(base):
        r = {"image": it["name"], "true_label": "" if it["label"] is None else ("cancer" if it["label"] else "normal")}
        for p in per:
            n, pr, pd, _ = per[p][k]
            r[f"{p}_prob"] = round(pr, 5); r[f"{p}_prediction"] = "cancer" if pd else "normal"
            if it["label"] is not None:
                r[f"{p}_correct"] = int(pd == it["label"])
        if len(per) > 1:
            r["same_answer"] = int(len({per[p][k][2] for p in per}) == 1)
        rows.append(r)
    with open(os.path.join(out, "all_predictions.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("saved", os.path.join(out, "all_predictions.csv"))
    print("\nDONE - all results in", os.path.abspath(out))
    return {"out": out, "results": results, "rows": rows, "charts": charts, "folders": folders, "thr": thr,
            "names": [it["name"] for it in base]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="image(s), folder(s) of images, or fold3_breast.npz")
    ap.add_argument("--precision", nargs="+", choices=["fp32", "fp16", "int8"], default=["int8"])
    ap.add_argument("--export", default="int8_export", help="INT8 model folder (for int8)")
    ap.add_argument("--feats", default="feats", help="trained heads folder (for fp32/fp16)")
    ap.add_argument("--mode", default="e2"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dim", type=int, default=1280)
    ap.add_argument("--out", default="predictions_eval")
    ap.add_argument("--labels", default=None); ap.add_argument("--masks_dir", default=None)
    ap.add_argument("--bs", type=int, default=None, help="batch size (default: 4 on CPU / small GPU, 8-16 on bigger GPUs)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto"); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--border_width", type=int, default=3)
    a = ap.parse_args()
    run_eval(a.input, a.precision, a.out, a.export, a.feats, a.labels, a.masks_dir, a.bs, a.limit, a.border_width,
             a.mode, a.seeds, a.dim, a.device)


if __name__ == "__main__":
    main()
