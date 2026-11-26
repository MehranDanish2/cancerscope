#!/usr/bin/env python3
"""CancerScope on Colab: frozen Virchow2 + small heads on the PanNuke breast files from prepare_breast.py.

Stages
  extract : run frozen Virchow2 once; cache CLS, mean token and patch tokens from 4 layers (GPU, gated model)
  train   : --mode e1 (last layer only)  or  --mode e2 (all 4 layers fused); fold 1 trains, fold 2 validates
  eval    : fold 3, ONCE, needs --final_test

Layout assumptions you should VERIFY on the first run (the script asserts the important ones):
  * Virchow2 output tokens = [CLS, 4 register tokens, 256 patch tokens], hidden size 1280, 224x224 input
  * the tapped layers are chosen evenly across model.blocks (3 hooks + the final normed output)
Labels are PROXIES built from nuclei masks; the segmentation target is a coarse 16x16 grid.
"""
import argparse, json, os, pickle
import numpy as np

GRID = 16
NT = 4  # number of cached layers (3 hooked blocks + final output)


# ------------------------------------------------------------------------------ extract
_ST_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64",
              "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def load_safetensors(path):
    """Read a .safetensors file tensor by tensor with plain file reads (no memory mapping).
    Windows reserves memory for a whole memory-mapped file, which fails with 'paging file is too small'
    on laptops with little RAM; this needs only the memory of the tensors themselves."""
    import struct, torch
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n)); base = 8 + n
        for name, info in header.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            buf = torch.empty(b - a, dtype=torch.uint8)
            f.seek(base + a)
            if b > a:
                f.readinto(memoryview(buf.numpy()))
            dt = getattr(torch, _ST_DTYPES[info["dtype"]])
            out[name] = buf.view(dt).reshape(info["shape"])
    return out


def empty_model(c):
    """Build the timm model WITHOUT allocating its weights (meta device), so loading the real weights needs only
    one copy in memory (2.5 GB instead of 5 GB for FP32). Falls back to a normal build on older PyTorch."""
    import timm, torch
    from timm.layers import SwiGLUPacked
    args = dict(pretrained=False, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU, **c.get("model_args", {}))
    try:
        with torch.device("meta"):
            return timm.create_model(c["architecture"], **args), True
    except Exception:
        return timm.create_model(c["architecture"], **args), False


def no_meta_left(model):
    import torch
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"weights not loaded for: {left[:5]}")


def load_virchow(device):
    """Loads Virchow2 from a local folder (config.json + model.safetensors) if present -> fully offline,
    no Hugging Face login. Folder: $VIRCHOW2_DIR, else ./virchow2 next to this file. Falls back to the hub."""
    import timm, torch
    from timm.layers import SwiGLUPacked
    local = os.environ.get("VIRCHOW2_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "virchow2"))
    if os.path.exists(os.path.join(local, "model.safetensors")) and os.path.exists(os.path.join(local, "config.json")):
        c = json.load(open(os.path.join(local, "config.json")))
        model, meta = empty_model(c)
        model.load_state_dict(load_safetensors(os.path.join(local, "model.safetensors")), strict=True, assign=meta)
        no_meta_left(model)
        model.pretrained_cfg = {**(getattr(model, "pretrained_cfg", None) or {}), **c.get("pretrained_cfg", {})}
        print(f"Virchow2 loaded from local folder {local} (offline, no login)")
    else:
        model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                                  mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    cfg = timm.data.resolve_data_config(model.pretrained_cfg, model=model)
    return model.eval().to(device), cfg   # fp32 weights; fp16 via autocast, as in the model card


def extract(a):
    import torch, torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: no GPU found; this will be extremely slow. In Colab: Runtime > Change runtime type > GPU.")
    model, cfg = load_virchow(dev)
    nb = len(model.blocks)
    taps = [nb // 4 - 1, nb // 2 - 1, (3 * nb) // 4 - 1]
    print(f"model has {nb} blocks; hooking blocks {taps} + final output")
    cap = {}
    for i in taps:
        model.blocks[i].register_forward_hook(lambda m, inp, out, k=i: cap.__setitem__(k, out))
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    size = cfg["input_size"][-1]
    os.makedirs(a.out, exist_ok=True)
    for fold in a.folds:
        d = np.load(os.path.join(a.prep_dir, f"fold{fold}_breast.npz"))
        imgs = d["images"]; n = len(imgs); dim = a.dim
        pre = os.path.join(a.out, f"fold{fold}")
        patches = np.lib.format.open_memmap(pre + "_patches4.npy", mode="w+", dtype=np.float16,
                                            shape=(n, NT, GRID * GRID, dim))
        cls_tok = np.zeros((n, dim), np.float16); mean_tok = np.zeros((n, dim), np.float16)
        with torch.no_grad():
            for s in range(0, n, a.bs):
                b = imgs[s:s + a.bs]
                x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 255.0
                x = F.interpolate(x, size=(size, size), mode="bicubic", antialias=True, align_corners=False)
                x = (x - mean) / std
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    out = model(x)
                assert out.shape[1] == 5 + GRID * GRID and out.shape[2] == dim, f"unexpected output {tuple(out.shape)}"
                toks = [cap[i][:, 5:].float() for i in taps] + [out[:, 5:].float()]
                patches[s:s + len(b)] = torch.stack(toks, 1).cpu().numpy()
                cls_tok[s:s + len(b)] = out[:, 0].float().cpu().numpy()
                mean_tok[s:s + len(b)] = out[:, 5:].float().mean(1).cpu().numpy()
                print(f"fold{fold}: {min(s + a.bs, n)}/{n}", flush=True)
        patches.flush()
        np.save(pre + "_cls.npy", cls_tok); np.save(pre + "_mean.npy", mean_tok)
        np.save(pre + "_ycls.npy", d["y_cls"]); np.save(pre + "_ygrid.npy", d["y_grid"])
        print(f"fold{fold}: done, {n} tiles, tile-cancer rate {d['y_cls'].mean():.3f}")


# -------------------------------------------------------------------------------- data
def load_cache(out, folds):
    parts = {k: [] for k in ("cls", "mean", "patches4", "ycls", "ygrid")}
    for f in folds:
        for k in parts:
            parts[k].append(np.load(os.path.join(out, f"fold{f}_{k}.npy"), mmap_mode="r" if k == "patches4" else None))
    return {k: (np.concatenate(v) if len(v) > 1 else v[0]) for k, v in parts.items()}


def cls_features(d):
    return np.concatenate([d["cls"], d["mean"]], 1).astype(np.float32)


def taps_for(mode):
    return [NT - 1] if mode == "e1" else list(range(NT))


def get_x(d, ix, taps):
    return np.array(d["patches4"][ix])[:, taps]


# ------------------------------------------------------------------------------ metrics
def dice_iou(pred, tgt):
    inter = (pred & tgt).sum(); union = (pred | tgt).sum()
    return (2 * inter + 1e-6) / (pred.sum() + tgt.sum() + 1e-6), (inter + 1e-6) / (union + 1e-6)


def seg_metrics(ps, yg, thr):
    pred = ps >= thr; tgt = yg.astype(bool)
    pd, pi = dice_iou(pred, tgt)
    pos = tgt.reshape(len(tgt), -1).any(1)
    per = [dice_iou(pred[i], tgt[i]) for i in np.where(pos)[0]]
    tp = (pred & tgt).sum()
    return {"dice_pooled": float(pd), "iou_pooled": float(pi),
            "dice_per_image_mean": float(np.mean([p[0] for p in per])) if per else None,
            "iou_per_image_mean": float(np.mean([p[1] for p in per])) if per else None,
            "grid_sensitivity": float(tp / max(tgt.sum(), 1)), "grid_precision": float(tp / max(pred.sum(), 1)),
            "n_images_with_cancer": int(pos.sum())}


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def cls_metrics(p, y, thr):
    from sklearn.metrics import roc_auc_score
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return {"auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else None,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1), "ece": ece(p, y), "threshold": float(thr),
            "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(logits, y):
    from scipy.optimize import minimize_scalar
    nll = lambda T: float(np.mean(np.logaddexp(0, logits / T) - y * (logits / T)))
    return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)


# --------------------------------------------------------------------------------- heads
def build_seg_head(n_taps, dim, hidden=256):
    import torch, torch.nn as nn

    class SegHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU()) for _ in range(n_taps)])
            self.fuse = nn.Sequential(nn.Conv2d(hidden * n_taps, hidden, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(hidden, 1, 1))

        def forward(self, x):                       # x: (B, T, 256, D)
            b, t, _, d = x.shape
            maps = [p(x[:, i].transpose(1, 2).reshape(b, d, GRID, GRID)) for i, p in enumerate(self.proj)]
            return self.fuse(torch.cat(maps, 1)).squeeze(1)
    return SegHead()


def predict_seg(model, d, taps, dev, bs=32):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(d["ycls"]), bs):
            x = torch.from_numpy(get_x(d, slice(s, s + bs), taps)).to(dev).float()
            out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------------- train
def train(a):
    import torch, torch.nn.functional as F
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, roc_curve
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load_cache(a.out, a.train_folds), load_cache(a.out, a.val_folds)
    tag = f"{a.mode}_s{a.seed}"
    # ---- classification: linear probe + temperature scaling + cutoff (validation fold only)
    Xtr, Xva = cls_features(tr), cls_features(va); best = (-1, None, None)
    for C in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, tr["ycls"])
        auc = roc_auc_score(va["ycls"], clf.decision_function(Xva)); print(f"  classifier C={C:g}: val AUC {auc:.4f}", flush=True)
        if auc > best[0]:
            best = (auc, C, clf)
    _, C, clf = best
    zva = clf.decision_function(Xva); T = fit_temperature(zva, va["ycls"].astype(np.float64))
    pva = sigmoid(zva / T); fpr, tpr, th = roc_curve(va["ycls"], pva)
    cls_thr = float(th[np.argmax(tpr - fpr)])
    pickle.dump({"clf": clf, "T": T, "thr": cls_thr}, open(os.path.join(a.out, f"cls_{tag}.pkl"), "wb"))
    print(f"  temperature T={T:.3f}, cutoff {cls_thr:.3f}")
    # ---- segmentation head
    taps = taps_for(a.mode)
    model = build_seg_head(len(taps), a.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    pos = float(tr["ygrid"].mean()); pw = torch.tensor(min((1 - pos) / max(pos, 1e-6), 20.0), device=dev)
    n = len(tr["ycls"]); best_d = -1; hist = []
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(n); tot = 0
        for s in range(0, n, a.bs):
            ix = np.sort(perm[s:s + a.bs])
            x = torch.from_numpy(get_x(tr, ix, taps)).to(dev).float()
            yg = torch.from_numpy(np.asarray(tr["ygrid"][ix])).to(dev).float()
            ls = model(x); p = torch.sigmoid(ls)
            dice = 1 - (2 * (p * yg).sum((1, 2)) + 1) / (p.sum((1, 2)) + yg.sum((1, 2)) + 1)
            loss = F.binary_cross_entropy_with_logits(ls, yg, pos_weight=pw) + dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ix)
        sched.step()
        dsc = seg_metrics(predict_seg(model, va, taps, dev), va["ygrid"], 0.5)["dice_pooled"]
        hist.append({"epoch": ep, "loss": tot / n, "val_dice": float(dsc)}); print(hist[-1], flush=True)
        if dsc > best_d:
            best_d = dsc; torch.save(model.state_dict(), os.path.join(a.out, f"seg_{tag}.pt"))
    model.load_state_dict(torch.load(os.path.join(a.out, f"seg_{tag}.pt"), map_location=dev))
    ps = predict_seg(model, va, taps, dev)
    seg_thr = float(max(np.linspace(0.1, 0.9, 17), key=lambda t: seg_metrics(ps, va["ygrid"], t)["dice_pooled"]))
    res = {"mode": a.mode, "seed": a.seed, "temperature": T, "classifier_C": C,
           "val_cls": cls_metrics(pva, va["ycls"], cls_thr), "seg_threshold": seg_thr,
           "val_seg": seg_metrics(ps, va["ygrid"], seg_thr), "history": hist}
    json.dump(res, open(os.path.join(a.out, f"val_{tag}.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


# ----------------------------------------------------------------------------------- eval
def save_overlays(prep_dir, fold, pred, path, k=8):
    from PIL import Image
    d = np.load(os.path.join(prep_dir, f"fold{fold}_breast.npz"))
    imgs, neo, ycls = d["images"], d["neo"], d["y_cls"]
    order = list(np.where(ycls == 1)[0][: k // 2]) + list(np.where(ycls == 0)[0][: k - k // 2])
    cols = []
    for i in order:
        im = imgs[i].astype(np.float32)
        t = im.copy(); m = neo[i] > 0; t[m] = 0.5 * t[m] + 0.5 * np.array([255, 0, 0])
        g = np.kron(pred[i], np.ones((256 // GRID, 256 // GRID))); p = im.copy()
        p = 0.55 * p + 0.45 * (g[..., None] * np.array([0, 90, 255]) + (1 - g[..., None]) * p)
        cols.append(np.concatenate([im, t, p], 0).astype(np.uint8))
    Image.fromarray(np.concatenate(cols, 1)).save(path)
    print("saved", path, "(rows: tile | true neoplastic (red) | predicted map (blue))")


def evaluate(a):
    import torch
    if not a.final_test:
        raise SystemExit("Refusing to touch the test fold. Re-run with --final_test when ALL tuning is finished.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    te = load_cache(a.out, a.test_folds); tag = f"{a.mode}_s{a.seed}"
    c = pickle.load(open(os.path.join(a.out, f"cls_{tag}.pkl"), "rb"))
    val = json.load(open(os.path.join(a.out, f"val_{tag}.json")))
    taps = taps_for(a.mode)
    model = build_seg_head(len(taps), a.dim).to(dev)
    model.load_state_dict(torch.load(os.path.join(a.out, f"seg_{tag}.pt"), map_location=dev))
    pc = sigmoid(c["clf"].decision_function(cls_features(te)) / c["T"])
    ps = predict_seg(model, te, taps, dev)
    res = {"mode": a.mode, "seed": a.seed, "n_test_tiles": int(len(pc)),
           "test_cls": cls_metrics(pc, te["ycls"], c["thr"]), "test_seg": seg_metrics(ps, te["ygrid"], val["seg_threshold"])}
    json.dump(res, open(os.path.join(a.out, f"test_{tag}.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
    if a.prep_dir and os.path.exists(os.path.join(a.prep_dir, f"fold{a.test_folds[0]}_breast.npz")):
        save_overlays(a.prep_dir, a.test_folds[0], (ps >= val["seg_threshold"]).astype(np.float32),
                      os.path.join(a.out, f"overlays_{tag}.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "train", "eval"])
    ap.add_argument("--prep_dir", default="breast_prepared", help="folder with foldN_breast.npz from prepare_breast.py")
    ap.add_argument("--out", default="feats")
    ap.add_argument("--mode", choices=["e1", "e2"], default="e1")
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--train_folds", type=int, nargs="+", default=[1])
    ap.add_argument("--val_folds", type=int, nargs="+", default=[2])
    ap.add_argument("--test_folds", type=int, nargs="+", default=[3])
    ap.add_argument("--dim", type=int, default=1280)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final_test", action="store_true")
    a = ap.parse_args()
    {"extract": extract, "train": train, "eval": evaluate}[a.stage](a)
