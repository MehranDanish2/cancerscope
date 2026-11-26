#!/usr/bin/env python3
"""int8_finalize.py - CancerScope INT8 (W8A8): (1) re-tune the cutoffs on fold 2, (2) export the real INT8 model,
(3) verify the exported files reproduce the simulation.

Put next to cancerscope_colab.py, fold3_compare.py, virchow2/, feats/, breast_prepared/ (your Drive folder) and run:

    python int8_finalize.py all          # retune -> new fold-3 overlays -> export -> verify
    python int8_finalize.py retune       # only step 1
    python int8_finalize.py export       # only step 2 (needs feats_int8/ from retune)
    python int8_finalize.py verify       # only step 3 (add --verify_all for all 775 tiles)

Step 1 (retune) - INT8 model, SAME activation scales as the fold3_compare INT8 run:
  * runs fold 2 (validation) -> refits temperature T and the cancer cutoff (Youden, exactly like `train`)
    and the 3 segmentation thresholds (grid search 0.1..0.9, exactly like `train`)
  * runs fold 3 ONCE and reports: FP16 original | INT8 with old cutoffs | INT8 with re-tuned cutoffs
  * writes feats_int8/ (same trained heads, new T/cutoff/seg thresholds) and new overlays/masks
    (fold3_results_int8_retuned.zip)
Step 2 (export) -> int8_export/ :
  virchow2_int8.safetensors   INT8 weights + scales + FP32 rest (load with the reference loader below)
  weights_int8.bin, bias_int32.bin, params_fp32.bin, manifest.json   raw arrays for C/HLS (offsets in manifest)
  heads/                      classifier (plain numpy arrays, no sklearn) + 3 segmentation heads
  golden/                     reference input/output vectors of one tile (incl. exact INT32 accumulators of block 0)
  README.md                   exactly what to compute
Step 3 (verify): rebuilds the model ONLY from int8_export/ and checks it matches the simulation.
Fold 3 is never used to choose anything. The Virchow2 licence still applies to the exported weights: keep them private.
"""
import argparse, json, os, pickle, shutil, subprocess, sys, zipfile
import numpy as np
import torch
import torch.nn.functional as F
import cancerscope_colab as cs

HERE = os.path.dirname(os.path.abspath(__file__))
ALIGN = 64


# =============================================================================================== shared
def dev_():
    return "cuda" if torch.cuda.is_available() else "cpu"


def scales_name(a):
    return f"int8_act_scales_pct{a.pct}_n{a.calib}.pt"


def from_results(a, rel):
    """read a file from the previous fold3_compare run: /content/fold3_results/<rel> or fold3_results.zip"""
    p = os.path.join(a.prev_results, rel)
    if os.path.exists(p):
        return p
    if os.path.exists(a.prev_zip):
        with zipfile.ZipFile(a.prev_zip) as zf:
            if rel in zf.namelist():
                os.makedirs(a.work, exist_ok=True); zf.extract(rel, a.work); return os.path.join(a.work, rel)
    return None


def load_heads(feats, a, dev):
    taps_sel = cs.taps_for(a.mode)
    c = pickle.load(open(os.path.join(feats, f"cls_{a.mode}_s{a.seeds[0]}.pkl"), "rb"))
    heads, thr = [], []
    for s in a.seeds:
        h = cs.build_seg_head(len(taps_sel), a.dim).to(dev)
        h.load_state_dict(torch.load(os.path.join(feats, f"seg_{a.mode}_s{s}.pt"), map_location=dev)); heads.append(h.eval())
        thr.append(json.load(open(os.path.join(feats, f"val_{a.mode}_s{s}.json")))["seg_threshold"])
    return c, heads, thr, taps_sel


def attach_taps(model):
    nb = len(model.blocks); taps = [nb // 4 - 1, nb // 2 - 1, (3 * nb) // 4 - 1]; cap = {}
    for i in taps:
        model.blocks[i].register_forward_hook(lambda m, inp, o, k=i: cap.__setitem__(k, o))
    return taps, cap


def make_forward(model, cfg, dev):
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    size = cfg["input_size"][-1]

    def pre(b):
        x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(size, size), mode="bicubic", antialias=True, align_corners=False)
        return (x - mean) / std

    def fwd(b):
        with torch.no_grad(), torch.autocast(device_type=dev, enabled=False):
            return model(pre(b))
    return fwd, pre


def run_tiles(fwd, cap, taps, heads, taps_sel, imgs, bs, dim, tag):
    """-> classifier features (fp16-rounded like the feature cache) and per-seed 16x16 seg probabilities"""
    n = len(imgs); feats = np.zeros((n, 2 * dim), np.float32); maps = np.zeros((len(heads), n, cs.GRID, cs.GRID), np.float32)
    for s in range(0, n, bs):
        o = fwd(imgs[s:s + bs]); e = s + len(o)
        feats[s:e] = torch.cat([o[:, 0].float(), o[:, 5:].float().mean(1)], 1).cpu().numpy().astype(np.float16)
        tk = torch.stack([cap[i][:, 5:].float() for i in taps] + [o[:, 5:].float()], 1).half().float()[:, taps_sel]
        with torch.no_grad(), torch.autocast(device_type=tk.device.type, enabled=False):
            for k, h in enumerate(heads):
                maps[k, s:e] = torch.sigmoid(h(tk)).cpu().numpy()
        if (s // bs) % 10 == 0 or e == n:
            print(f"[{tag}] {e}/{n}", flush=True)
    return feats, maps


def build_sim_int8(a, dev):
    """INT8 W8A8 simulation, identical to fold3_compare.py --precisions int8 (same QLinear, same scales)"""
    import fold3_compare as fc
    model, cfg = cs.load_virchow(dev)
    q = fc.swap_linears(model.blocks, fc.make_qlinear(), True, a.calib, a.pct)
    sp = a.scales or from_results(a, scales_name(a))
    fwd, _ = make_forward(model, cfg, dev)
    if sp and os.path.exists(sp):
        sc = torch.load(sp, map_location="cpu")
        assert len(sc) == len(q), f"scales file has {len(sc)} entries, model has {len(q)} INT8 layers"
        for x, v in zip(q, sc):
            x.amax.fill_(float(v))
        print(f"[int8] using activation scales from {sp} (same as your fold3_compare INT8 run)")
    else:
        print("[int8] WARNING: previous activation scales not found -> calibrating again on fold 1 "
              "(results can differ very slightly from your earlier INT8 run)")
        f1 = np.load(os.path.join(a.prep_dir, "fold1_breast.npz"))["images"]
        for s in range(0, min(a.calib * a.bs, len(f1)), a.bs):
            fwd(f1[s:s + a.bs])
        sp = os.path.join(a.work, scales_name(a)); os.makedirs(a.work, exist_ok=True)
        torch.save(torch.stack([x.amax.detach().cpu() for x in q]), sp)
    for x in q:
        x.seen = 10 ** 9
    taps, cap = attach_taps(model)
    return model, fwd, taps, cap, sp


def summarize(pc, maps, ycls, ygrid, thr, seg_thr):
    cl = cs.cls_metrics(pc, ycls, thr)
    seg = [cs.seg_metrics(maps[k], ygrid, seg_thr[k]) for k in range(len(maps))]
    return {"cls": cl, "dice": float(np.mean([s["dice_pooled"] for s in seg])),
            "dice_per_seed": [s["dice_pooled"] for s in seg], "seg_thresholds": list(map(float, seg_thr)), "cutoff": float(thr)}


# =============================================================================================== retune
def cmd_retune(a):
    from sklearn.metrics import roc_curve
    dev = dev_(); os.makedirs(a.work, exist_ok=True)
    c, heads, seg_old, taps_sel = load_heads(a.feats, a, dev)
    model, fwd, taps, cap, sp = build_sim_int8(a, dev)

    # ---- fold 2 (validation): refit T + cutoff + seg thresholds, same procedure as `train`
    d2 = np.load(os.path.join(a.prep_dir, "fold2_breast.npz")); y2, yg2 = d2["y_cls"].astype(int), d2["y_grid"]
    f2, m2 = run_tiles(fwd, cap, taps, heads, taps_sel, d2["images"], a.bs, a.dim, "int8 fold2")
    z2 = c["clf"].decision_function(f2)
    T = cs.fit_temperature(z2, y2.astype(np.float64)); p2 = cs.sigmoid(z2 / T)
    fpr, tpr, th = roc_curve(y2, p2); thr = float(th[np.argmax(tpr - fpr)])
    grid = np.linspace(0.1, 0.9, 17)
    seg_new = [float(max(grid, key=lambda t: cs.seg_metrics(m2[k], yg2, t)["dice_pooled"])) for k in range(len(heads))]
    print(f"[retune] fold 2: temperature {c['T']:.3f} -> {T:.3f}, cutoff {c['thr']:.3f} -> {thr:.3f}, "
          f"seg thresholds {seg_old} -> {seg_new}")

    # ---- fold 3 (test): once, nothing chosen here
    d3 = np.load(os.path.join(a.prep_dir, "fold3_breast.npz")); y3, yg3 = d3["y_cls"].astype(int), d3["y_grid"]
    f3, m3 = run_tiles(fwd, cap, taps, heads, taps_sel, d3["images"], a.bs, a.dim, "int8 fold3")
    z3 = c["clf"].decision_function(f3)
    old = summarize(cs.sigmoid(z3 / c["T"]), m3, y3, yg3, c["thr"], seg_old)
    new = summarize(cs.sigmoid(z3 / T), m3, y3, yg3, thr, seg_new)
    val_new = summarize(p2, m2, y2, yg2, thr, seg_new)

    rows = []
    fp16 = from_results(a, "fp16/metrics.json")
    if fp16:
        M = json.load(open(fp16)); ps = M["per_seed"]
        rows.append(("FP16 (your original model)", ps[0]["test_cls"], float(np.mean([x["test_seg"]["dice_pooled"] for x in ps])),
                     ps[0]["test_cls"]["threshold"]))
    rows.append(("INT8 W8A8, old cutoff", old["cls"], old["dice"], old["cutoff"]))
    rows.append(("INT8 W8A8, re-tuned cutoff", new["cls"], new["dice"], new["cutoff"]))
    line = "=" * 108
    print("\n" + line)
    print(f"{'Fold 3 (' + str(len(y3)) + ' test tiles)':30}{'Cutoff':>8}{'AUC':>8}{'Sens':>8}{'Spec':>8}{'Prec':>8}{'Missed':>8}{'FalseAl':>9}{'ECE':>8}{'Dice':>8}")
    print("-" * 108)
    for name, cl, dice, cut in rows:
        cm = cl["confusion"]
        print(f"{name:30}{cut:>8.3f}{cl['auc']:>8.4f}{cl['sensitivity']:>8.3f}{cl['specificity']:>8.3f}{cl['precision']:>8.3f}"
              f"{cm['fn']:>8}{cm['fp']:>9}{cl['ece']:>8.3f}{dice:>8.4f}")
    print(line)
    print("Missed = cancer tiles called normal (FN). FalseAl = normal tiles called cancer (FP). "
          "Cutoff, temperature and seg thresholds were chosen on fold 2 only.")

    # ---- feats_int8/: same heads, new settings (usable by fold3_compare.py and the exporter)
    out = a.feats_int8; os.makedirs(out, exist_ok=True)
    cal = {"precision": "INT8 W8A8", "temperature": T, "cls_threshold": thr, "seg_thresholds": seg_new,
           "old": {"temperature": c["T"], "cls_threshold": c["thr"], "seg_thresholds": seg_old},
           "act_quant": {"pct": a.pct, "calib_batches": a.calib, "bs": a.bs, "scales_file": "int8_act_scales.pt"},
           "fold2_validation": val_new, "fold3_test_old_cutoff": old, "fold3_test_retuned": new}
    for k, s in enumerate(a.seeds):
        pickle.dump({"clf": c["clf"], "T": T, "thr": thr}, open(os.path.join(out, f"cls_{a.mode}_s{s}.pkl"), "wb"))
        shutil.copy2(os.path.join(a.feats, f"seg_{a.mode}_s{s}.pt"), out)
        v = json.load(open(os.path.join(a.feats, f"val_{a.mode}_s{s}.json")))
        v["seg_threshold_fp16"] = v["seg_threshold"]; v["seg_threshold"] = seg_new[k]; v["int8_retuned"] = True
        json.dump(v, open(os.path.join(out, f"val_{a.mode}_s{s}.json"), "w"), indent=2)
    shutil.copy2(sp, os.path.join(out, "int8_act_scales.pt"))
    json.dump(cal, open(os.path.join(out, "int8_calibration.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(out, "int8_sim_fold3.npz"), logits=z3, seg_prob_per_seed=m3)
    print(f"[retune] saved {out}/ (int8_calibration.json, cls/seg/val files with the new settings)")
    del model; torch.cuda.empty_cache() if dev == "cuda" else None

    # ---- new overlays + masks for all 775 tiles with the re-tuned settings (reuses fold3_compare.py)
    if a.overlays:
        od = a.overlay_out; os.makedirs(od, exist_ok=True)
        shutil.copy2(sp, os.path.join(od, scales_name(a)))
        subprocess.run([sys.executable, os.path.join(HERE, "fold3_compare.py"), "--precisions", "int8", "--redo",
                        "--feats", out, "--out", od, "--prep_dir", a.prep_dir, "--mode", a.mode, "--dim", str(a.dim),
                        "--bs", str(a.bs), "--calib", str(a.calib), "--pct", str(a.pct), "--seeds", *map(str, a.seeds)], check=True)
        z = shutil.make_archive(os.path.join(HERE, os.path.basename(od.rstrip("/"))), "zip", od)
        print("[retune] overlays/masks with re-tuned cutoffs ->", z)


# =============================================================================================== export
def cmd_export(a):
    from safetensors.torch import save_file
    cal = json.load(open(os.path.join(a.feats_int8, "int8_calibration.json")))
    amax = torch.load(os.path.join(a.feats_int8, "int8_act_scales.pt"), map_location="cpu").float()
    exp = a.export_dir; os.makedirs(os.path.join(exp, "heads"), exist_ok=True); os.makedirs(os.path.join(exp, "golden"), exist_ok=True)
    dev = dev_()   # same device as the simulation: scales must be computed with the SAME arithmetic, bit for bit
    model, cfg = cs.load_virchow(dev)
    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith("blocks.")]
    assert len(lin) == len(amax), f"{len(lin)} Linear layers but {len(amax)} activation scales"
    tensors, layers, lin_keys = {}, [], set()
    with torch.no_grad():
        for (n, m), am in zip(lin, amax):
            w = m.weight.detach().float()
            sw = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)   # same expression/device as QLinear
            wq = torch.round(w / sw).clamp_(-127, 127)
            am_t = torch.zeros((), device=w.device); am_t.fill_(float(am))      # same as QLinear.amax
            sx_t = (am_t / 127.0).clamp_min(1e-12)                              # same as QLinear.forward
            sx = float(sx_t)
            b = m.bias.detach().float() if m.bias is not None else torch.zeros(m.out_features, device=w.device)
            bi = torch.round(b / (sx_t * sw[:, 0])).clamp_(-2 ** 31, 2 ** 31 - 1)
            tensors.update({f"{n}.weight_int8": wq.to(torch.int8).cpu().contiguous(), f"{n}.weight_scale": sw[:, 0].cpu().contiguous(),
                            f"{n}.bias": b.cpu().contiguous(), f"{n}.bias_int32": bi.cpu().to(torch.int32).contiguous(),
                            f"{n}.act_scale": sx_t.reshape(1).cpu().contiguous()})
            lin_keys |= {f"{n}.weight", f"{n}.bias"}
            layers.append({"name": n, "in": m.in_features, "out": m.out_features, "act_scale": sx})
    fp32_keys = []
    for k, v in model.state_dict().items():
        if k not in lin_keys:
            tensors[k] = v.detach().float().cpu().contiguous(); fp32_keys.append(k)
    nb = len(model.blocks); nh = model.blocks[0].attn.num_heads
    spec = {"model": "Virchow2 (timm VisionTransformer)", "virchow2_config": "virchow2_config.json",
            "blocks": nb, "dim": a.dim, "tokens": "[CLS, 4 register, 256 patch] = 261 for a 224x224 input",
            "taps_blocks": [nb // 4 - 1, nb // 2 - 1, (3 * nb) // 4 - 1], "int8_layers": layers,
            "quantisation": {"weights": "symmetric INT8 [-127,127], one FP32 scale per output channel",
                             "activations": "symmetric INT8 [-127,127], one FP32 scale per layer (static, calibrated on fold 1)",
                             "formula": "y = (sum_k xq[k]*wq[o,k]) * act_scale * weight_scale[o] + bias[o]   "
                                        "(= (acc_int32 + bias_int32[o]) * act_scale * weight_scale[o], up to bias rounding)"},
            "preprocessing": {"input": "256x256 RGB uint8 tile, /255", "resize": f"bicubic antialias -> {cfg['input_size'][-1]}x{cfg['input_size'][-1]}",
                              "mean": list(cfg["mean"]), "std": list(cfg["std"])},
            "decision": {"temperature": cal["temperature"], "cls_threshold": cal["cls_threshold"], "seg_thresholds": cal["seg_thresholds"]}}
    meta = {"format": "cancerscope-int8-w8a8-v1", "spec": json.dumps(spec)}
    save_file(tensors, os.path.join(exp, "virchow2_int8.safetensors"), metadata=meta)
    shutil.copy2(os.path.join(os.environ.get("VIRCHOW2_DIR", os.path.join(HERE, "virchow2")), "config.json"),
                 os.path.join(exp, "virchow2_config.json"))

    # ---- raw binaries for C/HLS
    entries = []

    def write_bin(fname, keys):
        off = 0
        with open(os.path.join(exp, fname), "wb") as fh:
            for k in keys:
                arr = tensors[k].numpy(); pad = (-off) % ALIGN
                fh.write(b"\0" * pad); off += pad
                fh.write(arr.tobytes(order="C"))
                entries.append({"name": k, "file": fname, "offset": off, "nbytes": int(arr.nbytes),
                                "dtype": str(arr.dtype), "shape": list(arr.shape)})
                off += arr.nbytes
        return off
    names = [l["name"] for l in layers]
    sz_w = write_bin("weights_int8.bin", [f"{n}.weight_int8" for n in names])
    sz_b = write_bin("bias_int32.bin", [f"{n}.bias_int32" for n in names])
    sz_f = write_bin("params_fp32.bin", [f"{n}.{s}" for n in names for s in ("weight_scale", "bias", "act_scale")] + fp32_keys)
    json.dump({**spec, "byte_order": "little-endian", "row_major": True, "alignment_bytes": ALIGN,
               "files": {"weights_int8.bin": sz_w, "bias_int32.bin": sz_b, "params_fp32.bin": sz_f}, "tensors": entries},
              open(os.path.join(exp, "manifest.json"), "w"), indent=1)
    del model, tensors

    # ---- heads: classifier as plain arrays, seg heads as safetensors
    c = pickle.load(open(os.path.join(a.feats_int8, f"cls_{a.mode}_s{a.seeds[0]}.pkl"), "rb"))
    scaler, lr = c["clf"].steps[0][1], c["clf"].steps[-1][1]
    np.savez(os.path.join(exp, "heads", "classifier.npz"), scaler_mean=scaler.mean_.astype(np.float64),
             scaler_scale=scaler.scale_.astype(np.float64), coef=lr.coef_.ravel().astype(np.float64),
             intercept=np.float64(lr.intercept_[0]), temperature=np.float64(c["T"]), threshold=np.float64(c["thr"]))
    for s in a.seeds:
        sd = torch.load(os.path.join(a.feats_int8, f"seg_{a.mode}_s{s}.pt"), map_location="cpu")
        save_file({k: v.float().contiguous() for k, v in sd.items()}, os.path.join(exp, "heads", f"seg_{a.mode}_s{s}.safetensors"))
    json.dump({"mode": a.mode, "seeds": a.seeds, "grid": cs.GRID, "dim": a.dim, "taps_used": cs.taps_for(a.mode),
               "seg_thresholds": cal["seg_thresholds"], "seg_threshold_ensemble": float(np.mean(cal["seg_thresholds"])),
               "classifier": "feature = concat(CLS token, mean of 256 patch tokens) of the final output (2*dim, rounded to FP16); "
                             "z = ((feature - scaler_mean)/scaler_scale) . coef + intercept;  p = sigmoid(z / temperature);  "
                             "cancer if p >= threshold",
               "seg_head": "per tap t: 1x1 conv dim->256 + GELU on the 16x16 patch-token grid; concat -> 3x3 conv 1024->256 "
                           "(pad 1) + GELU -> 1x1 conv 256->1 -> sigmoid; average the seeds; >= seg_threshold_ensemble = cancer "
                           "(see build_seg_head in cancerscope_colab.py)"},
              open(os.path.join(exp, "heads", "heads.json"), "w"), indent=2)
    write_readme(exp, cal, nb, nh, a.dim // nh)
    print(f"[export] wrote {exp}/ : INT8 weights {sz_w / 1e6:.0f} MB, FP32 params {sz_f / 1e6:.0f} MB, INT32 bias {sz_b / 1e6:.1f} MB")
    golden(a)


# ------------------------------------------------------------------------------------- reference loader
class IntLinear(torch.nn.Module):
    """INT8 Linear rebuilt from the exported files.
    arith="int": what the FPGA PL computes - INT8 x INT8 -> INT32 accumulate -> FP32 rescale + bias.
    arith="sim": the SAME arithmetic as the GPU simulation (fold3_compare QLinear), op for op. Used to prove the
                 exported numbers are exactly the simulated ones (any difference left would be a file error)."""

    def __init__(self, wq, sw, sx, b, arith="int"):
        super().__init__()
        self.register_buffer("wq", wq); self.register_buffer("sw", sw.float()); self.register_buffer("b", b.float())
        self.register_buffer("sx_t", torch.tensor(float(sx), dtype=torch.float32))
        self.sx, self.arith, self.record = float(sx), arith, None
        if arith == "sim":
            self.register_buffer("w_deq", wq.float() * self.sw[:, None])

    def forward(self, x):
        if self.arith == "sim":
            xd = torch.round(x.float() / self.sx_t).clamp_(-127, 127) * self.sx_t
            return F.linear(xd, self.w_deq, self.b)
        xq = torch.round(x.float() / self.sx_t).clamp_(-127, 127)              # INT8 activations
        acc = xq @ self.wq.float().t()                                          # integer-valued accumulator
        y = acc * (self.sx_t * self.sw) + self.b
        if self.record is not None:
            self.record.append((xq.to(torch.int8).cpu(), y.detach().cpu()))
        return y


def load_export(exp, dev, arith="int"):
    """Rebuild Virchow2-INT8 using ONLY the files in int8_export/ (+ timm for the FP32 glue ops)."""
    import timm
    from timm.layers import SwiGLUPacked
    from safetensors.torch import load_file
    c = json.load(open(os.path.join(exp, "virchow2_config.json")))
    man = json.load(open(os.path.join(exp, "manifest.json")))
    model, meta = cs.empty_model(c)                          # no FP32 weight copy in memory
    sd = cs.load_safetensors(os.path.join(exp, "virchow2_int8.safetensors"))
    names = [l["name"] for l in man["int8_layers"]]
    sfx = (".weight_int8", ".weight_scale", ".bias", ".bias_int32", ".act_scale")
    qk = {f"{n}{s}" for n in names for s in sfx}
    missing, unexpected = model.load_state_dict({k: v for k, v in sd.items() if k not in qk}, strict=False, assign=meta)
    assert not unexpected and set(missing) <= {f"{n}.{p}" for n in names for p in ("weight", "bias")}, (missing, unexpected)
    for n in names:
        parent, attr = n.rsplit(".", 1)
        setattr(model.get_submodule(parent), attr,
                IntLinear(sd[f"{n}.weight_int8"], sd[f"{n}.weight_scale"], float(sd[f"{n}.act_scale"][0]), sd[f"{n}.bias"], arith))
    cs.no_meta_left(model)
    p = man["preprocessing"]
    size = int(p["resize"].split("x")[-1])
    cfg = {"mean": p["mean"], "std": p["std"], "input_size": [3, size, size]}
    return model.eval().to(dev), cfg, man


def load_export_heads(exp, dev):
    from safetensors.torch import load_file
    hj = json.load(open(os.path.join(exp, "heads", "heads.json")))
    heads = []
    for s in hj["seeds"]:
        h = cs.build_seg_head(len(hj["taps_used"]), hj["dim"]).to(dev)
        h.load_state_dict(load_file(os.path.join(exp, "heads", f"seg_{hj['mode']}_s{s}.safetensors"))); heads.append(h.eval())
    return heads, dict(np.load(os.path.join(exp, "heads", "classifier.npz"))), hj


def classify_np(feats, C):
    z = ((feats.astype(np.float64) - C["scaler_mean"]) / C["scaler_scale"]) @ C["coef"] + C["intercept"]
    return z, 1.0 / (1.0 + np.exp(-z / C["temperature"]))


# =============================================================================================== golden
def golden(a):
    dev = dev_(); exp = a.export_dir
    model, cfg, man = load_export(exp, dev)
    heads, C, hj = load_export_heads(exp, dev)
    taps, cap = attach_taps(model); fwd, pre = make_forward(model, cfg, dev)
    d = np.load(os.path.join(a.prep_dir, "fold3_breast.npz"))
    i = int(np.where(d["y_cls"] == 1)[0][0]); img = d["images"][i:i + 1]
    blk_in = {}
    h0 = model.blocks[0].register_forward_pre_hook(lambda m, inp: blk_in.__setitem__("x", inp[0].detach().cpu()))
    lins = [(n, m) for n, m in model.blocks[0].named_modules() if isinstance(m, IntLinear)]
    for _, m in lins:
        m.record = []
    o = fwd(img); h0.remove()
    g = {"tile_index": np.int64(i), "image_uint8": img[0], "input_preprocessed": pre(img).cpu().numpy()[0],
         "block0_input": blk_in["x"].numpy()[0]}
    for n, m in lins:
        xq, y = m.record[0]; m.record = None
        acc = (xq[0].double().numpy() @ m.wq.cpu().double().numpy().T).astype(np.int64)    # exact INT32 accumulator
        assert np.abs(acc).max() < 2 ** 31
        g[f"block0_{n}_in_int8"] = xq[0].numpy(); g[f"block0_{n}_acc_int32"] = acc.astype(np.int32)
        g[f"block0_{n}_out_fp32"] = y[0].numpy()
    for t in taps:
        g[f"block{t}_output"] = cap[t][0].float().cpu().numpy()
    g["final_output_normed"] = o[0].float().cpu().numpy()
    feat = torch.cat([o[:, 0].float(), o[:, 5:].float().mean(1)], 1).cpu().numpy().astype(np.float16).astype(np.float32)
    z, p = classify_np(feat, C)
    tk = torch.stack([cap[t][:, 5:].float() for t in taps] + [o[:, 5:].float()], 1).half().float()[:, hj["taps_used"]]
    with torch.no_grad():
        maps = np.stack([torch.sigmoid(h(tk)).cpu().numpy()[0] for h in heads])
    g.update({"cls_feature": feat[0], "logit": np.float64(z[0]), "cancer_prob": np.float64(p[0]),
              "seg_prob_per_seed": maps, "seg_prob_ensemble": maps.mean(0)})
    np.savez_compressed(os.path.join(exp, "golden", f"tile_{i:04d}.npz"), **g)
    print(f"[export] golden vectors for fold-3 tile {i} (cancer p={p[0]:.4f}) -> {exp}/golden/tile_{i:04d}.npz")


# =============================================================================================== verify
def cmd_verify(a):
    dev = dev_(); exp = a.export_dir
    d = np.load(os.path.join(a.prep_dir, "fold3_breast.npz"))
    sim = np.load(os.path.join(a.feats_int8, "int8_sim_fold3.npz"))
    cal = json.load(open(os.path.join(a.feats_int8, "int8_calibration.json")))

    def run(arith, n):
        model, cfg, man = load_export(exp, dev, arith)
        heads, C, hj = load_export_heads(exp, dev)
        taps, cap = attach_taps(model); fwd, _ = make_forward(model, cfg, dev)
        feats, maps = run_tiles(fwd, cap, taps, heads, hj["taps_used"], d["images"][:n], a.bs, hj["dim"], f"verify {arith}")
        z, p = classify_np(feats, C)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
        return z, p, maps, C, hj

    def compare(z, p, maps, C, hj, n):
        zs, ms = sim["logits"][:n], sim["seg_prob_per_seed"][:, :n]
        thr, st = float(C["threshold"]), hj["seg_threshold_ensemble"]
        lab = int(((p >= thr) == (cs.sigmoid(zs / float(C["temperature"])) >= thr)).sum())
        same_mask = int(((maps.mean(0) >= st) == (ms.mean(0) >= st)).all((1, 2)).sum())
        return float(np.abs(z - zs).max()), float(np.abs(maps - ms).max()), lab, same_mask

    # ---- A0: compare the stored numbers directly with the simulation's quantised layers (no inference)
    from safetensors.torch import load_file
    a.scales = a.scales or os.path.join(a.feats_int8, "int8_act_scales.pt")
    smodel = build_sim_int8(a, dev)[0]
    q = [m for m in smodel.blocks.modules() if hasattr(m, "amax") and hasattr(m, "w")]
    sd = cs.load_safetensors(os.path.join(exp, "virchow2_int8.safetensors"))
    names = [l["name"] for l in json.load(open(os.path.join(exp, "manifest.json")))["int8_layers"]]
    bad_w = bad_s = 0; dw = ds = 0.0
    with torch.no_grad():
        for n_, m in zip(names, q):
            wd = sd[f"{n_}.weight_int8"].to(m.w.device).float() * sd[f"{n_}.weight_scale"].to(m.w.device)[:, None]
            ss = (m.amax / 127.0).clamp_min(1e-12)
            bad_w += int(not torch.equal(wd, m.w)); dw = max(dw, float((wd - m.w).abs().max()))
            bad_s += int(float(ss) != float(sd[f"{n_}.act_scale"][0])); ds = max(ds, abs(float(ss) - float(sd[f"{n_}.act_scale"][0])))
    print(f"\n[verify A0] stored INT8 numbers vs the simulation, {len(names)} layers")
    print(f"  layers with different weights: {bad_w} (max diff {dw:.2e}) | layers with different activation scale: {bad_s} (max diff {ds:.2e})")
    print("  RESULT A0:", "PASS - every stored weight and scale is identical to the simulation" if bad_w == 0 and bad_s == 0 else
          "FAIL - stored numbers differ from the simulation (re-run: python int8_finalize.py export)")
    del smodel, q, sd
    if dev == "cuda":
        torch.cuda.empty_cache()

    # ---- A: are the exported numbers exactly the simulated ones? (same arithmetic as the simulation)
    n = min(a.verify_n, len(d["images"]))
    z, p, maps, C, hj = run("sim", n)
    dz, dm, lab, sm = compare(z, p, maps, C, hj, n)
    okA = lab == n and sm == n and dz < 1e-3 and dm < 1e-3
    print(f"\n[verify A] exported files vs simulation, SAME arithmetic, {n} tiles")
    print(f"  max |logit diff| {dz:.2e} | max |seg prob diff| {dm:.2e} | same answer {lab}/{n} | identical masks {sm}/{n}")
    print("  RESULT A:", "PASS - the exported INT8 weights/scales are exactly the simulated model" if okA else
          "FAIL - the exported files differ from the simulated model (send me this output)")

    # ---- B: FPGA-style integer arithmetic (INT8 x INT8 -> INT32) on all fold-3 tiles
    n = len(d["images"]) if a.verify_all else min(a.verify_n, len(d["images"]))
    z, p, maps, C, hj = run("int", n)
    dz, dm, lab, sm = compare(z, p, maps, C, hj, n)
    print(f"\n[verify B] FPGA-style integer arithmetic (INT8 x INT8 -> INT32), {n} tiles")
    print(f"  max |logit diff| {dz:.2e} | max |seg prob diff| {dm:.2e} | same answer {lab}/{n} | identical masks {sm}/{n}")
    print("  (small differences are expected here: INT8 rounding amplifies tiny floating-point differences between two\n"
          "   ways of computing the same thing; what must match is the accuracy below)")
    if n == len(d["images"]):
        y, yg = d["y_cls"].astype(int), d["y_grid"]
        r = summarize(p, maps, y, yg, float(C["threshold"]), hj["seg_thresholds"]); cm = r["cls"]["confusion"]
        ref = cal["fold3_test_retuned"]; rc = ref["cls"]["confusion"]
        print(f"  {'':24}{'AUC':>8}{'Sens':>8}{'Spec':>8}{'Missed':>8}{'FalseAl':>9}{'Dice':>8}")
        print(f"  {'simulation (retune)':24}{ref['cls']['auc']:>8.4f}{ref['cls']['sensitivity']:>8.3f}{ref['cls']['specificity']:>8.3f}"
              f"{rc['fn']:>8}{rc['fp']:>9}{ref['dice']:>8.4f}")
        print(f"  {'exported, integer math':24}{r['cls']['auc']:>8.4f}{r['cls']['sensitivity']:>8.3f}{r['cls']['specificity']:>8.3f}"
              f"{cm['fn']:>8}{cm['fp']:>9}{r['dice']:>8.4f}")
        okB = abs(r["cls"]["auc"] - ref["cls"]["auc"]) < 0.003 and abs(cm["fn"] - rc["fn"]) <= 3 and \
            abs(cm["fp"] - rc["fp"]) <= 3 and abs(r["dice"] - ref["dice"]) < 0.005
        print("  RESULT B:", "PASS - integer arithmetic gives the same accuracy" if okB else
              "CHECK - accuracy differs more than expected (send me this output)")
    else:
        print("  (run with --verify_all to compare accuracy on all 775 tiles)")


# =============================================================================================== README
def write_readme(exp, cal, nb, nh, hd):
    txt = f"""# CancerScope - Virchow2 INT8 (W8A8) export

Research prototype, not for diagnosis. Contains Virchow2-derived weights: Virchow2 licence terms apply - keep private.

## Files
| File | Contents |
|---|---|
| virchow2_int8.safetensors | everything below in one file (Python: `load_export()` in int8_finalize.py) |
| weights_int8.bin | INT8 weights of the {4 * nb} Linear layers, row-major [out, in], 64-byte aligned |
| bias_int32.bin | per-layer INT32 bias = round(bias / (act_scale * weight_scale)) |
| params_fp32.bin | FP32: per-channel weight scales, biases, LayerNorm, LayerScale, patch embedding, position embedding, CLS/register tokens |
| manifest.json | name, file, byte offset, dtype and shape of every array + model spec + preprocessing + thresholds |
| virchow2_config.json | original timm architecture config |
| heads/classifier.npz | linear classifier as plain arrays (no sklearn) |
| heads/seg_e2_s*.safetensors | the 3 segmentation heads (FP32, ~3.7M params each) |
| heads/heads.json | how the heads are applied + thresholds |
| golden/tile_NNNN.npz | reference vectors for one fold-3 tile, for testbenches |

## INT8 Linear layer (runs in the PL) - qkv, attn.proj, mlp.fc1, mlp.fc2 of every block
    xq[k]  = clamp(round(x[k] / act_scale), -127, 127)            # INT8, one scale per layer
    acc[o] = sum_k xq[k] * wq[o, k]                               # INT8 x INT8 -> INT32
    y[o]   = acc[o] * act_scale * weight_scale[o] + bias[o]       # FP32 (or: (acc + bias_int32) * scale)

## FP32 parts (PS side), per block (timm VisionTransformer, pre-norm, LayerScale)
    x = x + ls1.gamma * attn.proj( softmax(q k^T / sqrt({hd})) v )   with q,k,v = split(attn.qkv(norm1(x))), {nh} heads x {hd}
    h = mlp.fc1(norm2(x));  h1, h2 = split(h, 2);  x = x + ls2.gamma * mlp.fc2( SiLU(h1) * h2 )
Final: norm(x). Tokens: [CLS, 4 register, 256 patch]. Hooked block outputs (taps): {[nb // 4 - 1, nb // 2 - 1, (3 * nb) // 4 - 1]}.

## Decision
cancer if p >= {cal['cls_threshold']:.4f} (temperature {cal['temperature']:.4f}); seg thresholds {cal['seg_thresholds']} (ensemble = mean).
These were re-tuned for INT8 on fold 2 (validation).

## Golden vectors (golden/tile_NNNN.npz)
image_uint8, input_preprocessed, block0_input (tokens entering block 0), for each Linear of block 0:
`..._in_int8`, `..._acc_int32` (exact), `..._out_fp32`; tap block outputs, final_output_normed, cls_feature, logit,
cancer_prob, seg_prob_per_seed, seg_prob_ensemble. A hardware INT8 layer must reproduce `acc_int32` bit-exactly.
"""
    open(os.path.join(exp, "README.md"), "w").write(txt)


# =============================================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "retune", "export", "verify"])
    col = os.path.isdir("/content")
    ap.add_argument("--prep_dir", default="breast_prepared"); ap.add_argument("--feats", default="feats")
    ap.add_argument("--feats_int8", default="feats_int8"); ap.add_argument("--export_dir", default="int8_export")
    ap.add_argument("--prev_results", default="/content/fold3_results" if col else "fold3_results",
                    help="output folder of fold3_compare.py (for the INT8 activation scales and FP16 reference)")
    ap.add_argument("--prev_zip", default="fold3_results.zip", help="used if --prev_results is gone (new Colab session)")
    ap.add_argument("--scales", default=None); ap.add_argument("--work", default="/content/int8_work" if col else "int8_work")
    ap.add_argument("--overlay_out", default="/content/fold3_results_int8_retuned" if col else "fold3_results_int8_retuned")
    ap.add_argument("--no_overlays", dest="overlays", action="store_false")
    ap.add_argument("--mode", default="e2"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dim", type=int, default=1280); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--calib", type=int, default=16); ap.add_argument("--pct", type=float, default=0.9999)
    ap.add_argument("--verify_n", type=int, default=64)
    ap.add_argument("--verify_all", action="store_true", help="part B on all 775 tiles (default when running `all`)")
    a = ap.parse_args()
    if dev_() == "cpu":
        print("WARNING: no GPU found - this will be very slow (Colab: Runtime > Change runtime type > GPU).")
    if a.cmd in ("all", "retune"):
        cmd_retune(a)
    if a.cmd in ("all", "export"):
        cmd_export(a)
    if a.cmd == "all":
        a.verify_all = True
    if a.cmd in ("all", "verify"):
        cmd_verify(a)


if __name__ == "__main__":
    main()
