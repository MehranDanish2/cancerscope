"""Read RESULTS.BIN written by the board (or by the PC test program cs_host) and
  1. compare it with the PyTorch INT8 reference (test_vectors/ref_torch.npz), and/or
  2. compute the full metric table (same definitions as the GUI / predict_eval.py) against fold-3 labels and masks.

    python fpga/tools/board_results.py RESULTS.BIN                  # metrics + comparison
    python fpga/tools/board_results.py RESULTS.BIN --pc_csv results/run_xxx/all_predictions.csv
"""
import argparse, json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def read_results(path):
    raw = open(path, "rb").read()
    if raw[:8] != b"CSRESLT1":
        raise SystemExit(f"{path}: not a CancerScope results file")
    n, ns, grid, ver = struct.unpack("<4I", raw[8:24])
    rec = 16 + ns * grid * grid * 4
    m = (len(raw) - 64) // rec
    if m < n:
        print(f"note: file has {m} of {n} tiles (run stopped early?)")
    idx, logit, prob, pred, seg = [], [], [], [], []
    for i in range(m):
        b = raw[64 + i * rec: 64 + (i + 1) * rec]
        j, lg, pr, pd = struct.unpack("<IffI", b[:16])
        idx.append(j); logit.append(lg); prob.append(pr); pred.append(pd)
        seg.append(np.frombuffer(b[16:], np.float32).reshape(ns, grid, grid) if ns else None)
    return {"index": np.array(idx), "logit": np.array(logit), "prob": np.array(prob), "pred": np.array(pred), "seg": seg,
            "nseeds": ns, "grid": grid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--project", default=os.path.abspath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--data", default=None)
    ap.add_argument("--ref", default=os.path.join(HERE, "..", "test_vectors", "ref_torch.npz"))
    ap.add_argument("--info", default=os.path.join(HERE, "..", "sd_card", "csmodel_info.json"))
    ap.add_argument("--pc_csv", default=None, help="all_predictions.csv of a PC/GUI run, to compare tile by tile")
    ap.add_argument("--out", default=None, help="folder for the metric report (default: next to RESULTS.BIN)")
    ap.add_argument("--cutoff", type=float, default=None, help="cancer cutoff (default: from csmodel_info.json)")
    ap.add_argument("--seg_thr", type=float, default=None, help="segmentation threshold (default: from csmodel_info.json)")
    a = ap.parse_args()
    R = read_results(a.results)
    info = json.load(open(a.info)) if os.path.exists(a.info) else {}
    thr = a.cutoff if a.cutoff is not None else info.get("cls_threshold")
    seg_thr = a.seg_thr if a.seg_thr is not None else info.get("seg_threshold")
    if thr is None:
        raise SystemExit("cutoff unknown: pass --cutoff or keep fpga/sd_card/csmodel_info.json")
    print(f"{len(R['index'])} tiles in {a.results}")

    if a.ref and os.path.exists(a.ref):
        ref = np.load(a.ref); k = [i for i, j in enumerate(R["index"]) if j < len(ref["prob"])]
        if k:
            j = R["index"][k]
            dp = np.abs(R["prob"][k] - ref["prob"][j]); dl = np.abs(R["logit"][k] - ref["logit"][j])
            same = int((R["pred"][k] == (ref["prob"][j] >= thr)).sum()) if thr is not None else None
            print(f"vs PyTorch INT8 ({len(k)} tiles): max |logit diff| {dl.max():.2e}, max |prob diff| {dp.max():.2e}, "
                  f"same decision {same}/{len(k)}")
            if R["nseeds"]:
                ds = max(np.abs(R["seg"][i] - ref["seg"][jj]).max() for i, jj in zip(k, j))
                print(f"  max |seg prob diff| {ds:.2e}")

    if a.pc_csv and os.path.exists(a.pc_csv):
        import csv
        rows = {int(r["image"]): r for r in csv.DictReader(open(a.pc_csv))}
        col = next((c for c in next(iter(rows.values())).keys() if c.startswith("int8") and c.endswith("prob")), None)
        if col:
            pc = np.array([float(rows[i][col]) for i in R["index"] if i in rows])
            bd = np.array([p for i, p in zip(R["index"], R["prob"]) if i in rows])
            print(f"vs PC INT8 run ({len(pc)} tiles): max |prob diff| {np.abs(pc - bd).max():.2e}, "
                  f"same decision {int(((pc >= thr) == (bd >= thr)).sum())}/{len(pc)}")

    sys.path.insert(0, a.project)
    data = a.data or next((p for p in [os.path.join(a.project, "fold3_breast.npz"),
                                       os.path.join(a.project, "breast_prepared", "fold3_breast.npz")] if os.path.exists(p)), None)
    if data is None:
        print("fold3_breast.npz not found - skipping metrics"); return
    import predict_eval as pe
    from scipy import ndimage as ndi
    d = np.load(data); items = []
    for i, j in enumerate(R["index"]):
        it = {"name": f"{j:04d}", "label": int(d["y_cls"][j]), "mask": d["neo"][j] > 0, "grid": d["y_grid"][j].astype(bool),
              "cancer_prob": float(R["prob"][i]), "pred": int(R["prob"][i] >= thr), "pred_grid": None,
              "pred_mask": np.zeros(d["neo"][j].shape, bool)}
        if R["nseeds"]:
            m = R["seg"][i].mean(0)
            it["pred_grid"] = m >= seg_thr
            it["pred_mask"] = ndi.zoom(m, d["neo"].shape[1] // R["grid"], order=1, mode="nearest") >= seg_thr
        else:
            it["mask"] = None
        items.append(it)
    M = pe.compute_metrics(items, {"thr": thr})
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.results)), "board_metrics")
    os.makedirs(out, exist_ok=True)
    pe.report(M, {"thr": thr, "seconds": 0, "n_tiles": len(items), "device": "FPGA"}, out, "int8")
    json.dump(M, open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
