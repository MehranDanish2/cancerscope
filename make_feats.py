"""make_feats.py - run once in your CancerScope folder.
1) checks that every file the app needs is in place
2) rebuilds feats/ (FP32 / FP16 heads with the ORIGINAL settings) from feats_int8/
"""
import glob, json, os, pickle, shutil

# --- auto-fix the usual unzip problems: an extra folder level (x\x\...) and a renamed weights file
for d in ("feats_int8", "int8_export", "virchow2"):
    inner = os.path.join(d, d)
    if os.path.isdir(inner):
        for name in os.listdir(inner):
            src, dst = os.path.join(inner, name), os.path.join(d, name)
            if not os.path.exists(dst):
                shutil.move(src, dst)
        try:
            os.rmdir(inner)
        except OSError:
            pass
        print(f"fixed: moved the files of {inner} up into {d}")
if not os.path.exists("virchow2/model.safetensors"):
    cands = [p for p in glob.glob("virchow2/model*.safetensors")]
    if len(cands) == 1:
        os.rename(cands[0], "virchow2/model.safetensors")
        print(f"fixed: renamed {cands[0]} to virchow2/model.safetensors")

NEED = ["cancerscope_gui.py", "predict_eval.py", "int8_finalize.py", "cancerscope_colab.py",
        "virchow2/config.json", "virchow2/model.safetensors",
        "int8_export/virchow2_int8.safetensors", "int8_export/manifest.json", "int8_export/virchow2_config.json",
        "int8_export/heads/classifier.npz", "int8_export/heads/heads.json",
        "feats_int8/int8_calibration.json"] + \
       [f"feats_int8/{k}_e2_s{s}.{e}" for s in (0, 1, 2) for k, e in (("cls", "pkl"), ("seg", "pt"), ("val", "json"))]

missing = [f for f in NEED if not os.path.exists(f)]
print("Checking files ...")
for f in NEED:
    print(("  OK       " if f not in missing else "  MISSING  ") + f)
if os.path.exists("cancerscope_colab.py") and "VIRCHOW2_DIR" not in open("cancerscope_colab.py", encoding="utf-8").read():
    print("  WARNING  cancerscope_colab.py is the OLD version (it would ask for a Hugging Face login) - download the new one")
if missing:
    print("\nFix the MISSING files above (check for an extra folder level after unzipping), then run this again.")
    raise SystemExit(1)

src, dst = "feats_int8", "feats"
os.makedirs(dst, exist_ok=True)
old = json.load(open(f"{src}/int8_calibration.json"))["old"]        # original FP32/FP16 settings
for s in (0, 1, 2):
    c = pickle.load(open(f"{src}/cls_e2_s{s}.pkl", "rb"))
    c["T"], c["thr"] = old["temperature"], old["cls_threshold"]
    pickle.dump(c, open(f"{dst}/cls_e2_s{s}.pkl", "wb"))
    shutil.copy2(f"{src}/seg_e2_s{s}.pt", dst)
    v = json.load(open(f"{src}/val_e2_s{s}.json"))
    v["seg_threshold"] = v.pop("seg_threshold_fp16", v["seg_threshold"]); v.pop("int8_retuned", None)
    json.dump(v, open(f"{dst}/val_e2_s{s}.json", "w"), indent=2)
print("\nfeats rebuilt:", sorted(os.listdir(dst)))
print("FP32 cutoff", round(old["cls_threshold"], 3), "| temperature", round(old["temperature"], 3),
      "| seg thresholds", old["seg_thresholds"])
print("\nAll set - start the app with:  python cancerscope_gui.py")
