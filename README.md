# CancerScope

Breast-cancer detection and segmentation on histopathology image tiles, using the frozen **Virchow2** pathology foundation model with small trained heads. The model runs at **FP32**, **FP16** or **INT8 (W8A8)**, ships with an offline desktop app, and has a bare-metal port to the **Xilinx Zynq-7020 FPGA** (ALINX AX7Z020B).

> ⚠️ Research prototype only. Not for diagnosis.

## Results (PanNuke breast, fold 3 held-out test set)

| Metric | FP32 | INT8 W8A8 |
|---|---|---|
| Weights size | ~2525 MB | **~638 MB** |
| Accuracy | 94.58% | 94.71% |
| Recall (sensitivity) | 93.93% | 95.19% |
| Specificity | 95.62% | 93.94% |
| F1-score | 95.53% | 95.69% |
| AUC-ROC | 0.9859 | 0.9865 |
| Dice (16×16 grid) | 0.8606 | 0.8579 |
| Missed cancers / false alarms | 29 / 13 | 23 / 18 |

INT8 cuts the model to a quarter of its size with no loss in accuracy.

## How it works

1. **Extract:** frozen Virchow2 (ViT, 1280-dim) runs once per 224×224 tile. CLS, mean and patch tokens from 4 layers are cached.
2. **Train:** a classifier and 3 segmentation heads on the fused features (fold 1 trains, fold 2 validates, temperature scaling and a Youden cutoff are tuned on fold 2).
3. **Evaluate:** fold 3, once.
4. **Quantise:** `int8_finalize.py` re-tunes the cutoffs for INT8, exports INT8 weights plus raw arrays for C/HLS, and checks the export against the simulation.
5. **FPGA:** INT8 × INT8 → INT32 matrix multiplies run in the programmable logic (Vitis HLS, 256 MACs/clock at 100 MHz). The ARM cores run everything else and stream weights block by block from the SD card. See [`cs_fpga/README.md`](cs_fpga/README.md).

## Repository layout

| Path | What it is |
|---|---|
| `cancerscope_colab.py` | Feature extraction, training and evaluation (`extract` / `train` / `eval`) |
| `predict_eval.py` | Offline inference on images, folders or the test set at FP32 / FP16 / INT8, with full metrics and plots |
| `int8_finalize.py` | INT8 re-tuning, export and verification |
| `cancerscope_gui.py` | Tkinter desktop app: add images, pick precisions, see metrics, masks and overlays |
| `make_feats.py` | Helper to rebuild cached features |
| `cs_fpga/` | Zynq-7020 port: HLS kernel, bare-metal ARM code, build scripts, PC UART client |
| `feats/`, `feats_int8/`, `int8_export/` | Trained heads and the exported INT8 model |
| `results/` | Saved runs from the desktop app |

## Getting started

```bash
pip install torch timm numpy pillow scikit-learn matplotlib
```

Virchow2 is a gated model. Request access at [paige-ai/Virchow2](https://huggingface.co/paige-ai/Virchow2) and put `config.json` and `model.safetensors` in `virchow2/`.

```bash
# desktop app
python cancerscope_gui.py

# command line: compare FP32 and INT8 on the test set
python predict_eval.py --input breast_prepared/fold3_breast.npz --precision fp32 int8

# your own images (labels read from file names containing "cancer" or "normal")
python predict_eval.py --input my_images --precision int8
```

## Data

[PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke) breast tiles (256×256, 40×). Cancer/normal labels and the segmentation targets are proxies built from the nuclei masks.

## Author

[Mehran Danish](https://github.com/MehranDanish2), NUST College of E&ME
