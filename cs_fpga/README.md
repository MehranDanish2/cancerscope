# CancerScope INT8 on the ALINX AX7Z020B (Zynq-7020)

The verified INT8 W8A8 model (455 / 23 / 18 / 279 on fold 3), unchanged, running on the board:

| Part | Where it runs | What it does |
|---|---|---|
| `hls/cs_gemm.cpp` | **PL** (FPGA fabric), 100 MHz | INT8 x INT8 -> INT32 matrix multiply for all 128 quantised layers (qkv, proj, fc1, fc2 of 32 blocks), 256 MACs per clock |
| `ps/cs_model.c` | **PS** (ARM Cortex-A9) | patch embedding, LayerNorm, attention softmax, SwiGLU, residuals, re-scaling, classifier, 3 segmentation heads (FP32) |
| `ps/cs_run.c` | PS | streams the weights from the SD card block by block and pushes a batch of 64 tiles through each block |
| `ps/cs_uart.c` | PS | UART mode: receives images from the PC, sends the results back (packets with CRC-32, re-send on error) |
| `ps/main_zynq.c` | PS | bare-metal main: SD card (FatFs), PL driver, UART at 921600 baud, self-tests |
| `tools/uart_client.py` | PC | sends test images to the board over the UART and saves the results, overlays and metrics |

**Why streaming:** the board has 512 MB DDR3 (2 x MT41K128M16), the INT8 weights are 637 MB. The program loads one
block (20 MB) at a time, runs all tiles of the batch through it, then loads the next block. One pass over the SD
card (~690 MB, ~35 s) is shared by the 64 tiles of a batch (~0.5 s per tile).

## Memory map (512 MB)

| Address | Use |
|---|---|
| 0x0010_0000 - 0x00FF_FFFF | program, 1 MB stack |
| 0x0100_0000 - ... | buffers: global params 4 MB, one block 20 MB, one seg head 15 MB, scratch 16 MB, 64 tiles x 4 MB = 253 MB |
| total used | ~310 MB of 494 MB available |

## Expected speed (estimate - the board prints the real numbers)

| Step | Work per tile | Time per tile |
|---|---|---|
| PL: INT8 GEMMs | 164 G MAC | ~10 s (100 MHz, 256 MAC/clock, ~75% busy) |
| PS: attention, patch embedding | 5.8 G MAC FP32 | ~6-10 s |
| PS: 3 segmentation heads | 2.8 G MAC FP32 | ~3-5 s (set `CS_DO_SEG 0` to skip) |
| SD card | 690 MB per batch of 64 | ~0.5 s |
| **Total** | | **~20-25 s per tile, all 775 tiles in ~4.5-5.5 hours** |

This first version is built to be **exactly right**, not fast. Speed-ups that keep the accuracy are listed at the end.

---

## Step by step

### 0. What you need
* Vivado + Vitis HLS + Vitis (any version 2020.1 - 2024.x), with Zynq-7000 support
* The project folder with `int8_export/`, `fold3_breast.npz`, `virchow2/` (as for the GUI)
* A microSD card (8 GB or more) formatted **FAT32**, the MINI-USB cable (UART), the JTAG cable, 5 V supply

### 1. Make the SD-card files (on the PC, ~5 min)
Put this `fpga` folder inside the project folder (`New folder (2)\fpga`), then in Anaconda PowerShell:
```
cd "C:\Users\Mehran Danish\Desktop\New folder (2)"
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python fpga\tools\pack_for_fpga.py
```
It writes `fpga\sd_card\` (CSMODEL.BIN ~690 MB, FOLD3IN.BIN ~470 MB, GEMMQKV.BIN, GEMMFC2.BIN) and
`fpga\test_vectors\` (real block-0 GEMMs + PyTorch results of tiles 0-3). For a quick first board test use
`--limit 64` (one batch).

### 2. Optional: check the C code on the PC first
Needs gcc (MSYS2/MinGW or WSL): `cd fpga\host; make; .\cs_host ..\sd_card\CSMODEL.BIN ..\sd_card\FOLD3IN.BIN RES.BIN 0 4 4 1`
then `python fpga\tools\board_results.py fpga\host\RES.BIN`. It must say *same decision 4/4* with differences ~1e-5.
(Tested here on a small test model: max probability difference 1.3e-5; running every GEMM through the HLS kernel
source gave a byte-identical result file.)

### 3. Build the PL accelerator (Vitis HLS, ~10 min)
```
cd fpga\hls
vitis_hls -f run_hls.tcl                     (2024.1+:  vitis-run --mode hls --tcl run_hls.tcl)
```
C simulation runs first: it must print `gemm_qkv.bin ... PASS`, `gemm_fc2.bin ... PASS`, `ALL TESTS PASSED`
(real Virchow2 data, bit exact). Then synthesis and IP export to `cs_gemm_prj/sol1/impl/ip`.
Check the synthesis report: DSP ~130/220, BRAM ~70/140, timing met at 10 ns.

### 4. Build the hardware (Vivado, ~30-40 min)
Vivado -> Tcl console:
```
cd C:/Users/Mehran Danish/Desktop/New folder (2)/fpga/vivado
source build_vivado.tcl
```
Produces `cs_fpga/cs_fpga.xsa`, `utilization.txt`, `timing.txt`.
**DDR settings:** the script uses the AX7Z020B manual values (MT41K128M16, 32-bit, 533 MHz, auto training).
If you have ALINX's example project for this board, open its block design, double-click the ZYNQ block,
*Presets > Save configuration* to a .tcl, and put that path in `PS_PRESET` at the top of the script - that is
the safest way to get the exact DDR timing of your board.

### 5. Build the ARM program (Vitis, ~5 min)
```
cd fpga\vitis
xsct create_vitis_xsct.tcl                  (Vitis 2019.2 - 2023.1)
vitis -s create_vitis.py                    (Vitis Unified 2023.2+)
```
Manual alternative: new platform from `cs_fpga.xsa` (standalone, ps7_cortexa9_0, add library **xilffs**) ->
empty C application -> import the 6 files from `fpga\ps` -> C/C++ settings: `-O3`, misc flags
`-mfpu=neon -funsafe-math-optimizations -ftree-vectorize -ffp-contract=off`, linker library `m` ->
in `lscript.ld` set the stack to `0x100000` -> build.

### 6. Run on the board - images from the PC over the UART (default)
The model stays on the SD card; the test images and the results travel over the MINI-USB serial cable.
1. Copy CSMODEL.BIN, GEMMQKV.BIN and GEMMFC2.BIN from `fpga\sd_card\` to the root of the FAT32 card, insert it.
2. Boot switch to JTAG, connect JTAG + MINI-USB, power on. Find the COM port: Device Manager > Ports >
   "Silicon Labs CP210x USB to UART Bridge (COMx)".
3. Vitis: *Run As > Launch Hardware*. (Optional: watch the start-up in PuTTY at **921600** baud, then close PuTTY -
   only one program can use the COM port.)
4. On the PC (Anaconda PowerShell, project folder, `pip install pyserial` once):
   ```
   python fpga\tools\uart_client.py --port COM5 --npz fold3_breast.npz --count 8
   python fpga\tools\uart_client.py --port COM5 --images D:\my_tiles
   ```
   The client prepares each image (resize 224 + normalise, exactly as on the PC), sends it with a checksum
   (~6.5 s per image at 921600 baud), starts the batch, prints the board's progress, receives probability,
   decision and the 3 segmentation maps per image, and saves `fpga\uart_runs\run_<time>\`: predictions.csv,
   overlays\<image>.png (green cancer outline), RESULTS.BIN, and for fold-3 tiles the full metric table.
   Up to 64 images per batch (the board loads the model from the SD card once per batch, ~35 s).
   Image names containing "cancer" or "normal" are used as labels for a correct/wrong count.

SD-card mode instead (no PC needed while it runs): build with `-DCS_MODE=2`, copy FOLD3IN.BIN too; results go to
RESULTS.BIN on the card (step 7).

The log shows, in order:
```
PL self-test (random 264x256x128): PASS - PL ... GMAC/s
PL golden test 0:/GEMMQKV.BIN (M=264 N=3840 K=1280): PASS - bit exact
PL golden test 0:/GEMMFC2.BIN (M=264 N=1280 K=3456): PASS - bit exact
model: 32 blocks, dim 1280, 261 tokens | tiles 0..774, batch 64 | weights per block 19.9 MB
  batch 1: block  1/32 done ...
tile    0  p=0.9xxx  CANCER
[64/775] xx s/tile ... ETA ... min
```
(UART mode: `READY - waiting for images on the UART`; SD mode: results written to `RESULTS.BIN` after every batch.)

### 7. Results on the PC (SD-card mode; the UART client does this automatically)
```
python fpga\tools\board_results.py E:\RESULTS.BIN --pc_csv results\run_20261125_012550\all_predictions.csv
```
Prints the comparison with PyTorch and with your GUI INT8 run, and the full metric table (same definitions as
the GUI) into `board_metrics\`. Target: TP 455 / FN 23 / FP 18 / TN 279, AUC 0.9865, Dice (grid) ~0.858.

To boot without JTAG later: Vitis *Create Boot Image* (FSBL + bitstream + cs_app.elf) -> BOOT.BIN on the card,
boot switch to SD.

---

## Files
```
fpga/
  README.md
  tools/pack_for_fpga.py     export -> SD card files + test vectors     (PC)
  tools/board_results.py     RESULTS.BIN -> metrics / comparisons      (PC)
  tools/cs_layout.py         CSMODEL.BIN header layout (generates ps/cs_layout.h)
  tools/uart_client.py       PC side of UART mode
  ps/                        ARM code (also compiled on the PC by host/; host: --uart PORT emulates the UART on a TCP socket)
  host/                      PC build of the same program (software or HLS-source GEMM)
  hls/                       PL kernel, testbench, HLS script, ap_int headers (Apache-2.0) for PC builds
  vivado/build_vivado.tcl    block design + bitstream + .xsa
  vitis/                     scripts that create the bare-metal app
```

## File formats
* **CSMODEL.BIN**: 4096-byte header (uint32 words, see `tools/cs_layout.py`), global section (patch embedding,
  prefix tokens + position embedding, final norm, classifier), 32 equal block sections (LayerNorms, LayerScales,
  per layer: INT8 weights [N_pad][K_pad], FP32 scale = act_scale x weight_scale, FP32 bias, act_scale), one section
  per segmentation seed. N padded to 128, K to 64, rows (tokens) 261 -> 264, all zero padding.
* **FOLD3IN.BIN**: `CSINPUT1`, n, 3, 224, 224, then preprocessed float32 tiles (resize + normalise done on the PC,
  exactly as in the PC pipeline).
* **RESULTS.BIN**: `CSRESLT1`, n, seeds, grid; per tile: index, logit, probability, decision, seed maps 3 x 16 x 16.

## Next speed-ups (after the board reproduces the PC numbers)
1. PL: double-buffer the tile loads (dataflow) and run at 150 MHz -> GEMM time ~10 s -> ~5 s.
2. PL: run attention QK^T and AV in INT8 too -> ~6-10 s less ARM time (changes the numbers slightly: re-verify on PC first).
3. PL: segmentation-head convolutions on the same GEMM engine (INT8, re-verify).
4. Use the second ARM core for the FP32 parts.
