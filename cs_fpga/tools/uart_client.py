"""CancerScope PC <-> FPGA over the UART: send test images to the board, get the results back.

The model stays on the board's SD card (CSMODEL.BIN). This program
  1. prepares each image exactly like the PC pipeline (resize to 224 bicubic + normalise),
  2. sends it to the board over the serial port (with a checksum; bad packets are re-sent),
  3. tells the board to run the batch, prints the board's progress, and receives the results,
  4. saves predictions.csv, an overlay picture per image, RESULTS.BIN, and (for fold-3 tiles) the full metrics.

Examples (Anaconda PowerShell, project folder):
    python fpga\\tools\\uart_client.py --port COM5 --npz fold3_breast.npz --count 8
    python fpga\\tools\\uart_client.py --port COM5 --images D:\\my_tiles
    python fpga\\tools\\uart_client.py --port COM5 --images tile1.png tile2.png
Find the COM port in Windows Device Manager > Ports (COM & LPT) > "Silicon Labs CP210x ... (COMx)".
Needs:  pip install pyserial
"""
import argparse, csv, json, os, struct, subprocess, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SYNC = b"\xa5\x5a"
EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


class Board:
    def __init__(self, port, baud):
        import serial
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0.2, write_timeout=None)
        self.buf = bytearray(); self.text = ""; self.packets = []

    def close(self):
        self.ser.close()

    def send(self, typ, payload=b""):
        self.ser.write(SYNC + struct.pack("<BI", ord(typ), len(payload)) + payload + struct.pack("<I", zlib.crc32(payload)))
        self.ser.flush()

    def _pump(self):
        data = self.ser.read(self.ser.in_waiting or 1)
        if data:
            self.buf += data
        while True:
            k = self.buf.find(SYNC)
            text = self.buf if k < 0 else self.buf[:k]
            if k < 0 and self.buf.endswith(b"\xa5"):
                text = self.buf[:-1]
            if text:
                self._text(bytes(text)); del self.buf[:len(text)]
            if k < 0 or len(self.buf) < 7:
                return
            typ, n = struct.unpack("<BI", self.buf[2:7])
            if n > 64 * 1024 * 1024:                       # garbage that looked like a header
                del self.buf[:2]; continue
            if len(self.buf) < 7 + n + 4:
                return
            payload = bytes(self.buf[7:7 + n]); crc = struct.unpack("<I", self.buf[7 + n:11 + n])[0]
            del self.buf[:11 + n]
            if crc == zlib.crc32(payload):
                self.packets.append((chr(typ), payload))
            else:
                print("  (damaged packet from the board ignored)")

    def _text(self, b):
        self.text += b.decode("ascii", "replace").replace("\r", "")
        while "\n" in self.text:
            line, self.text = self.text.split("\n", 1)
            if line.strip():
                print("  board> " + line, flush=True)

    def wait(self, types, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            for i, (t, p) in enumerate(self.packets):
                if t in types or t == "E":
                    del self.packets[i]
                    if t == "E" and "E" not in types:
                        raise RuntimeError("board error: " + p.decode("ascii", "replace"))
                    return t, p
            self._pump()
        return None, None


def load_inputs(a):
    """-> list of (name, uint8 RGB image, label or None, true mask or None, npz index or None)"""
    out = []
    if a.npz:
        d = np.load(a.npz); n = len(d["images"]); s = a.start; e = n if a.count is None else min(n, s + a.count)
        for i in range(s, e):
            out.append((f"{i:04d}", d["images"][i], int(d["y_cls"][i]) if "y_cls" in d.files else None,
                        (d["neo"][i] > 0) if "neo" in d.files else None, i))
    for p in a.images or []:
        files = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXT)) if os.path.isdir(p) else [p]
        for f in files:
            from PIL import Image
            name = os.path.splitext(os.path.basename(f))[0]; low = name.lower()
            lab = 1 if "cancer" in low else (0 if "normal" in low else None)
            out.append((name, np.array(Image.open(f).convert("RGB")), lab, None, None))
    return out


def preprocess(img, cfg):
    import torch, torch.nn.functional as F
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1); std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    x = torch.from_numpy(np.ascontiguousarray(img[None])).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(cfg["size"], cfg["size"]), mode="bicubic", antialias=True, align_corners=False)
    return ((x - mean) / std)[0].numpy().astype(np.float32)


def overlay(img, prob_map, thr, path, title):
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    H, W = img.shape[:2]
    m = ndi.zoom(prob_map, (H / prob_map.shape[0], W / prob_map.shape[1]), order=1, mode="nearest") >= thr
    edge = m & ~ndi.binary_erosion(m, iterations=2)
    o = img.astype(np.float32).copy()
    o[m] = 0.75 * o[m] + 0.25 * np.array([0, 255, 0])
    o[edge] = [0, 255, 0]
    pic = Image.new("RGB", (2 * W + 10, H + 28), "white")
    pic.paste(Image.fromarray(img.astype(np.uint8)), (0, 28)); pic.paste(Image.fromarray(o.astype(np.uint8)), (W + 10, 28))
    ImageDraw.Draw(pic).text((4, 8), title, fill=(0, 0, 0))
    pic.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="COM5 (Windows), /dev/ttyUSB0 (Linux) or socket://localhost:5555 (PC test)")
    ap.add_argument("--baud", type=int, default=921600, help="must match CS_UART_BAUD in main_zynq.c")
    ap.add_argument("--npz", help="fold3_breast.npz (labels and masks give full metrics)")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--images", nargs="*", help="image files and/or folders (PNG, JPG, TIF)")
    ap.add_argument("--project", default=os.path.abspath(os.path.join(HERE, "..", "..")))
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=0, help="images per batch (default: the board's maximum)")
    a = ap.parse_args()
    if not a.npz and not a.images:
        ap.error("give --npz and/or --images")

    cfg = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "size": 224}
    cp = os.path.join(a.project, "int8_export", "virchow2_config.json")
    if os.path.exists(cp):
        pc = json.load(open(cp)).get("pretrained_cfg", {})
        cfg.update({k: pc[k] for k in ("mean", "std") if k in pc}); cfg["size"] = pc.get("input_size", [3, 224, 224])[-1]
    items = load_inputs(a)
    if not items:
        sys.exit("no images found")
    out = a.out or os.path.join(HERE, "..", "uart_runs", time.strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(out, "overlays"), exist_ok=True)
    print(f"{len(items)} image(s) -> {a.port} at {a.baud} baud; results in {out}")

    b = Board(a.port, a.baud)
    info = None
    for _ in range(10):
        b.send("H"); t, p = b.wait("I", 3)
        if t == "I":
            info = p; break
    if info is None:
        sys.exit("no answer from the board: check the COM port, the baud rate, and that the board shows READY")
    _, ver, img_sz, nseeds, grid, maxb, rec_n, cut, seg_thr, temp, _ = struct.unpack("<8sIIIIIIfffI", info)
    print(f"board ready: input {img_sz}x{img_sz}, cutoff {cut:.4f}, {nseeds} seg heads, up to {maxb} images per batch")
    if img_sz != cfg["size"]:
        sys.exit(f"the board expects {img_sz}x{img_sz} inputs but the config says {cfg['size']}")
    B = min(a.batch or maxb, maxb)
    bytes_per_img = 3 * img_sz * img_sz * 4 + 15
    send_s = bytes_per_img * 10 / a.baud

    results = {}; t_all = time.time()
    for b0 in range(0, len(items), B):
        part = items[b0:b0 + B]; n = len(part)
        print(f"\nbatch {b0 // B + 1}: sending {n} image(s), ~{send_s:.1f} s each")
        b.send("B", struct.pack("<I", n)); t, p = b.wait("A", 10)
        if t != "A":
            sys.exit("board did not accept the batch")
        for k, (name, img, lab, mask, idx) in enumerate(part):
            x = preprocess(img, cfg).tobytes(); tag = b0 + k
            for attempt in range(6):
                b.send("M", struct.pack("<I", tag) + x)
                t, p = b.wait("A", send_s + 15)
                if t == "A":
                    i, st = struct.unpack("<II", p)
                    if st == 0 and i == tag:
                        break
                    print(f"  image {name}: board said {['ok', 'bad checksum', 'timeout', 'bad size', 'batch full'][min(st, 4)]} - resending")
                else:
                    print(f"  image {name}: no answer - resending")
            else:
                sys.exit("could not send the image after 6 tries")
            print(f"  sent {k + 1}/{n}: {name}", flush=True)
        b.send("R")
        print("  running on the FPGA (progress from the board below) ...")
        got = 0
        while got < n:
            t, p = b.wait("OD", 3600)
            if t is None:
                sys.exit("timeout waiting for results")
            if t == "O":
                tag, logit, prob, pred = struct.unpack("<IffI", p[:16])
                maps = np.frombuffer(p[16:], np.float32).reshape(nseeds, grid, grid) if nseeds else None
                results[tag] = (logit, prob, pred, maps, p); got += 1
        t, p = b.wait("D", 60)
        if t == "D":
            nn, sec = struct.unpack("<If", p)
            print(f"  batch done on the board: {nn} image(s) in {sec:.0f} s ({sec / nn:.1f} s per image)")
    b.close()

    # ---------------- save
    rows = []
    with open(os.path.join(out, "RESULTS.BIN"), "wb") as f:
        f.write(b"CSRESLT1" + struct.pack("<4I", len(items), nseeds, grid, 1) + b"\0" * 40)
        for tag, (name, img, lab, mask, idx) in enumerate(items):
            logit, prob, pred, maps, raw = results[tag]
            f.write(struct.pack("<I", idx if idx is not None else tag) + raw[4:])
            area = None
            if maps is not None:
                m = maps.mean(0); area = float((m >= seg_thr).mean() * 100)
                verdict = "CANCER" if pred else "normal"
                truth = "" if lab is None else ("  truth: " + ("CANCER" if lab else "normal") + ("  CORRECT" if lab == pred else "  WRONG"))
                overlay(img, m, seg_thr, os.path.join(out, "overlays", f"{name}.png"),
                        f"{name}  FPGA: {verdict}  p={prob:.3f} (cutoff {cut:.3f})  cancer area {area:.1f}%{truth}")
            rows.append({"image": name, "npz_index": "" if idx is None else idx, "truth": "" if lab is None else ("cancer" if lab else "normal"),
                         "fpga_prob": f"{prob:.6f}", "fpga_result": "cancer" if pred else "normal",
                         "correct": "" if lab is None else int(lab == pred), "cancer_area_pct": "" if area is None else f"{area:.2f}"})
    with open(os.path.join(out, "predictions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    labelled = [r for r in rows if r["correct"] != ""]
    print(f"\n{len(rows)} image(s) in {time.time() - t_all:.0f} s total. Saved predictions.csv, overlays\\, RESULTS.BIN in {out}")
    if labelled:
        print(f"correct: {sum(int(r['correct']) for r in labelled)}/{len(labelled)}")
    if a.npz and not a.images:
        subprocess.call([sys.executable, os.path.join(HERE, "board_results.py"), os.path.join(out, "RESULTS.BIN"),
                         "--project", a.project, "--data", a.npz, "--out", os.path.join(out, "metrics"),
                         "--cutoff", repr(cut), "--seg_thr", repr(seg_thr), "--ref", ""])


if __name__ == "__main__":
    main()
