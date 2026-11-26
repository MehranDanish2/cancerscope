"""Pack the verified INT8 export (int8_export/) into the files the FPGA board reads from its SD card.

Run on the PC from the project folder (needs torch + timm, no GPU):
    python fpga/tools/pack_for_fpga.py                       # full fold 3
    python fpga/tools/pack_for_fpga.py --limit 20            # first 20 tiles only (quick test)

Writes fpga/sd_card/:
    CSMODEL.BIN   header + global params + 32 block sections + seg-head sections (~690 MB)
    FOLD3IN.BIN   preprocessed fold-3 tiles, float32 [3][224][224] each (~600 KB per tile)
and fpga/test_vectors/:
    gemm_qkv.bin, gemm_fc2.bin   real INT8 GEMM inputs/outputs of block 0 (HLS testbench, bit-exact)
    ref_torch.npz                PyTorch INT8 results of the first --ref tiles (to check the C code / board)
"""
import argparse, json, os, shutil, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cs_layout import FIELDS, IDX, HEADER_BYTES, MAGIC, VERSION   # noqa: E402

ALIGN, TN, TK, MALIGN = 64, 128, 64, 8   # TN/TK must match hls/cs_gemm.h


def up(n, a):
    return (n + a - 1) // a * a


class Section:
    def __init__(self):
        self.buf = bytearray()

    def add(self, arr):
        pad = (-len(self.buf)) % ALIGN
        self.buf += b"\0" * pad
        off = len(self.buf)
        self.buf += np.ascontiguousarray(arr).tobytes()
        return off

    def finish(self):
        self.buf += b"\0" * ((-len(self.buf)) % ALIGN)
        return bytes(self.buf)


def pad2(a, rows, cols):
    out = np.zeros((rows, cols), a.dtype)
    out[:a.shape[0], :a.shape[1]] = a
    return out


def pad1(a, n):
    out = np.zeros(n, a.dtype)
    out[:len(a)] = a
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.abspath(os.path.join(HERE, "..", "..")), help="CancerScope project folder")
    ap.add_argument("--export", default=None, help="int8_export folder (default: <project>/int8_export)")
    ap.add_argument("--data", default=None, help="fold3_breast.npz (default: <project>/fold3_breast.npz)")
    ap.add_argument("--out", default=os.path.abspath(os.path.join(HERE, "..")))
    ap.add_argument("--limit", type=int, default=None, help="only the first N tiles in FOLD3IN.BIN")
    ap.add_argument("--ref", type=int, default=4, help="tiles to run in PyTorch as reference")
    ap.add_argument("--skip_input", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.project)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("VIRCHOW2_DIR", os.path.join(a.project, "virchow2"))
    import torch
    import int8_finalize as F8
    exp = a.export or os.path.join(a.project, "int8_export")
    data = a.data or next((p for p in [os.path.join(a.project, "fold3_breast.npz"),
                                       os.path.join(a.project, "breast_prepared", "fold3_breast.npz")] if os.path.exists(p)), None)
    sd_dir, tv_dir = os.path.join(a.out, "sd_card"), os.path.join(a.out, "test_vectors")
    os.makedirs(sd_dir, exist_ok=True); os.makedirs(tv_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    print("loading the INT8 export (CPU) ...", flush=True)
    model, cfg, man = F8.load_export(exp, "cpu", arith="int")
    heads, C, hj = F8.load_export_heads(exp, "cpu")
    blocks = model.blocks
    b0 = blocks[0]
    dim = model.embed_dim; nh = b0.attn.num_heads; hd = dim // nh; nb = len(blocks)
    fc1_out = b0.mlp.fc1.wq.shape[0]; hid = b0.mlp.fc2.wq.shape[1]
    P = model.patch_embed.proj.kernel_size[0]; img = cfg["input_size"][-1]; grid = img // P
    prefix = model.num_prefix_tokens; T = prefix + grid * grid
    assert fc1_out == 2 * hid and not b0.mlp.gate_last, "expected SwiGLUPacked (act(x1)*x2)"
    assert isinstance(model.norm_pre, torch.nn.Identity) and isinstance(b0.attn.q_norm, torch.nn.Identity)
    eps = float(b0.norm1.eps); scale = float(b0.attn.scale)
    taps = [nb // 4 - 1, nb // 2 - 1, (3 * nb) // 4 - 1]
    mpad, kpd, kph = up(T, MALIGN), up(dim, TK), up(hid, TK)
    npq, npp, np1, np2 = up(3 * dim, TN), up(dim, TN), up(fc1_out, TN), up(dim, TN)
    f32 = lambda t: t.detach().float().cpu().numpy().astype(np.float32)
    print(f"model: {nb} blocks, dim {dim}, {nh} heads, MLP {fc1_out}->{hid}, {T} tokens, patch {P}, input {img}", flush=True)

    # ---------------- global section
    g = Section(); H = {}
    H["G_PATCH_W"] = g.add(f32(model.patch_embed.proj.weight).reshape(dim, -1))
    H["G_PATCH_B"] = g.add(f32(model.patch_embed.proj.bias))
    x0 = model._pos_embed(torch.zeros(1, grid, grid, dim))[0]          # prefix tokens + position embedding
    assert x0.shape == (T, dim)
    H["G_X0"] = g.add(f32(x0))
    H["G_NORM_W"] = g.add(f32(model.norm.weight)); H["G_NORM_B"] = g.add(f32(model.norm.bias))
    H["G_CLS_MEAN"] = g.add(C["scaler_mean"].astype(np.float64)); H["G_CLS_SCALE"] = g.add(C["scaler_scale"].astype(np.float64))
    H["G_CLS_COEF"] = g.add(C["coef"].astype(np.float64)); H["G_CLS_ICPT"] = g.add(np.array([C["intercept"]], np.float64))
    glob = g.finish()

    # ---------------- block sections (identical layout for every block)
    def lin(sec, m, np_, kp, key):
        H[f"B_{key}_W"] = sec.add(pad2(m.wq.cpu().numpy().astype(np.int8), np_, kp))
        H[f"B_{key}_S"] = sec.add(pad1(f32(m.sx_t * m.sw), np_))           # same fp32 product as IntLinear
        H[f"B_{key}_B"] = sec.add(pad1(f32(m.b), np_))
        H[f"B_{key}_SX"] = sec.add(np.array([float(m.sx_t)] * 16, np.float32))

    blk_bytes = []
    for k, b in enumerate(blocks):
        s = Section()
        H["B_LN1_W"] = s.add(f32(b.norm1.weight)); H["B_LN1_B"] = s.add(f32(b.norm1.bias))
        lin(s, b.attn.qkv, npq, kpd, "QKV"); lin(s, b.attn.proj, npp, kpd, "PROJ")
        H["B_LS1"] = s.add(f32(b.ls1.gamma))
        H["B_LN2_W"] = s.add(f32(b.norm2.weight)); H["B_LN2_B"] = s.add(f32(b.norm2.bias))
        lin(s, b.mlp.fc1, np1, kpd, "FC1"); lin(s, b.mlp.fc2, np2, kph, "FC2")
        H["B_LS2"] = s.add(f32(b.ls2.gamma))
        blk_bytes.append(s.finish())
    assert len({len(x) for x in blk_bytes}) == 1

    # ---------------- segmentation heads, one section per seed
    used = list(hj["taps_used"]); seed_bytes = []
    for h in heads:
        s = Section(); sd = {k: f32(v) for k, v in h.state_dict().items()}
        for u in range(4):
            if u < len(used):
                H[f"S_PW{u}"] = s.add(sd[f"proj.{u}.0.weight"].reshape(-1, dim)); H[f"S_PB{u}"] = s.add(sd[f"proj.{u}.0.bias"])
            else:
                H[f"S_PW{u}"] = H[f"S_PB{u}"] = 0
        H["S_FW"] = s.add(np.ascontiguousarray(sd["fuse.0.weight"].transpose(2, 3, 0, 1)))   # [ky][kx][out][in]
        H["S_FB"] = s.add(sd["fuse.0.bias"]); H["S_OW"] = s.add(sd["fuse.2.weight"].reshape(-1)); H["S_OB"] = s.add(sd["fuse.2.bias"])
        seed_bytes.append(s.finish())
    seg_hid = heads[0].state_dict()["fuse.0.bias"].shape[0]

    # ---------------- header + file
    glob_off = HEADER_BYTES; blk_off = glob_off + len(glob); blk_stride = len(blk_bytes[0])
    seed_off = blk_off + nb * blk_stride; seed_stride = len(seed_bytes[0]); fsize = seed_off + len(heads) * seed_stride
    fb = lambda v: struct.unpack("<I", struct.pack("<f", float(v)))[0]
    H.update({"MAGIC0": MAGIC[0], "MAGIC1": MAGIC[1], "VERSION": VERSION, "DIM": dim, "HEADS": nh, "HEAD_DIM": hd, "BLOCKS": nb,
              "FC1_OUT": fc1_out, "HIDDEN": hid, "TOKENS": T, "PREFIX": prefix, "GRID": grid, "PATCH": P, "IMG": img, "MPAD": mpad,
              "KP_DIM": kpd, "KP_HID": kph, "NP_QKV": npq, "NP_PROJ": npp, "NP_FC1": np1, "NP_FC2": np2, "NTAPS": 3,
              "TAP0": taps[0], "TAP1": taps[1], "TAP2": taps[2], "SEG_HID": seg_hid, "SEG_NUSED": len(used), "NSEEDS": len(heads),
              "F_LN_EPS": fb(eps), "F_ATTN_SCALE": fb(scale), "F_TEMP": fb(C["temperature"]), "F_CLS_THR": fb(C["threshold"]),
              "F_SEG_THR": fb(hj["seg_threshold_ensemble"]), "GLOB_OFF": glob_off, "GLOB_SIZE": len(glob), "BLK_OFF": blk_off,
              "BLK_STRIDE": blk_stride, "SEED_OFF": seed_off, "SEED_STRIDE": seed_stride, "FILE_SIZE": fsize, "CHECK": 0xC0FFEE01})
    for u in range(4):
        H[f"SEG_USED{u}"] = used[u] if u < len(used) else 0
    words = np.zeros(HEADER_BYTES // 4, np.uint32)
    for n in FIELDS:
        assert n in H, f"header field {n} not set"
        assert 0 <= int(H[n]) < 2 ** 32, n
        words[IDX[n]] = int(H[n])
    mp = os.path.join(sd_dir, "CSMODEL.BIN")
    with open(mp, "wb") as fh:
        fh.write(words.tobytes()); fh.write(glob)
        for x in blk_bytes:
            fh.write(x)
        for x in seed_bytes:
            fh.write(x)
    assert os.path.getsize(mp) == fsize
    print(f"wrote {mp}: {fsize / 1e6:.1f} MB (block section {blk_stride / 1e6:.2f} MB x {nb}, seg head {seed_stride / 1e6:.2f} MB x {len(heads)})")
    json.dump({"cls_threshold": float(C["threshold"]), "temperature": float(C["temperature"]),
               "seg_threshold": float(hj["seg_threshold_ensemble"]), "tokens": T, "mpad": mpad, "dim": dim, "blocks": nb,
               "padded": {"qkv": [npq, kpd], "proj": [npp, kpd], "fc1": [np1, kpd], "fc2": [np2, kph]}},
              open(os.path.join(sd_dir, "csmodel_info.json"), "w"), indent=1)

    # ---------------- inputs + PyTorch reference
    if data is None:
        raise SystemExit("fold3_breast.npz not found - pass --data")
    d = np.load(data); imgs = d["images"]; n = len(imgs) if a.limit is None else min(a.limit, len(imgs))
    fwd, pre = F8.make_forward(model, cfg, "cpu")
    if not a.skip_input:
        ip = os.path.join(sd_dir, "FOLD3IN.BIN")
        with open(ip, "wb") as fh:
            fh.write(b"CSINPUT1" + struct.pack("<4I", n, 3, img, img) + b"\0" * 40)
            for s in range(0, n, 16):
                fh.write(pre(imgs[s:min(n, s + 16)]).cpu().numpy().astype(np.float32).tobytes())
                print(f"  inputs {min(n, s + 16)}/{n}", end="\r", flush=True)
        print(f"\nwrote {ip}: {n} tiles, {os.path.getsize(ip) / 1e6:.0f} MB")

    nr = min(a.ref, n)
    taps_idx, cap = F8.attach_taps(model)
    lins = {"qkv": b0.attn.qkv, "fc2": b0.mlp.fc2}
    for m in lins.values():
        m.record = []
    o = fwd(imgs[:nr])
    feat = torch.cat([o[:, 0].float(), o[:, 5:].float().mean(1)], 1).numpy().astype(np.float16).astype(np.float32)
    z, p = F8.classify_np(feat, C)
    tk = torch.stack([cap[t][:, 5:].float() for t in taps_idx] + [o[:, 5:].float()], 1).half().float()[:, used]
    maps = np.stack([torch.sigmoid(h(tk)).numpy() for h in heads], 1)                 # [n, seeds, 16, 16]
    np.savez(os.path.join(tv_dir, "ref_torch.npz"), index=np.arange(nr), logit=z, prob=p, seg=maps, feat=feat,
             label=d["y_cls"][:nr])
    print(f"wrote {tv_dir}/ref_torch.npz: PyTorch INT8 results of tiles 0..{nr - 1}: p = {np.round(p, 4).tolist()}")

    for key, m, kp, np_ in (("qkv", lins["qkv"], kpd, npq), ("fc2", lins["fc2"], kph, np2)):
        xq = m.record[0][0][0].numpy().astype(np.int8); m.record = None              # tile 0, [T, K]
        A = pad2(xq, mpad, kp); W = pad2(m.wq.numpy().astype(np.int8), np_, kp)
        Cx = (A.astype(np.int64) @ W.astype(np.int64).T)
        assert np.abs(Cx).max() < 2 ** 31
        with open(os.path.join(tv_dir, f"gemm_{key}.bin"), "wb") as fh:
            fh.write(b"CSGEMM01" + struct.pack("<3I", mpad, np_, kp) + b"\0" * 4)
            fh.write(A.tobytes()); fh.write(W.tobytes()); fh.write(Cx.astype(np.int32).tobytes())
        shutil.copy2(os.path.join(tv_dir, f"gemm_{key}.bin"), os.path.join(sd_dir, f"GEMM{key.upper()}.BIN"))
        print(f"wrote {tv_dir}/gemm_{key}.bin  (M={mpad} N={np_} K={kp}) + copy sd_card/GEMM{key.upper()}.BIN")
    print(f"\nCopy everything in {sd_dir} (CSMODEL.BIN, FOLD3IN.BIN, GEMMQKV.BIN, GEMMFC2.BIN) to the root of a FAT32 microSD card.")


if __name__ == "__main__":
    main()
