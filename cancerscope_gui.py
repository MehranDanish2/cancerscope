#!/usr/bin/env python3
"""CancerScope desktop app - test as many images as you like with the FP32 and INT8 models, fully offline.

Run:  python cancerscope_gui.py
Put this file in your project folder, next to: predict_eval.py, int8_finalize.py, cancerscope_colab.py,
int8_export/ (INT8 model), virchow2/ + feats/ (FP32 model).

What it does
  1. Add images (any number, any folders) - or the fold-3 test set (.npz) for the full evaluation
  2. Tick FP32 and/or INT8 (FP16 too if you have an NVIDIA GPU) and press Run
  3. See the results: metrics table, graphs, every image with its cancer mask/boundary
Every run is saved in its own dated folder (results/run_YYYYMMDD_HHMMSS) with all images, masks, CSV tables and graphs.
Labels for metrics: file names containing "cancer" or "normal", a CSV (file,label), or the .npz test set.
Research prototype only - not for diagnosis.
"""
import csv, glob, io, os, platform, queue, re, subprocess, sys, threading, time, traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

HERE = os.path.dirname(os.path.abspath(__file__))
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
LABEL = {"fp32": "FP32", "fp16": "FP16", "int8": "INT8 W8A8"}
SIZE_MB = {"fp32": 2525, "fp16": 1262, "int8": 638}
NEEDS = {"fp32": ["virchow2/config.json", "virchow2/model.safetensors", "feats/cls_e2_s0.pkl", "feats/seg_e2_s0.pt", "feats/val_e2_s0.json"],
         "int8": ["int8_export/virchow2_int8.safetensors", "int8_export/manifest.json", "int8_export/heads/classifier.npz"],
         "code": ["predict_eval.py", "int8_finalize.py", "cancerscope_colab.py"]}
NEEDS["fp16"] = NEEDS["fp32"]


class QueueWriter(io.TextIOBase):
    """sends everything the model code prints to the GUI"""

    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(("log", s))
        return len(s)

    def flush(self):
        pass


class ImageView(ttk.Frame):
    """shows one image, scaled to fit the available space"""

    def __init__(self, master, empty="(nothing to show)"):
        super().__init__(master)
        self.lbl = ttk.Label(self, anchor="center", text=empty); self.lbl.pack(fill="both", expand=True)
        self.empty, self.src, self.tkimg, self._job = empty, None, None, None
        self.bind("<Configure>", lambda e: self._schedule())

    def show(self, path):
        self.src = Image.open(path).convert("RGB") if path and os.path.exists(path) else None
        self._schedule()

    def _schedule(self):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(60, self._render)

    def _render(self):
        self._job = None
        if self.src is None:
            self.lbl.configure(image="", text=self.empty); return
        w, h = max(self.winfo_width() - 6, 50), max(self.winfo_height() - 6, 50)
        s = min(w / self.src.width, h / self.src.height)
        im = self.src.resize((max(1, int(self.src.width * s)), max(1, int(self.src.height * s))), Image.LANCZOS)
        self.tkimg = ImageTk.PhotoImage(im); self.lbl.configure(image=self.tkimg, text="")


def fmt(v, pct):
    return "-" if v is None else (f"{100 * v:.2f}%" if pct else f"{v:.4f}")


def open_path(p):
    try:
        if platform.system() == "Windows":
            os.startfile(p)  # noqa
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", p])
        else:
            subprocess.Popen(["xdg-open", p])
    except Exception as e:
        messagebox.showinfo("Open", f"{p}\n\n({e})")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CancerScope - FP32 vs INT8 image test")
        self.geometry("1440x880"); self.minsize(1100, 680)
        self.q, self.inputs, self.running, self.res = queue.Queue(), [], False, None
        self.project = tk.StringVar(value=HERE)
        self.labels_csv, self.masks_dir = tk.StringVar(), tk.StringVar()
        self.out_base = tk.StringVar(value=os.path.join(HERE, "results"))
        self.use = {"fp32": tk.BooleanVar(value=True), "int8": tk.BooleanVar(value=True), "fp16": tk.BooleanVar(value=False)}
        self.bs = tk.IntVar(value=4)
        self.device_choice = tk.StringVar(value="Auto (GPU if usable)")
        self.status = tk.StringVar(value="Add test images, choose the models, press Run.")
        self.device = tk.StringVar(value="Checking for a GPU…")
        self.view_prec = tk.StringVar(value="int8")
        self.filter = tk.StringVar(value="All images")
        self._style(); self._build()
        self.after(100, self._poll); self.after(200, self._detect_device); self._check_models()

    # ------------------------------------------------------------------------------------------ layout
    def _style(self):
        st = ttk.Style(self)
        if "clam" in st.theme_names():
            st.theme_use("clam")
        st.configure("Run.TButton", font=("TkDefaultFont", 12, "bold"), padding=8)
        st.configure("Treeview", rowheight=24)
        st.configure("Head.TLabel", font=("TkDefaultFont", 11, "bold"))
        st.configure("Horizontal.TProgressbar", background="#2a78d6", troughcolor="#e3e2de", bordercolor="#c3c2b7",
                     lightcolor="#2a78d6", darkcolor="#2a78d6", thickness=14)

    def _build(self):
        pw = ttk.PanedWindow(self, orient="horizontal"); pw.pack(fill="both", expand=True, padx=6, pady=6)
        left = ttk.Frame(pw, width=390); right = ttk.Frame(pw)
        pw.add(left, weight=0); pw.add(right, weight=1)

        bottom = ttk.Frame(left); bottom.pack(side="bottom", fill="x")      # always visible
        # 1. images
        f1 = ttk.LabelFrame(left, text=" 1. Test images "); f1.pack(fill="both", expand=True, pady=(0, 6))
        b = ttk.Frame(f1); b.pack(fill="x", padx=6, pady=4)
        ttk.Button(b, text="Add images…", command=self.add_images).pack(side="left")
        ttk.Button(b, text="Add folder…", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(b, text="Test set (.npz)…", command=self.add_npz).pack(side="left")
        lf = ttk.Frame(f1); lf.pack(fill="both", expand=True, padx=6)
        self.listbox = tk.Listbox(lf, selectmode="extended", height=6, activestyle="none")
        sb = ttk.Scrollbar(lf, command=self.listbox.yview); self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        b2 = ttk.Frame(f1); b2.pack(fill="x", padx=6, pady=4)
        self.count = ttk.Label(b2, text="0 images"); self.count.pack(side="left")
        ttk.Button(b2, text="Clear", command=self.clear).pack(side="right")
        ttk.Button(b2, text="Remove selected", command=self.remove_sel).pack(side="right", padx=4)

        # 2. ground truth
        f2 = ttk.LabelFrame(left, text=" 2. Ground truth (optional, for accuracy metrics) "); f2.pack(fill="x", pady=(0, 6))
        ttk.Label(f2, text="Labels are also read from file names containing\n\"cancer\" or \"normal\" (e.g. cancer_3.png).",
                  foreground="#52514e").pack(anchor="w", padx=6, pady=(2, 4))
        for txt, var, cmd in (("Labels CSV", self.labels_csv, self.pick_csv), ("True masks", self.masks_dir, self.pick_masks)):
            r = ttk.Frame(f2); r.pack(fill="x", padx=6, pady=2)
            ttk.Label(r, text=txt, width=10).pack(side="left")
            ttk.Entry(r, textvariable=var).pack(side="left", fill="x", expand=True)
            ttk.Button(r, text="…", width=3, command=cmd).pack(side="left", padx=2)
            ttk.Button(r, text="✕", width=3, command=lambda v=var: v.set("")).pack(side="left")

        # 3. models
        f3 = ttk.LabelFrame(left, text=" 3. Models "); f3.pack(fill="x", pady=(0, 6))
        self.cb = {}
        for p, txt in (("fp32", "FP32 - original model (~2.5 GB)"), ("int8", "INT8 W8A8 - FPGA model (~640 MB)"),
                       ("fp16", "FP16 - half precision (needs NVIDIA GPU)")):
            self.cb[p] = ttk.Checkbutton(f3, text=txt, variable=self.use[p]); self.cb[p].pack(anchor="w", padx=6)
        r = ttk.Frame(f3); r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="Project", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.project).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="…", width=3, command=self.pick_project).pack(side="left", padx=2)
        self.model_status = ttk.Label(f3, text="", foreground="#52514e", justify="left"); self.model_status.pack(anchor="w", padx=6)
        r = ttk.Frame(f3); r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="Device", width=10).pack(side="left")
        self.dev_cb = ttk.Combobox(r, textvariable=self.device_choice, state="readonly", width=20,
                                   values=["Auto (GPU if usable)", "GPU", "CPU"])
        self.dev_cb.pack(side="left")
        ttk.Label(r, text="  Batch").pack(side="left")
        ttk.Spinbox(r, from_=1, to=64, textvariable=self.bs, width=4).pack(side="left", padx=(4, 0))
        ttk.Label(f3, textvariable=self.device, foreground="#52514e", wraplength=360, justify="left").pack(anchor="w", padx=6, pady=(2, 4))

        # 4. output + run
        f4 = ttk.LabelFrame(left, text=" 4. Results folder "); f4.pack(fill="x", pady=(0, 6))
        r = ttk.Frame(f4); r.pack(fill="x", padx=6, pady=4)
        ttk.Entry(r, textvariable=self.out_base).pack(side="left", fill="x", expand=True)
        ttk.Button(r, text="…", width=3, command=self.pick_out).pack(side="left", padx=2)
        self.run_btn = ttk.Button(bottom, text="▶  Run", style="Run.TButton", command=self.run); self.run_btn.pack(fill="x")
        self.pb = ttk.Progressbar(bottom, maximum=100); self.pb.pack(fill="x", pady=4)
        ttk.Label(bottom, textvariable=self.status, wraplength=370, justify="left").pack(anchor="w")

        # right: tabs
        self.nb = ttk.Notebook(right); self.nb.pack(fill="both", expand=True)
        self.tab_sum, self.tab_gr, self.tab_img, self.tab_log = (ttk.Frame(self.nb) for _ in range(4))
        for t, n in ((self.tab_sum, "  Summary  "), (self.tab_gr, "  Graphs  "), (self.tab_img, "  Images  "), (self.tab_log, "  Log  ")):
            self.nb.add(t, text=n)
        # summary
        top = ttk.Frame(self.tab_sum); top.pack(fill="x", padx=8, pady=6)
        self.sum_title = ttk.Label(top, text="No results yet.", style="Head.TLabel"); self.sum_title.pack(side="left")
        ttk.Button(top, text="Open results folder", command=lambda: self.res and open_path(self.res["out"])).pack(side="right")
        self.sum_tree = ttk.Treeview(self.tab_sum, show="headings"); self.sum_tree.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        # graphs
        top = ttk.Frame(self.tab_gr); top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="Graph:").pack(side="left")
        self.graph_sel = ttk.Combobox(top, state="readonly", width=60); self.graph_sel.pack(side="left", padx=6)
        self.graph_sel.bind("<<ComboboxSelected>>", lambda e: self._show_graph())
        ttk.Button(top, text="Open image file", command=lambda: self._graph_path() and open_path(self._graph_path())).pack(side="right")
        self.graph_view = ImageView(self.tab_gr, "Graphs appear here after a run."); self.graph_view.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        # images
        ip = ttk.PanedWindow(self.tab_img, orient="horizontal"); ip.pack(fill="both", expand=True, padx=8, pady=8)
        il = ttk.Frame(ip, width=600); ir = ttk.Frame(ip); ip.add(il, weight=0); ip.add(ir, weight=1)
        fr = ttk.Frame(il); fr.pack(fill="x", pady=(0, 4))
        ttk.Label(fr, text="Show:").pack(side="left")
        self.filter_cb = ttk.Combobox(fr, state="readonly", textvariable=self.filter, width=28,
                                      values=["All images", "Predicted cancer (any model)", "Wrong (any model)", "Models disagree"])
        self.filter_cb.pack(side="left", padx=4); self.filter_cb.bind("<<ComboboxSelected>>", lambda e: self._fill_images())
        tf = ttk.Frame(il); tf.pack(fill="both", expand=True)
        self.img_tree = ttk.Treeview(tf, show="headings", selectmode="browse")
        sb = ttk.Scrollbar(tf, command=self.img_tree.yview); self.img_tree.configure(yscrollcommand=sb.set)
        self.img_tree.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.img_tree.bind("<<TreeviewSelect>>", lambda e: self._show_overlay())
        self.prec_bar = ttk.Frame(ir); self.prec_bar.pack(fill="x")
        self.img_view = ImageView(ir, "Select an image on the left."); self.img_view.pack(fill="both", expand=True)
        # log
        self.log = tk.Text(self.tab_log, wrap="none", font=("Courier", 10))
        sb = ttk.Scrollbar(self.tab_log, command=self.log.yview); self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")

    # ------------------------------------------------------------------------------------------ inputs
    def _refresh_list(self):
        self.listbox.delete(0, "end")
        for p in self.inputs:
            self.listbox.insert("end", os.path.basename(p) if not p.endswith(".npz") else f"[test set] {os.path.basename(p)}")
        n = sum(1 for p in self.inputs if not p.endswith(".npz"))
        self.count.configure(text="Test set (.npz)" if any(p.endswith(".npz") for p in self.inputs) else f"{n} images")

    def _add(self, paths):
        if any(p.endswith(".npz") for p in self.inputs):
            self.inputs = []
        for p in paths:
            if p not in self.inputs:
                self.inputs.append(p)
        self._refresh_list()

    def add_images(self):
        fs = filedialog.askopenfilenames(title="Choose test images", filetypes=[("Images", " ".join("*" + e for e in EXTS)), ("All", "*.*")])
        self._add(list(fs))

    def add_folder(self):
        d = filedialog.askdirectory(title="Choose a folder of test images")
        if d:
            fs = sorted(f for f in glob.glob(os.path.join(d, "**", "*"), recursive=True) if f.lower().endswith(EXTS)
                        and not re.search(r"_(mask|overlay|pred|true)\.", os.path.basename(f)))
            if not fs:
                messagebox.showwarning("No images", "No .png/.jpg/.tif images found in that folder."); return
            self._add(fs)

    def add_npz(self):
        f = filedialog.askopenfilename(title="Choose fold3_breast.npz", filetypes=[("NumPy test set", "*.npz")])
        if f:
            self.inputs = [f]; self._refresh_list()

    def remove_sel(self):
        for i in reversed(self.listbox.curselection()):
            del self.inputs[i]
        self._refresh_list()

    def clear(self):
        self.inputs = []; self._refresh_list()

    def pick_csv(self):
        f = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")]); f and self.labels_csv.set(f)

    def pick_masks(self):
        d = filedialog.askdirectory(); d and self.masks_dir.set(d)

    def pick_out(self):
        d = filedialog.askdirectory(); d and self.out_base.set(d)

    def pick_project(self):
        d = filedialog.askdirectory()
        if d:
            self.project.set(d); self._check_models()

    def _check_models(self):
        pr = self.project.get(); lines = []
        for key, name in (("fp32", "FP32 model"), ("int8", "INT8 model"), ("code", "Scripts")):
            miss = [f for f in NEEDS[key] if not os.path.exists(os.path.join(pr, f))]
            lines.append(f"{'✓' if not miss else '✗'} {name}" + ("" if not miss else f" - missing: {', '.join(miss)}"))
        self.model_status.configure(text="\n".join(lines))

    def _detect_device(self):
        def work():
            try:
                import torch
                if not torch.cuda.is_available():
                    if torch.version.cuda is None:
                        txt = (f"CPU only: PyTorch {torch.__version__} is the CPU build. To use an NVIDIA GPU such as a "
                               "Quadro M1200, install torch==2.14.* from download.pytorch.org/whl/cu126")
                    else:
                        txt = "CPU only: no usable NVIDIA GPU found (check the driver with nvidia-smi)"
                    self.q.put(("device", (txt, False, False, 4))); return
                name = torch.cuda.get_device_name(0); cap = torch.cuda.get_device_capability(0)
                mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
                arch = f"sm_{cap[0]}{cap[1]}"
                if arch not in torch.cuda.get_arch_list():
                    txt = (f"{name} found, but PyTorch {torch.__version__} cannot use it ({arch}). Install "
                           "torch==2.14.* from download.pytorch.org/whl/cu126. Running on CPU for now.")
                    self.q.put(("device", (txt, False, False, 4))); return
                bs = 4 if mem < 6 else 8 if mem < 12 else 16
                fast16 = cap >= (7, 0)
                txt = f"GPU ready: {name}, {mem:.1f} GB" + ("" if fast16 else " (FP16 is not faster on this GPU - use FP32 / INT8)")
                self.q.put(("device", (txt, True, fast16, bs)))
            except Exception:
                self.q.put(("device", ("PyTorch not found - install: pip install torch timm safetensors scikit-learn scipy matplotlib pillow",
                                       False, False, 4)))
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------------------------------ run
    def run(self):
        if self.running:
            return
        precs = [p for p in ("fp32", "fp16", "int8") if self.use[p].get()]
        if not self.inputs:
            messagebox.showwarning("No images", "Add test images first."); return
        if not precs:
            messagebox.showwarning("No model", "Tick at least one model (FP32 / INT8)."); return
        pr = self.project.get()
        miss = [f for p in precs + ["code"] for f in NEEDS[p] if not os.path.exists(os.path.join(pr, f))]
        if miss:
            messagebox.showerror("Missing files", "These files are missing in the project folder:\n\n" + "\n".join(sorted(set(miss))))
            return
        out = os.path.join(self.out_base.get(), "run_" + time.strftime("%Y%m%d_%H%M%S"))
        self.running, self.stage, self.n_stages = True, 0, len(precs)
        self.run_btn.configure(state="disabled"); self.pb["value"] = 0
        self.log.delete("1.0", "end"); self.nb.select(self.tab_log)
        self.status.set(f"Running {', '.join(LABEL[p] for p in precs)} on {self.device_choice.get()} … results -> {out}")
        args = dict(inputs=list(self.inputs), precisions=precs, out=out, export=os.path.join(pr, "int8_export"),
                    feats=os.path.join(pr, "feats"), labels=self.labels_csv.get() or None,
                    masks_dir=self.masks_dir.get() or None, bs=max(1, int(self.bs.get())),
                    device={"GPU": "cuda", "CPU": "cpu"}.get(self.device_choice.get(), "auto"))
        threading.Thread(target=self._worker, args=(pr, args), daemon=True).start()

    def _worker(self, project, args):
        old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = QueueWriter(self.q)
        try:
            os.environ["VIRCHOW2_DIR"] = os.path.join(project, "virchow2")
            if project not in sys.path:
                sys.path.insert(0, project)
            import predict_eval as pe
            res = pe.run_eval(**args)
            self.q.put(("done", res))
        except BaseException:
            self.q.put(("error", traceback.format_exc()))
        finally:
            sys.stdout, sys.stderr = old

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", val); self.log.see("end")
                    if "##########" in val:
                        self.stage += 1
                    m = re.search(r"tiles (\d+)/(\d+)", val)
                    if m and self.n_stages:
                        e, n = int(m.group(1)), int(m.group(2))
                        self.pb["value"] = 100 * (max(self.stage - 1, 0) + 0.9 * e / n) / self.n_stages
                        self.status.set(f"Model {self.stage}/{self.n_stages}: {e}/{n} tiles")
                elif kind == "device":
                    txt, gpu, fast16, bs = val; self.device.set(txt); self.bs.set(bs); self.gpu_ok = gpu
                    if not gpu:
                        self.use["fp16"].set(False); self.cb["fp16"].state(["disabled"])
                        self.device_choice.set("CPU"); self.dev_cb.configure(values=["CPU"])
                    elif not fast16:
                        self.cb["fp16"].configure(text="FP16 - half precision (runs, but not faster on this GPU)")
                elif kind == "done":
                    self.running = False; self.run_btn.configure(state="normal"); self.pb["value"] = 100
                    self.status.set(f"Done. Results saved in {val['out']}"); self._show_results(val)
                elif kind == "error":
                    self.running = False; self.run_btn.configure(state="normal")
                    self.log.insert("end", "\n" + val); self.log.see("end"); self.status.set("Error - see the Log tab.")
                    messagebox.showerror("Error", val.strip().splitlines()[-1])
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # ------------------------------------------------------------------------------------------ results
    def _show_results(self, res):
        import predict_eval as pe
        self.res = res; precs = list(res["results"]); rows = res["rows"]
        has_lab = all("classification" in res["results"][p] for p in precs)
        # ---- summary table
        cols = ["Parameter"] + [LABEL[p] for p in precs] + ["Ideal"]
        self.sum_tree.delete(*self.sum_tree.get_children())
        self.sum_tree.configure(columns=cols)
        for i, c in enumerate(cols):
            self.sum_tree.heading(c, text=c); self.sum_tree.column(c, width=260 if i == 0 else 130, anchor="w" if i == 0 else "e")
        table = [["Model size"] + [f"~{SIZE_MB[p]} MB" for p in precs] + ["Lower"],
                 ["Images analysed"] + [str(len(rows))] * len(precs) + [""],
                 ["Predicted cancer"] + [str(sum(r[f"{p}_prediction"] == "cancer" for r in rows)) for p in precs] + [""],
                 ["Predicted normal"] + [str(sum(r[f"{p}_prediction"] == "normal" for r in rows)) for p in precs] + [""]]
        if len(precs) > 1:
            table.append(["Same answer as " + LABEL[precs[0]]] + ["-"] + [str(sum(r[f"{p}_prediction"] == r[f"{precs[0]}_prediction"]
                                                                              for r in rows)) for p in precs[1:]] + ["Higher"])
        if has_lab:
            cm = [res["results"][p]["classification"]["confusion"] for p in precs]
            table += [["Missed cancers (FN)"] + [str(c["fn"]) for c in cm] + ["Lower"],
                      ["False alarms (FP)"] + [str(c["fp"]) for c in cm] + ["Lower"]]
        for sec, key, name, meaning, ideal, pct in pe.ROWS:
            vals = [res["results"][p].get(sec, {}).get(key) for p in precs]
            if any(v is not None for v in vals):
                table.append([name] + [fmt(v, pct) for v in vals] + [ideal])
        for r in table:
            self.sum_tree.insert("", "end", values=r)
        with open(os.path.join(res["out"], "summary_table.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows([cols] + table)
        lab_txt = "with labels -> full metrics" if has_lab else "no labels -> predictions only (name files cancer_… / normal_… for metrics)"
        self.sum_title.configure(text=f"{len(rows)} images, {', '.join(LABEL[p] for p in precs)} - {lab_txt}")
        # ---- graphs
        names = {"comparison_chart.png": "Metrics comparison (all models)", "probability_comparison.png": "Cancer probability: model vs model"}
        self.graphs = []
        for g in res["charts"]:
            b = os.path.basename(g); prec = os.path.basename(os.path.dirname(g))
            self.graphs.append((names.get(b, f"ROC / precision-recall / confusion matrix - {LABEL.get(prec, prec)}"), g))
        self.graph_sel.configure(values=[n for n, _ in self.graphs])
        if self.graphs:
            self.graph_sel.current(0); self._show_graph()
        # ---- images
        for w in self.prec_bar.winfo_children():
            w.destroy()
        ttk.Label(self.prec_bar, text="Overlay from:").pack(side="left", padx=(0, 4))
        for p in precs:
            ttk.Radiobutton(self.prec_bar, text=LABEL[p], value=p, variable=self.view_prec, command=self._show_overlay).pack(side="left", padx=4)
        ttk.Button(self.prec_bar, text="Open image file", command=lambda: self._overlay_path() and open_path(self._overlay_path())).pack(side="right")
        if self.view_prec.get() not in precs:
            self.view_prec.set(precs[-1])
        icol = ["Image", "Truth"] + [f"{p} prob" for p in precs] + [f"{p} result" for p in precs]
        self.img_tree.configure(columns=icol)
        for c in icol:
            self.img_tree.heading(c, text=c.replace("fp32", "FP32").replace("fp16", "FP16").replace("int8", "INT8"))
            self.img_tree.column(c, width=120 if c == "Image" else 95, anchor="w", stretch=c == "Image")
        self.img_tree.tag_configure("wrong", foreground="#c0392b"); self.img_tree.tag_configure("diff", background="#fff4d6")
        self._fill_images(); self.nb.select(self.tab_sum)

    def _fill_images(self):
        if not self.res:
            return
        precs = list(self.res["results"]); f = self.filter.get()
        self.img_tree.delete(*self.img_tree.get_children())
        for r in self.res["rows"]:
            wrong = any(r.get(f"{p}_correct") == 0 for p in precs)
            diff = len({r[f"{p}_prediction"] for p in precs}) > 1
            if (f.startswith("Wrong") and not wrong) or (f.startswith("Models") and not diff) or \
                    (f.startswith("Predicted cancer") and not any(r[f"{p}_prediction"] == "cancer" for p in precs)):
                continue
            vals = [r["image"], r["true_label"] or "?"] + [f"{r[f'{p}_prob']:.3f}" for p in precs] + \
                   [r[f"{p}_prediction"] + ("" if r.get(f"{p}_correct", 1) else " ✗") for p in precs]
            self.img_tree.insert("", "end", iid=r["image"], values=vals,
                                 tags=tuple(t for t, c in (("wrong", wrong), ("diff", diff)) if c))
        kids = self.img_tree.get_children()
        if kids:
            self.img_tree.selection_set(kids[0])

    def _overlay_path(self):
        sel = self.img_tree.selection()
        if not sel or not self.res:
            return None
        d = os.path.join(self.res["folders"][self.view_prec.get()], "overlays")
        hits = glob.glob(os.path.join(glob.escape(d), glob.escape(sel[0]) + "_true-*.png")) or \
            [p for p in [os.path.join(d, sel[0] + ".png")] if os.path.exists(p)]
        return hits[0] if hits else None

    def _show_overlay(self):
        self.img_view.show(self._overlay_path())

    def _graph_path(self):
        i = self.graph_sel.current()
        return self.graphs[i][1] if getattr(self, "graphs", None) and i >= 0 else None

    def _show_graph(self):
        self.graph_view.show(self._graph_path())


if __name__ == "__main__":
    App().mainloop()
