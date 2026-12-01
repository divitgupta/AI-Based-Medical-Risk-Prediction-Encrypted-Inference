# Draws the paper's charts from the project's results/ files.
# Usage (from the project root): ~/aimlel-venv/bin/python docs/paper/make_charts.py docs/paper/figures
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
load = lambda *p: json.load(open(os.path.join(ROOT, *p)))
m, el, bp = load("metrics.json"), load("elastic.json"), load("base_paper.json")

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9a9893"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2,
  "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
  "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

def hbar(ax, labels, vals, colors, fmt, xlabel, xlim=None, log=False, floor=None):
    y = list(range(len(labels)))[::-1]
    shown = [max(v, floor) if floor else v for v in vals]
    bars = ax.barh(y, shown, color=colors, height=0.6, edgecolor="white", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    if log: ax.set_xscale("log")
    else: ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="x", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    if xlim: ax.set_xlim(*xlim)
    lo, hi = ax.get_xlim()
    for b, s, v in zip(bars, shown, vals):
        x = s * 1.35 if log else s + 0.015 * (hi - lo)
        ax.text(x, b.get_y() + b.get_height() / 2, fmt(v), va="center", ha="left", color=INK, fontsize=8)

NAME = {"logreg": "Logistic regression", "mlp": "MLP", "elastic": "Elastic Learner", "xgboost": "XGBoost"}
ORDER = ["logreg", "mlp", "elastic", "xgboost"]
COL = {"logreg": BLUE, "mlp": GRAY, "elastic": GRAY, "xgboost": ORANGE}

# Fig: accuracy and missed disease cases per model (two measures -> two panels, no dual axis)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.9))
acc = [el["rows"][k]["pooled"]["accuracy"] * 100 for k in ORDER]
fn = [el["rows"][k]["pooled"]["confusion"]["fn"] for k in ORDER]
hbar(a1, [NAME[k] for k in ORDER], acc, [COL[k] for k in ORDER], lambda v: f"{v:.1f}%", "Accuracy, pooled out-of-fold (%)", (70, 90))
a1.set_title("(a) Accuracy", fontsize=8.5, color=INK, loc="left")
hbar(a2, [NAME[k] for k in ORDER], fn, [COL[k] for k in ORDER], lambda v: f"{int(v)} of 138", "Disease cases missed (false negatives)", (0, 45))
a2.set_title("(b) Missed disease cases", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(h_pad=1.0)
fig.savefig(os.path.join(out, "fig_accuracy.png")); plt.close(fig)

# Fig: what encryption changes per model
fig, ax = plt.subplots(figsize=(3.5, 1.8))
keys = ["logreg", "mlp", "xgboost"]
shift = [m["fhe"][k]["max_abs_prob_diff"] for k in keys]
same = [round(m["fhe"][k]["agreement"] * 303) for k in keys]
labels = [f"{NAME[k]}\n({m['fhe'][k]['n_bits']}-bit)" for k in keys]
hbar(ax, labels, shift, [BLUE, GRAY, ORANGE], lambda v: "", "Largest change in p(disease) after encryption", (0, 0.42))
for i, (v, s) in enumerate(zip(shift, same)):
    ax.text(v + 0.006, 2 - i, f"{v:.3f}  ({s}/303 same)", va="center", fontsize=8, color=INK)
fig.savefig(os.path.join(out, "fig_agreement.png")); plt.close(fig)

# Fig: cost of encryption (two measures -> two panels, log scale)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.7))
ms = [m["fhe"][k]["real_exec_ms_per_sample"] for k in keys]
pbs = [m["fhe"][k]["cost_mean"]["pbs_count"] for k in keys]
fmt_t = lambda v: f"{v/1000:.1f} s" if v >= 1000 else f"{v:.0f} ms"
hbar(a1, [NAME[k] for k in keys], ms, [BLUE, GRAY, ORANGE], fmt_t, "Encrypted time per patient (ms, log scale)", (3, 3e6), log=True)
a1.set_title("(a) Time", fontsize=8.5, color=INK, loc="left")
hbar(a2, [NAME[k] for k in keys], pbs, [BLUE, GRAY, ORANGE], lambda v: "0 (none needed)" if v == 0 else f"{v:,.0f}",
     "Programmable bootstraps per patient (log scale)", (0.5, 3e6), log=True, floor=0.5)
a2.set_title("(b) Bootstraps", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(h_pad=1.0)
fig.savefig(os.path.join(out, "fig_cost.png")); plt.close(fig)

# Fig: base paper's data, split by row vs split by patient
fig, ax = plt.subplots(figsize=(3.5, 2.4))
rows, vals, cols = [], [], []
for k in ["xgboost", "mlp", "logreg"]:
    for split, col, tag in [("row_split", ORANGE, "split by row"), ("patient_split", BLUE, "split by patient")]:
        rows.append(f"{NAME[k]}, {tag}"); vals.append(bp[split]["models"][k]["accuracy"] * 100); cols.append(col)
hbar(ax, rows, vals, cols, lambda v: f"{v:.1f}%", "Accuracy on the base paper's 1,025 rows (%)", (70, 107))
ax.axvline(85, color=INK2, lw=0.9, ls="--")
ax.text(85.4, 5.55, "base paper's LR: 85%", fontsize=7.5, color=INK2, va="bottom")
fig.savefig(os.path.join(out, "fig_base_split.png")); plt.close(fig)
print("ok")
