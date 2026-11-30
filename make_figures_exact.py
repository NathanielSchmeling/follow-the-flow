"""Figures for the exact-budget version of the paper (seeds 60-64), drawn at the width they are printed (ICML text width
6.75 in) with 8 pt text typeset by pdflatex in Times (embedded Type-1 fonts).
Data: figures_data/exact_data.json (or figures/exact_data.json) from make_exact_data.py (per-seed values and mean learning curves). Without it, the probe and
accuracy figures are drawn from the report's means (no error bars) and the curves figure is a placeholder."""
import json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 8
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
                     "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"})
TEXT = 6.75
GREY, ACC, ACC2 = "#9a9a9a", "#1f5fa8", "#7fa7d6"
BENCH = [("mlp_pmnist", "MLP permuted\nMNIST"), ("mlp_rlmnist", "MLP random-label\nMNIST"),
         ("mlp_lpcifar", "MLP label-shuffled\nCIFAR-10"), ("cnn_lpcifar", "CNN label-shuffled\nCIFAR-10"),
         ("cnn_rlcifar", "CNN random-label\nCIFAR-10")]
NAMES = {"ext": "Extended (ours)", "ours": "Ours", "dense:sleaky": "Smooth-Leaky", "dense:l2er": "L2 + eff. rank",
         "dense:adamo": "AdamO", "dense:cbp": "Continual backprop", "est": "Best established"}
ROWS = ["ext", "ours", "dense:sleaky", "dense:l2er", "dense:adamo", "dense:cbp", "est"]

# report means (exact_confirm_study.py --report), used only when exact_data.json is absent
REPORT = {
    "probe_score": {"mlp_pmnist": dict(ext=32.9, ours=25.4, sleaky=22.5, l2er=16.8, adamo=26.4, cbp=20.2, est=20.8),
                    "mlp_rlmnist": dict(ext=46.8, ours=46.7, sleaky=29.7, l2er=32.1, adamo=29.8, cbp=18.7, est=23.4),
                    "mlp_lpcifar": dict(ext=60.1, ours=50.0, sleaky=25.2, l2er=23.4, adamo=21.8, cbp=22.4, est=22.4),
                    "cnn_lpcifar": dict(ext=31.2, ours=31.3, sleaky=25.0, l2er=23.2, adamo=23.8, cbp=18.1, est=16.3),
                    "cnn_rlcifar": dict(ext=69.9, ours=38.9, sleaky=56.5, l2er=36.0, adamo=24.1, cbp=31.3, est=31.3)},
    "final": {"mlp_pmnist": dict(ext=87.80, ours=85.16, sleaky=81.58, l2er=88.09, adamo=88.03, cbp=81.65, est=84.50),
              "mlp_rlmnist": dict(ext=99.15, ours=99.72, sleaky=64.17, l2er=75.73, adamo=75.26, cbp=45.13, est=51.91),
              "mlp_lpcifar": dict(ext=95.31, ours=92.87, sleaky=87.39, l2er=73.46, adamo=54.40, cbp=79.40, est=79.40),
              "cnn_lpcifar": dict(ext=93.89, ours=92.45, sleaky=94.19, l2er=92.08, adamo=74.89, cbp=89.06, est=90.74),
              "cnn_rlcifar": dict(ext=100.0, ours=95.77, sleaky=100.0, l2er=91.39, adamo=68.95, cbp=86.88, est=86.88)}}

DATA = None
for _p in ("figures/exact_data.json", "figures_data/exact_data.json"):     # paper folder, or this repository
    if os.path.exists(_p):
        DATA = json.load(open(_p))
        break
os.makedirs("figures", exist_ok=True)


def values(key, cell, row):
    """(mean, sd) of a measure for one row of one benchmark"""
    if DATA is None:
        k = row.replace("dense:", "")
        return REPORT[key][cell][k], 0.0
    c = DATA[cell]
    name = c["best_established"] if row == "est" else row
    v = c["arms"][name][key]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def dotplot(key, xlabel, out, xlims):
    fig, axes = plt.subplots(1, 5, figsize=(TEXT, 2.05), sharey=True, layout="constrained")
    for ax, (cell, title) in zip(axes, BENCH):
        for i, row in enumerate(ROWS):
            m, sd = values(key, cell, row)
            col = ACC if row == "ext" else ACC2 if row == "ours" else GREY
            ax.errorbar(m, len(ROWS) - 1 - i, xerr=sd, fmt="o", color=col, ms=4.5 if row in ("ext", "ours") else 3.5,
                        capsize=2, lw=1)
        ax.set_ylim(-0.7, len(ROWS) - 0.4)
        ax.set_xlim(*xlims[cell])
        ax.set_title(title)
        ax.locator_params(axis="x", nbins=4)
    axes[2].set_xlabel(xlabel)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([NAMES[r] for r in ROWS][::-1])
    fig.savefig(out, backend="pgf")


dotplot("probe_score", r"probe score at the end of training (\%)", "figures/probe.pdf",
        {"mlp_pmnist": (10, 40), "mlp_rlmnist": (10, 60), "mlp_lpcifar": (10, 70), "cnn_lpcifar": (10, 40),
         "cnn_rlcifar": (10, 80)})
dotplot("final", r"final accuracy (\%)", "figures/accuracy.pdf",
        {"mlp_pmnist": (79, 90), "mlp_rlmnist": (35, 102), "mlp_lpcifar": (50, 100), "cnn_lpcifar": (70, 100),
         "cnn_rlcifar": (60, 102)})
print("probe, accuracy ok" + ("" if DATA else " (report means, no error bars)"))


def smooth(x, k=10):
    return [st.mean(x[max(0, i - k + 1):i + 1]) for i in range(len(x))]


fig, axs = plt.subplots(2, 3, figsize=(TEXT, 4.3))
axes = [axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0], axs[1, 1]]
axs[1, 2].axis("off")
if DATA is None:
    for ax in axes:
        ax.text(0.5, 0.5, "awaiting exact_data.json", ha="center", va="center", transform=ax.transAxes)
else:
    for ax, (cell, title) in zip(axes, BENCH):
        c = DATA[cell]
        best = c["best_dense"]
        lines = [("ext", "extended (ours)", ACC, 1.6), ("ours", "ours", ACC2, 1.2),
                 (best, "best dense compared", "#444444", 1.0), ("dense:cbp", "continual backprop", "#b0b0b0", 1.0),
                 ("static", "ours without periodic rewiring", "#d9a441", 1.0)]
        for name, lab, col, lw in lines:
            if name in c["arms"]:
                m = smooth(c["arms"][name]["curve"])
                ax.plot(range(1, len(m) + 1), m, color=col, lw=lw, label=lab)
        ax.set_title(title.replace("\n", " "))
        ax.set_xlabel("task")
    for ax in (axes[0], axes[3]):
        ax.set_ylabel(r"online accuracy (\%)")
    h, l = axes[0].get_legend_handles_labels()
    axs[1, 2].legend(h, l, loc="center", frameon=False)
fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.09, wspace=0.28, hspace=0.55)
fig.savefig("figures/curves.pdf", backend="pgf")
print("curves ok")
