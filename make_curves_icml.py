"""(ICML version: 6.75 in wide, all text 8 pt, saved without cropping so it is included at scale 1.)
Accuracy over the task sequence (mean of 5 seeds, 10-task moving average) from the raw run files.
Run from the folder that holds study/ and study2/."""
import json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study2 as S
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FS = 8
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "font.family": "serif",
                     "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

def runs(bench, name):
    c = S.best(bench, name)
    return [json.load(open(S.final_file(bench, name, c, s))) for s in range(5)
            if os.path.exists(S.final_file(bench, name, c, s))]

def smooth(a, k=10):
    return [st.mean(a[max(0, i - k + 1):i + 1]) for i in range(len(a))]

best = {"pmnist": "snp", "rlmnist": "l2init", "lpcifar": "cbp"}
label = {"snp": "best tuned dense fix", "l2init": "best tuned dense fix", "cbp": "best tuned dense fix"}
bname = {"snp": "shrink & perturb", "l2init": "L2 to init", "cbp": "continual backprop"}
lines = [("bp", "plain backprop", "#b0b0b0", "-"), (None, None, "#6b6b6b", "-"),
         ("recipe", "SET + random starts + L2", "#8fb3d9", "-"), ("flow", "flow + random starts + L2 (ours)", "#1f5fa8", "-"),
         ("cbp-full", "dense, 10× weights (reference)", "#444444", ":")]
titles = {"pmnist": "Permuted MNIST", "rlmnist": "Random-label MNIST", "lpcifar": "Label-shuffled CIFAR-10"}
fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.5))
for ax, bench in zip(axes, ["pmnist", "rlmnist", "lpcifar"]):
    for name, lab, col, ls in lines:
        if name is None:
            name, lab = best[bench], label[best[bench]]
        R = runs(bench, name)
        cs = [smooth([x * 100 for x in r["acc"]]) for r in R]
        L = min(len(c) for c in cs)
        m = [st.mean(c[i] for c in cs) for i in range(L)]
        ax.plot(range(1, L + 1), m, color=col, ls=ls, lw=1.6 if name == "flow" else 1.0, label=lab)
    ax.set_title(titles[bench])
    ax.text(0.98, {"pmnist": 0.45, "rlmnist": 0.30, "lpcifar": 0.04}[bench], f"best dense: {bname[best[bench]]}", transform=ax.transAxes, ha="right", color="#555555")
    ax.set_xlabel("task")
    if bench == "pmnist":
        ax.set_ylim(55, 90)
        ax.set_ylabel("online accuracy (%)")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.36, wspace=0.28)
plt.savefig("curves.pdf")   # 6.75 x 2.5 in, included at scale 1
print("ok")
