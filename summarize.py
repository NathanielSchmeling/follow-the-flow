"""
python summarize.py [results_dir ...]   -> table, paired comparisons, plasticity_curves.png

With several folders, methods from the 2nd, 3rd... folder get a suffix from the folder
name (results_randinit -> "set+randinit") and are compared with the same method from the
first folder, e.g.  python summarize.py results results_randinit

Plasticity is measured as online accuracy on each new task (prediction before learning).
  final  = mean accuracy over the last 10% of tasks   <- the main number
  peak   = best 10-task average early on
  drop   = peak - final  (how much ability to learn new tasks was lost)
"""
import json, os, sys, statistics as st
from collections import defaultdict

DIRS = sys.argv[1:] or ["results"]
runs = defaultdict(dict)
variants = []                                   # (variant name, base name)
for k, RES in enumerate(DIRS):
    tag = "" if k == 0 else "+" + os.path.basename(os.path.normpath(RES)).replace("results_", "")
    for f in sorted(os.listdir(RES)):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(RES, f)))
            runs[r["method"] + tag][r["seed"]] = r
            if tag and (r["method"] + tag, r["method"]) not in variants:
                variants.append((r["method"] + tag, r["method"]))


def smooth(a, k=10):
    return [sum(a[max(0, i - k + 1): i + 1]) / len(a[max(0, i - k + 1): i + 1]) for i in range(len(a))]


def stats(r):
    acc = [x * 100 for x in r["acc"]]
    n = max(1, len(acc) // 10)
    final = sum(acc[-n:]) / n
    peak = max(smooth(acc)[: max(10, len(acc) // 2)])
    dead = sum(r["dead"][-1]) / len(r["dead"][-1]) * 100
    dens = (sum(r["dens"][-1]) / len(r["dens"][-1])) if r.get("dens") else 1.0
    return dict(final=final, peak=peak, drop=peak - final, mean=sum(acc) / len(acc), dead=dead, dens=dens)


S = {m: {s: stats(r) for s, r in seeds.items()} for m, seeds in runs.items()}
order = sorted(S, key=lambda m: -st.mean(v["final"] for v in S[m].values()))


def ms(vals):
    vals = list(vals)
    return f"{st.mean(vals):6.2f} ± {st.pstdev(vals):4.2f}" if len(vals) > 1 else f"{vals[0]:6.2f}       "


W = max(15, max(len(m) for m in S))
print(f"\n{'method':{W}s} {'n':>2s}  {'final acc (last 10%)':>20s}  {'peak':>7s}  {'drop':>6s}  {'dead units':>10s}  {'density':>8s}")
for m in order:
    v = S[m].values()
    print(f"{m:{W}s} {len(S[m]):2d}  {ms(x['final'] for x in v):>20s}  "
          f"{st.mean(x['peak'] for x in v):7.2f}  {st.mean(x['drop'] for x in v):6.2f}  "
          f"{st.mean(x['dead'] for x in v):9.1f}%  {st.mean(x['dens'] for x in v):8.4f}")

PAIRS = [
    ("cbp", "bp", "sanity check: continual backprop should beat plain backprop"),
    ("set", "static", "sanity check: rewiring should beat a fixed sparse mask"),
    ("flow-dst", "set", "score, standard DST: flow vs magnitude"),
    ("flow-dst", "grad-dst", "score, standard DST: flow vs gradient utility"),
    ("myco", "myco-mag", "full system minus flow (magnitude)"),
    ("myco", "myco-grad", "full system minus flow (gradient utility)"),
    ("myco", "myco-nobranch", "full system minus self-regulated density (fixed budget)"),
    ("myco", "flow-dst", "full system minus fusion (= plain flow DST)"),
    ("myco", "set", "full system vs standard DST"),
    ("myco", "cbp", "full system vs continual backprop (dense)"),
    ("myco", "wreinit", "full system vs weight reinitialization (dense)"),
    ("myco", "bp", "full system vs plain backprop (dense)"),
]
PAIRS += [(v, b, "variant vs original") for v, b in variants if "+tuned" not in v]
TAGS = sorted({v[len(b):] for v, b in variants})
for t in TAGS:
    PAIRS += [(f"flow-dst{t}", f"set{t}", f"flow vs magnitude, within {t}"),
              (f"flow-dst{t}", f"grad-dst{t}", f"flow vs gradient utility, within {t}"),
              (f"myco{t}", f"flow-dst{t}", f"fusion's contribution, within {t}"),
              (f"myco{t}", f"myco-nobranch{t}", f"self-regulated density's contribution, within {t}"),
              (f"myco{t}", f"myco-grad{t}", f"full system: flow vs gradient utility, within {t}")]
    if t.startswith("+tuned"):
        continue
    for d in ["bp", "l2", "snp", "cbp", "wreinit"]:
        for dd in [d] + [d + u for u in TAGS if not u.startswith("+tuned")]:
            PAIRS.append((f"myco{t}", dd, "vs dense baseline"))
if "+tuned" in TAGS:          # the fair, size-matched, everyone-tuned comparison (sweep.py)
    PAIRS += [("myco-nobranch+tuned", "myco-nobranch+randinit", "mycorrhizal: tuned vs untuned")]
    for d in ["bp", "l2", "snp", "cbp", "wreinit"]:
        PAIRS += [(f"{d}+tuned", f"{d}+small_dense", "small dense: tuned vs untuned")]
        best_d = f"{d}+tuned" if d != "bp" else "bp+small_dense"
        PAIRS += [("myco-nobranch+tuned", best_d, "SIZE-MATCHED, BOTH TUNED")]
if "+tuned_l2" in TAGS:       # does mycorrhizal rewiring add anything on top of weight decay?
    M = "myco-nobranch+tuned_l2"
    PAIRS += [(M, "l2+tuned", "WITH L2: mycorrhizal + L2 vs size-matched dense L2"),
              (M, "snp+tuned", "WITH L2: mycorrhizal + L2 vs size-matched shrink-and-perturb"),
              (M, "cbp+tuned", "WITH L2: mycorrhizal + L2 vs size-matched continual backprop"),
              (M, "myco-nobranch+tuned", "WITH L2: what adding L2 did to the mycorrhizal network"),
              (M, "static+tuned_l2", "WITH L2: mycorrhizal rewiring vs fixed sparse mask, both + L2"),
              (M, "set+tuned_l2", "WITH L2: mycorrhizal rewiring vs standard sparse training, both + L2"),
              ("static+tuned_l2", "l2+tuned", "WITH L2: fixed sparse mask + L2 vs size-matched dense L2")]
PAIRS = [p for p in PAIRS if "+tuned" not in p[0] or p[0] in ("myco-nobranch+tuned", "static+tuned_l2")
         or p[0].endswith("+tuned_l2") or p[2].startswith("small dense")]
print("\nPaired comparisons of final accuracy (same seeds):")
for a, b, label in PAIRS:
    if a in S and b in S:
        seeds = sorted(set(S[a]) & set(S[b]))
        if seeds:
            d = [S[a][s]["final"] - S[b][s]["final"] for s in seeds]
            print(f"  {a:>22s} - {b:<13s} {st.mean(d):+6.2f} pts, better on {sum(x > 0 for x in d)}/{len(d)} seeds  [{label}]")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    style = {"bp": ("#888888", "--"), "l2": ("#aaaaaa", ":"), "snp": ("#bbbbbb", "-."), "cbp": ("#333333", "-"),
             "wreinit": ("#666666", "-"), "static": ("#c9b7a0", ":"), "set": ("#4a72b0", "-"),
             "grad-dst": ("#7b5ea7", "-"), "flow-dst": ("#c9a227", "-"), "myco": ("#2e7d32", "-"),
             "myco-mag": ("#81c784", "--"), "myco-grad": ("#a5d6a7", ":"), "myco-nobranch": ("#43a047", "-.")}
    for m in order:
        curves = [smooth([x * 100 for x in r["acc"]], 10) for r in runs[m].values()]
        L = min(len(c) for c in curves)
        mean = [sum(c[i] for c in curves) / len(curves) for i in range(L)]
        base = m.split("+")[0]
        col, ls = style.get(base, (None, "-"))
        if "+" in m:                            # variants: same colour, solid and thicker
            ls, lw = "-", 2.2
        else:
            lw = 2.2 if m == "myco" else 1.3
            if variants and base in {b for _, b in variants}:
                ls = ":"                        # originals with a variant: dotted, for contrast
        ax.plot(range(L), mean, label=m, color=col, linestyle=ls, linewidth=lw)
    ax.set_xlabel("task number")
    ax.set_ylabel("online accuracy on the current task (%), 10-task average")
    ax.set_title("Loss of plasticity on Permuted MNIST")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plasticity_curves.png", dpi=120)
    print("\nSaved plasticity_curves.png")
except ImportError:
    print("\n(install matplotlib to also get plasticity_curves.png)")
