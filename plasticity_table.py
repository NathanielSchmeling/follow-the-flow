"""
Learning versus keeping the ability to learn, from existing results (no new runs; seeds 5-9).

For every benchmark and every method with confirmation runs on seeds 5-9 -- the final method (confirm/), ours +
Smooth-Leaky (swap/), the three 2026 remedies (newbase/) and the re-tuned dense baselines that were evaluated
(budget/: the best dense method of each benchmark and continual backpropagation) -- it reports, from the per-task
accuracies:
  first      accuracy on task 0 (a freshly initialized network: no plasticity can have been lost yet)
  early      mean accuracy over tasks 1 to 10% of the run
  late       mean accuracy over the last 10% of tasks (the paper's metric)
  change     late - early: positive = the method learns new tasks better over time, negative = it loses plasticity
and, paired over seeds, our final method minus each method in late accuracy and in change (95% t-intervals).
Definitions fixed before computing anything.

  python plasticity_table.py
"""
import glob, json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B

BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar"), ("cnn", "rlcifar")]
SEEDS = [5, 6, 7, 8, 9]


def metrics(acc):
    n = len(acc)
    k = max(1, n // 10)
    early = acc[1:1 + k] if n > 1 else acc
    return 100 * acc[0], 100 * st.mean(early), 100 * st.mean(acc[-k:])


def by_seed(files):
    out = {}
    for f in files:
        m = re.search(r"(?:seed|__s)(\d+)\.json$", f)
        if m and int(m.group(1)) in SEEDS:
            out[int(m.group(1))] = json.load(open(f))["acc"]
    return out if len(out) == len(SEEDS) else None


def methods(arch, bench):
    cell = f"{arch}_{bench}"
    rows = [("ours (final)", by_seed(glob.glob(os.path.join("confirm", cell, "final_seed*.json")))),
            ("ours + Smooth-Leaky", by_seed(glob.glob(os.path.join("swap", cell, "confirm", "ours+sleaky__*.json"))))]
    for m, name in [("sleaky", "Smooth-Leaky"), ("l2er", "L2 + effective rank"), ("adamo", "AdamO")]:
        rows.append((name, by_seed(glob.glob(os.path.join("newbase", cell, "confirm", f"{m}__*.json")))))
    names = sorted({os.path.basename(f).split("__")[0]
                    for f in glob.glob(os.path.join("budget", cell, "confirm", "*__*.json"))})
    for m in names:
        rows.append((f"{m} (re-tuned)", by_seed(glob.glob(os.path.join("budget", cell, "confirm", f"{m}__*.json")))))
    return [(n, v) for n, v in rows if v is not None]


def main():
    summary = []
    for arch, bench in BENCHES:
        rows = methods(arch, bench)
        if not rows or rows[0][0] != "ours (final)":
            print(f"\n[{arch.upper()} {bench}] final method's runs not found")
            continue
        M = {n: {s: metrics(v[s]) for s in SEEDS} for n, v in rows}
        ours = M["ours (final)"]
        print(f"\n[{arch.upper()} {bench}]  (tasks: {len(rows[0][1][SEEDS[0]])})")
        print(f"  {'method':24s} {'first':>6s} {'early':>6s} {'late':>6s} {'change':>7s}   "
              f"ours - this: late                          ours - this: change")
        for n, v in M.items():
            f, e, l = (st.mean(v[s][i] for s in SEEDS) for i in range(3))
            line = f"  {n:24s} {f:6.1f} {e:6.1f} {l:6.1f} {l - e:+7.1f}"
            if n != "ours (final)":
                dl = [ours[s][2] - v[s][2] for s in SEEDS]
                dc = [(ours[s][2] - ours[s][1]) - (v[s][2] - v[s][1]) for s in SEEDS]
                line += f"   {B.fmt(dl):42s} {B.fmt(dc)}"
            print(line)
            summary.append((f"{arch} {bench}", n, l - e))
    print("\nCHANGE (late - early) by benchmark: positive = keeps learning new tasks better, negative = loses plasticity")
    names = []
    for _, n, _ in summary:
        if n not in names:
            names.append(n)
    cells = []
    for b, _, _ in summary:
        if b not in cells:
            cells.append(b)
    print(f"  {'method':24s}" + "".join(f"{c:>14s}" for c in cells))
    for n in names:
        vals = {b: c for b, nn, c in summary if nn == n}
        print(f"  {n:24s}" + "".join(f"{vals[c]:+14.1f}" if c in vals else f"{'-':>14s}" for c in cells))


if __name__ == "__main__":
    main()
