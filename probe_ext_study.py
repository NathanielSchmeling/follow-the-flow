"""
Settling the ties of the trainability probe (probe_study.py) with five more seeds. Added after probe_study.py's results;
the extension, the cells and the reading are fixed here, before any of its runs.

In probe_study.py (seeds 5-9) our strongest version, ours + Smooth-Leaky + effective rank, kept plasticity at least as
well as every dense method everywhere, and was significantly better in every comparison except four, all on the two
random-label benchmarks: random-label MNIST vs L2 + effective rank, and convolutional random-label CIFAR-10 vs L2 +
effective rank, Smooth-Leaky and (on the loss metric) continual backpropagation.

RUNS: seeds 10-14 with the probe, for the two random-label benchmarks (MLP random-label MNIST, CNN random-label
CIFAR-10), for ours + Smooth-Leaky + effective rank, our final method, L2 + effective rank, Smooth-Leaky and re-tuned
continual backpropagation (every dense method of a tied comparison, and the final method for reference), at the settings
of probe_study.py. 50 runs.
READING (fixed now): over all ten seeds (5-14), ours + Smooth-Leaky + effective rank minus each dense method in
retention, on both benchmarks, with 95% t-intervals over the ten paired seeds. BETTER THAN EVERY DENSE METHOD ON THE
RANDOM-LABEL BENCHMARKS = every interval above zero on the probe score (primary); the loss metric of Lyle et al. is
reported the same way (secondary). Whatever comes out is reported; no further seeds are added. Seeds 10-14 alone are
shown too.

  python probe_ext_study.py --plan
  python probe_ext_study.py --lanes 8
  python probe_ext_study.py --report
"""
import argparse, os, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import probe_study as P

CELLS = [("mlp", "rlmnist"), ("cnn", "rlcifar")]
NEW_SEEDS = [10, 11, 12, 13, 14]
ALL_SEEDS = P.SEEDS + NEW_SEEDS
OURS = "ours+sleaky+er"
DENSE = ["l2er", "sleaky", "cbp (re-tuned)"]
NAMES = [OURS, "final"] + DENSE


def methods(a, b):
    ms = P.methods(a, b)
    return {n: ms[n] for n in NAMES if n in ms}


def jobs():
    out = []
    for a, b in CELLS:
        for n, (mk, _) in methods(a, b).items():
            for s in NEW_SEEDS:
                p = P.path(a, b, n, s)
                out.append((f"{a} {b} {n} seed {s}", mk(s, p), p))
    return out


def load(a, b, n, seeds):
    import json
    v = {}
    for s in seeds:
        p = P.path(a, b, n, s)
        if os.path.exists(p):
            v[s] = json.load(open(p))
    return v if len(v) == len(seeds) else None


def report():
    ok_primary, ok_loss = [], []
    for a, b in CELLS:
        print(f"\n[{a.upper()} {b}]  retention (probe at the end minus at the start)")
        for label, seeds in (("seeds 10-14", NEW_SEEDS), ("all ten seeds 5-14", ALL_SEEDS)):
            R = {n: load(a, b, n, seeds) for n in NAMES}
            if any(v is None for v in R.values()):
                print(f"  {label}: not complete")
                continue
            ret = {n: {s: P.pscore(v[s], "1") - P.pscore(v[s], "0") for s in seeds} for n, v in R.items()}
            lret = {n: {s: P.ploss(v[s], "0") - P.ploss(v[s], "1") for s in seeds} for n, v in R.items()}
            print(f"  {label}: " + "   ".join(f"{n} {st.mean(ret[n].values()):+.1f}" for n in NAMES))
            for d in DENSE:
                dp = [ret[OURS][s] - ret[d][s] for s in seeds]
                dl = [lret[OURS][s] - lret[d][s] for s in seeds]
                print(f"    {OURS} - {d:16s} probe {B.fmt(dp):44s} [Lyle loss: {B.fmt(dl)}]")
                if seeds == ALL_SEEDS:
                    ok_primary.append((f"{a} {b} vs {d}", B.interval(dp)[0] > 0))
                    ok_loss.append((f"{a} {b} vs {d}", B.interval(dl)[0] > 0))
    if len(ok_primary) == len(CELLS) * len(DENSE):
        for label, ok in (("probe score (primary)", ok_primary), ("Lyle et al. loss (secondary)", ok_loss)):
            miss = [c for c, good in ok if not good]
            print(f"\nREADING on the {label}, ten seeds: "
                  + ("BETTER THAN EVERY DENSE METHOD ON THE RANDOM-LABEL BENCHMARKS" if not miss else
                     "not shown better than every dense method (interval not above zero: " + "; ".join(miss) + ")"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for c in CELLS:
            print(f"  {c[0]} {c[1]}: " + ", ".join(methods(*c)))
        print(f"runs: {len(jobs())} (seeds 10-14); seeds 5-9 from probe_study.py: "
              + ("found" if all(load(x, y, n, P.SEEDS) for x, y in CELLS for n in NAMES) else "MISSING"))
        return
    if not a.report:
        js = jobs()
        bad = [j for j in js if P.crashed(j[2])]
        todo = [j for j in js if not os.path.exists(j[2]) and j not in bad]
        print(f"PROBE EXTENSION: {len(js)} runs, {len(js) - len(todo) - len(bad)} done, {len(bad)} crashed (not retried), "
              f"{len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(P.run, todo))
    report()


if __name__ == "__main__":
    main()
