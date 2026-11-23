"""
Replication of the one unresolved comparison of probe_end_study.py, on new seeds (pre-registered here, before any run).

In probe_end_study.py (seeds 15-19), ours + Smooth-Leaky + effective rank was more trainable at the end of training than
every dense method in 22 of 23 comparisons. The 23rd -- against Smooth-Leaky on convolutional random-label CIFAR-10 --
favoured ours on all five seeds (+20.6 probe score) but its interval included zero (-5.6 to +46.8), because Smooth-Leaky
diverged on one seed. That study is reported as it came out; this is a separate, larger replication of that comparison.

RUNS: ten new seeds, 20-29, for ours + Smooth-Leaky + effective rank and for Smooth-Leaky on convolutional random-label
CIFAR-10, at the settings of probe_study.py, with the probe. 20 runs.
MEASURES: as in probe_end_study.py -- the probe at the end of training; probe score (primary) and probe loss (secondary);
a diverged run counts at chance (score 10%, loss ln 10).
READING (fixed now): analysed on seeds 20-29 ALONE (not pooled with any earlier seeds). The replication SUPPORTS "more
trainable than Smooth-Leaky at the end" if the paired difference ours minus Smooth-Leaky in probe score has a 95%
t-interval above zero; the loss is reported the same way. Whatever comes out is reported next to the original study.

  python probe_rep_study.py --plan
  python probe_rep_study.py --lanes 8
  python probe_rep_study.py --report
"""
import argparse, json, os, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import probe_study as P

CELL = ("cnn", "rlcifar")
SEEDS = list(range(20, 30))
NAMES = ["ours+sleaky+er", "sleaky"]


def jobs():
    ms = P.methods(*CELL)
    return [(f"{CELL[0]} {CELL[1]} {n} seed {s}", ms[n][0](s, P.path(*CELL, n, s)), P.path(*CELL, n, s))
            for n in NAMES for s in SEEDS]


def load(n):
    v = {s: json.load(open(P.path(*CELL, n, s))) for s in SEEDS if os.path.exists(P.path(*CELL, n, s))}
    return v if len(v) == len(SEEDS) else None


def report():
    R = {n: load(n) for n in NAMES}
    print(f"REPLICATION: CNN random-label CIFAR-10, probe at the end of training, seeds 20-29")
    if any(v is None for v in R.values()):
        print("  not complete")
        return
    for n, v in R.items():
        div = sum(1 for s in SEEDS if "1" not in v[s].get("probe", {}))
        print(f"  {n:16s} score {st.mean(P.pscore(v[s], '1') for s in SEEDS):6.1f}   loss "
              f"{st.mean(P.ploss(v[s], '1') for s in SEEDS):.3f}   late acc {st.mean(P.late(v[s]['acc']) for s in SEEDS):.2f}"
              + (f"   ({div} diverged)" if div else ""))
    o, d = R["ours+sleaky+er"], R["sleaky"]
    ds = [P.pscore(o[s], "1") - P.pscore(d[s], "1") for s in SEEDS]
    dl = [P.ploss(d[s], "1") - P.ploss(o[s], "1") for s in SEEDS]
    print(f"  ours minus Smooth-Leaky: score {B.fmt(ds)}")
    print(f"                           loss  {B.fmt(dl)}   (theirs minus ours; positive = ours better)")
    print("\nREADING: the replication " + ("SUPPORTS" if B.interval(ds)[0] > 0 else "does NOT support")
          + " \"more trainable than Smooth-Leaky at the end\" (probe score, seeds 20-29)"
          + f"; on the loss: {'above zero' if B.interval(dl)[0] > 0 else 'not above zero'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        print(f"  {CELL[0]} {CELL[1]}: " + ", ".join(NAMES) + f"   runs: {len(jobs())} (seeds 20-29)")
        return
    if not a.report:
        js = jobs()
        bad = [j for j in js if P.crashed(j[2])]
        todo = [j for j in js if not os.path.exists(j[2]) and j not in bad]
        print(f"REPLICATION: {len(js)} runs, {len(js) - len(todo) - len(bad)} done, {len(bad)} crashed (not retried), "
              f"{len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(P.run, todo))
    report()


if __name__ == "__main__":
    main()
