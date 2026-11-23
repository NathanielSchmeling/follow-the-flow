"""
Second replication of the end-of-training comparison with Smooth-Leaky, to settle the probe LOSS (pre-registered here,
before any run; added after probe_rep_study.py).

probe_rep_study.py (seeds 20-29) supported "more trainable than Smooth-Leaky at the end" on the probe score (10/10
seeds), but on the probe loss -- the metric of Lyle et al. -- ours led on 9 of 10 seeds without significance (+0.51,
-0.10 to +1.11), because Smooth-Leaky diverged on two seeds (a diverged run counts at chance, loss ln 10), which makes the
differences far from normally distributed. That result is reported as it came out; this is a separate, larger replication.

RUNS: twenty new seeds, 30-49, for ours + Smooth-Leaky + effective rank and for Smooth-Leaky on convolutional
random-label CIFAR-10, at the settings of probe_study.py, with the probe. 40 runs.
READING (fixed now), on seeds 30-49 ALONE:
  primary   probe LOSS at the end, Smooth-Leaky minus ours (positive = ours more trainable): 95% t-interval above zero
  robust    the exact two-sided sign test on the same paired differences (how many seeds ours wins), p < 0.05 -- fixed
            in advance because diverged runs make the t-interval's normality assumption doubtful
  also      the probe score, reported the same way
Whatever comes out is reported next to the two earlier studies.

  python probe_rep2_study.py --plan
  python probe_rep2_study.py --lanes 8
  python probe_rep2_study.py --report
"""
import argparse, json, math, os, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import probe_study as P

CELL = ("cnn", "rlcifar")
SEEDS = list(range(30, 50))
NAMES = ["ours+sleaky+er", "sleaky"]


def sign_test(d):
    """exact two-sided sign test; ties (zero differences) dropped"""
    w = sum(1 for x in d if x > 0)
    n = sum(1 for x in d if x != 0)
    k = max(w, n - w)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
    return w, n, p


def jobs():
    ms = P.methods(*CELL)
    return [(f"{CELL[0]} {CELL[1]} {n} seed {s}", ms[n][0](s, P.path(*CELL, n, s)), P.path(*CELL, n, s))
            for n in NAMES for s in SEEDS]


def load(n):
    v = {s: json.load(open(P.path(*CELL, n, s))) for s in SEEDS if os.path.exists(P.path(*CELL, n, s))}
    return v if len(v) == len(SEEDS) else None


def report():
    R = {n: load(n) for n in NAMES}
    print("SECOND REPLICATION: CNN random-label CIFAR-10, probe at the end of training, seeds 30-49")
    if any(v is None for v in R.values()):
        print("  not complete")
        return
    for n, v in R.items():
        div = sum(1 for s in SEEDS if "1" not in v[s].get("probe", {}))
        print(f"  {n:16s} score {st.mean(P.pscore(v[s], '1') for s in SEEDS):6.1f}   loss "
              f"{st.mean(P.ploss(v[s], '1') for s in SEEDS):.3f}   late acc {st.mean(P.late(v[s]['acc']) for s in SEEDS):.2f}"
              + (f"   ({div} diverged)" if div else ""))
    o, d = R["ours+sleaky+er"], R["sleaky"]
    dl = [P.ploss(d[s], "1") - P.ploss(o[s], "1") for s in SEEDS]
    ds = [P.pscore(o[s], "1") - P.pscore(d[s], "1") for s in SEEDS]
    wl, nl, pl = sign_test(dl)
    ws, ns, ps = sign_test(ds)
    print(f"  loss  (Smooth-Leaky minus ours): {B.fmt(dl)}   sign test {wl}/{nl} seeds, p = {pl:.2g}")
    print(f"  score (ours minus Smooth-Leaky): {B.fmt(ds)}   sign test {ws}/{ns} seeds, p = {ps:.2g}")
    t_ok, s_ok = B.interval(dl)[0] > 0, pl < 0.05
    print("\nREADING (seeds 30-49):")
    print(f"  primary, probe loss t-interval: {'ABOVE ZERO -- ours more trainable' if t_ok else 'not above zero'}")
    print(f"  robust, sign test on the loss:  {'SIGNIFICANT -- ours more trainable' if s_ok else 'not significant'}")
    print(f"  probe score: t-interval {'above zero' if B.interval(ds)[0] > 0 else 'not above zero'}, "
          f"sign test p = {ps:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        print(f"  {CELL[0]} {CELL[1]}: " + ", ".join(NAMES) + f"   runs: {len(jobs())} (seeds 30-49)")
        return
    if not a.report:
        js = jobs()
        bad = [j for j in js if P.crashed(j[2])]
        todo = [j for j in js if not os.path.exists(j[2]) and j not in bad]
        print(f"SECOND REPLICATION: {len(js)} runs, {len(js) - len(todo) - len(bad)} done, {len(bad)} crashed "
              f"(not retried), {len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(P.run, todo))
    report()


if __name__ == "__main__":
    main()
