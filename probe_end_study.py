"""
Trainability at the end of training, on fresh seeds (pre-registered; added after probe_study.py and probe_ext_study.py).

Why: those studies measured RETENTION, the probe at the end of training minus the probe at the start. That rewards a
method whose fresh network learns badly (on convolutional random-label CIFAR-10, L2 + effective rank starts at chance),
and it left one tie. The question that matters for plasticity is simpler: after a long stream of tasks, how well can the
network still learn something new? So this study compares the probe AT THE END of training directly, between methods.
Because the probe results on seeds 5-14 have been seen, everything here runs on fresh seeds 15-19, which no study has
used, on all five benchmarks and all methods of probe_study.py, at the same settings.

MEASURES at the end of training (the probe of probe.py: random labels for 500 fresh images, 10 passes, on a copy):
  primary    probe score, the mean accuracy over the 10 passes (higher = more trainable)
  secondary  probe loss over the last pass, the metric of Lyle et al. (2023) (lower = more trainable)
A run that diverged counts at chance (score 10%, loss ln 10).
READING (fixed now), for ours + Smooth-Leaky + effective rank, and separately for the final method:
  MORE TRAINABLE THAN EVERY DENSE METHOD AT THE END = on every benchmark, against every dense method, the paired
  difference over seeds 15-19 (95% t-interval) lies above zero (score: ours minus theirs; loss: theirs minus ours).
Reported whichever way it comes out; no further seeds will be added.

  python probe_end_study.py --plan
  python probe_end_study.py --lanes 8
  python probe_end_study.py --report
"""
import argparse, json, os, statistics as st, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import probe_study as P

SEEDS = [15, 16, 17, 18, 19]
OURS = ["ours+sleaky+er", "final"]


def jobs():
    out = []
    for a, b in P.BENCHES:
        for n, (mk, _) in P.methods(a, b).items():
            for s in SEEDS:
                p = P.path(a, b, n, s)
                out.append((f"{a} {b} {n} seed {s}", mk(s, p), p))
    return out


def load(a, b, n):
    v = {}
    for s in SEEDS:
        p = P.path(a, b, n, s)
        if os.path.exists(p):
            v[s] = json.load(open(p))
    return v if len(v) == len(SEEDS) else None


def report():
    verdict = {(o, m): [] for o in OURS for m in ("score", "loss")}
    for a, b in P.BENCHES:
        ms = P.methods(a, b)
        R = {n: load(a, b, n) for n in ms}
        print(f"\n[{a.upper()} {b}]  probe at the END of training (seeds 15-19)")
        print(f"  {'method':26s}{'score %':>9s}{'loss':>8s}{'late acc':>10s}")
        for n, v in R.items():
            if v is None:
                print(f"  {n:26s} not complete")
                continue
            div = sum(1 for s in SEEDS if "1" not in v[s].get("probe", {}))
            print(f"  {n:26s}{st.mean(P.pscore(v[s], '1') for s in SEEDS):9.1f}"
                  f"{st.mean(P.ploss(v[s], '1') for s in SEEDS):8.3f}"
                  f"{st.mean(P.late(v[s]['acc']) for s in SEEDS):10.2f}" + (f"  ({div} diverged)" if div else ""))
        for o in OURS:
            if R.get(o) is None:
                continue
            print(f"  {o} minus each dense method (score: ours - theirs; loss: theirs - ours; positive = ours better)")
            for n, (_, kind) in ms.items():
                if kind != "dense" or R.get(n) is None:
                    continue
                ds = [P.pscore(R[o][s], "1") - P.pscore(R[n][s], "1") for s in SEEDS]
                dl = [P.ploss(R[n][s], "1") - P.ploss(R[o][s], "1") for s in SEEDS]
                verdict[(o, "score")].append((f"{a} {b} vs {n}", B.interval(ds)[0] > 0))
                verdict[(o, "loss")].append((f"{a} {b} vs {n}", B.interval(dl)[0] > 0))
                print(f"    vs {n:22s} score {B.fmt(ds):44s} loss {B.fmt(dl)}")
    print("\nREADING (seeds 15-19)")
    for o in OURS:
        for m, label in (("score", "probe score (primary)"), ("loss", "Lyle et al. loss (secondary)")):
            rows = verdict[(o, m)]
            if not rows:
                continue
            miss = [c for c, good in rows if not good]
            print(f"  {o}, {label}: " + ("MORE TRAINABLE THAN EVERY DENSE METHOD AT THE END" if not miss else
                                         f"not shown more trainable than every dense method ({len(miss)} of {len(rows)} "
                                         "comparisons not above zero: " + "; ".join(miss) + ")"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for c in P.BENCHES:
            print(f"  {c[0]} {c[1]}: " + ", ".join(P.methods(*c)))
        print(f"runs: {len(jobs())} (seeds 15-19)")
        return
    if not a.report:
        js = jobs()
        bad = [j for j in js if P.crashed(j[2])]
        todo = [j for j in js if not os.path.exists(j[2]) and j not in bad]
        print(f"END-OF-TRAINING PROBE: {len(js)} runs, {len(js) - len(todo) - len(bad)} done, {len(bad)} crashed "
              f"(not retried), {len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(P.run, todo))
    report()


if __name__ == "__main__":
    main()
