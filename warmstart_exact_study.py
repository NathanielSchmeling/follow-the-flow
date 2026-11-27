"""
The warm-start appendix at an exact budget (pre-registered here, before any of its runs; after exact_confirm_study.py).

Why: warmstart_study.py and warmstart_followup.py ran our method and the extended version with unit resets, whose
connection count drifted upward (budget_drift.py). This repeats both studies, unchanged in design, with every sparse run
held at exactly its budget after every step (--exact_budget --trim_every_step):
  ours   the base method at its exact-budget MLP label-shuffled CIFAR-10 setting (exact_tuning/selected.json)
  ext    the extended version at its exact-budget setting (exact_confirm_study.py, tuning T1)
  dense, densefull   L2 at width 30 (size-matched) and width 256 (10x the weights), as before
TUNING (seeds 100-102), as warmstart_followup.py with both extension rules: learning rate for fresh and warm, then
  shrink-and-perturb at the warm rate. Dense and full-size dense have no sparse mask, so their earlier tuning runs
  (warmstart2/) are reused unchanged; ours and ext are tuned again.
EVALUATION on fresh seeds, every arm re-run (dense included) so all comparisons are paired:
  seeds 65-69   all three modes (fresh, warm, snp) for every method
  seeds 70-79   fresh and warm for every method, analysed alone
READINGS (fixed now, as in the earlier two studies):
  PRIMARY   on seeds 70-79: our method's warm-start penalty (fresh - warm) is smaller than size-matched dense's:
            (dense penalty - our penalty), 95% t-interval above zero; robust check, exact two-sided sign test, p < 0.05
  ALSO      the same for ext, and both against full-size dense (seeds 70-79)
  ALSO      seeds 65-69: (a) ours-snp minus dense-snp and ext-snp minus dense-snp; each version (warm, and with S&P)
            minus full-size dense retrained from scratch
  BUDGET CHECK: every ours and ext run ends exactly at its budget.
Whatever comes out replaces the earlier warm-start results in the appendix.

  python warmstart_exact_study.py --plan
  python warmstart_exact_study.py --lanes 8
  python warmstart_exact_study.py --report
"""
import argparse, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import warmstart_study as W
import warmstart_followup as F
import exact_confirm_study as C
from probe_rep2_study import sign_test

ROOT, OLD_ROOT = "warmstart_exact", "warmstart2"
EVAL, REP = [65, 66, 67, 68, 69], list(range(70, 80))
ARCH, BENCH = "mlp", "lpcifar"

_dense_base = F._base                                          # warmstart_study's argv builder (dense is unchanged)


def base_command(method, seed, out):
    if method == "ours":
        return C.ours_argv(ARCH, BENCH, C.selected_base(ARCH, BENCH), seed, out, [])
    if method == "ext":
        e = C.sel_ext(ARCH, BENCH)
        if e is None:
            sys.exit("exact_confirm/: the extended version's exact-budget tuning is not complete")
        return C.ext_argv(ARCH, BENCH, e[1], seed, out, [])
    return _dense_base(method, seed, out)


def path(method, mode, cfg, seed, stage):
    root = OLD_ROOT if (method in ("dense", "densefull") and stage in ("L", "S")) else ROOT
    return os.path.join(root, stage, f"{method}_{mode}__{W.tag(cfg)}__s{seed}.json")


F._base = base_command                                         # F.base_command adds densefull's width on top of this
W.path = path
W.EVAL = EVAL
F.REP = REP


def main_run(lanes):
    for i in range(6):          # each pass adds the runs the previous one made decidable (grids, then extensions)
        js = F.tune_jobs()
        if all(os.path.exists(j[4]) or W.crashed(j[4]) for j in js):
            break
        W.run_all(js, lanes, f"TUNING pass {i + 1} (seeds 100-102)")
    W.run_all(F.eval_jobs(EVAL, W.MODES, "E"), lanes, "EVALUATION, seeds 65-69 (all modes)")
    W.run_all(F.eval_jobs(REP, ["fresh", "warm"], "R"), lanes, "EVALUATION, seeds 70-79 (fresh and warm)")


def budget_bad():
    bad = []
    for m in ("ours", "ext"):
        for mode in W.MODES:
            c = F.selected(m, mode)
            if c is None:
                continue
            seeds = EVAL + (REP if mode != "snp" else [])
            for s in seeds:
                for stage in ("E", "R"):
                    p = path(m, mode, c, s, stage)
                    if os.path.exists(p):
                        r = json.load(open(p))
                        if r.get("live") is None or r["live"] != r.get("budget"):
                            bad.append(f"{m} {mode} seed {s}")
    return bad


def report():
    print("WARM START AT AN EXACT BUDGET (MLP, CIFAR-10 in 10 chunks; test accuracy after the last chunk)")
    print("\nSelected settings (tuning seeds 100-102):")
    for m in F.METHODS:
        for mode in W.MODES:
            c = F.selected(m, mode)
            print(f"  {m + ' ' + mode:16s} {W.tag(c) if c else 'not complete'}")
    V = {(m, mode): F.vals(m, mode, EVAL, "E") for m in F.METHODS for mode in W.MODES}
    print("\nSeeds 65-69, final test %:")
    for (m, mode), v in V.items():
        print(f"  {m + ' ' + mode:16s} " + (f"{st.mean(v):6.2f} +- {st.stdev(v):4.2f}" if v else "not complete"))

    def d(A, x, y):
        return None if A.get(x) is None or A.get(y) is None else [a - b for a, b in zip(A[x], A[y])]
    pen0 = d(V, ("dense", "fresh"), ("dense", "warm"))
    print("\n  dense warm-start penalty (fresh - warm), seeds 65-69: " + (B.fmt(pen0) if pen0 else "not complete"))
    for label, x, y in (("(a) ours-snp minus dense-snp", ("ours", "snp"), ("dense", "snp")),
                        ("(a) ext-snp minus dense-snp", ("ext", "snp"), ("dense", "snp")),
                        ("ours-warm minus densefull-fresh", ("ours", "warm"), ("densefull", "fresh")),
                        ("ours-snp minus densefull-fresh", ("ours", "snp"), ("densefull", "fresh")),
                        ("ext-warm minus densefull-fresh", ("ext", "warm"), ("densefull", "fresh")),
                        ("ext-snp minus densefull-fresh", ("ext", "snp"), ("densefull", "fresh")),
                        ("densefull penalty (fresh - warm)", ("densefull", "fresh"), ("densefull", "warm"))):
        v = d(V, x, y)
        print(f"  {label:36s} " + (B.fmt(v) if v else "not complete"))

    R = {(m, mode): F.vals(m, mode, REP, "R") for m in F.METHODS for mode in ("fresh", "warm")}
    print("\nSeeds 70-79 (analysed alone): warm-start penalty = fresh - warm")
    if any(v is None for v in R.values()):
        print("  not complete")
    else:
        pen = {m: d(R, (m, "fresh"), (m, "warm")) for m in F.METHODS}
        for m in F.METHODS:
            print(f"  {m:10s} penalty {B.fmt(pen[m])}")
        print()
        verdict = None
        for m, ref in (("ours", "dense"), ("ext", "dense"), ("ours", "densefull"), ("ext", "densefull")):
            diff = [p - o for p, o in zip(pen[ref], pen[m])]
            w, n, p = sign_test(diff)
            ok = B.interval(diff)[0] > 0
            print(f"  {ref} penalty minus {m} penalty: {B.fmt(diff):48s} sign test {w}/{n}, p = {p:.2g}")
            if (m, ref) == ("ours", "dense"):
                verdict = (ok, p < 0.05)
        print("\nREADING (seeds 70-79):")
        print(f"  PRIMARY, our method's penalty smaller than dense's: "
              f"{'YES (t-interval above zero)' if verdict[0] else 'not shown (t-interval includes zero)'}; "
              f"robust sign test: {'significant' if verdict[1] else 'not significant'}")
    bad = budget_bad()
    print("\nBUDGET CHECK (ours, ext): " + ("every run ends exactly at its budget" if not bad else "MISMATCH: " + "; ".join(bad)))


def plan():
    for m in F.METHODS:
        argv = W.command(m, "warm", {"lr": 0.03}, 70, "PLAN.json")
        print(f"  {m:9s}: " + " ".join(os.path.basename(x) if x.endswith(".py") else x for x in argv[1:]))
    t = F.tune_jobs()
    reused = sum(1 for j in t if j[0] in ("dense", "densefull") and os.path.exists(j[4]))
    print(f"  tuning runs decidable now: {len(t)}, of which {reused} reused dense runs from {OLD_ROOT}/ "
          f"and {sum(not os.path.exists(j[4]) for j in t)} to run; more follow as grids complete")
    print(f"  evaluation seeds 65-69: up to {len(F.METHODS) * 3 * len(EVAL)}; seeds 70-79: {len(F.METHODS) * 2 * len(REP)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan()
        return
    if not a.report:
        main_run(a.lanes)
    report()


if __name__ == "__main__":
    main()
