"""
Warm-start follow-up (pre-registered here, before any of its runs; added after warmstart_study.py's results were seen).

Why. warmstart_study.py (seeds 0-4) left three gaps, all reported as they came out:
  1. (b) for our method: its warm-start penalty was near zero (+0.05) against dense's +1.56, but the difference was not
     significant (+1.51, -0.04 to +3.06, 4/5 seeds).
  2. Grid edges: dense and our method chose shrink 0.2 for S&P, and the extended version learning rate 0.3 -- both
     already one-step extensions, so stronger settings were never tried.
  3. Dense was size-matched (width 30). A full-size dense network (width 256, 10x the weights, the network a practitioner
     would use) was not tested, so it is unknown whether a normal-sized network has a larger warm-start penalty than ours,
     and whether our warm-started network matches a full-size one retrained from scratch.

PART 1, GRID EDGES (added after the results; labelled as such). For every arm whose selected setting lies at an edge that
was itself an extension, one more step beyond it on the tuning seeds 100-102: learning rate 0.3 -> 1.0 (0.003 -> 0.001),
shrink 0.2 -> 0.1 (0.9 -> 0.95), noise 3e-2 -> 1e-1 (3e-4 -> 1e-4). If a method's warm learning rate changes, its S&P grid
is re-run at the new rate (with both extension rules). Arms whose selection changes are re-run on seeds 0-4.
PART 2, FULL-SIZE DENSE ("densefull"): dense with L2 (same L2 as the size-matched dense) at width 256, tuned exactly as
the other arms (learning rate, then S&P, with both extension rules), then all three modes on seeds 0-4.
PART 3, REPLICATION OF (b) on ten new seeds 5-14, analysed on their own: modes fresh and warm for dense, densefull, ours and
ext, at the selected settings after part 1. 80 runs.

READING (fixed now):
  PRIMARY  on seeds 5-14: our method's warm-start penalty (fresh - warm) is smaller than size-matched dense's:
           (dense penalty - our penalty), 95% t-interval above zero. Robust check, fixed in advance: exact two-sided sign
           test on the same paired differences, p < 0.05.
  ALSO, same test: the extended version against dense; both against full-size dense (seeds 5-14).
  ALSO, seeds 0-4: (a) with the settings after part 1 (ours-snp minus dense-snp); and the practical question, our method
           (warm, and with S&P) minus full-size dense retrained from scratch.
Whatever comes out is reported in the appendix next to warmstart_study.py's results.

  python warmstart_followup.py --plan
  python warmstart_followup.py --lanes 8
  python warmstart_followup.py --report
"""
import argparse, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import warmstart_study as W
from probe_rep2_study import sign_test

METHODS = ["dense", "densefull", "ours", "ext"]
REP = list(range(5, 15))
EXT2_LR = {0.3: 1.0, 0.003: 0.001}
EXT2_SHRINK = {0.2: 0.1, 0.9: 0.95}
EXT2_NOISE = {3e-2: 1e-1, 3e-4: 1e-4}

_base = W.base_command


def base_command(method, seed, out):
    if method == "densefull":
        return _base("dense", seed, out) + ["--width", "256"]     # last --width wins
    return _base(method, seed, out)


W.base_command = base_command                                    # W.command builds every argv through this


# ------------------------------------------------------------------------------------------------ grids, both extension rules
def lr_cfgs(m, mode):
    cfgs = W.lr_cfgs(m, mode)                                    # base grid + first extension
    b = W.best(m, mode, cfgs, "L")
    if b is not None and b[1]["lr"] in EXT2_LR:
        cfgs = cfgs + [{"lr": EXT2_LR[b[1]["lr"]]}]
    return cfgs


def lr_best(m, mode):
    b = W.best(m, mode, lr_cfgs(m, mode), "L")
    return None if b is None else b[1]["lr"]


def snp_cfgs(m):
    lr = lr_best(m, "warm")
    if lr is None:
        return None
    cfgs = [{"lr": lr, "shrink": s, "noise": n} for s in W.SHRINKS for n in W.NOISES]
    for ext in (({"shrink": W.SHRINK_EXT}, {"noise": W.NOISE_EXT}), ({"shrink": EXT2_SHRINK}, {"noise": EXT2_NOISE})):
        b = W.best(m, "snp", cfgs, "S")
        if b is None:
            return cfgs
        for rule in ext:
            (k, table), = rule.items()
            v = b[1][k]
            if v in table:
                c = dict(b[1], **{k: table[v]})
                if c not in cfgs:
                    cfgs = cfgs + [c]
    return cfgs


def selected(m, mode):
    if mode == "snp":
        cfgs = snp_cfgs(m)
        b = None if cfgs is None else W.best(m, "snp", cfgs, "S")
        return None if b is None else b[1]
    lr = lr_best(m, mode)
    return None if lr is None else {"lr": lr}


# ------------------------------------------------------------------------------------------------ jobs
def tune_jobs():
    out = []
    for m in METHODS:
        for mode in ("fresh", "warm"):
            out += [(m, mode, c, s, W.path(m, mode, c, s, "L")) for c in lr_cfgs(m, mode) for s in W.TUNE]
        out += [(m, "snp", c, s, W.path(m, "snp", c, s, "S")) for c in (snp_cfgs(m) or []) for s in W.TUNE]
    return out


def eval_jobs(seeds, modes, stage):
    out = []
    for m in METHODS:
        for mode in modes:
            c = selected(m, mode)
            if c is not None:
                out += [(m, mode, c, s, W.path(m, mode, c, s, stage)) for s in seeds]
    return out


def main_run(lanes):
    for i in range(6):          # each pass adds the runs the previous one made decidable (grids, then extensions)
        js = tune_jobs()
        if all(os.path.exists(j[4]) or W.crashed(j[4]) for j in js):
            break
        W.run_all(js, lanes, f"TUNING pass {i + 1} (seeds 100-102)")
    W.run_all(eval_jobs(W.EVAL, W.MODES, "E"), lanes, "EVALUATION, seeds 0-4 (new or changed settings)")
    W.run_all(eval_jobs(REP, ["fresh", "warm"], "R"), lanes, "REPLICATION of (b), seeds 5-14")


# ------------------------------------------------------------------------------------------------ report
def vals(m, mode, seeds, stage):
    c = selected(m, mode)
    if c is None:
        return None
    ps = [W.path(m, mode, c, s, stage) for s in seeds]
    return [W.final(p) for p in ps] if all(os.path.exists(p) for p in ps) else None


def report():
    print("WARM-START FOLLOW-UP")
    print("\nSelected settings (after part 1; * = changed from warmstart_study.py):")
    for m in METHODS:
        for mode in W.MODES:
            c, old = selected(m, mode), (W.selected(m, mode) if m != "densefull" else None)
            mark = "*" if (m != "densefull" and c != old) else " "
            print(f"  {mark} {m + ' ' + mode:16s} {W.tag(c) if c else 'not complete'}")
    V = {(m, mode): vals(m, mode, W.EVAL, "E") for m in METHODS for mode in W.MODES}
    print("\nSeeds 0-4, final test %:")
    for (m, mode), v in V.items():
        print(f"  {m + ' ' + mode:16s} " + (f"{st.mean(v):6.2f} +- {st.stdev(v):4.2f}" if v else "not complete"))

    def d(A, x, y):
        return None if A[x] is None or A[y] is None else [a - b for a, b in zip(A[x], A[y])]
    for label, x, y in (("(a) ours-snp minus dense-snp", ("ours", "snp"), ("dense", "snp")),
                        ("(a) ext-snp minus dense-snp", ("ext", "snp"), ("dense", "snp")),
                        ("ours-warm minus densefull-fresh", ("ours", "warm"), ("densefull", "fresh")),
                        ("ours-snp minus densefull-fresh", ("ours", "snp"), ("densefull", "fresh")),
                        ("ext-warm minus densefull-fresh", ("ext", "warm"), ("densefull", "fresh")),
                        ("ext-snp minus densefull-fresh", ("ext", "snp"), ("densefull", "fresh")),
                        ("densefull penalty (fresh - warm)", ("densefull", "fresh"), ("densefull", "warm"))):
        v = d(V, x, y)
        print(f"  {label:36s} " + (B.fmt(v) if v else "not complete"))

    R = {(m, mode): vals(m, mode, REP, "R") for m in METHODS for mode in ("fresh", "warm")}
    print("\nREPLICATION, seeds 5-14 (analysed alone): warm-start penalty = fresh - warm")
    if any(v is None for v in R.values()):
        print("  not complete")
        return
    pen = {m: d(R, (m, "fresh"), (m, "warm")) for m in METHODS}
    for m in METHODS:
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
    print("\nREADING (seeds 5-14):")
    print(f"  PRIMARY, our method's penalty smaller than dense's: "
          f"{'YES (t-interval above zero)' if verdict[0] else 'not shown (t-interval includes zero)'}; "
          f"robust sign test: {'significant' if verdict[1] else 'not significant'}")


def plan():
    for m in METHODS:
        argv = W.command(m, "warm", {"lr": 0.03}, 0, "PLAN.json")
        print(f"  {m:9s}: " + " ".join(os.path.basename(x) if x.endswith(".py") else x for x in argv[1:]))
    t = tune_jobs()
    print(f"  tuning runs decidable now: {len(t)} ({sum(not os.path.exists(j[4]) for j in t)} new); more follow as "
          f"grids complete. Evaluation seeds 0-4: up to {len(METHODS) * 3 * 5}; replication seeds 5-14: "
          f"{len(METHODS) * 2 * len(REP)}")
    print(f"  warmstart_study.py results found: {sum(1 for j in t if os.path.exists(j[4]))} of the tuning runs")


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
