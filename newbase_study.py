"""
Three recent remedies as additional dense baselines on the supervised benchmarks (newbase.py): Randomized Smooth-Leaky
activations (sleaky), L2 with effective-rank regularization (l2er) and AdamO (adamo).

Why: the paper's claim is that the final method beats every tuned dense remedy at the same weight budget. Three 2026
papers propose new remedies; this study adds them under exactly the protocol of budget_study.py, so they get the same
tuning budget as every other dense baseline and as the final method.

Protocol (fixed before any run; identical to budget_study.py except for the methods):
  Networks: the size-matched dense networks of the earlier studies (MLP width from study.matched_width; CNN channel
  multiplier cnn_study.MULT). The final method is NOT re-run: its confirmation runs (confirm/, seeds 5-9) are reused.
  STAGE A (seed 100), a broad grid per method:
    sleaky  without a tuned learning rate (MLP pmnist, rlmnist): s {0.25, 0.6, 1.5, 4} x (l, u) {(0.01, 0.05),
            (0.3, 0.8), (0.5, 1.0), (0.7, 1.0)} = 16; with a tuned learning rate: lr {0.01, 0.03, 0.1} x s {0.6, 1.5}
            x (l, u) {(0.01, 0.05), (0.3, 0.8), (0.6, 1.0)} = 18 (the ranges of the paper's grid)
    l2er    without: L2 {3e-4, 1e-3, 3e-3, 1e-2} x beta {1e-4, 1e-3, 1e-2, 1e-1} = 16; with: lr {0.01, 0.03, 0.1} x
            L2 {1e-3, 3e-3, 1e-2} x beta {1e-3, 1e-2} = 18 (as shrink-and-perturb's two settings)
    adamo   every benchmark (Adam needs its own learning rate): lr {1e-4, 3e-4, 1e-3} x lambda {1e-3, 1e-2, 1e-1, 1,
            10} = 15
  STAGE B (seeds 100, 101, 102), 9 settings around the stage-A best: sleaky s x {1/2, 1, 2} x l x {1/2, 1, 1.5}
    (l capped at u); l2er L2 x {1/2, 1, 2} x beta x {1/3, 1, 3}; adamo lambda x {1/2, 1, 2} x lr x {1/1.7, 1, 1.7}.
    Where stage A tuned the learning rate, sleaky and l2er keep the stage-A rate (as shrink-and-perturb does).
    One-step extension at an edge, as in budget_study.py.
  SELECTION: each new method's best stage-B setting (mean over seeds 100-102). The best dense method of a benchmark is
    now chosen among ALL dense methods -- budget_study.py's re-tuned methods and the three new ones -- by the same
    stage-B mean.
  EVALUATION: all three new methods at their selected settings on the confirmation seeds 5-9.
  READING (as in budget_study.py): per benchmark, final method minus the best dense method (old or new), paired over
    seeds, 95% t-interval; pooled over the 25 benchmark-seed pairs; "works everywhere" = pooled interval above zero and
    no benchmark significantly below zero. Also reported: final minus each new method. Reported whichever way it
    comes out.

Needs: data/mnist.pt, data/cifar10.pt, confirm/ (final method) and budget/ (the re-tuned dense baselines).

  python newbase_study.py --plan
  python newbase_study.py --lanes 8
  python newbase_study.py --report
"""
import argparse, itertools, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B

ROOT = "newbase"
NEW = ["sleaky", "l2er", "adamo"]
BENCHES, SEED_A, SEEDS_B, CONFIRM = B.BENCHES, B.SEED_A, B.SEEDS_B, B.CONFIRM


def pairs_grid(lr, s, pairs):
    out = []
    for v in itertools.product(lr or [None], s, pairs):
        c = {"sl_s": v[1], "sl_l": v[2][0], "sl_u": v[2][1]}
        if v[0] is not None:
            c["lr"] = v[0]
        out.append(c)
    return out


def stage_a(arch, bench, m):
    lr = B.uses_lr(arch, bench)
    if m == "sleaky":
        if lr:
            return pairs_grid(B.LR_A, [0.6, 1.5], [(0.01, 0.05), (0.3, 0.8), (0.6, 1.0)])
        return pairs_grid(None, [0.25, 0.6, 1.5, 4], [(0.01, 0.05), (0.3, 0.8), (0.5, 1.0), (0.7, 1.0)])
    if m == "l2er":
        if lr:
            return B.grid(lr=B.LR_A, l2=[1e-3, 3e-3, 1e-2], er=[1e-3, 1e-2])
        return B.grid(l2=[3e-4, 1e-3, 3e-3, 1e-2], er=[1e-4, 1e-3, 1e-2, 1e-1])
    return B.grid(lr=[1e-4, 3e-4, 1e-3], iso=[1e-3, 1e-2, 1e-1, 1.0, 10.0])


def steps(m):
    return {"sleaky": [("sl_s", [0.5, 1, 2]), ("sl_l", [0.5, 1, 1.5])],
            "l2er": [("l2", [0.5, 1, 2]), ("er", [1 / 3, 1, 3])],
            "adamo": [("iso", [0.5, 1, 2]), ("lr", [1 / 1.7, 1, 1.7])]}[m]


def fix(cfgs):
    out = []
    for c in cfgs:
        if "sl_l" in c:
            c = dict(c, sl_l=min(c["sl_l"], c["sl_u"]))
        if c not in out:
            out.append(c)
    return out


def path(arch, bench, m, cfg, seed, stage):
    return os.path.join(ROOT, f"{arch}_{bench}", stage, f"{m}__{B.tag(cfg)}__s{seed}.json")


def log_of(out):
    return os.path.join("logs", "newbase_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def crashed(out):
    """the run ended with a Python error (no result file, a traceback in its log)"""
    if os.path.exists(out) or not os.path.exists(log_of(out)):
        return False
    with open(log_of(out)) as f:
        return "Traceback" in f.read()


def score(arch, bench, m, cfg, seeds, stage):
    """mean final accuracy over seeds; -inf if a run crashed (a failed setting that cannot be selected);
    None while runs are missing"""
    ps = [path(arch, bench, m, cfg, s, stage) for s in seeds]
    if any(crashed(p) for p in ps):
        return float("-inf")
    return st.mean(B.final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def a_best(arch, bench, m):
    rows = [(score(arch, bench, m, c, [SEED_A], "a"), c) for c in stage_a(arch, bench, m)]
    return None if any(r[0] is None for r in rows) else B.best_of(rows)[1]


def b_cfgs(arch, bench, m, with_ext=True):
    b = a_best(arch, bench, m)
    if b is None:
        return None
    cfgs = fix(B.around(b, steps(m)))
    if not with_ext:
        return cfgs
    rows = [(score(arch, bench, m, c, SEEDS_B, "b"), c) for c in cfgs]
    if any(r[0] is None for r in rows):
        return cfgs
    ext = [c for c in fix(B.extension(b, steps(m), B.best_of(rows)[1])) if c not in cfgs]
    return cfgs + ext


def b_best(arch, bench, m):
    cfgs = b_cfgs(arch, bench, m)
    if cfgs is None:
        return None
    rows = [(score(arch, bench, m, c, SEEDS_B, "b"), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else B.best_of(rows)


def best_dense_all(arch, bench):
    """(name, is_new, stage-B mean) of the best dense method among budget_study.py's and the new ones"""
    rows = [(m, False, B.b_best(arch, bench, m)) for m in B.METHODS[arch]] + [(m, True, b_best(arch, bench, m))
                                                                             for m in NEW]
    if any(r[2] is None for r in rows):
        return None
    m, new, v = max(rows, key=lambda r: r[2][0])
    return m, new, v[0]


# ------------------------------------------------------------------------------------------------ running
def command(arch, bench, m, cfg, seed, out, extra):
    args = [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")]
    if arch == "mlp":
        import study
        return [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", m, "--seed", str(seed),
                "--out", out, "--verbose"] + study.BENCH[bench]["args"] \
            + ["--width", str(study.matched_width(study.BENCH[bench]["in_dim"], 1.0))] + args + extra
    import cnn_study as CS
    return [sys.executable, os.path.join(HERE, "cnn_expr.py"), "--method", m, "--seed", str(seed), "--out", out,
            "--verbose"] + CS.BENCH[bench] + ["--width_mult", f"{CS.MULT:g}"] + args + extra


def run(job, extra):
    arch, bench, m, cfg, seed, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = log_of(out)
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(command(arch, bench, m, cfg, seed, out, extra), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.1f}%"


def run_all(jobs, lanes, extra, title):
    bad = [j for j in jobs if crashed(j[5])]
    todo = [j for j in jobs if not os.path.exists(j[5]) and j not in bad]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo) - len(bad)} done, {len(bad)} crashed (not retried), "
          f"{len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j, extra)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {j[2]} {B.tag(j[3])} seed {j[4]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def jobs_a():
    return [(a, b, m, c, SEED_A, path(a, b, m, c, SEED_A, "a")) for a, b in BENCHES for m in NEW
            for c in stage_a(a, b, m)]


def jobs_b(with_ext):
    out = []
    for a, b in BENCHES:
        for m in NEW:
            for c in b_cfgs(a, b, m, with_ext) or []:
                out += [(a, b, m, c, s, path(a, b, m, c, s, "b")) for s in SEEDS_B]
    return out


def jobs_eval():
    out = []
    for a, b in BENCHES:
        for m in NEW:
            bb = b_best(a, b, m)
            if bb is not None:
                out += [(a, b, m, bb[1], s, path(a, b, m, bb[1], s, "confirm")) for s in CONFIRM]
    return out


def plan():
    na = len(jobs_a())
    nb = len(BENCHES) * len(NEW) * 9 * len(SEEDS_B)
    print(f"stage A: {na} runs (seed 100)")
    print(f"stage B: {nb} runs, plus up to {len(BENCHES) * len(NEW) * 2 * len(SEEDS_B)} for one-step extensions")
    print(f"evaluation: {len(BENCHES) * len(NEW) * len(CONFIRM)} runs (seeds 5-9)")
    for a, b in BENCHES:
        print(f"  {a} {b}: " + ", ".join(f"{m} {len(stage_a(a, b, m))}+27" for m in NEW))
    missing = [f"{a}_{b}" for a, b in BENCHES if not B.confirm_runs(a, b, "final")]
    print("final method's confirmation runs (confirm/): " + ("found" if not missing else f"MISSING for {missing}"))
    old = [f"{a}_{b}" for a, b in BENCHES if B.best_dense(a, b) is None]
    print("budget_study.py results (budget/): " + ("found" if not old else f"MISSING for {old}"))


def main_run(a, extra):
    run_all(jobs_a(), a.lanes, extra, "STAGE A (seed 100)")
    run_all(jobs_b(False), a.lanes, extra, "STAGE B (seeds 100-102)")
    run_all(jobs_b(True), a.lanes, extra, "STAGE B one-step extensions")
    run_all(jobs_eval(), a.lanes, extra, "EVALUATION on the confirmation seeds 5-9")


# ------------------------------------------------------------------------------------------------ report
def conf(arch, bench, m, new):
    if new:
        bb = b_best(arch, bench, m)
        p = lambda s: path(arch, bench, m, bb[1], s, "confirm")
    else:
        bb = B.b_best(arch, bench, m)
        p = lambda s: B.path(arch, bench, m, bb[1], s, "confirm")
    v = {s: B.final_of(p(s)) for s in CONFIRM if os.path.exists(p(s))}
    return (v if len(v) == len(CONFIRM) else None), bb


def report():
    pooled, verdicts, per_new = [], [], {m: [] for m in NEW}
    for a, b in BENCHES:
        print(f"\n[{a.upper()} {b}]")
        for m in NEW:
            ab, bb = a_best(a, b, m), b_best(a, b, m)
            print(f"  {m:7s} stage A best: {B.tag(ab) if ab else '-'}   stage B best: "
                  + (f"{B.tag(bb[1])}  mean over seeds 100-102 {bb[0]:.2f}" if bb else "-"))
        bad = [p for p in [j[5] for j in jobs_a() + jobs_b(True) if j[0] == a and j[1] == b] if crashed(p)]
        for p in bad:
            print(f"  CRASHED (setting counted as failed, not selectable): {os.path.basename(p)}  see {log_of(p)}")
        old = B.best_dense(a, b)
        if old:
            print(f"  re-tuned best dense of budget_study.py: {old} (stage-B mean {B.b_best(a, b, old)[0]:.2f})")
        ours = B.confirm_runs(a, b, "final")
        if not ours:
            print("  final method's confirmation runs not found (confirm/)")
            continue
        print(f"  seeds 5-9: final method {st.mean(ours.values()):.2f}")
        for m in NEW:
            v, bb = conf(a, b, m, True) if b_best(a, b, m) else (None, None)
            if v is None:
                print(f"    {m:7s} evaluation incomplete")
                continue
            d = [ours[s] - v[s] for s in CONFIRM]
            per_new[m].append(d)
            print(f"    {m:7s} ({B.tag(bb[1])}): {st.mean(v.values()):.2f} ± {st.stdev(v.values()):.2f}   "
                  f"final - this: {B.fmt(d)}")
        bd = best_dense_all(a, b)
        if bd is None:
            print("  tuning incomplete")
            continue
        v, bb = conf(a, b, bd[0], bd[1])
        if v is None:
            print(f"  best dense overall: {bd[0]} -- evaluation incomplete")
            continue
        d = [ours[s] - v[s] for s in CONFIRM]
        pooled.append(d)
        verdicts.append((f"{a} {b}", B.interval(d)[1] < 0))
        print(f"  BEST DENSE OVERALL: {bd[0]} ({'new' if bd[1] else 'budget_study.py'}; stage-B mean {bd[2]:.2f}), "
              f"seeds 5-9 {st.mean(v.values()):.2f}   final - this: {B.fmt(d)}")
    print("\nALL BENCHMARKS (seeds 5-9)")
    for m, ds in per_new.items():
        d = [x for dd in ds for x in dd]
        if len(d) > 1:
            print(f"  final vs {m:7s} {B.fmt(d)}  ({len(ds)} benchmarks)")
    if pooled:
        d = [x for dd in pooled for x in dd]
        print(f"  final vs best dense overall {B.fmt(d)}  ({len(pooled)} benchmarks)")
        if len(verdicts) == len(BENCHES):
            below = [v[0] for v in verdicts if v[1]]
            ok = B.interval(d)[0] > 0 and not below
            print(f"\nREADING: {'WORKS EVERYWHERE' if ok else 'does not work everywhere'} (benchmarks significantly "
                  f"below the best dense method: {', '.join(below) or 'none'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if a.plan:
        plan()
        return
    if not a.report:
        main_run(a, extra)
    report()


if __name__ == "__main__":
    main()
