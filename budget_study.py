"""
Equal-budget re-tuning of the dense baselines (supervised benchmarks).

Why: the final method was tuned in two stages -- broad grids on one seed (flow rewiring's grid, then the reset rate), then
a joint 3x3 grid (turnover x reset rate) on THREE seeds (100-102) -- while every dense baseline was tuned on a single grid
on one seed (100). A baseline picked on one seed can be represented by a setting that was lucky on that seed. The
fresh-seed confirmation (confirm_study.py, seeds 5-9) removes selection effects from the final method's numbers, but not
under-tuning of the baselines. Here every size-matched dense method gets the same two-stage tuning as the final method.

Protocol (fixed before any run):
  Methods: every size-matched dense method of the earlier studies -- MLP: l2, snp, cbp, l2init; CNN: bp, l2, snp, cbp,
  l2init. The final method is NOT re-run: its confirmation runs on seeds 5-9 are reused unchanged.
  STAGE A (seed 100), a broad grid per method, at least as many settings as the final method's one-seed stages:
    one setting (no learning rate tuned: MLP pmnist, rlmnist): 16 log-spaced values
    one setting + learning rate (MLP lpcifar, both CNN benchmarks): learning rate {0.01, 0.03, 0.1} x 5 values
    shrink-and-perturb: L2 x perturbation, 4 x 4 (or 3 x 2 x learning rate 3 = 18)
    plain backprop (CNN only, learning rate only): 9 log-spaced learning rates
  STAGE B (seeds 100, 101, 102), 9 settings around the stage-A best, like the final method's 3x3 joint grid:
    one setting: 9 values x 2^(k/4), k = -4..4 (with a tuned learning rate: setting x {1/2, 1, 2} x learning rate x
    {1/1.7, 1, 1.7}); shrink-and-perturb: L2 x {1/2, 1, 2} x perturbation x {1/3, 1, 3}; backprop: learning rate x 2^(k/4).
    One-step extension: a setting selected at the edge of its stage-B range adds one more step beyond it (3 seeds).
  SELECTION: each method's best stage-B setting by the mean over the three seeds; the best dense method of a benchmark is
  the method with the highest such mean (continual backprop is always run too).
  EVALUATION: the best dense method and continual backprop at their new settings on the confirmation seeds 5-9, compared
  with the final method's existing confirmation runs on the same seeds.
  READING (as in confirm_study.py): per benchmark, final method minus the re-tuned best dense method, paired over seeds
  (95% t-interval); pooled over the 25 benchmark-seed pairs; "works everywhere" = pooled interval above zero and no
  benchmark significantly below zero. Also reported: against re-tuned continual backprop, and the old baseline numbers.
  Reported whichever way it comes out.

Needs: data/mnist.pt, data/cifar10.pt, and confirm_study.py's results (confirm/) for the final method.

  python budget_study.py --plan              # number of runs per stage, nothing is run
  python budget_study.py --lanes 8           # everything (resumable)
  python budget_study.py --report
"""
import argparse, itertools, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = "budget"
BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar"), ("cnn", "rlcifar")]
SEED_A, SEEDS_B, CONFIRM = 100, [100, 101, 102], [5, 6, 7, 8, 9]
LR_A = [0.01, 0.03, 0.1]
METHODS = {"mlp": ["l2", "snp", "cbp", "l2init"], "cnn": ["bp", "l2", "snp", "cbp", "l2init"]}
KNOB = {"l2": "l2", "cbp": "replacement_rate", "l2init": "l2init"}            # single-setting methods
RANGE = {"l2": (1e-5, 1e-1), "replacement_rate": (1e-5, 3e-2), "l2init": (1e-5, 1.0)}
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
T95.update({k: 2.06 for k in range(20, 30)})


def r2(x):
    return float(f"{x:.2g}")


def logspace(lo, hi, n):
    return [r2(lo * (hi / lo) ** (i / (n - 1))) for i in range(n)]


def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


def tag(cfg):
    return "_".join(f"{k}{v:g}" for k, v in sorted(cfg.items()))


def uses_lr(arch, bench):
    return arch == "cnn" or bench == "lpcifar"


# ------------------------------------------------------------------------------------------------ grids
def stage_a(arch, bench, m):
    lr = uses_lr(arch, bench)
    if m == "bp":
        return [{"lr": v} for v in logspace(0.003, 0.3, 9)]
    if m == "snp":
        if lr:
            return grid(lr=LR_A, l2=[1e-3, 3e-3, 1e-2], perturb=[1e-5, 1e-4])
        return grid(l2=[3e-4, 1e-3, 3e-3, 1e-2], perturb=[1e-6, 1e-5, 1e-4, 1e-3])
    k = KNOB[m]
    if lr:
        return grid(lr=LR_A, **{k: logspace(*RANGE[k], 5)})
    return [{k: v} for v in logspace(*RANGE[k], 16)]


def steps(arch, bench, m):
    """(knob, factors) pairs varied in stage B"""
    q = [2 ** (k / 4) for k in range(-4, 5)]
    if m == "bp":
        return [("lr", q)]
    if m == "snp":
        return [("l2", [0.5, 1, 2]), ("perturb", [1 / 3, 1, 3])]
    if uses_lr(arch, bench):
        return [(KNOB[m], [0.5, 1, 2]), ("lr", [1 / 1.7, 1, 1.7])]
    return [(KNOB[m], q)]


def around(base, st_):
    axes = {k: [r2(base[k] * f) for f in fs] for k, fs in st_}
    return [dict(base, **dict(zip(axes, v))) for v in itertools.product(*axes.values())]


def extension(base, st_, best):
    """one more step beyond the edge for each knob selected at an edge of its stage-B range"""
    out = []
    for k, fs in st_:
        vals = [r2(base[k] * f) for f in fs]
        ratio = fs[-1] / fs[-2]
        if best[k] == max(vals):
            out.append(dict(best, **{k: r2(best[k] * ratio)}))
        elif best[k] == min(vals):
            out.append(dict(best, **{k: r2(best[k] / ratio)}))
    return [c for c in out if not (c.get("lr", 0) > 1)]


# ------------------------------------------------------------------------------------------------ paths
def path(arch, bench, m, cfg, seed, stage):
    return os.path.join(ROOT, f"{arch}_{bench}", stage, f"{m}__{tag(cfg)}__s{seed}.json")


def final_of(p):
    acc = json.load(open(p))["acc"]
    k = max(1, len(acc) // 10)
    return sum(acc[-k:]) / k * 100


def score(arch, bench, m, cfg, seeds, stage):
    ps = [path(arch, bench, m, cfg, s, stage) for s in seeds]
    return st.mean(final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def best_of(rows):
    rows = [r for r in rows if r[0] is not None]
    return max(rows, key=lambda r: r[0]) if rows else None


def a_best(arch, bench, m):
    cfgs = stage_a(arch, bench, m)
    rows = [(score(arch, bench, m, c, [SEED_A], "a"), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else best_of(rows)[1]


def b_cfgs(arch, bench, m, with_ext=True):
    b = a_best(arch, bench, m)
    if b is None:
        return None
    cfgs = around(b, steps(arch, bench, m))
    if not with_ext:
        return cfgs
    rows = [(score(arch, bench, m, c, SEEDS_B, "b"), c) for c in cfgs]
    if any(r[0] is None for r in rows):
        return cfgs
    ext = [c for c in extension(b, steps(arch, bench, m), best_of(rows)[1]) if c not in cfgs]
    return cfgs + ext


def b_best(arch, bench, m):
    cfgs = b_cfgs(arch, bench, m)
    if cfgs is None:
        return None
    rows = [(score(arch, bench, m, c, SEEDS_B, "b"), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else best_of(rows)


def best_dense(arch, bench):
    rows = {m: b_best(arch, bench, m) for m in METHODS[arch]}
    if any(v is None for v in rows.values()):
        return None
    return max(rows, key=lambda m: rows[m][0])


# ------------------------------------------------------------------------------------------------ running
def command(arch, bench, m, cfg, seed, out, extra):
    args = [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")]
    if arch == "mlp":
        import study
        return [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", m, "--seed", str(seed),
                "--out", out, "--verbose"] + study.BENCH[bench]["args"] \
            + ["--width", str(study.matched_width(study.BENCH[bench]["in_dim"], 1.0))] + args + extra
    import cnn_study as CS
    return [sys.executable, os.path.join(HERE, "cnn_expr.py"), "--method", CS.METHODS[m][0], "--seed", str(seed),
            "--out", out, "--verbose"] + CS.BENCH[bench] + CS.fixed_args(m) + args + extra


def run(job, extra):
    arch, bench, m, cfg, seed, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "budget_" + out.replace(os.sep, "_").replace(".json", ".txt"))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(command(arch, bench, m, cfg, seed, out, extra), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {final_of(out):.1f}%"


def run_all(jobs, lanes, extra, title):
    todo = [j for j in jobs if not os.path.exists(j[5])]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j, extra)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {j[2]} {tag(j[3])} seed {j[4]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def jobs_a():
    return [(a, b, m, c, SEED_A, path(a, b, m, c, SEED_A, "a"))
            for a, b in BENCHES for m in METHODS[a] for c in stage_a(a, b, m)]


def jobs_b(with_ext):
    out = []
    for a, b in BENCHES:
        for m in METHODS[a]:
            for c in b_cfgs(a, b, m, with_ext) or []:
                out += [(a, b, m, c, s, path(a, b, m, c, s, "b")) for s in SEEDS_B]
    return out


def jobs_eval():
    out = []
    for a, b in BENCHES:
        bd = best_dense(a, b)
        if bd is None:
            continue
        for m in dict.fromkeys([bd, "cbp"]):
            c = b_best(a, b, m)[1]
            out += [(a, b, m, c, s, path(a, b, m, c, s, "confirm")) for s in CONFIRM]
    return out


def plan():
    na = len(jobs_a())
    nb = sum(len(METHODS[a]) * 9 * len(SEEDS_B) for a, b in BENCHES)
    print(f"stage A: {na} runs (seed 100)")
    print(f"stage B: {nb} runs (9 settings x 3 seeds per method), plus up to "
          f"{sum(len(METHODS[a]) * 2 * len(SEEDS_B) for a, b in BENCHES)} for one-step extensions")
    print(f"evaluation: up to {len(BENCHES) * 2 * len(CONFIRM)} runs (best dense method + continual backprop, seeds 5-9)")
    for a, b in BENCHES:
        print(f"  {a} {b}: " + ", ".join(f"{m} {len(stage_a(a, b, m))}+27" for m in METHODS[a]))


def main_run(a, extra):
    run_all(jobs_a(), a.lanes, extra, "STAGE A (seed 100)")
    run_all(jobs_b(False), a.lanes, extra, "STAGE B (seeds 100-102)")
    run_all(jobs_b(True), a.lanes, extra, "STAGE B one-step extensions")
    run_all(jobs_eval(), a.lanes, extra, "EVALUATION on the confirmation seeds 5-9")


# ------------------------------------------------------------------------------------------------ report
def interval(d):
    h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def fmt(d):
    lo, hi = interval(d)
    return (f"{st.mean(d):+6.2f} [{lo:+.2f}, {hi:+.2f}], better on {sum(x > 0 for x in d)}/{len(d)}"
            + ("  excludes 0" if lo > 0 or hi < 0 else ""))


def confirm_runs(arch, bench, name):
    p = lambda s: os.path.join("confirm", f"{arch}_{bench}", f"{name}_seed{s}.json")
    return {s: final_of(p(s)) for s in CONFIRM if os.path.exists(p(s))}


def old_best_dense(arch, bench):
    names = [n for n in ["l2", "snp", "l2init", "bp"] if confirm_runs(arch, bench, n)]
    return names[0] if names else "cbp"


def report():
    pooled, pooled_cbp, verdicts = [], [], []
    for a, b in BENCHES:
        print(f"\n[{a.upper()} {b}]")
        for m in METHODS[a]:
            ab = a_best(a, b, m)
            bb = b_best(a, b, m)
            print(f"  {m:7s} stage A best: {tag(ab) if ab else '-'}   stage B best: "
                  + (f"{tag(bb[1])}  mean over seeds 100-102 {bb[0]:.2f}" if bb else "-"))
        bd = best_dense(a, b)
        ours = confirm_runs(a, b, "final")
        old = old_best_dense(a, b)
        oldv = confirm_runs(a, b, old)
        if not ours:
            print("  final method's confirmation runs not found (confirm/)")
            continue
        print(f"  seeds 5-9:  final method {st.mean(ours.values()):.2f}   old best dense ({old}) "
              + (f"{st.mean(oldv.values()):.2f}" if oldv else "-")
              + (f"   old cbp {st.mean(confirm_runs(a, b, 'cbp').values()):.2f}" if confirm_runs(a, b, 'cbp') else ""))
        if bd is None:
            print("  tuning incomplete")
            continue
        for m in dict.fromkeys([bd, "cbp"]):
            c = b_best(a, b, m)[1]
            v = {s: final_of(path(a, b, m, c, s, "confirm")) for s in CONFIRM
                 if os.path.exists(path(a, b, m, c, s, "confirm"))}
            if len(v) < len(CONFIRM):
                print(f"  re-tuned {m}: evaluation incomplete")
                continue
            d = [ours[s] - v[s] for s in CONFIRM if s in ours]
            lab = "re-tuned best dense" if m == bd else "re-tuned cbp"
            print(f"  {lab} ({m}, {tag(c)}): {st.mean(v.values()):.2f} ± {st.stdev(v.values()):.2f}   "
                  f"final - this: {fmt(d)}")
            if m == bd:
                pooled.append(d)
                verdicts.append((f"{a} {b}", interval(d)[1] < 0))
            if m == "cbp":
                pooled_cbp.append(d)
    if pooled:
        print("\nALL BENCHMARKS (seeds 5-9)")
        for lab, ds in (("final vs re-tuned best dense", pooled), ("final vs re-tuned continual backprop", pooled_cbp)):
            d = [x for dd in ds for x in dd]
            if len(d) > 1:
                print(f"  {lab:38s} {fmt(d)}  ({len(ds)} benchmarks)")
        if len(verdicts) == len(BENCHES):
            d = [x for dd in pooled for x in dd]
            below = [v[0] for v in verdicts if v[1]]
            ok = interval(d)[0] > 0 and not below
            print(f"\nREADING (as in confirm_study.py): {'WORKS EVERYWHERE' if ok else 'does not work everywhere'}"
                  f" (benchmarks significantly below the re-tuned best dense: {', '.join(below) or 'none'})")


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
