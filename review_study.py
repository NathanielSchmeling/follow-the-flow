"""
Two experiments requested in review (pre-registered here, before any of their runs).

PART 1 -- WHAT THE FULL METHOD LOSES WHEN ONLY ITS REWIRING RULE CHANGES. The paper's ablations removed pieces from flow
rewiring without unit resets, on development seeds. Here the full method keeps everything -- architecture, density, L2,
unit resets, regrowth at random positions with small random weights, learning rate -- and only the withdrawal rule
changes:
  ours       flow (the final method at its selected settings, swap_study.final_cfg)
  static     no rewiring: the initial sparse mask is kept (unit resets still draw new incoming connections)
  random     withdraw mature connections at random            (--prune_random)
  magnitude  withdraw by |w|                                   (method set)
  wg         withdraw by |w * g|                               (method grad-dst)
Because rewiring and unit resets share a forgetting budget, each rewiring variant gets its turnover tuned on seeds
100-102: {zeta/3, zeta, 3 zeta} around our selected zeta, one step further (x3 or /3) if the best lies at an edge. Its other
settings stay ours. All five benchmarks (MLP permuted MNIST, random-label MNIST, label-shuffled CIFAR-10; CNN
label-shuffled and random-label CIFAR-10).

PART 2 -- THE FIRST-LAYER VARIANT ON FRESH SEEDS. On permuted MNIST, scoring the first layer without the input-activity
term (--first_score noinput) recovered +0.9 points on the tuning seeds only (pmnist_screen.py). Here it runs, without any
re-tuning, for our method and for the extended version (er_followup_study.py) on the three MLP benchmarks (the CNN's
first layer is dense), with L2 + effective rank (the best dense method on permuted MNIST) as the reference there.

EVALUATION for both parts: seeds 50-54, which no study has used; our method and the extended version are re-run on them
so that every comparison is paired.
READING (fixed now):
  P1-a  rewiring matters:     ours minus static, pooled over the five benchmarks with a hierarchical bootstrap
                              (benchmarks, then seeds, resampled): 95% interval above zero
  P1-b  the flow score matters: ours minus random, minus magnitude and minus wg, each the same way
        Per-benchmark paired t-intervals are reported for each; a benchmark where a variant is significantly better
        than ours is reported as such.
  P2    adopt the first-layer variant (for a version) only if, on seeds 50-54, permuted MNIST improves (t-interval above
        zero) and no MLP benchmark is significantly worse. Also reported: each version, with and without the variant,
        minus L2 + effective rank on permuted MNIST.
Whatever comes out is reported in the paper.

  python review_study.py --plan
  python review_study.py --lanes 8
  python review_study.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import stats_extra as X

ROOT = "review"
BENCHES = B.BENCHES
MLP = [b for b in BENCHES if b[0] == "mlp"]
TUNE = [100, 101, 102]
EVAL = [50, 51, 52, 53, 54]
VARIANTS = {"static": ("static", []), "random": ("set", ["--prune_random"]), "magnitude": ("set", []),
            "wg": ("grad-dst", [])}
REWIRING = ["random", "magnitude", "wg"]


# ------------------------------------------------------------------------------------------------ commands
def ours_argv(arch, bench, seed, out):
    import swap_study as S
    if S.final_cfg(arch, bench) is None:
        sys.exit(f"confirm/{arch}_{bench}: the final method's settings were not found")
    return S.command(arch, bench, "l2er", {}, seed, out, [])


def ext_argv(arch, bench, seed, out):
    import er_followup_study as E
    bb = E.b_best(arch, bench, "sl+er")
    if bb is None:
        sys.exit(f"erfollow/{arch}_{bench}: the extended version's settings were not found")
    return E.arm_command(arch, bench, "sl+er", bb[1], seed, out, [])


def l2er_argv(arch, bench, seed, out):
    import newbase_study as N
    bb = N.b_best(arch, bench, "l2er")
    if bb is None:
        sys.exit(f"newbase/{arch}_{bench}: L2 + effective rank settings were not found")
    return N.command(arch, bench, "l2er", bb[1], seed, out, [])


def base_zeta(arch, bench):
    argv = ours_argv(arch, bench, 0, "x.json")
    z = [argv[i + 1] for i, t in enumerate(argv[:-1]) if t == "--zeta"]
    return float(z[-1]) if z else 0.05                     # 0.05: the default of both experiment scripts


def with_method(argv, method):
    i = argv.index("--method")
    return argv[:i + 1] + [method] + argv[i + 2:]


def command(arch, bench, arm, zeta, seed, out):
    if arm == "ours":
        return ours_argv(arch, bench, seed, out)
    if arm == "ours+noinput":
        return ours_argv(arch, bench, seed, out) + ["--first_score", "noinput"]
    if arm == "ext":
        return ext_argv(arch, bench, seed, out)
    if arm == "ext+noinput":
        return ext_argv(arch, bench, seed, out) + ["--first_score", "noinput"]
    if arm == "l2er":
        return l2er_argv(arch, bench, seed, out)
    method, extra = VARIANTS[arm]
    argv = with_method(ours_argv(arch, bench, seed, out), method) + extra
    return argv + (["--zeta", f"{zeta:g}"] if zeta is not None else [])


# ------------------------------------------------------------------------------------------------ files
def path(arch, bench, arm, zeta, seed, stage):
    z = "" if zeta is None else f"__zeta{zeta:g}"
    return os.path.join(ROOT, f"{arch}_{bench}", stage, f"{arm}{z}__s{seed}.json")


def log_of(out):
    return os.path.join("logs", "review_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def crashed(out):
    if os.path.exists(out) or not os.path.exists(log_of(out)):
        return False
    with open(log_of(out)) as f:
        return "Traceback" in f.read()


def score(arch, bench, arm, zeta):
    ps = [path(arch, bench, arm, zeta, s, "tune") for s in TUNE]
    if any(crashed(p) for p in ps):
        return float("-inf")                                   # a crashed setting counts as failed
    return st.mean(B.final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def zetas(arch, bench, arm):
    z0 = base_zeta(arch, bench)
    grid = [z0 / 3, z0, z0 * 3]
    rows = [(score(arch, bench, arm, z), z) for z in grid]
    if any(r[0] is None for r in rows):
        return grid
    best = max(rows)[1]
    if best == grid[0]:
        grid = [z0 / 9] + grid
    elif best == grid[-1] and z0 * 9 <= 0.9:
        grid = grid + [z0 * 9]
    return grid


def selected_zeta(arch, bench, arm):
    grid = zetas(arch, bench, arm)
    rows = [(score(arch, bench, arm, z), z) for z in grid]
    return None if any(r[0] is None for r in rows) else max(rows)[1]


# ------------------------------------------------------------------------------------------------ running
def run(job):
    arch, bench, arm, zeta, seed, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(command(arch, bench, arm, zeta, seed, out), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.2f}%"


def run_all(jobs, lanes, title):
    bad = [j for j in jobs if crashed(j[5])]
    todo = [j for j in jobs if not os.path.exists(j[5]) and j not in bad]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo) - len(bad)} done, {len(bad)} failed (not retried), "
          f"{len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j)
        n[0] += 1
        z = "" if j[3] is None else f" zeta {j[3]:g}"
        print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {j[2]}{z} seed {j[4]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def tune_jobs():
    return [(a, b, arm, z, s, path(a, b, arm, z, s, "tune")) for a, b in BENCHES for arm in REWIRING
            for z in zetas(a, b, arm) for s in TUNE]


def eval_arms(a, b):
    arms = [("ours", None), ("static", None)] + [(arm, selected_zeta(a, b, arm)) for arm in REWIRING]
    if a == "mlp":
        arms += [("ours+noinput", None), ("ext", None), ("ext+noinput", None)]
        if b == "pmnist":
            arms += [("l2er", None)]
    return [(arm, z) for arm, z in arms if not (arm in REWIRING and z is None)]


def eval_jobs():
    return [(a, b, arm, z, s, path(a, b, arm, z, s, "eval")) for a, b in BENCHES for arm, z in eval_arms(a, b)
            for s in EVAL]


def main_run(lanes):
    run_all(tune_jobs(), lanes, "PART 1 TUNING, turnover of each rewiring variant (seeds 100-102)")
    run_all(tune_jobs(), lanes, "PART 1 TUNING, one-step extensions")
    run_all(eval_jobs(), lanes, "EVALUATION, both parts (seeds 50-54)")


# ------------------------------------------------------------------------------------------------ report
def vals(a, b, arm, z):
    ps = [path(a, b, arm, z, s, "eval") for s in EVAL]
    return [B.final_of(p) for p in ps] if all(os.path.exists(p) for p in ps) else None


def report():
    print("REVIEW STUDY (seeds 50-54; final accuracy, mean over seeds)")
    V = {}
    for a, b in BENCHES:
        arms = eval_arms(a, b)
        print(f"\n[{a.upper()} {b}]")
        for arm, z in arms:
            v = vals(a, b, arm, z)
            V[(a, b, arm)] = v
            zs = f" (zeta {z:g})" if z is not None else ""
            print(f"  {arm + zs:28s} " + (f"{st.mean(v):6.2f} +- {st.stdev(v):4.2f}" if v else "not complete"))
    print("\nPART 1: ours minus each variant (per benchmark: paired 95% t-interval)")
    verdict = {}
    for arm in ["static"] + REWIRING:
        per = {}
        for a, b in BENCHES:
            o, v = V.get((a, b, "ours")), V.get((a, b, arm))
            if o and v:
                per[f"{a} {b}"] = [x - y for x, y in zip(o, v)]
        if len(per) < len(BENCHES):
            print(f"  vs {arm}: not complete")
            continue
        print(f"  vs {arm}")
        for k, d in per.items():
            print(f"    {k:14s} {B.fmt(d)}")
        print(f"    POOLED       {X.fmt(per)}")
        verdict[arm] = X.hboot(per)[1] > 0
        worse = [k for k, d in per.items() if B.interval(d)[1] < 0]
        if worse:
            print(f"    the variant is significantly better than ours on: {', '.join(worse)}")
    print("\nPART 2: first layer without the input-activity term (MLP)")
    p2 = {}
    for ver in ("ours", "ext"):
        print(f"  {ver}+noinput minus {ver}")
        worse, pm_up = [], False
        for a, b in MLP:
            o, v = V.get((a, b, ver)), V.get((a, b, ver + "+noinput"))
            if not (o and v):
                print(f"    {b}: not complete")
                continue
            d = [y - x for x, y in zip(o, v)]
            print(f"    {b:10s} {B.fmt(d)}")
            if B.interval(d)[1] < 0:
                worse.append(b)
            if b == "pmnist" and B.interval(d)[0] > 0:
                pm_up = True
        p2[ver] = pm_up and not worse
    ref = V.get(("mlp", "pmnist", "l2er"))
    if ref:
        for arm in ("ours", "ours+noinput", "ext", "ext+noinput"):
            v = V.get(("mlp", "pmnist", arm))
            if v:
                print(f"  permuted MNIST, {arm} minus L2 + effective rank: {B.fmt([x - y for x, y in zip(v, ref)])}")
    print("\nREADING (seeds 50-54)")
    if "static" in verdict:
        print(f"  P1-a rewiring matters (ours > static, pooled): {'YES' if verdict['static'] else 'not shown'}")
    for arm in REWIRING:
        if arm in verdict:
            print(f"  P1-b flow score vs {arm:9s} (pooled):      {'YES' if verdict[arm] else 'not shown'}")
    for ver in p2:
        print(f"  P2 adopt the first-layer variant for {ver}: {'YES' if p2[ver] else 'no'}")


def plan():
    for a, b in BENCHES:
        print(f"  {a} {b}: our turnover {base_zeta(a, b):g}; tuning grid {', '.join(f'{z:g}' for z in zetas(a, b, 'wg'))}")
    a, b = BENCHES[0]
    for arm in ("ours", "static", "random", "ours+noinput", "ext+noinput", "l2er"):
        z = base_zeta(a, b) if arm in REWIRING else None
        argv = command(a, b, arm, z, 50, "PLAN.json")
        print(f"  {arm:13s}: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))
    print(f"  runs: tuning {len(tune_jobs())} (+ up to {len(BENCHES) * len(REWIRING) * len(TUNE)} extensions), "
          f"evaluation {sum(len(eval_arms(a, b)) for a, b in BENCHES) * len(EVAL)}")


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
