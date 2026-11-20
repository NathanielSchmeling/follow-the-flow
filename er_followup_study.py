"""
Follow-up, added after newbase_study.py and swap_study.py had been seen: can our method, combined with the
effective-rank step of L2 + effective rank (newbase.py), also win permuted MNIST -- the one benchmark where a dense
method (L2 + effective rank) still beats ours + Smooth-Leaky?

Because the idea came from those results, everything is confirmed on FRESH seeds 10-14, which no study has used.

ARMS (both use --swap_er; see newbase.py):
  er       ours + effective rank: the final method (confirm/ settings) plus the effective-rank step on its own L2
  sl+er    ours + Smooth-Leaky + effective rank: the ours + Smooth-Leaky setting that swap_study.py selected per
           benchmark (unchanged), plus the effective-rank step
TUNING, for each arm, exactly as the effective-rank swap of swap_study.py would have been tuned:
  stage A (seed 100): our L2 {3e-4, 1e-3, 3e-3, 1e-2} x beta {1e-4, 1e-3, 1e-2, 1e-1} = 16
  stage B (seeds 100-102): L2 x {1/2, 1, 2} x beta x {1/3, 1, 3}, plus the one-step extension
  A setting with a crashed run counts as failed (cannot be selected, not retried), as in newbase_study.py.
CONFIRMATION on seeds 10-14 for every benchmark: both arms at their selected settings, the final method, ours +
  Smooth-Leaky (swap_study.py's selection), the best dense method overall (newbase_study.py's selection), and L2 +
  effective rank (newbase_study.py's selection; the same runs where it is the best dense method).
READINGS (seeds 10-14, paired over seeds, 95% t-intervals; reported whichever way they come out):
  primary, per arm: arm minus the best dense method overall, per benchmark and pooled; WORKS EVERYWHERE = pooled
    interval above zero and no benchmark significantly below zero.
  also, per arm: arm minus the final method (does the effective-rank step help?), arm minus L2 + effective rank
    (does rewiring add on top of it?); and ours + Smooth-Leaky and the final method minus the best dense method,
    which re-test swap_study.py's and newbase_study.py's readings on fresh seeds.

  python er_followup_study.py --plan
  python er_followup_study.py --lanes 8
  python er_followup_study.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import newbase_study as N
import swap_study as S

ROOT = "erfollow"
ARMS = ["er", "sl+er"]
FRESH = [10, 11, 12, 13, 14]
BENCHES, SEED_A, SEEDS_B = B.BENCHES, B.SEED_A, B.SEEDS_B
STEPS = [("sparse_l2", [0.5, 1, 2]), ("swap_er", [1 / 3, 1, 3])]


def stage_a():
    return B.grid(sparse_l2=[3e-4, 1e-3, 3e-3, 1e-2], swap_er=[1e-4, 1e-3, 1e-2, 1e-1])


def sleaky_cfg(arch, bench):
    bb = S.b_best(arch, bench, "sleaky")
    return None if bb is None else bb[1]


def full_cfg(arch, bench, arm, cfg):
    """the settings passed on top of the final method's: (swap_study 'x', dict)"""
    if arm == "er":
        return "l2er", dict(cfg)
    return "sleaky", dict(sleaky_cfg(arch, bench), **cfg)


# ------------------------------------------------------------------------------------------------ files
def path(arch, bench, arm, cfg, seed, stage):
    return os.path.join(ROOT, f"{arch}_{bench}", stage, f"{arm}__{B.tag(cfg)}__s{seed}.json")


def cpath(arch, bench, name, seed):
    return os.path.join(ROOT, f"{arch}_{bench}", "fresh", f"{name}__s{seed}.json")


def log_of(out):
    return os.path.join("logs", "erfollow_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def crashed(out):
    if os.path.exists(out) or not os.path.exists(log_of(out)):
        return False
    with open(log_of(out)) as f:
        return "Traceback" in f.read()


def score(arch, bench, arm, cfg, seeds, stage):
    ps = [path(arch, bench, arm, cfg, s, stage) for s in seeds]
    if any(crashed(p) for p in ps):
        return float("-inf")
    return st.mean(B.final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def a_best(arch, bench, arm):
    rows = [(score(arch, bench, arm, c, [SEED_A], "a"), c) for c in stage_a()]
    return None if any(r[0] is None for r in rows) else B.best_of(rows)[1]


def b_cfgs(arch, bench, arm, with_ext=True):
    b = a_best(arch, bench, arm)
    if b is None:
        return None
    cfgs = B.around(b, STEPS)
    if not with_ext:
        return cfgs
    rows = [(score(arch, bench, arm, c, SEEDS_B, "b"), c) for c in cfgs]
    if any(r[0] is None for r in rows):
        return cfgs
    return cfgs + [c for c in B.extension(b, STEPS, B.best_of(rows)[1]) if c not in cfgs]


def b_best(arch, bench, arm):
    cfgs = b_cfgs(arch, bench, arm)
    if cfgs is None:
        return None
    rows = [(score(arch, bench, arm, c, SEEDS_B, "b"), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else B.best_of(rows)


# ------------------------------------------------------------------------------------------------ commands
def arm_command(arch, bench, arm, cfg, seed, out, extra):
    x, c = full_cfg(arch, bench, arm, cfg)
    return S.command(arch, bench, x, c, seed, out, extra)


def fresh_methods(arch, bench):
    """{name: command builder (seed, out) -> argv} for the confirmation on seeds 10-14"""
    out = {}
    for arm in ARMS:
        bb = b_best(arch, bench, arm)
        if bb is not None:
            out[arm] = lambda s, o, arm=arm, c=bb[1]: arm_command(arch, bench, arm, c, s, o, [])
    out["final"] = lambda s, o: S.command(arch, bench, "l2er", {}, s, o, [])          # final settings, no swap
    sl = sleaky_cfg(arch, bench)
    out["ours+sleaky"] = lambda s, o: S.command(arch, bench, "sleaky", sl, s, o, [])
    bd = N.best_dense_all(arch, bench)
    names = {"l2er"} | ({bd[0]} if bd else set())
    for m in names:
        new = m in N.NEW
        bb = N.b_best(arch, bench, m) if new else B.b_best(arch, bench, m)
        cmd = N.command if new else B.command
        out[f"dense:{m}"] = lambda s, o, m=m, c=bb[1], cmd=cmd: cmd(arch, bench, m, c, s, o, [])
    return out, (f"dense:{bd[0]}" if bd else None)


# ------------------------------------------------------------------------------------------------ running
def run(job):
    label, argv, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.1f}%"


def run_all(jobs, lanes, title):
    bad = [j for j in jobs if crashed(j[2])]
    todo = [j for j in jobs if not os.path.exists(j[2]) and j not in bad]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo) - len(bad)} done, {len(bad)} crashed (not retried), "
          f"{len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def tune_jobs(stage, with_ext=True):
    jobs = []
    for a, b in BENCHES:
        for arm in ARMS:
            cfgs = stage_a() if stage == "a" else (b_cfgs(a, b, arm, with_ext) or [])
            seeds = [SEED_A] if stage == "a" else SEEDS_B
            for c in cfgs:
                for s in seeds:
                    p = path(a, b, arm, c, s, stage)
                    jobs.append((f"{a} {b} {arm} {B.tag(c)} seed {s}",
                                 arm_command(a, b, arm, c, s, p, []), p))
    return jobs


def fresh_jobs():
    jobs = []
    for a, b in BENCHES:
        meths, _ = fresh_methods(a, b)
        for name, mk in meths.items():
            for s in FRESH:
                p = cpath(a, b, name, s)
                jobs.append((f"{a} {b} {name} seed {s}", mk(s, p), p))
    return jobs


def main_run(lanes):
    run_all(tune_jobs("a"), lanes, "STAGE A (seed 100)")
    run_all(tune_jobs("b", False), lanes, "STAGE B (seeds 100-102)")
    run_all(tune_jobs("b", True), lanes, "STAGE B one-step extensions")
    run_all(fresh_jobs(), lanes, "CONFIRMATION on fresh seeds 10-14")


def plan():
    missing = [f"{a}_{b}" for a, b in BENCHES if sleaky_cfg(a, b) is None or S.final_cfg(a, b) is None
               or N.best_dense_all(a, b) is None]
    print("swap_study.py, newbase_study.py, budget_study.py and confirm/ results: "
          + ("found" if not missing else f"MISSING for {missing}"))
    for a, b in BENCHES:
        bd = N.best_dense_all(a, b)
        print(f"  {a} {b}: ours+sleaky setting {B.tag(sleaky_cfg(a, b)) if sleaky_cfg(a, b) else '-'};  "
              f"best dense overall {bd[0] if bd else '-'}")
    n_fresh = sum(len(fresh_methods(a, b)[0]) for a, b in BENCHES) * len(FRESH)
    print(f"runs: stage A {len(tune_jobs('a'))}, stage B {len(BENCHES) * len(ARMS) * 27} plus up to "
          f"{len(BENCHES) * len(ARMS) * 6} extensions, confirmation about {n_fresh} "
          f"(seeds 10-14)")


# ------------------------------------------------------------------------------------------------ report
def fresh_vals(a, b, name):
    v = {s: B.final_of(cpath(a, b, name, s)) for s in FRESH if os.path.exists(cpath(a, b, name, s))}
    return v if len(v) == len(FRESH) else None


def report():
    rows = {k: [] for k in ["er-dense", "sl+er-dense", "er-final", "sl+er-final", "er-l2er", "sl+er-l2er",
                            "ours+sleaky-dense", "final-dense"]}
    flags = {k: [] for k in rows}
    for a, b in BENCHES:
        print(f"\n[{a.upper()} {b}]")
        for arm in ARMS:
            ab, bb = a_best(a, b, arm), b_best(a, b, arm)
            print(f"  {arm:6s} stage A best: {B.tag(ab) if ab else '-'}   stage B best: "
                  + (f"{B.tag(bb[1])}  mean over seeds 100-102 {bb[0]:.2f}" if bb else "-"))
        bad = [j[2] for j in tune_jobs("a") + tune_jobs("b") if j[0].startswith(f"{a} {b} ") and crashed(j[2])]
        for p in bad:
            print(f"  CRASHED (setting counted as failed): {os.path.basename(p)}  see {log_of(p)}")
        meths, dense = fresh_methods(a, b)
        vals = {n: fresh_vals(a, b, n) for n in meths}
        print("  seeds 10-14: " + "   ".join(f"{n} {st.mean(v.values()):.2f}" if v else f"{n} -"
                                              for n, v in vals.items()))
        if dense is None or vals.get(dense) is None:
            print("  confirmation incomplete")
            continue
        pairs = [("er", dense, "er-dense"), ("sl+er", dense, "sl+er-dense"), ("er", "final", "er-final"),
                 ("sl+er", "final", "sl+er-final"), ("er", "dense:l2er", "er-l2er"),
                 ("sl+er", "dense:l2er", "sl+er-l2er"), ("ours+sleaky", dense, "ours+sleaky-dense"),
                 ("final", dense, "final-dense")]
        for x, y, key in pairs:
            if vals.get(x) is None or vals.get(y) is None:
                continue
            d = [vals[x][s] - vals[y][s] for s in FRESH]
            rows[key].append(d)
            flags[key].append((f"{a} {b}", B.interval(d)[1] < 0))
            print(f"    {x} - {y.replace('dense:', '')}: {B.fmt(d)}")
    print("\nALL BENCHMARKS (fresh seeds 10-14)")
    for key, ds in rows.items():
        if len(ds) != len(BENCHES):
            continue
        d = [y for dd in ds for y in dd]
        below = [n for n, w in flags[key] if w]
        x, y = key.split("-")
        verdict = ""
        if y == "dense":
            ok = B.interval(d)[0] > 0 and not below
            verdict = f"  -> {'WORKS EVERYWHERE' if ok else 'does not work everywhere'}"
        print(f"  {x} - {'best dense overall' if y == 'dense' else y}: {B.fmt(d)}; significantly below on: "
              f"{', '.join(below) or 'none'}{verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan()
        return
    if not a.report:
        main_run(a.lanes)
    report()


if __name__ == "__main__":
    main()
