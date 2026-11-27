"""
Does the tuned split of the budget between layers hold up on fresh seeds? (pre-registered here, before any of its runs;
after exact_confirm_study.py.)

The first layer's density d1 was tuned with turnover and reset rate on seeds 100-102 only (exact_tuning_study.py,
exact_confirm_study.py T1), so the paper treats it as a tuned hyperparameter. This check re-runs our method and the
extended version on the MLP benchmarks with a UNIFORM split (d1 = d = 0.1, every sparse layer at 10%), everything else
at the selected settings, on the same fresh seeds 60-64, and pairs each run with the tuned-split run of
exact_confirm_study.py on that seed (those runs are reused, not repeated). Every run also measures the probe.
  arms: ours-uniform, ext-uniform  x  pmnist, rlmnist, lpcifar  x  seeds 60-64  = 30 runs
READING (fixed now): per version and benchmark, tuned minus uniform final accuracy, paired 95% t-interval. The split is
reported as CONFIRMED ON FRESH SEEDS for a version if the interval lies above zero on at least two of the three
benchmarks and below zero on none. Reported alongside (secondary): the same for the probe score, and pooled over the
three benchmarks (hierarchical bootstrap). No setting is changed on the basis of these seeds.

  python exact_split_check.py --plan
  python exact_split_check.py --lanes 8
  python exact_split_check.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import stats_extra as SX
import exact_confirm_study as C

ROOT = "exact_split"
SEEDS = C.EVAL
BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar")]
VERSIONS = ["ours", "ext"]
UNIFORM = 0.1


def knobs(a, b, v):
    if v == "ours":
        return dict(C.selected_base(a, b))
    e = C.sel_ext(a, b)
    if e is None:
        sys.exit("exact_confirm/: the extended version's tuning is not complete")
    return dict(e[1])


def command(a, b, v, seed, out):
    k = dict(knobs(a, b, v), first_density=UNIFORM)
    f = C.ours_argv if v == "ours" else C.ext_argv
    return f(a, b, k, seed, out, C.PROBE)


def path(a, b, v, s):
    return os.path.join(ROOT, f"{a}_{b}", f"{v}-uniform__s{s}.json")


def log_of(out):
    return os.path.join("logs", "xsplit_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def run(job):
    a, b, v, s, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(command(a, b, v, s, out), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(out):
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.2f}%"


def jobs():
    return [(a, b, v, s, path(a, b, v, s)) for a, b in BENCHES for v in VERSIONS for s in SEEDS]


def report():
    print("SPLIT CHECK ON FRESH SEEDS 60-64: tuned split (exact_confirm_study.py) minus uniform split (d1 = 0.1)")
    bad = []
    for v in VERSIONS:
        print(f"\n[{'our method' if v == 'ours' else 'extended version'}]")
        per_acc, per_probe, above, below = {}, {}, 0, 0
        for a, b in BENCHES:
            tuned = C.load(a, b, v)
            ps = [path(a, b, v, s) for s in SEEDS]
            if tuned is None or not all(os.path.exists(p) for p in ps):
                print(f"  {b:8s} not complete")
                continue
            uni = [json.load(open(p)) for p in ps]
            for s, r in zip(SEEDS, uni):
                if r.get("live") is None or r["live"] != r.get("budget"):
                    bad.append(f"{v} {b} seed {s}")
            d = [C._final(t) - C._final(u) for t, u in zip(tuned, uni)]
            dp = [C.pscore(t) - C.pscore(u) for t, u in zip(tuned, uni)]
            per_acc[b], per_probe[b] = d, dp
            above += C.sig_above(d)
            below += C.sig_below(d)
            d1 = knobs(a, b, v)["first_density"]
            print(f"  {b:8s} tuned d1 {d1:g}: {st.mean(C._final(t) for t in tuned):6.2f}   uniform: "
                  f"{st.mean(C._final(u) for u in uni):6.2f}   accuracy {B.fmt(d)}")
            print(f"  {'':8s} probe score {B.fmt(dp)}")
        if len(per_acc) == len(BENCHES):
            print(f"  POOLED accuracy {SX.fmt(per_acc)}")
            print(f"  POOLED probe    {SX.fmt(per_probe)}")
            ok = above >= 2 and below == 0
            print(f"  READING: split {'CONFIRMED ON FRESH SEEDS' if ok else 'not confirmed'} "
                  f"(interval above zero on {above} of 3 benchmarks, below zero on {below})")
    print("\nBUDGET CHECK: " + ("every run ends exactly at its budget" if not bad else "MISMATCH: " + "; ".join(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for ar, b in BENCHES:
            for v in VERSIONS:
                print(f"  {b} {v}: tuned d1 {knobs(ar, b, v)['first_density']:g} -> uniform {UNIFORM:g}")
        argv = command("mlp", "pmnist", "ext", 60, "PLAN.json")
        print("  example: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))
        print(f"  runs: {len(jobs())} (the tuned-split runs are reused from exact_confirm/)")
        return
    if not a.report:
        js = jobs()
        todo = [j for j in js if not os.path.exists(j[4])]
        print(f"SPLIT CHECK: {len(js)} runs, {len(js) - len(todo)} done, {len(todo)} to go", flush=True)
        n = [0]

        def one(j):
            msg = run(j)
            n[0] += 1
            print(f"  [{n[0]}/{len(todo)}] {j[1]} {j[2]} seed {j[3]}: {msg}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))
    report()


if __name__ == "__main__":
    main()
