"""
The convolutional-network check (cnn_expr.py): does the MLP result hold for a CNN?
Same protocol as study.py / study2.py: every method tuned on seed 100 (learning rate tuned jointly
for every method, from the start), the best setting run on evaluation seeds 0-4, the best size-matched
dense method chosen on the tuning seed.

Fixed in advance:
  PRIMARY   flow (flow + random starts + L2) vs the best size-matched dense method: paired difference in
            final accuracy (mean online accuracy over the last 10% of tasks), 5 seeds, 95% t-interval.
            The result goes in the paper whichever way it comes out.
  secondary flow vs each dense method; flow vs set (magnitude score, same random starts and L2), vs grad
            (|w*g|), vs static (no rewiring); flow vs the full-size dense networks (~8x the weights).
  sanity    does bp lose accuracy from its early peak (is there plasticity loss to fix)?
  grow_init is fixed at 0.25, the value every MLP benchmark selected.

Methods
  size-matched dense (channels x0.336, 21.4k weights): bp, l2, snp, cbp (authors' ConvCBP), l2init
  full-size dense reference (178k weights): bp-full, cbp-full
  sparse, full channel counts, 10% of the connections in conv2/conv3/fc1/fc2 (21.6k weights):
    static, set, grad, flow

  python cnn_study.py --time                 # ~5 min: times one task per method, estimates the total
  python cnn_study.py --lanes 4              # everything (resumable; finished runs are kept)
  python cnn_study.py --report               # just the report
  python cnn_study.py --benchmarks lpcifar rlcifar   # add the random-label benchmark (optional)
  python cnn_study.py --benchmarks rlcifar lpcifar --extended   # one-time grid extension past every edge
  python cnn_study.py --benchmarks rlcifar lpcifar --extended --report
"""
import argparse, itertools, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cnn_expr import matched_mult, n_weights

ROOT = "cnn_study"
TUNE_SEED = 100
DENSITY = 0.1
MULT = matched_mult(DENSITY)

BENCH = {
    "lpcifar": ["--benchmark", "lpcifar", "--tasks", "200", "--images_per_task", "10000"],
    "rlcifar": ["--benchmark", "rlcifar", "--tasks", "200", "--images_per_task", "500", "--epochs_per_task", "20"],
}
LR = [0.01, 0.03, 0.1]


def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


SPARSE_GRID = grid(lr=LR, sparse_l2=[3e-4, 1e-3], zeta=[0.05, 0.2])
# name -> (cnn_expr method, kind, grid)
METHODS = {
    "bp": ("bp", "dense", grid(lr=LR)),
    "l2": ("l2", "dense", grid(lr=LR, l2=[1e-4, 1e-3, 1e-2])),
    "snp": ("snp", "dense", grid(lr=LR, l2=[1e-3, 1e-2], perturb=[1e-5, 1e-4])),
    "cbp": ("cbp", "dense", grid(lr=LR, replacement_rate=[1.6e-4, 1.6e-3, 6.4e-3])),
    "l2init": ("l2init", "dense", grid(lr=LR, l2init=[1e-4, 1e-3, 1e-2])),
    "bp-full": ("bp", "full", grid(lr=LR)),
    "cbp-full": ("cbp", "full", grid(lr=LR, replacement_rate=[1.6e-4, 1.6e-3])),
    "static": ("static", "sparse", grid(lr=LR, sparse_l2=[3e-4, 1e-3])),
    "set": ("set", "sparse", SPARSE_GRID),
    "grad": ("grad-dst", "sparse", SPARSE_GRID),
    "flow": ("flow-dst", "sparse", SPARSE_GRID),
}
DENSE_MATCHED = ["bp", "l2", "snp", "cbp", "l2init"]

# --extended (fixed before any extended run): for each method, every setting whose tuned best value lies at an edge
# of its original grid gets ONE further step beyond that edge; the new configurations are all combinations of
# {best value, next value} on the edge settings, other settings at their best value. Re-tuned once over the union;
# evaluation seeds are rerun only for methods whose best setting changed. No second extension, whatever happens.
NEXT = {   # setting -> (one step below the grid, one step above)
    "lr": (0.003, 0.3), "l2": (1e-5, 3e-2), "perturb": (1e-6, 1e-3), "l2init": (1e-5, 3e-2),
    "replacement_rate": (1.6e-5, None), "sparse_l2": (1e-4, 3e-3), "zeta": (0.02, 0.5),
}
SNP_L2_BELOW = 1e-4            # shrink-and-perturb's L2 grid starts at 1e-3
CBP_ABOVE = {"cbp": 2.56e-2, "cbp-full": 6.4e-3}


def ext_configs(bench, name):
    b = best(bench, name)
    if b is None:
        return None
    g = METHODS[name][2]
    opts = {}
    for k, v in b.items():
        vals = sorted({c[k] for c in g})
        opts[k] = [v]
        if len(vals) < 2:
            continue
        below, above = NEXT[k]
        if k == "l2" and name == "snp":
            below = SNP_L2_BELOW
        if k == "replacement_rate":
            above = CBP_ABOVE[name]
        if v == vals[0] and below is not None:
            opts[k].append(below)
        elif v == vals[-1] and above is not None:
            opts[k].append(above)
    new = [dict(zip(opts, c)) for c in itertools.product(*opts.values())]
    return [c for c in new if c not in g]


def grid_of(bench, name, ext):
    return METHODS[name][2] + ((ext_configs(bench, name) or []) if ext else [])


def tag(cfg):
    return "_".join(f"{k}{v:g}" for k, v in cfg.items())


def fixed_args(name):
    kind = METHODS[name][1]
    if kind == "dense":
        return ["--width_mult", f"{MULT:g}"]
    if kind == "sparse":
        return ["--density", f"{DENSITY:g}", "--grow_init", "0.25"]
    return ["--width_mult", "1"]


def final_acc(path):
    acc = json.load(open(path))["acc"]
    n = max(1, len(acc) // 10)
    return sum(acc[-n:]) / n * 100


def tune_path(bench, name, cfg):
    return os.path.join(ROOT, bench, "tune", f"{name}__{tag(cfg)}.json")


def best(bench, name, ext=False):
    cfgs = grid_of(bench, name, ext) if ext else METHODS[name][2]
    rows = [(final_acc(tune_path(bench, name, c)), c) for c in cfgs if os.path.exists(tune_path(bench, name, c))]
    return max(rows, key=lambda r: r[0])[1] if rows and len(rows) == len(cfgs) else None


def command(bench, name, cfg, seed, out, extra):
    return [sys.executable, os.path.join(HERE, "cnn_expr.py"), "--method", METHODS[name][0], "--seed", str(seed),
            "--out", out, "--verbose"] + BENCH[bench] + fixed_args(name) \
        + [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")] + extra


def run(bench, name, cfg, seed, out, extra):
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"cnn_{bench}_{os.path.basename(out).replace('.json', '.txt')}")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(command(bench, name, cfg, seed, out, extra), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    r = json.load(open(out))
    r["study_name"], r["sweep_config"] = name, cfg
    json.dump(r, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    return f"done in {(time.time() - t0) / 60:.1f} min, final {final_acc(out):.1f}%"


def run_all(jobs, lanes, extra, title):
    todo = [j for j in jobs if not os.path.exists(j[4])]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    done = [0]

    def one(j):
        msg = run(*j, extra)
        done[0] += 1
        print(f"  [{done[0]}/{len(todo)}] {j[1]} {tag(j[2])} seed {j[3]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def run_bench_ext(bench, seeds, lanes, extra):
    """The one-time grid extension. Original results are untouched; extended evaluation results go to final_ext/."""
    import shutil
    if any(best(bench, n) is None for n in METHODS):
        print(f"[{bench}] the original study is incomplete; run it first")
        return
    jobs = [(bench, n, c, TUNE_SEED, tune_path(bench, n, c)) for n in METHODS for c in ext_configs(bench, n)]
    for j in jobs:
        print(f"  extension: {j[1]:9s} {tag(j[2])}")
    run_all(jobs, lanes, extra, f"[{bench}] extension, tuning (seed {TUNE_SEED})")
    fin, ext_dir = os.path.join(ROOT, bench, "final"), os.path.join(ROOT, bench, "final_ext")
    os.makedirs(ext_dir, exist_ok=True)
    jobs = []
    for s in seeds:
        for n in METHODS:
            cfg, old = best(bench, n, ext=True), best(bench, n)
            if cfg is None:
                print(f"[{bench}] {n}: extended tuning incomplete (a run failed?), skipped")
                continue
            src, out = os.path.join(fin, f"{n}_seed{s}.json"), os.path.join(ext_dir, f"{n}_seed{s}.json")
            if cfg == old and os.path.exists(src):
                if not os.path.exists(out):
                    shutil.copy(src, out)                 # best setting unchanged: reuse the original run
            else:
                jobs.append((bench, n, cfg, s, out))
    run_all(jobs, lanes, extra, f"[{bench}] extension, evaluation seeds for methods whose best setting changed")


def run_bench(bench, seeds, lanes, extra):
    run_all([(bench, n, c, TUNE_SEED, tune_path(bench, n, c)) for n in METHODS for c in METHODS[n][2]],
            lanes, extra, f"[{bench}] phase 1, tuning (seed {TUNE_SEED})")
    jobs = []
    for s in seeds:                                     # seeds outer: partial results stay balanced
        for n in METHODS:
            cfg = best(bench, n)
            if cfg is None:
                print(f"[{bench}] {n}: tuning incomplete (a run failed?), skipped")
                continue
            jobs.append((bench, n, cfg, s, os.path.join(ROOT, bench, "final", f"{n}_seed{s}.json")))
    run_all(jobs, lanes, extra, f"[{bench}] phase 2, best settings on seeds {seeds}")


def time_check(lanes, extra):
    """One task of every method, run `lanes` at a time as in the real study; extrapolates the total."""
    import tempfile
    tmp = tempfile.mkdtemp()
    per_task = {}

    def one(name):
        cfg = METHODS[name][2][0]
        out = os.path.join(tmp, f"{name}.json")
        cmd = command("lpcifar", name, cfg, 0, out, ["--tasks", "2"] + extra)
        t0 = time.time()
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if rc != 0:
            print(f"  {name}: FAILED; run this to see the error:\n    {' '.join(cmd)}")
            return
        per_task[name] = json.load(open(out))["minutes"] / 2
        print(f"  {name:9s} {per_task[name] * 60:5.1f} s per task (with {lanes} running at once)", flush=True)
    print(f"Timing 2 tasks of each method, {lanes} at a time...")
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, list(METHODS)))
    if len(per_task) == len(METHODS):
        tasks = 200
        total = sum(per_task[n] * tasks * (len(METHODS[n][2]) + 5) for n in METHODS) / lanes
        print(f"\nEstimated total for lpcifar: {total / 60:.1f} hours with --lanes {lanes} "
              f"({sum(len(METHODS[n][2]) for n in METHODS)} tuning runs + {5 * len(METHODS)} evaluation runs).")
        print("If the GPU is far from full (nvidia-smi), more lanes will be faster; rerun --time with --lanes N.")


# ------------------------------------------------------------------------------------- report
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def ci(d):
    if len(d) < 2:
        return ""
    h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    m = st.mean(d)
    return f"[{m - h:+.2f}, {m + h:+.2f}]" + ("  excludes 0" if abs(m) > h else "")


def load_final(bench, ext=False):
    out = {}
    d = os.path.join(ROOT, bench, "final_ext" if ext else "final")
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(d, f)))
            acc = [x * 100 for x in r["acc"]]
            k = max(1, len(acc) // 10)
            peak = max(sum(acc[i:i + 10]) / len(acc[i:i + 10]) for i in range(max(1, len(acc) // 2)))
            out.setdefault(r["study_name"], {})[r["seed"]] = dict(
                final=sum(acc[-k:]) / k, first=sum(acc[:k]) / k, peak=peak, params=r["n_params"],
                dead=sum(r["dead"][-1]) / len(r["dead"][-1]) * 100)
    return out


def report(benches, ext=False):
    summary = {}
    for bench in benches:
        if ext:
            print(f"\n[{bench}] GRID EXTENSION (one step past each edge; original results in the plain report)")
            for n in METHODS:
                o, e = best(bench, n), best(bench, n, ext=True)
                if o is not None and e is not None:
                    print(f"  {n:9s} {'CHANGED' if e != o else 'same   '}  {tag(o)}  ->  {tag(e)}"
                          f"  ({final_acc(tune_path(bench, n, o)):.2f} -> {final_acc(tune_path(bench, n, e)):.2f})")
        print(f"\n[{bench}] tuning seed {TUNE_SEED}: best setting (final accuracy, last 10% of tasks)")
        for n in METHODS:
            G = grid_of(bench, n, ext)
            rows = sorted([(final_acc(tune_path(bench, n, c)), c) for c in G
                           if os.path.exists(tune_path(bench, n, c))], key=lambda r: -r[0])
            if rows:
                b = rows[0][1]
                edges = [f"{k}={v:g}" for k, v in b.items() if len({c[k] for c in G}) > 1
                         and v in (min(c[k] for c in G), max(c[k] for c in G))]
                print(f"  {n:9s} {rows[0][0]:6.2f}  {tag(b)}  [{len(rows)}/{len(G)} done]"
                      + (f"   (edge of grid: {', '.join(edges)})" if edges else ""))
        R = load_final(bench, ext)
        if not R:
            continue
        tuned = {n: final_acc(tune_path(bench, n, best(bench, n, ext))) for n in DENSE_MATCHED if best(bench, n, ext)}
        bd = max(tuned, key=tuned.get) if tuned else None
        print(f"\n[{bench}] evaluation seeds (best size-matched dense, chosen on the tuning seed: {bd})")
        print(f"  {'method':9s} n  weights   final (last 10%)   first 10%   drop from peak   dead units")
        for n in sorted(R, key=lambda n: -st.mean(v["final"] for v in R[n].values())):
            v = list(R[n].values())
            f = [x["final"] for x in v]
            print(f"  {n:9s} {len(v)}  {v[0]['params']:7d}   {st.mean(f):6.2f} ± {st.stdev(f) if len(f) > 1 else 0:4.2f}"
                  f"      {st.mean(x['first'] for x in v):6.2f}      {st.mean(x['peak'] - x['final'] for x in v):6.2f}"
                  f"          {st.mean(x['dead'] for x in v):5.1f}%")
        if "bp" in R:
            drop = st.mean(x["peak"] - x["final"] for x in R["bp"].values())
            print(f"  sanity: size-matched bp loses {drop:.2f} points from its early peak"
                  + ("" if drop >= 1 else "  (little plasticity loss: the comparison measures level, not recovery)"))
        comps = [("flow", bd, "PRIMARY  flow vs best size-matched dense")] + \
                [("flow", d, "flow vs dense") for d in DENSE_MATCHED if d != bd] + \
                [("flow", "set", "flow vs magnitude (set)"), ("flow", "grad", "flow vs |w*g| (grad)"),
                 ("flow", "static", "flow vs no rewiring (static)"), ("flow", "bp-full", "flow vs full-size bp"),
                 ("flow", "cbp-full", "flow vs full-size cbp"), ("cbp", "bp", "sanity: cbp vs bp")]
        print("  paired differences (A - B), 95% interval:")
        summary[bench] = {"best_dense": bd, "methods": {n: {str(s): v for s, v in R[n].items()} for n in R}, "diffs": {}}
        for a, b, label in comps:
            if a in R and b in R:
                seeds = sorted(set(R[a]) & set(R[b]))
                d = [R[a][s]["final"] - R[b][s]["final"] for s in seeds]
                if d:
                    print(f"    {label:42s} {a} - {b}: {st.mean(d):+6.2f}, better on "
                          f"{sum(x > 0 for x in d)}/{len(d)}  {ci(d)}")
                    summary[bench]["diffs"][f"{a}-{b}"] = d
    os.makedirs(ROOT, exist_ok=True)
    json.dump(summary, open(os.path.join(ROOT, "summary_ext.json" if ext else "summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", nargs="+", choices=list(BENCH), default=["lpcifar"])
    ap.add_argument("--seeds", type=int, default=5, help="evaluation seeds 0..N-1")
    ap.add_argument("--lanes", type=int, default=4, help="runs at once on the GPU")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--extended", action="store_true", help="the one-time grid extension (see NEXT)")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    print(f"size-matched dense: channels x{MULT:g} ({n_weights(MULT, 1.0):.0f} weights); "
          f"sparse: {n_weights(1.0, DENSITY):.0f}; full-size dense: {n_weights(1.0, 1.0):.0f}")
    if a.time:
        time_check(a.lanes, extra)
        return
    if not a.report:
        for b in a.benchmarks:
            (run_bench_ext if a.extended else run_bench)(b, list(range(a.seeds)), a.lanes, extra)
    report(a.benchmarks, a.extended)


if __name__ == "__main__":
    main()
