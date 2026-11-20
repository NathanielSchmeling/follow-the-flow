"""
The full test: does sparse rewiring (+ random starts + L2) keep networks able to learn better
than the established fixes, at the same number of weights, across benchmarks, with every
method tuned the same way? And do further complementary fixes stack on top of it?

Benchmarks (plasticity_expr.py --benchmark):
  pmnist   Permuted MNIST, 400 tasks              (inputs change)
  rlmnist  Random-label MNIST, memorize 500 images, new labels every task  (trainability)
  lpcifar  Label-permuted CIFAR-10, 200 tasks      (targets change, harder inputs)

Methods (all tuned on seed 100, then run on the evaluation seeds):
  size-matched dense (same weight count as the 10% sparse net, width computed per benchmark)
    bp, l2, snp (shrink & perturb), cbp (continual backprop), l2init (L2 toward the initial weights)
  full-size reference: cbp-full (dense, width 256, ~10x the weights)
  sparse, 10% of connections, width 256, all with tuned L2
    static        fixed random mask
    set           SET rewiring, new connections start at zero
    recipe        SET rewiring with small random starting weights   <- the candidate
    grad-fusion   prune by |w x grad| + fusion check + random starts (best in the leave-one-out)
    myco          mycorrhizal: flow + fusion + random starts
  stack (recipe's tuned settings + one more mechanism, tuned)
    recipe+noise   + small Gaussian noise on the weights (the "perturb" of shrink & perturb)
    recipe+resets  + continual-backprop-style resets of whole low-utility units
    recipe-wider   5% of connections at a larger width with the same weight count

Comparisons fixed in advance (the report prints exactly these):
  1. recipe vs the best size-matched dense method (picked on the tuning seed, not the
     evaluation seeds), and vs each dense method
  2. recipe vs set (random starts) and vs static (rewiring)
  3. grad-fusion and myco vs recipe (do the extra rules add anything?)
  4. each stack variant vs recipe
  5. recipe vs full-size continual backprop (reference)
  sanity: bp must lose accuracy over tasks (otherwise the benchmark shows no plasticity loss),
          and cbp should beat bp.

  python study.py                                  # everything, resumable
  python study.py --benchmarks pmnist rlmnist      # a subset (e.g. split across two machines)
  python study.py --report                         # just the report
  python study.py -- --tasks 3 --cpu               # extra args go to every run (for testing)
"""
import argparse, itertools, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "study"
TUNE_SEED = 100

BENCH = {
    "pmnist": dict(in_dim=784, args=["--benchmark", "pmnist", "--tasks", "400", "--images_per_task", "10000",
                                     "--lr", "0.1"]),
    "rlmnist": dict(in_dim=784, args=["--benchmark", "rlmnist", "--tasks", "200", "--images_per_task", "500",
                                      "--epochs_per_task", "20", "--lr", "0.1"]),
    "rlcifar": dict(in_dim=3072, args=["--benchmark", "rlcifar", "--tasks", "200", "--images_per_task", "500",
                                       "--epochs_per_task", "20", "--lr", "0.01"]),
    # lr 0.1: at 0.01 plain backprop showed no plasticity loss in 200 tasks (pilot), at 0.1 it
    # learned to ~35% and then collapsed to chance with 60% dead units. Chosen from bp-only pilots.
    "lpcifar": dict(in_dim=3072, args=["--benchmark", "lpcifar", "--tasks", "200", "--images_per_task", "10000",
                                       "--lr", "0.1"]),
}
WIDTH, DENSITY, LAYERS = 256, 0.1, 3


def grid(**axes):
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


def n_weights(in_dim, w, d):
    """Expected number of weights and biases: sparse hidden layers, dense output layer."""
    return d * (in_dim * w + (LAYERS - 1) * w * w) + 10 * w + LAYERS * w + 10


def matched_width(in_dim, d):
    target = n_weights(in_dim, WIDTH, DENSITY)
    return min(range(4, 4000), key=lambda w: abs(n_weights(in_dim, w, d) - target))


SPARSE_GRID = grid(sparse_l2=[1e-3, 3e-3], zeta=[0.05, 0.2], grow_init=[0.1, 0.25])
# name -> (plasticity_expr method, kind, grid)
METHODS = {
    "bp": ("bp", "dense", [{}]),
    "l2": ("l2", "dense", grid(l2=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2])),
    "snp": ("snp", "dense", grid(l2=[1e-3, 3e-3, 1e-2], perturb=[1e-5, 1e-4])),
    "cbp": ("cbp", "dense", grid(replacement_rate=[1.6e-4, 1.6e-3, 6.4e-3])),
    "l2init": ("l2init", "dense", grid(l2init=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2])),
    "cbp-full": ("cbp", "full", grid(replacement_rate=[1.6e-4, 1.6e-3])),
    "static": ("static", "sparse", grid(sparse_l2=[1e-3, 3e-3, 1e-2])),
    "set": ("set", "sparse", grid(sparse_l2=[1e-3, 3e-3], zeta=[0.05, 0.2])),
    "recipe": ("set", "sparse", SPARSE_GRID),
    "grad-fusion": ("myco-nb-grad", "sparse", SPARSE_GRID),
    "myco": ("myco-nobranch", "sparse", SPARSE_GRID),
    "recipe+noise": ("set", "stack", grid(sparse_perturb=[1e-5, 1e-4, 1e-3])),
    "recipe+resets": ("set", "stack", grid(unit_reset_rate=[1.6e-4, 1.6e-3, 6.4e-3])),
    "recipe-wider": ("set", "stack-wide", grid(sparse_l2=[1e-3, 3e-3])),
}
DENSE_MATCHED = ["l2", "snp", "cbp", "l2init"]


def tag(cfg):
    return "default" if not cfg else "_".join(f"{k}{v:g}" for k, v in cfg.items())


def fixed_args(name, bench):
    kind, in_dim = METHODS[name][1], BENCH[bench]["in_dim"]
    if kind == "dense":
        return ["--width", str(matched_width(in_dim, 1.0))]
    if kind == "stack-wide":
        return ["--density", "0.05", "--width", str(matched_width(in_dim, 0.05))]
    return []                                   # sparse, stack, full: width 256 (default)


def final_acc(path):
    acc = json.load(open(path))["acc"]
    n = max(1, len(acc) // 10)
    return sum(acc[-n:]) / n * 100


def tune_path(bench, name, cfg):
    return os.path.join(ROOT, bench, "tune", f"{name}__{tag(cfg)}.json")


def configs(bench, name):
    """The tuning grid; stack variants build on recipe's best setting, so they need it first."""
    g = METHODS[name][2]
    if METHODS[name][1] in ("stack", "stack-wide"):
        base = best(bench, "recipe")
        if base is None:
            return None
        return [dict(base, **c) for c in g]
    return g


def best(bench, name):
    cfgs = configs(bench, name)
    if cfgs is None:
        return None
    rows = [(final_acc(tune_path(bench, name, c)), c) for c in cfgs if os.path.exists(tune_path(bench, name, c))]
    return max(rows, key=lambda r: r[0])[1] if rows and len(rows) == len(cfgs) else None


def run(bench, name, cfg, seed, out, extra):
    if os.path.exists(out):
        return "skipped (done)"
    method = METHODS[name][0]
    cmd = [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", method, "--seed", str(seed),
           "--out", out, "--verbose"] + BENCH[bench]["args"] + fixed_args(name, bench) \
        + [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")] + extra
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"study_{bench}_{os.path.basename(out).replace('.json', '.txt')}")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    r = json.load(open(out))
    r["study_name"], r["sweep_config"] = name, cfg
    json.dump(r, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    return f"done in {(time.time() - t0) / 60:.1f} min"


def run_all(jobs, lanes, extra, title):
    todo = [j for j in jobs if not os.path.exists(j[4])]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

    def one(j):
        print(f"  {j[0]} {j[1]} {tag(j[2])} seed {j[3]}: {run(*j, extra)}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def run_bench(bench, seeds, lanes, extra):
    base = [n for n in METHODS if METHODS[n][1] not in ("stack", "stack-wide")]
    run_all([(bench, n, c, TUNE_SEED, tune_path(bench, n, c)) for n in base for c in configs(bench, n)],
            lanes, extra, f"[{bench}] phase 1, tune base methods (seed {TUNE_SEED})")
    stack = [n for n in METHODS if n not in base]
    if best(bench, "recipe") is None:
        print(f"[{bench}] recipe tuning incomplete; cannot tune the stack variants")
        return
    run_all([(bench, n, c, TUNE_SEED, tune_path(bench, n, c)) for n in stack for c in configs(bench, n)],
            lanes, extra, f"[{bench}] phase 2, tune stack variants on top of recipe's best setting")
    jobs, old = [], os.path.join(ROOT, bench, "final", "superseded")
    for s in seeds:                                    # seeds outer: partial results stay balanced
        for n in METHODS:
            cfg = best(bench, n)
            if cfg is None:
                print(f"[{bench}] {n}: tuning incomplete, skipped")
                continue
            out = os.path.join(ROOT, bench, "final", f"{n}_seed{s}.json")
            if os.path.exists(out) and json.load(open(out)).get("sweep_config") != cfg:
                os.makedirs(old, exist_ok=True)       # best setting changed since this run: set it aside
                os.replace(out, os.path.join(old, os.path.basename(out)))
            jobs.append((bench, n, cfg, s, out))
    run_all(jobs, lanes, extra, f"[{bench}] phase 3, best settings on seeds {seeds}")


# ------------------------------------------------------------------------------------- report
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
       11: 2.20, 12: 2.18, 13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 20: 2.09}


def ci(d):
    if len(d) < 2:
        return ""
    h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    m = st.mean(d)
    return f"[{m - h:+.2f}, {m + h:+.2f}]" + ("  excludes 0" if abs(m) > h else "")


def load_final(bench):
    out = {}
    d = os.path.join(ROOT, bench, "final")
    if not os.path.isdir(d):
        return out
    for f in os.listdir(d):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(d, f)))
            acc = [x * 100 for x in r["acc"]]
            k = max(1, len(acc) // 10)
            early = max(sum(acc[i:i + 10]) / len(acc[i:i + 10]) for i in range(max(1, len(acc) // 2)))
            out.setdefault(r["study_name"], {})[r["seed"]] = dict(
                final=sum(acc[-k:]) / k, mean=sum(acc) / len(acc), peak=early,
                dead=sum(r["dead"][-1]) / len(r["dead"][-1]) * 100)
    return out


def tuning_table(bench):
    print(f"\n[{bench}] tuning seed {TUNE_SEED}: final accuracy (last 10% of tasks)")
    for n in METHODS:
        cfgs = configs(bench, n)
        if not cfgs:
            continue
        rows = sorted([(final_acc(tune_path(bench, n, c)), c) for c in cfgs if os.path.exists(tune_path(bench, n, c))],
                      key=lambda r: -r[0])
        if not rows:
            continue
        b = rows[0][1]
        edges = [f"{k}={v:g}" for k, v in b.items() if k in {kk for c in METHODS[n][2] for kk in c}
                 and len({c[k] for c in cfgs}) > 1 and v in (min(c[k] for c in cfgs), max(c[k] for c in cfgs))]
        note = f"   (edge of grid: {', '.join(edges)})" if edges and len(rows) == len(cfgs) else ""
        print(f"  {n:14s} best {rows[0][0]:6.2f}  {tag(b)}  [{len(rows)}/{len(cfgs)} done]{note}")


def report(benches):
    pooled = {}
    for bench in benches:
        tuning_table(bench)
        R = load_final(bench)
        if not R:
            continue
        tuned = {n: final_acc(tune_path(bench, n, best(bench, n))) for n in DENSE_MATCHED if best(bench, n)}
        best_dense = max(tuned, key=tuned.get) if tuned else None
        print(f"\n[{bench}] evaluation seeds   (dense width {matched_width(BENCH[bench]['in_dim'], 1.0)}, "
              f"wider-sparse width {matched_width(BENCH[bench]['in_dim'], 0.05)}; best size-matched dense = {best_dense})")
        print(f"  {'method':14s} n   final (last 10%)   mean over tasks   drop from peak   dead units")
        for n in sorted(R, key=lambda n: -st.mean(v["final"] for v in R[n].values())):
            v = list(R[n].values())
            f = [x["final"] for x in v]
            print(f"  {n:14s} {len(v)}   {st.mean(f):6.2f} ± {st.stdev(f) if len(f) > 1 else 0:4.2f}"
                  f"     {st.mean(x['mean'] for x in v):6.2f}          {st.mean(x['peak'] - x['final'] for x in v):5.2f}"
                  f"          {st.mean(x['dead'] for x in v):5.1f}%")
        if "bp" in R:
            drop = st.mean(x["peak"] - x["final"] for x in R["bp"].values())
            flag = "OK" if drop >= 1 else "WARNING: little plasticity loss, comparisons on this benchmark say little"
            print(f"  sanity: bp loses {drop:.2f} points from its early peak  -> {flag}")
        comps = [("recipe", best_dense, "1. recipe vs best size-matched dense")] + \
                [("recipe", d, "1. recipe vs dense") for d in DENSE_MATCHED] + \
                [("recipe", "set", "2. random starts (recipe vs set)"),
                 ("recipe", "static", "2. rewiring (recipe vs static)"),
                 ("grad-fusion", "recipe", "3. grad-fusion vs recipe"),
                 ("myco", "recipe", "3. mycorrhizal vs recipe"),
                 ("recipe+noise", "recipe", "4. + noise"),
                 ("recipe+resets", "recipe", "4. + unit resets"),
                 ("recipe-wider", "recipe", "4. sparser and wider"),
                 ("recipe", "cbp-full", "5. recipe vs full-size cbp (10x weights)"),
                 ("cbp", "bp", "sanity: cbp vs bp")]
        print("  paired differences (A - B), 95% interval:")
        for a, b, label in comps:
            if a in R and b in R:
                seeds = sorted(set(R[a]) & set(R[b]))
                d = [R[a][s]["final"] - R[b][s]["final"] for s in seeds]
                if d:
                    print(f"    {label:44s} {a} - {b}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {ci(d)}")
                    key = label if not label.startswith("1. recipe vs dense") else f"1. recipe vs {b}"
                    pooled.setdefault(key, []).append(d)
    if len(benches) > 1 and pooled:
        print("\nAll benchmarks together (each seed of each benchmark is one pair):")
        for k, ds in pooled.items():
            d = [x for dd in ds for x in dd]
            pos = sum(st.mean(dd) > 0 for dd in ds)
            print(f"  {k:46s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs, "
                  f"ahead on {pos}/{len(ds)} benchmarks  {ci(d)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", nargs="+", choices=list(BENCH), default=["pmnist", "rlmnist", "lpcifar"])
    ap.add_argument("--seeds", type=int, default=5, help="evaluation seeds 0..N-1")
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        for b in a.benchmarks:
            run_bench(b, list(range(a.seeds)), a.lanes, extra)
    report(a.benchmarks)


if __name__ == "__main__":
    main()
