"""
Follow-up to study.py: fixes the three problems found in its results.

1. CIFAR learning rate. At lr 0.1 even the full-size dense network collapsed, so label-permuted
   CIFAR mostly measured tolerance of a high learning rate. Here every method on lpcifar gets
   its learning rate tuned too (0.01, 0.03, 0.1), in two steps on the tuning seed:
     a. try 0.01 and 0.03 with the method's best settings at 0.1
     b. if another rate wins, re-tune the method's own settings at that rate
   The best of everything tried is used.
2. Grid edges. L2-toward-initial-weights gets 0.03 and 0.1 (it was best at its strongest value,
   0.01, on random-label MNIST); the sparse methods get sparse_l2 = 0.0003 (many were best at
   the weakest value, 0.001). On all three benchmarks.
Confirmation run (added afterwards): "flow" (flow pruning + random starts + L2, no fusion) and
"grad" (|w x grad| pruning, no fusion), tuned like everything else; report section E.

3. Which mycorrhizal piece matters. Leave-one-out around the mycorrhizal network's best
   setting on random-label MNIST (where it beat plain SET by 24 points), seeds 0-4:
     myco-no-fusion     flow pruning, no fusion check
     myco-mag-score     magnitude pruning instead of flow, fusion kept
     myco-grad-score    |w x grad| pruning instead of flow, fusion kept
     myco-no-randstart  new connections start at zero
     myco-neither       magnitude pruning and no fusion (= SET at the mycorrhizal settings)

Runs already done by study.py with the same setting are reused, not repeated. New results go
to study2/; study/ is only read. The stack variants (noise, resets, wider) are not re-run;
study.py's report still shows them.

  python study2.py                          # all of it, resumable (~10-12 h at 3 lanes)
  python study2.py --benchmarks rlmnist     # a subset
  python study2.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import study
from study import BENCH, grid, tag, final_acc, ci, DENSE_MATCHED, matched_width

OLD, NEW, TUNE_SEED = "study", "study2", 100
LRS = [0.01, 0.03]                       # tried on lpcifar besides its default 0.1
LR_BENCH = ["lpcifar"]
ABL_BENCH = ["rlmnist"]

SP3 = [3e-4, 1e-3, 3e-3]
METHODS = {   # name -> (plasticity_expr method, kind, grid at the benchmark's default lr)
    "bp": ("bp", "dense", [{}]),
    "l2": ("l2", "dense", grid(l2=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2])),
    "snp": ("snp", "dense", grid(l2=[1e-3, 3e-3, 1e-2], perturb=[1e-5, 1e-4])),
    "cbp": ("cbp", "dense", grid(replacement_rate=[1.6e-4, 1.6e-3, 6.4e-3])),
    "l2init": ("l2init", "dense", grid(l2init=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])),
    "cbp-full": ("cbp", "full", grid(replacement_rate=[1.6e-4, 1.6e-3])),
    "static": ("static", "sparse", grid(sparse_l2=[3e-4, 1e-3, 3e-3, 1e-2])),
    "set": ("set", "sparse", grid(sparse_l2=SP3, zeta=[0.05, 0.2])),
    "recipe": ("set", "sparse", grid(sparse_l2=SP3, zeta=[0.05, 0.2], grow_init=[0.1, 0.25])),
    "grad-fusion": ("myco-nb-grad", "sparse", grid(sparse_l2=SP3, zeta=[0.05, 0.2], grow_init=[0.1, 0.25])),
    "myco": ("myco-nobranch", "sparse", grid(sparse_l2=SP3, zeta=[0.05, 0.2], grow_init=[0.1, 0.25])),
    # confirmation run (added after the leave-one-out showed fusion adds nothing):
    "flow": ("flow-dst", "sparse", grid(sparse_l2=SP3, zeta=[0.05, 0.2], grow_init=[0.1, 0.25])),  # myco minus fusion
    "grad": ("grad-dst", "sparse", grid(sparse_l2=SP3, zeta=[0.05, 0.2], grow_init=[0.1, 0.25])),  # |w x grad|, no fusion
}
ABLATIONS = {   # label -> (method, change to myco's best setting)
    "myco-no-fusion": ("flow-dst", {}),
    "myco-mag-score": ("myco-nb-mag", {}),
    "myco-grad-score": ("myco-nb-grad", {}),
    "myco-no-randstart": ("myco-nobranch", {"grow_init": 0.0}),
    "myco-neither": ("set", {}),
}


def fixed_args(name, bench):
    kind = METHODS[name][1] if name in METHODS else "sparse"
    if kind == "dense":
        return ["--width", str(matched_width(BENCH[bench]["in_dim"], 1.0))]
    return []


# ----------------------------------------------------------------------------- bookkeeping
def tune_file(bench, name, cfg):
    """Existing result (study2 first, then study) or the path a new run should write to."""
    new = os.path.join(NEW, bench, "tune", f"{name}__{tag(cfg)}.json")
    old = os.path.join(OLD, bench, "tune", f"{name}__{tag(cfg)}.json")
    if os.path.exists(new):
        return new
    if os.path.exists(old) and "lr" not in cfg:
        return old
    return new


def score(bench, name, cfg):
    p = tune_file(bench, name, cfg)
    return final_acc(p) if os.path.exists(p) else None


def best_of(bench, name, cfgs):
    rows = [(score(bench, name, c), c) for c in cfgs]
    if any(s is None for s, _ in rows):
        return None
    return max(rows, key=lambda r: r[0])[1]


def lr_candidates(bench, name):
    """All settings considered for this method on this benchmark (None if not ready)."""
    base_grid = METHODS[name][2]
    if bench not in LR_BENCH:
        return base_grid
    b0 = best_of(bench, name, base_grid)
    if b0 is None:
        return None
    probes = [dict(b0, lr=lr) for lr in LRS]
    if any(score(bench, name, p) is None for p in probes):
        return None
    lr_scores = {None: score(bench, name, b0), **{lr: score(bench, name, dict(b0, lr=lr)) for lr in LRS}}
    best_lr = max(lr_scores, key=lr_scores.get)
    cands = base_grid + probes
    if best_lr is not None:
        cands += [dict(c, lr=best_lr) for c in base_grid if dict(c, lr=best_lr) not in probes]
    return cands


def best(bench, name):
    c = lr_candidates(bench, name)
    return None if c is None else best_of(bench, name, c)


def final_file(bench, name, cfg, seed):
    old = os.path.join(OLD, bench, "final", f"{name}_seed{seed}.json")
    if "lr" not in cfg and os.path.exists(old) and json.load(open(old)).get("sweep_config") == cfg:
        return old                                         # same setting as study.py: reuse
    return os.path.join(NEW, bench, "final", f"{name}_seed{seed}.json")


# ----------------------------------------------------------------------------- running
def run(bench, name, method, cfg, seed, out, extra):
    if os.path.exists(out):
        if json.load(open(out)).get("sweep_config") == cfg:
            return "skipped (done)"
        sup = os.path.join(os.path.dirname(out), "superseded")
        os.makedirs(sup, exist_ok=True)
        os.replace(out, os.path.join(sup, os.path.basename(out)))
    cmd = [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", method, "--seed", str(seed),
           "--out", out, "--verbose"] + BENCH[bench]["args"] + fixed_args(name, bench) \
        + [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")] + extra
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"study2_{bench}_{os.path.basename(out).replace('.json', '.txt')}")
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
    def done(j):
        return os.path.exists(j[5]) and json.load(open(j[5])).get("sweep_config") == j[3]
    todo = [j for j in jobs if not done(j)]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

    def one(j):
        print(f"  {j[0]} {j[1]} {tag(j[3])} seed {j[4]}: {run(*j, extra)}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def tune_jobs(bench, cfgs_of):
    jobs = []
    for n in METHODS:
        for c in cfgs_of(n) or []:
            jobs.append((bench, n, METHODS[n][0], c, TUNE_SEED, tune_file(bench, n, c)))
    return jobs


def run_bench(bench, seeds, lanes, extra):
    run_all(tune_jobs(bench, lambda n: METHODS[n][2]), lanes, extra,
            f"[{bench}] 1. tuning grids with extended edges (seed {TUNE_SEED})")
    if bench in LR_BENCH:
        def probes(n):
            b0 = best_of(bench, n, METHODS[n][2])
            return [] if b0 is None else [dict(b0, lr=lr) for lr in LRS]
        run_all(tune_jobs(bench, probes), lanes, extra, f"[{bench}] 2a. learning rate {LRS} at each method's best setting")
        run_all(tune_jobs(bench, lambda n: lr_candidates(bench, n) or []), lanes, extra,
                f"[{bench}] 2b. re-tune settings at the winning learning rate")
    jobs = []
    for s in seeds:
        for n in METHODS:
            c = best(bench, n)
            if c is None:
                print(f"[{bench}] {n}: tuning incomplete, skipped")
                continue
            jobs.append((bench, n, METHODS[n][0], c, s, final_file(bench, n, c, s)))
    run_all(jobs, lanes, extra, f"[{bench}] 3. best settings on seeds {seeds}")
    if bench in ABL_BENCH:
        mc = best(bench, "myco")
        if mc is None:
            return
        jobs = [(bench, lab, m, dict(mc, **ch), s, os.path.join(NEW, bench, "ablate", f"{lab}_seed{s}.json"))
                for s in seeds for lab, (m, ch) in ABLATIONS.items()]
        run_all(jobs, lanes, extra, f"[{bench}] 4. leave-one-out around myco's best setting {tag(mc)}")


# ----------------------------------------------------------------------------- report
def load(path):
    r = json.load(open(path))
    acc = [x * 100 for x in r["acc"]]
    k = max(1, len(acc) // 10)
    early = max(sum(acc[i:i + 10]) / len(acc[i:i + 10]) for i in range(max(1, len(acc) // 2)))
    return dict(final=sum(acc[-k:]) / k, mean=sum(acc) / len(acc), drop=early - sum(acc[-k:]) / k,
                dead=sum(r["dead"][-1]) / len(r["dead"][-1]) * 100)


def report(benches, seeds):
    pooled = {}
    for bench in benches:
        R, cfg_of = {}, {}
        for n in METHODS:
            c = best(bench, n)
            if c is None:
                continue
            cfg_of[n] = c
            for s in seeds:
                p = final_file(bench, n, c, s)
                if os.path.exists(p) and json.load(open(p)).get("sweep_config") == c:
                    R.setdefault(n, {})[s] = load(p)
        for lab in ABLATIONS:
            for s in seeds:
                p = os.path.join(NEW, bench, "ablate", f"{lab}_seed{s}.json")
                if os.path.exists(p):
                    R.setdefault(lab, {})[s] = load(p)
        if not R:
            continue
        tuned = {n: score(bench, n, cfg_of[n]) for n in DENSE_MATCHED if n in cfg_of}
        bd = max(tuned, key=tuned.get) if tuned else None
        print(f"\n[{bench}]  best size-matched dense (picked on tuning seed) = {bd}")
        print(f"  {'method':18s} n  final (last 10%)  mean   drop  dead   setting")
        for n in sorted(R, key=lambda n: -st.mean(v["final"] for v in R[n].values())):
            v = list(R[n].values())
            f = [x["final"] for x in v]
            sd = st.stdev(f) if len(f) > 1 else 0
            print(f"  {n:18s} {len(v)}  {st.mean(f):6.2f} ± {sd:4.2f}   {st.mean(x['mean'] for x in v):6.2f} "
                  f"{st.mean(x['drop'] for x in v):5.2f} {st.mean(x['dead'] for x in v):5.1f}%  {tag(cfg_of.get(n, {})) if n in cfg_of else ''}")
        comps = [("myco", bd, "A. mycorrhizal vs best dense"),
                 ("grad-fusion", bd, "A. grad-fusion vs best dense"),
                 ("recipe", bd, "A. recipe vs best dense"),
                 ("myco", "recipe", "B. mycorrhizal vs recipe"),
                 ("grad-fusion", "recipe", "B. grad-fusion vs recipe"),
                 ("myco", "cbp-full", "C. mycorrhizal vs full-size cbp (10x)")]
        comps += [("myco", lab, f"D. myco vs {lab}") for lab in ABLATIONS]
        comps += [("flow", bd, "E. flow (no fusion) vs best dense"),
                  ("flow", "myco", "E. fusion check: flow vs myco"),
                  ("flow", "grad", "E. score: flow vs |w x grad|"),
                  ("flow", "recipe", "E. score: flow vs magnitude (recipe)"),
                  ("flow", "cbp-full", "E. flow vs full-size cbp (10x)")]
        print("  paired differences (A - B), 95% interval:")
        for a, b, label in comps:
            if a in R and b in R:
                ss = sorted(set(R[a]) & set(R[b]))
                d = [R[a][s]["final"] - R[b][s]["final"] for s in ss]
                if d:
                    print(f"    {label:40s} {a} - {b}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {ci(d)}")
                    if label[0] in "ABE":
                        pooled.setdefault(label, []).append(d)
        if R.get("myco") and any(l in R for l in ABLATIONS):
            print("  (D rows: positive = removing or swapping that piece hurt)")
    if len(benches) > 1 and pooled:
        print("\nAll benchmarks together:")
        for k, ds in pooled.items():
            d = [x for dd in ds for x in dd]
            print(f"  {k:40s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs, "
                  f"ahead on {sum(st.mean(dd) > 0 for dd in ds)}/{len(ds)} benchmarks  {ci(d)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", nargs="+", choices=["pmnist", "rlmnist", "lpcifar"],
                    default=["rlmnist", "lpcifar", "pmnist"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    seeds = list(range(a.seeds))
    if not a.report:
        for b in a.benchmarks:
            run_bench(b, seeds, a.lanes, extra)
    report(a.benchmarks, seeds)


if __name__ == "__main__":
    main()
