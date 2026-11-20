"""
Fair hyperparameter sweep for the size-matched comparison.

The small dense baselines (41 units/layer, the same number of connections as the
10%-dense mycorrhizal network) were run with one setting each. Here every method,
including the mycorrhizal network, gets a small grid:

  phase 1 (tune):  every config, on a TUNING seed (100) not used for evaluation
  phase 2 (final): each method's best config on the evaluation seeds 0 1 2

Selecting on a separate seed keeps the final numbers free of selection bias.
Each method gets 3-6 configs (the paper's own grids where it gave them).

  python sweep.py                 # both phases (resumable)
  python sweep.py --phase tune    # just phase 1
  python sweep.py --show          # print the tuning table so far
  python sweep.py -- --tasks 3 --cpu   # extra args go to every run (for testing)

Then:  python summarize.py results results_randinit results_small_dense results_tuned

Second experiment (sparse networks + weight decay):
  python sweep.py --space l2
  python summarize.py results results_tuned results_tuned_l2
"""
import argparse, itertools, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TUNE_DIR, FINAL_DIR = "results_sweep_tune", "results_tuned"     # set by --space
TUNE_SEED, EVAL_SEEDS = 100, [0, 1, 2]
SMALL = ["--width", "41"]


def grid(**axes):
    keys = list(axes)
    for vals in itertools.product(*axes.values()):
        yield dict(zip(keys, vals))


# method -> (fixed args, list of tuned settings). Values in brackets were the defaults before.
SPACE = {
    # L2: paper's grid {1e-3, 1e-4, 1e-5}, half-steps, extended upward after the
    # first sweep picked the top value (1e-3)                            [1e-4]
    "l2": (SMALL, list(grid(l2=[1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]))),
    # Shrink & perturb: paper's noise grid {1e-4, 1e-5, 1e-6} x decays, decay extended
    # upward for the same reason                                         [1e-4, 1e-5]
    "snp": (SMALL, list(grid(l2=[1e-2, 3e-3, 1e-3, 1e-4], perturb=[1e-4, 1e-5, 1e-6]))),
    # Continual backprop: paper's {1e-4, 1e-5, 1e-6} per example, x16 per batch,
    # plus a faster rate since a 41-unit layer has few units to replace. Best was
    # inside the grid, so not extended                                   [1.6e-3]
    "cbp": (SMALL, list(grid(replacement_rate=[1.6e-5, 1.6e-4, 1.6e-3, 6.4e-3]))),
    # Weight reinitialization: fraction of weights reset per update, extended upward [1e-3]
    "wreinit": (SMALL, list(grid(reinit_frac=[1e-1, 3e-2, 1e-2, 1e-3, 1e-4]))),
    # Plain backprop has nothing to tune at a fixed learning rate; it is re-run on the
    # tuning seed only so its row appears in the table.
    "bp": (SMALL, [{}]),
    # Mycorrhizal network, final design (flow + fusion + random-start growth, fixed
    # budget): turnover rate x starting-weight scale, extended toward faster turnover
    # and smaller starting weights                                       [0.05, 1.0]
    "myco-nobranch": ([], list(grid(zeta=[0.02, 0.05, 0.1, 0.2], grow_init=[0.25, 0.5, 1.0]))),
}


# Second experiment: does mycorrhizal rewiring add anything ON TOP OF weight decay?
# The sparse networks get L2 (tuned the same way); compare against the tuned small dense
# L2 network from the main space. Controls: a fixed sparse mask + L2 (no rewiring) and
# standard sparse training (magnitude pruning, zero-start growth) + L2.
SPACE_L2 = {
    "myco-nobranch": ([], list(grid(sparse_l2=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                                    zeta=[0.2], grow_init=[0.25])) +
                          list(grid(sparse_l2=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                                    zeta=[0.1], grow_init=[0.5]))),
    "static": ([], list(grid(sparse_l2=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2]))),
    "set": ([], list(grid(sparse_l2=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2]))),
}
SPACES = {"main": (SPACE, "results_sweep_tune", "results_tuned"),
          "l2": (SPACE_L2, "results_sweep_tune_l2", "results_tuned_l2")}


def tag(cfg):
    return "default" if not cfg else "_".join(f"{k}{v:g}" for k, v in cfg.items())


def cfg_args(cfg):
    return [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")]


def run_one(method, cfg, seed, out, extra):
    if os.path.exists(out):
        return "skipped (done)"
    fixed, _ = SPACE[method]
    cmd = [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", method, "--seed", str(seed),
           "--out", out, "--verbose"] + fixed + cfg_args(cfg) + extra
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "sweep_" + os.path.basename(out).replace(".json", ".txt"))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    r = json.load(open(out))
    r["sweep_config"] = cfg
    json.dump(r, open(out, "w"))
    return f"done in {(time.time() - t0) / 60:.1f} min"


def final_acc(path):
    r = json.load(open(path))
    acc = r["acc"]
    n = max(1, len(acc) // 10)
    return sum(acc[-n:]) / n * 100


def tuning_table():
    best = {}
    print(f"\nTuning seed {TUNE_SEED}: final accuracy (last 10% of tasks)")
    for m, (_, cfgs) in SPACE.items():
        rows = []
        for cfg in cfgs:
            p = os.path.join(TUNE_DIR, f"{m}__{tag(cfg)}.json")
            if os.path.exists(p):
                rows.append((final_acc(p), cfg))
        if not rows:
            continue
        rows.sort(key=lambda x: -x[0])
        best[m] = rows[0][1]
        n_total = len(cfgs)
        edges = []
        for k, v in best[m].items():
            vals = sorted({c[k] for c in cfgs})
            if len(vals) > 1 and v in (vals[0], vals[-1]):
                edges.append(f"{k}={v:g} is the {'lowest' if v == vals[0] else 'highest'} value tried")
        print(f"  {m}  ({len(rows)}/{n_total} configs done)")
        for acc, cfg in rows:
            mark = "  <- best" if cfg is rows[0][1] else ""
            print(f"      {acc:6.2f}  {tag(cfg)}{mark}")
        if edges and len(rows) == n_total:
            print(f"      NOTE: best is at the edge of the grid ({'; '.join(edges)})")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "final", "both"], default="both")
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--space", choices=list(SPACES), default="main",
                    help="main = size-matched sweep; l2 = sparse networks with weight decay")
    a, extra = ap.parse_known_args()
    global SPACE, TUNE_DIR, FINAL_DIR
    SPACE, TUNE_DIR, FINAL_DIR = SPACES[a.space]
    if extra and extra[0] == "--":
        extra = extra[1:]
    if a.show:
        tuning_table()
        return

    if a.phase in ("tune", "both"):
        os.makedirs(TUNE_DIR, exist_ok=True)
        jobs = [(m, c, TUNE_SEED, os.path.join(TUNE_DIR, f"{m}__{tag(c)}.json"))
                for m, (_, cfgs) in SPACE.items() for c in cfgs]
        todo = [j for j in jobs if not os.path.exists(j[3])]
        print(f"Phase 1 (tune, seed {TUNE_SEED}): {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

        def one(j):
            print(f"  {j[0]} {tag(j[1])}: {run_one(*j, extra)}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))

    best = tuning_table()

    if a.phase in ("final", "both"):
        missing = [m for m in SPACE if m not in best]
        if missing:
            print(f"\nCannot start phase 2: no tuning results yet for {missing}")
            return
        os.makedirs(FINAL_DIR, exist_ok=True)
        jobs = [(m, best[m], s, os.path.join(FINAL_DIR, f"{m}_seed{s}.json"))
                for m in SPACE if m != "bp" for s in EVAL_SEEDS]
        # if a better setting was found since the last final run, set the old file aside
        old_dir = os.path.join(FINAL_DIR, "superseded")
        for m, cfg, sd, path in jobs:
            if os.path.exists(path) and json.load(open(path)).get("sweep_config") != cfg:
                os.makedirs(old_dir, exist_ok=True)
                prev = tag(json.load(open(path)).get("sweep_config", {}))
                os.replace(path, os.path.join(old_dir, f"{m}_seed{sd}__{prev}.json"))
                print(f"  {m} seed {sd}: best setting changed from {prev} to {tag(cfg)}; will rerun")
        todo = [j for j in jobs if not os.path.exists(j[3])]
        print(f"\nPhase 2 (best config, seeds {EVAL_SEEDS}): {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

        def one(j):
            print(f"  {j[0]} {tag(j[1])} seed {j[2]}: {run_one(*j, extra)}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))
        if a.space == "main":
            print("\nDone. Compare with:\n  python summarize.py results results_randinit results_small_dense results_tuned")
        else:
            print("\nDone. Compare with:\n  python summarize.py results results_tuned results_tuned_l2")


if __name__ == "__main__":
    main()
