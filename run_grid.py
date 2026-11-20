"""
Run the whole plasticity grid: every method x every seed, skipping runs that are
already in the results file (so it can be stopped and restarted at any time).

  python run_grid.py                      # all 14 methods, seeds 0 1 2
  python run_grid.py --lanes 3            # run 3 at a time (recommended on one GPU)
  python run_grid.py --methods myco set   # a subset
  python run_grid.py --dry_run            # list what would run

Seeds are the outer loop, so partial results stay balanced across methods.
Extra arguments after `--` are passed to plasticity_expr.py, e.g.
  python run_grid.py -- --tasks 200
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plasticity_expr import DENSE, SPARSE, ABLATE

RESULTS = "results"          # one JSON file per run (parallel runs never share a file)


def out_path(m, s):
    return os.path.join(RESULTS, f"{m}_seed{s}.json")


def done():
    """(method, seed) pairs already finished in RESULTS."""
    keys = set()
    if os.path.isdir(RESULTS):
        for f in os.listdir(RESULTS):
            if f.endswith(".json"):
                try:
                    r = json.load(open(os.path.join(RESULTS, f)))
                    keys.add((r["method"], r["seed"]))
                except Exception:
                    pass
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=[m for m in DENSE + SPARSE if m not in ABLATE])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--results", default="results",
                    help="results folder; use a new one for a variant, e.g. --results results_randinit")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    global RESULTS
    RESULTS = a.results

    finished = done()
    todo = [(s, m) for s in a.seeds for m in a.methods if (m, s) not in finished]
    n_done = sum((m, s) in finished for s in a.seeds for m in a.methods)
    print(f"{len(a.seeds) * len(a.methods)} runs in total, {n_done} already done, {len(todo)} to go", flush=True)
    if a.dry_run:
        for s, m in todo:
            print(f"  {m} seed {s}")
        return
    os.makedirs("logs", exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    def one(job):
        s, m = job
        t0 = time.time()
        cmd = [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", m, "--seed", str(s),
               "--out", out_path(m, s), "--verbose"] + extra
        with open(os.path.join("logs", f"{os.path.basename(RESULTS)}_{m}_seed{s}.txt"), "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        status = "done" if rc == 0 else f"FAILED (exit {rc}), see logs/{os.path.basename(RESULTS)}_{m}_seed{s}.txt"
        print(f"  {m} seed {s}: {status} in {(time.time() - t0) / 60:.1f} min", flush=True)

    with ThreadPoolExecutor(max_workers=a.lanes) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
