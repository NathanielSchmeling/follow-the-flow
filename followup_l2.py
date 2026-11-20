"""
Follow-up to the weight-decay test (run after `python sweep.py --space l2`).

Step 1, more seeds: the mycorrhizal network + L2 beat SET + L2 by 0.41 points and the
  size-matched dense L2 / shrink-and-perturb networks by 0.5-0.8 on 3/3 seeds. Here the four
  are re-run, with their already-tuned settings, on 5 new seeds (3-7) -> 8 seeds each.
  Files go into the same folders as before (results_tuned_l2, results_tuned).

Step 2, leave-one-out with L2: which mycorrhizal piece accounts for the edge? Each
  variant removes one piece from the final design and keeps everything else, including the
  mycorrhizal network's tuned settings (decay, turnover, starting-weight scale), on seeds 0-4:
    no-flow-mag    prune by |weight| instead of flow         (method myco-nb-mag)
    no-flow-grad   prune by |weight x gradient|              (method myco-nb-grad)
    no-fusion      no redundancy check on new connections    (method flow-dst)
    no-randstart   new connections start at zero weight      (grow_init 0)
  Files go into results_l2_ablate. The variants were not re-tuned, which favors the full
  design slightly; a piece that matters should still show up as a clear, consistent loss.

Step 3, fairer SET control: the original SET paper (Mocanu et al. 2018) starts new
  connections at small random values; our `set` baseline starts them at zero (the RigL /
  "Fantastic Weights" convention). Random starts are one of the mycorrhizal pieces, so SET
  gets them too: decay {1e-3, 3e-3} x starting-weight scale {0.25, 0.5, 1.0}, tuned on seed 100,
  best setting on seeds 0-7. Files go into results_l2_setrand.

  python followup_l2.py            # all steps, 40 runs, resumable (~2.5 h at 3 lanes)
  python followup_l2.py --report   # just the comparison
  python followup_l2.py -- --tasks 3 --cpu   # extra args go to every run (for testing)
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sweep import SMALL, cfg_args, tag

NEW_SEEDS = [3, 4, 5, 6, 7]
ABL_SEEDS = [0, 1, 2, 3, 4]
ABL_DIR = "results_l2_ablate"
SETR_DIR = "results_l2_setrand"
SETR_GRID = [{"sparse_l2": d, "grow_init": g} for d in (1e-3, 3e-3) for g in (0.25, 0.5, 1.0)]
MYCO = ("myco-nobranch", "results_tuned_l2", [])
STEP1 = [MYCO, ("set", "results_tuned_l2", []), ("l2", "results_tuned", SMALL), ("snp", "results_tuned", SMALL)]
# label -> (method to run, changes to the mycorrhizal network's tuned config)
ABLATIONS = {
    "no-flow-mag": ("myco-nb-mag", {}),
    "no-flow-grad": ("myco-nb-grad", {}),
    "no-fusion": ("flow-dst", {}),
    "no-randstart": ("myco-nobranch", {"grow_init": 0.0}),
}


def tuned_cfg(method, folder):
    p = os.path.join(folder, f"{method}_seed0.json")
    if not os.path.exists(p):
        sys.exit(f"Missing {p}. Run `python sweep.py` and `python sweep.py --space l2` first.")
    return json.load(open(p))["sweep_config"]


def run(method, label, fixed, cfg, seed, out, extra):
    if os.path.exists(out):
        return "skipped (done)"
    cmd = [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", method, "--seed", str(seed),
           "--out", out, "--verbose"] + fixed + cfg_args(cfg) + extra
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"followup_{os.path.basename(os.path.dirname(out))}_{label}_seed{seed}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    r = json.load(open(out))
    r["sweep_config"], r["method"], r["run_method"] = cfg, label, method
    json.dump(r, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    return f"done in {(time.time() - t0) / 60:.1f} min"


def jobs():
    myco_cfg = tuned_cfg(*MYCO[:2])
    out = []
    for s in NEW_SEEDS:                                     # seeds outer: partial results stay balanced
        for m, folder, fixed in STEP1:
            out.append((m, m, fixed, tuned_cfg(m, folder), s, os.path.join(folder, f"{m}_seed{s}.json")))
    for s in ABL_SEEDS:
        for label, (m, change) in ABLATIONS.items():
            out.append((m, label, [], dict(myco_cfg, **change), s, os.path.join(ABL_DIR, f"{label}_seed{s}.json")))
    return out


def setr_tune_jobs():
    return [("set", "set-randstart", [], c, 100, os.path.join(SETR_DIR, "tune", f"set-randstart__{tag(c)}.json"))
            for c in SETR_GRID]


def setr_best():
    rows = [(final(j[5]), j[3]) for j in setr_tune_jobs() if os.path.exists(j[5])]
    return max(rows, key=lambda x: x[0])[1] if len(rows) == len(SETR_GRID) else None


def setr_final_jobs():
    best = setr_best()
    return [] if best is None else [("set", "set-randstart", [], best, s, os.path.join(SETR_DIR, f"set-randstart_seed{s}.json"))
                                    for s in range(8)]


# two-sided 95% t critical values by degrees of freedom
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def final(path):
    acc = json.load(open(path))["acc"]
    n = max(1, len(acc) // 10)
    return sum(acc[-n:]) / n * 100


def load(folder, name):
    res = {}
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            if f.startswith(name + "_seed") and f.endswith(".json"):
                r = json.load(open(os.path.join(folder, f)))
                res[r["seed"]] = (final(os.path.join(folder, f)), sum(r["dead"][-1]) / len(r["dead"][-1]) * 100)
    return res


def report():
    rows = {"mycorrhizal + L2": load("results_tuned_l2", "myco-nobranch"),
            "SET + L2": load("results_tuned_l2", "set"),
            "fixed sparse + L2": load("results_tuned_l2", "static"),
            "dense L2 (size-matched)": load("results_tuned", "l2"),
            "dense shrink&perturb (size-matched)": load("results_tuned", "snp")}
    rows["SET + L2 + random starts"] = load(SETR_DIR, "set-randstart")
    rows.update({f"minus {k[3:]}" if k.startswith("no-") else k: load(ABL_DIR, k) for k in ABLATIONS})
    W = max(len(k) for k in rows)
    print(f"\n{'':{W}s}  n   final acc (last 10%)   dead units")
    for k, v in rows.items():
        if v:
            a = [x[0] for x in v.values()]
            sd = f" ± {st.stdev(a):.2f}" if len(a) > 1 else ""
            print(f"{k:{W}s}  {len(v)}   {st.mean(a):6.2f}{sd:8s}        {st.mean(x[1] for x in v.values()):5.1f}%")

    M = rows["mycorrhizal + L2"]
    print("\nMycorrhizal + L2 minus each, paired on shared seeds (95% interval of the mean difference):")
    for k, v in rows.items():
        seeds = sorted(set(M) & set(v))
        if k == "mycorrhizal + L2" or not seeds:
            continue
        d = [M[s][0] - v[s][0] for s in seeds]
        if len(d) > 1:
            h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / len(d) ** 0.5
            ci = f"[{st.mean(d) - h:+.2f}, {st.mean(d) + h:+.2f}]" + ("  excludes 0" if abs(st.mean(d)) > h else "")
        else:
            ci = ""
        print(f"  vs {k:{W}s} {st.mean(d):+6.2f} pts, better on {sum(x > 0 for x in d)}/{len(d)} seeds  {ci}")
    if setr_best() is not None:
        print("\nSET + random starts, tuning seed 100:")
        for j in setr_tune_jobs():
            print(f"    {final(j[5]):6.2f}  {tag(j[3])}" + ("  <- best" if j[3] == setr_best() else ""))
    print("\nFor the leave-one-out rows, a positive difference means removing that piece hurt.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        for d in (ABL_DIR, os.path.join(SETR_DIR, "tune")):
            os.makedirs(d, exist_ok=True)

        def one(j):
            print(f"  {j[1]} {tag(j[3])} seed {j[4]}: {run(*j, extra)}", flush=True)
        for name, js in [("Steps 1-2 (more seeds, leave-one-out)", jobs),
                         ("Step 3a (SET + random starts, tuning)", setr_tune_jobs),
                         ("Step 3b (SET + random starts, best setting on seeds 0-7)", setr_final_jobs)]:
            all_j = js()
            todo = [j for j in all_j if not os.path.exists(j[5])]
            print(f"{name}: {len(all_j)} runs, {len(all_j) - len(todo)} done, {len(todo)} to go", flush=True)
            with ThreadPoolExecutor(a.lanes) as ex:
                list(ex.map(one, todo))
    report()


if __name__ == "__main__":
    main()
