"""
RL pilot: does SAC at a high replay ratio lose plasticity on this task, and does a
flow-rewired sparse critic help?

  plain SAC  vs  SAC + periodic resets (the standard fix)  vs  SAC + flow-rewired critic
  (--with_set adds a SET-rewired critic, to compare flow with weight-size pruning)
  Hopper-v5, 200k environment steps, 8 updates per step, seeds 0-2.

Default settings, no tuning: the pilot only decides whether the full study is worth running.
Go-ahead rules, written before the runs:
  1. resets beat plain SAC (otherwise this task shows no plasticity loss to fix)
  2. flow trains stably and is at least on par with plain SAC

  python rl_pilot.py                # all runs, resumable (3 at a time)
  python rl_pilot.py --stacked      # faster: each method's missing seeds in one process
  python rl_pilot.py --report
  python rl_pilot.py -- --steps 3000 --cpu    # extra args go to every run (testing)
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "rl_pilot"
METHODS = ["sac", "reset", "flow"]          # --with_set adds the SET-rewired critic
SEEDS = [0, 1, 2]


def path(m, s):
    return os.path.join(OUT, f"{m}_seed{s}.json")


def run(m, s, extra):
    if os.path.exists(path(m, s)):
        return "skipped (done)"
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"rl_pilot_{m}_seed{s}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "rl_sac.py"), "--method", m, "--seed", str(s),
                              "--out", path(m, s), "--verbose"] + extra, stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def run_stacked(m, seeds, extra):
    """All missing seeds of one method in one process (rl_sac_stacked.py): same algorithm, faster."""
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"rl_pilot_{m}_stacked_{'_'.join(map(str, seeds))}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "rl_sac_stacked.py"), "--method", m,
                              "--seeds", *map(str, seeds), "--out_dir", OUT, "--verbose"] + extra,
                             stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def report():
    R = {}
    for m in METHODS:
        for s in SEEDS:
            if os.path.exists(path(m, s)):
                r = json.load(open(path(m, s)))
                k = max(1, len(r["returns"]) // 10)
                R.setdefault(m, {})[s] = dict(final=st.mean(r["returns"][-k:]), mean=st.mean(r["returns"]),
                                               dead=r["dead"][-1] * 100, curve=r["returns"])
    if not R:
        print("no results yet")
        return
    print(f"\n{'method':8s} n  final return (last 10%)  mean over run  dead critic units")
    for m in sorted(R, key=lambda m: -st.mean(v["final"] for v in R[m].values())):
        v = list(R[m].values())
        f = [x["final"] for x in v]
        sd = st.stdev(f) if len(f) > 1 else 0
        print(f"{m:8s} {len(v)}  {st.mean(f):8.1f} ± {sd:6.1f}        {st.mean(x['mean'] for x in v):8.1f}"
              f"         {st.mean(x['dead'] for x in v):5.1f}%")
    print("\npaired differences in final return (same seeds):")
    for a, b, label in [("reset", "sac", "rule 1: resets vs plain SAC (plasticity loss present?)"),
                        ("flow", "sac", "rule 2: flow critic vs plain SAC"),
                        ("flow", "reset", "flow critic vs resets"),
                        ("flow", "set", "flow vs weight-size pruning")]:
        if a in R and b in R:
            ss = sorted(set(R[a]) & set(R[b]))
            d = [R[a][s]["final"] - R[b][s]["final"] for s in ss]
            print(f"  {a:6s} - {b:6s} {st.mean(d):+8.1f}, better on {sum(x > 0 for x in d)}/{len(d)}   [{label}]")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for m in R:
            curves = [v["curve"] for v in R[m].values()]
            L = min(len(c) for c in curves)
            ax.plot([(i + 1) * 5 for i in range(L)], [st.mean(c[i] for c in curves) for i in range(L)], label=m)
        ax.set_xlabel("environment steps (thousands)")
        ax.set_ylabel("evaluation return")
        ax.set_title("RL pilot: Hopper-v5, 8 updates per step")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("rl_pilot_curves.png", dpi=120)
        print("\nSaved rl_pilot_curves.png")
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--with_set", action="store_true", help="also run the SET-rewired critic (3 more runs)")
    ap.add_argument("--stacked", action="store_true",
                    help="run each method's missing seeds together in one process (rl_sac_stacked.py)")
    a, extra = ap.parse_known_args()
    if a.with_set:
        METHODS.append("set")
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report and a.stacked:
        jobs = [(m, [s for s in SEEDS if not os.path.exists(path(m, s))]) for m in METHODS]
        jobs = [j for j in jobs if j[1]]
        print(f"stacked: {len(jobs)} processes for the missing seeds: " +
              ", ".join(f"{m} {ss}" for m, ss in jobs), flush=True)
        os.makedirs(OUT, exist_ok=True)

        def one_s(j):
            print(f"  {j[0]} seeds {j[1]}: {run_stacked(*j, extra)}", flush=True)
        with ThreadPoolExecutor(max(1, len(jobs))) as ex:
            list(ex.map(one_s, jobs))
    elif not a.report:
        jobs = [(m, s) for s in SEEDS for m in METHODS]
        todo = [j for j in jobs if not os.path.exists(path(*j))]
        print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

        def one(j):
            print(f"  {j[0]} seed {j[1]}: {run(*j, extra)}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))
    report()


if __name__ == "__main__":
    main()
