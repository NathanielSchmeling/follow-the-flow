"""
RL pilot 2: does flow rewiring add anything on top of a strong standard SAC setup?

All three use the strong baseline: SAC with LayerNorm in the critic and AdamW weight decay 0.01
on the critic, 8 updates per environment step, 200k steps, seeds 0-2 (stacked, rl_sac_stacked.py).
  strong          dense critic
  strong+static   sparse critic, 25% of connections, fixed mask   (sparsity alone)
  strong+flow     sparse critic, 25%, flow-rewired with random starts
on Hopper-v5 and Walker2d-v5: 6 processes (3 seeds each), run in parallel.

Readings, written before the runs (untuned pilot, so a guide for the next step, not a result):
  - flow beats strong on both tasks   -> it adds to the standard toolkit
  - flow beats static                 -> the rewiring rule matters, not just sparsity
  - static ~ flow                     -> sparsity is what helps (already published)

  python rl_pilot2.py               # resumable
  python rl_pilot2.py --report
  python rl_pilot2.py -- --steps 2000 --cpu     # extra args go to every run (testing)
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "rl_pilot2"
ENVS = ["Hopper-v5", "Walker2d-v5"]
METHODS = {"strong": "sac", "strong+static": "static", "strong+flow": "flow"}
STRONG = ["--layernorm", "--critic_wd", "0.01"]
SEEDS = [0, 1, 2]


def path(env, name, s):
    return os.path.join(OUT, env, f"{METHODS[name]}_strong_seed{s}.json")


def run(env, name, seeds, extra):
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"rl_pilot2_{env}_{name}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "rl_sac_stacked.py"), "--method", METHODS[name],
                              "--env", env, "--seeds", *map(str, seeds), "--out_dir", os.path.join(OUT, env),
                              "--tag", "_strong", "--verbose"] + STRONG + extra, stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def load(p):
    r = json.load(open(p))
    k = max(1, len(r["returns"]) // 10)
    return dict(final=st.mean(r["returns"][-k:]), mean=st.mean(r["returns"]), dead=r["dead"][-1] * 100,
                curve=r["returns"])


def report():
    pooled = {}
    curves = {}
    for env in ENVS:
        R = {n: {s: load(path(env, n, s)) for s in SEEDS if os.path.exists(path(env, n, s))} for n in METHODS}
        if env == "Hopper-v5":                              # pilot 1's bare SAC and flow, for reference
            for n, f in (("bare SAC (pilot 1)", "sac"), ("bare flow (pilot 1)", "flow")):
                R[n] = {s: load(os.path.join("rl_pilot", f"{f}_seed{s}.json")) for s in SEEDS
                        if os.path.exists(os.path.join("rl_pilot", f"{f}_seed{s}.json"))}
        R = {n: v for n, v in R.items() if v}
        if not R:
            continue
        curves[env] = R
        print(f"\n[{env}]\n  {'method':20s} n  final return (last 10%)  mean over run  dead critic units")
        for n in sorted(R, key=lambda n: -st.mean(v["final"] for v in R[n].values())):
            v = list(R[n].values())
            f = [x["final"] for x in v]
            sd = st.stdev(f) if len(f) > 1 else 0
            print(f"  {n:20s} {len(v)}  {st.mean(f):8.1f} ± {sd:6.1f}        {st.mean(x['mean'] for x in v):8.1f}"
                  f"         {st.mean(x['dead'] for x in v):5.1f}%")
        print("  paired differences in final return:")
        for a, b in [("strong+flow", "strong"), ("strong+flow", "strong+static"), ("strong+static", "strong")]:
            if a in R and b in R:
                ss = sorted(set(R[a]) & set(R[b]))
                d = [R[a][s]["final"] - R[b][s]["final"] for s in ss]
                rel = 100 * st.mean(d) / st.mean(R[b][s]["final"] for s in ss)   # % of the baseline's mean
                print(f"    {a:14s} - {b:14s} {st.mean(d):+8.1f} ({rel:+5.1f}%), better on {sum(x > 0 for x in d)}/{len(d)}")
                pooled.setdefault(f"{a} - {b}", []).append((rel, sum(x > 0 for x in d), len(d)))
    if len(curves) > 1:
        print("\nBoth tasks (average of the per-task % differences; seeds better):")
        for k, v in pooled.items():
            print(f"  {k:32s} {st.mean(x[0] for x in v):+5.1f}%, better on {sum(x[1] for x in v)}/{sum(x[2] for x in v)}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(curves), figsize=(7 * len(curves), 4.5), squeeze=False)
        for ax, (env, R) in zip(axes[0], curves.items()):
            for n, v in R.items():
                cs = [x["curve"] for x in v.values()]
                L = min(len(c) for c in cs)
                ax.plot([(i + 1) * 5 for i in range(L)], [st.mean(c[i] for c in cs) for i in range(L)], label=n,
                        linestyle="--" if "pilot 1" in n else "-")
            ax.set_title(f"{env}, 8 updates per step")
            ax.set_xlabel("environment steps (thousands)")
            ax.set_ylabel("evaluation return")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig("rl_pilot2_curves.png", dpi=120)
        print("\nSaved rl_pilot2_curves.png")
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--parallel", type=int, default=6, help="processes at once (each runs 3 seeds)")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        jobs = [(env, n, [s for s in SEEDS if not os.path.exists(path(env, n, s))]) for env in ENVS for n in METHODS]
        jobs = [j for j in jobs if j[2]]
        print(f"{len(jobs)} processes to run: " + ", ".join(f"{e} {n}" for e, n, _ in jobs), flush=True)

        def one(j):
            print(f"  {j[0]} {j[1]} seeds {j[2]}: {run(*j, extra)}", flush=True)
        with ThreadPoolExecutor(max(1, a.parallel)) as ex:
            list(ex.map(one, jobs))
    report()


if __name__ == "__main__":
    main()
