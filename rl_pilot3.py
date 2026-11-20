"""
RL pilot 3: a changing world. Does flow rewiring keep an agent able to re-adapt?

Hopper-v5 whose ground friction changes every 80k steps through a repeating cycle
  x1.0 -> x0.4 (slippery) -> x2.0 (sticky) -> x1.0 -> x0.4 -> x2.0      (480k steps)
(like the Slippery Ant task of Dohare et al., Nature 2024, scaled to a laptop). The cycle repeats
so each friction is met twice: an agent that keeps its plasticity should do at least as well on
the second visit; one that loses it does worse.

SAC, 4 updates per step, no LayerNorm, seeds 0-2 (stacked), 4 processes in parallel:
  sac           dense critic
  static        sparse critic, 25% of connections, fixed mask           (sparsity alone)
  flow          sparse critic, flow-rewired, random starts              (critic loss only)
  flow-actor    same, flow also credits what each connection delivers to the actor

Go-ahead rule, written before the runs:
  1. plain SAC does worse on its second visit to the slippery and sticky segments than on its first
     (otherwise this setup shows no plasticity loss to fix, and we stop)
Then: second-cycle return of each sparse critic vs plain SAC, and flow vs static.

  python rl_pilot3.py               # resumable
  python rl_pilot3.py --report
  python rl_pilot3.py -- --change_every 2000 --cpu     # extra args go to every run (testing)
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "rl_pilot3"
ENV = "Hopper-v5"
FRICTIONS = [1.0, 0.4, 2.0, 1.0, 0.4, 2.0]
METHODS = {"sac": ["--method", "sac"], "static": ["--method", "static"], "flow": ["--method", "flow"],
           "flow-actor": ["--method", "flow", "--flow_signal", "both", "--tag", "_actor"]}
FILE = {"sac": "sac", "static": "static", "flow": "flow", "flow-actor": "flow_actor"}
COMMON = ["--env", ENV, "--replay_ratio", "4", "--frictions", *map(str, FRICTIONS), "--change_every", "80000"]
SEEDS = [0, 1, 2]


def path(n, s):
    return os.path.join(OUT, f"{FILE[n]}_seed{s}.json")


def run(n, seeds, extra):
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"rl_pilot3_{n}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "rl_sac_stacked.py"), *METHODS[n],
                              "--seeds", *map(str, seeds), "--out_dir", OUT, "--verbose"] + COMMON + extra,
                             stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def segments(r):
    """Mean of the last quarter of evaluations inside each friction segment."""
    per = r["change_every"] // r["eval_every"]
    out = []
    for k in range(len(r["frictions"])):
        seg = r["returns"][k * per:(k + 1) * per]
        q = max(1, len(seg) // 4)
        out.append(st.mean(seg[-q:]))
    return out


def report():
    R = {}
    for n in METHODS:
        for s in SEEDS:
            if os.path.exists(path(n, s)):
                r = json.load(open(path(n, s)))
                R.setdefault(n, {})[s] = dict(seg=segments(r), curve=r["returns"], dead=r["dead"][-1] * 100,
                                               fr=r["frictions"], every=r["change_every"] // r["eval_every"])
    if not R:
        print("no results yet")
        return
    fr = next(iter(next(iter(R.values())).values()))["fr"]
    head = "  ".join(f"x{f:g}".rjust(7) for f in fr)
    print(f"\nReturn at the end of each friction segment (mean of seeds):\n  {'method':11s} n  {head}   2nd cycle  dead")
    for n in R:
        v = list(R[n].values())
        segs = [st.mean(x["seg"][k] for x in v) for k in range(len(fr))]
        c2 = st.mean(st.mean(x["seg"][3:]) for x in v)
        print(f"  {n:11s} {len(v)}  " + "  ".join(f"{x:7.0f}" for x in segs) +
              f"   {c2:8.0f}  {st.mean(x['dead'] for x in v):4.1f}%")

    print("\nSecond visit minus first visit, slippery and sticky segments (negative = lost plasticity):")
    for n in R:
        d = [st.mean([R[n][s]["seg"][4] - R[n][s]["seg"][1], R[n][s]["seg"][5] - R[n][s]["seg"][2]]) for s in R[n]]
        tag = "   <- go-ahead rule 1: should be negative" if n == "sac" else ""
        print(f"  {n:11s} {st.mean(d):+8.1f}, worse on second visit for {sum(x < 0 for x in d)}/{len(d)} seeds{tag}")

    print("\nSecond cycle (last three segments), paired by seed:")
    for a, b in [("flow-actor", "sac"), ("flow", "sac"), ("static", "sac"),
                 ("flow-actor", "static"), ("flow", "static"), ("flow-actor", "flow")]:
        if a in R and b in R:
            ss = sorted(set(R[a]) & set(R[b]))
            d = [st.mean(R[a][s]["seg"][3:]) - st.mean(R[b][s]["seg"][3:]) for s in ss]
            base = st.mean(st.mean(R[b][s]["seg"][3:]) for s in ss)
            print(f"  {a:10s} - {b:7s} {st.mean(d):+8.1f} ({100 * st.mean(d) / base:+5.1f}%), better on {sum(x > 0 for x in d)}/{len(d)}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5))
        for n, v in R.items():
            cs = [x["curve"] for x in v.values()]
            L = min(len(c) for c in cs)
            ax.plot([(i + 1) * 5 for i in range(L)], [st.mean(c[i] for c in cs) for i in range(L)], label=n)
        every = next(iter(next(iter(R.values())).values()))["every"] * 5
        for k, f in enumerate(fr):
            ax.axvline(k * every, color="grey", lw=0.6, ls=":")
            ax.text(k * every + 2, ax.get_ylim()[1] * 0.97, f"x{f:g}", fontsize=8, color="grey", va="top")
        ax.set_xlabel("environment steps (thousands)")
        ax.set_ylabel("evaluation return")
        ax.set_title(f"RL pilot 3: {ENV} with changing friction, 4 updates per step")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("rl_pilot3_curves.png", dpi=120)
        print("\nSaved rl_pilot3_curves.png")
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        jobs = [(n, [s for s in SEEDS if not os.path.exists(path(n, s))]) for n in METHODS]
        jobs = [j for j in jobs if j[1]]
        print(f"{len(jobs)} processes to run: " + ", ".join(n for n, _ in jobs), flush=True)

        def one(j):
            print(f"  {j[0]} seeds {j[1]}: {run(*j, extra)}", flush=True)
        with ThreadPoolExecutor(max(1, a.parallel)) as ex:
            list(ex.map(one, jobs))
    report()


if __name__ == "__main__":
    main()
