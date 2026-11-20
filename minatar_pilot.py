"""
Switching-MinAtar pilot: does plain DQN lose plasticity when it keeps cycling through games,
and if so, does a flow-rewired network keep it?

Cycle: breakout -> space_invaders -> asterix -> freeway -> seaquest, 100k steps per visit,
4 cycles (2M steps), seeds 0-2 stacked (minatar_dqn.py).

  python minatar_pilot.py --check     # step 1: plain DQN only (the go-ahead check)
  python minatar_pilot.py             # step 2: all methods (dqn, redo, snp, static, flow)
  python minatar_pilot.py --report

Go-ahead rule, written before the runs:
  plain DQN scores LOWER on its last visit to a game than on its first, on average over the five
  games (each game's change measured relative to its first-visit score) and in at least 3 of 5 games.
  More practice on a game should make it better; doing worse means it is losing the ability to learn.
  If not, this setup shows no plasticity loss and the method comparison is not run.
"""
import argparse, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "minatar"
METHODS = ["dqn", "redo", "snp", "static", "flow"]
SEEDS = [0, 1, 2]


def path(m, s):
    return os.path.join(OUT, f"{m}_seed{s}.json")


def run(m, seeds, extra):
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"minatar_{m}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "minatar_dqn.py"), "--method", m,
                              "--seeds", *map(str, seeds), "--out_dir", OUT, "--verbose"] + extra,
                             stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def visits(r):
    """{game: [score on visit 1, visit 2, ...]}"""
    out = {}
    for g, s in zip(r["schedule"], r["scores"]):
        out.setdefault(g, []).append(s)
    return out


def rel(first, last):
    return (last - first) / max(abs(first), 1.0)


def nmean(xs):
    """Mean ignoring missing values (a visit with no finished episode)."""
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return st.mean(xs) if xs else float("nan")


def report():
    R = {m: {s: json.load(open(path(m, s))) for s in SEEDS if os.path.exists(path(m, s))} for m in METHODS}
    R = {m: v for m, v in R.items() if v}
    if not R:
        print("no results yet")
        return
    games = next(iter(next(iter(R.values())).values()))["games"]
    for m, runs in R.items():
        V = {s: visits(r) for s, r in runs.items()}
        nv = len(next(iter(V.values()))[games[0]])
        print(f"\n[{m}]  score per visit (mean of {len(runs)} seeds; last 25% of each visit)")
        print("  " + "game".ljust(16) + "".join(f"visit {i + 1}".rjust(10) for i in range(nv)) + "   last vs first")
        changes = []
        for g in games:
            row = [nmean([V[s][g][i] for s in V]) for i in range(nv)]
            ch = nmean([rel(V[s][g][0], V[s][g][-1]) for s in V])
            changes.append(ch)
            print("  " + g.ljust(16) + "".join(f"{x:10.2f}" for x in row) + f"   {100 * ch:+6.0f}%")
        dead = st.mean(r["dead"][-1] for r in runs.values()) * 100
        changes = [c for c in changes if not math.isnan(c)]
        print(f"  average change, last vs first visit: {100 * st.mean(changes):+.0f}%, "
              f"worse in {sum(c < 0 for c in changes)}/{len(games)} games;  dead hidden units at the end {dead:.1f}%")
        if m == "dqn":
            ok = st.mean(changes) < 0 and sum(c < 0 for c in changes) >= 3
            print(f"  GO-AHEAD RULE: {'PASSED - plain DQN loses plasticity here' if ok else 'FAILED - no plasticity loss shown; stop'}")
    if "dqn" in R and len(R) > 1:
        print("\nLast cycle, each game's score relative to plain DQN's (same seed), averaged over games:")
        for m in R:
            if m == "dqn":
                continue
            per_seed = []
            for s in sorted(set(R[m]) & set(R["dqn"])):
                Vm, Vd = visits(R[m][s]), visits(R["dqn"][s])
                per_seed.append(nmean([rel(Vd[g][-1], Vm[g][-1]) for g in games]))
            print(f"  {m:7s} vs dqn  {100 * st.mean(per_seed):+6.1f}%, better on {sum(x > 0 for x in per_seed)}/{len(per_seed)} seeds")
        if "flow" in R:
            for b in ("static", "redo", "snp"):
                if b in R:
                    per_seed = [nmean([rel(visits(R[b][s])[g][-1], visits(R["flow"][s])[g][-1]) for g in games])
                                for s in sorted(set(R["flow"]) & set(R[b]))]
                    print(f"  flow vs {b:7s} {100 * st.mean(per_seed):+6.1f}%, better on {sum(x > 0 for x in per_seed)}/{len(per_seed)} seeds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run plain DQN only (go-ahead check)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--parallel", type=int, default=5)
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        ms = ["dqn"] if a.check else METHODS
        jobs = [(m, [s for s in SEEDS if not os.path.exists(path(m, s))]) for m in ms]
        jobs = [j for j in jobs if j[1]]
        print(f"{len(jobs)} processes to run: " + ", ".join(m for m, _ in jobs), flush=True)

        def one(j):
            print(f"  {j[0]} seeds {j[1]}: {run(*j, extra)}", flush=True)
        with ThreadPoolExecutor(max(1, a.parallel)) as ex:
            list(ex.map(one, jobs))
    report()


if __name__ == "__main__":
    main()
