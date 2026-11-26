"""
Pilot after the budget-drift finding (budget_drift.py): unit resets let our networks' connection count drift upward
(+30% to +150% by the end of training), so the "same weight budget" comparisons were not at the same budget. With
--exact_budget every layer returns to exactly its initial connection count at each rewiring: a reset still refills a
unit, and rewiring then also withdraws that excess, by lowest flow.

This is a PILOT on the development seeds 0-4 (no claims are made from it): does the advantage survive at an exact budget?
Arms, at the final method's selected settings (nothing re-tuned), all five benchmarks:
  ours          as in the paper (budget drifts)
  ours-exact    with --exact_budget (exact at every rewiring, every 100 steps)
  ours-step     with --exact_budget --trim_every_step (exact after every step; added while the pilot ran)
  dense         the best dense method re-tuned at our tuning budget (budget_study.py), at its selected setting
Reported: per benchmark and pooled (hierarchical bootstrap), ours-exact minus ours and ours-exact minus dense; and a
check of every ours-exact run's final connection count against its budget (must be exact), plus the drift of ours.

  python budget_pilot.py --plan
  python budget_pilot.py --lanes 8
  python budget_pilot.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import stats_extra as X

ROOT = "budget_pilot"
SEEDS = [0, 1, 2, 3, 4]
ARMS = ["ours", "ours-exact", "ours-step", "dense"]


def command(a, b, arm, seed, out):
    if arm == "dense":
        m = B.best_dense(a, b)
        return B.command(a, b, m, B.b_best(a, b, m)[1], seed, out, [])
    import swap_study as S
    argv = S.command(a, b, "l2er", {}, seed, out, [])
    return argv + {"ours": [], "ours-exact": ["--exact_budget"],
                   "ours-step": ["--exact_budget", "--trim_every_step"]}[arm]


def path(a, b, arm, s):
    return os.path.join(ROOT, f"{a}_{b}", f"{arm}__s{s}.json")


def log_of(out):
    return os.path.join("logs", "bpilot_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def run(job):
    a, b, arm, s, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(command(a, b, arm, s, out), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.2f}%"


def jobs():
    return [(a, b, arm, s, path(a, b, arm, s)) for a, b in B.BENCHES for arm in ARMS for s in SEEDS]


def vals(a, b, arm):
    ps = [path(a, b, arm, s) for s in SEEDS]
    return [B.final_of(p) for p in ps] if all(os.path.exists(p) for p in ps) else None


def end_density(p):
    r = json.load(open(p))
    d = r["dens"][-1]
    d = list(d.values()) if isinstance(d, dict) else d
    return st.mean(d), r.get("live"), r.get("budget")


def report():
    print("BUDGET PILOT (development seeds 0-4; final accuracy)")
    per_fix, per_dense, per_step, bad = {}, {}, {}, []
    for a, b in B.BENCHES:
        V = {arm: vals(a, b, arm) for arm in ARMS}
        print(f"\n[{a.upper()} {b}]  " + "   ".join(f"{arm} {st.mean(v):.2f}" if v else f"{arm} -" for arm, v in V.items()))
        if V["ours"] and V["ours-exact"]:
            d = [y - x for x, y in zip(V["ours"], V["ours-exact"])]
            per_fix[f"{a} {b}"] = d
            print(f"  ours-exact minus ours:  {B.fmt(d)}")
        if V["ours"] and V["ours-step"]:
            d = [y - x for x, y in zip(V["ours"], V["ours-step"])]
            per_step[f"{a} {b}"] = d
            print(f"  ours-step minus ours:   {B.fmt(d)}")
            print(f"  ours-step minus dense:  {B.fmt([y - x for x, y in zip(V['dense'], V['ours-step'])])}" if V["dense"] else "")
        if V["dense"] and V["ours-exact"]:
            d = [y - x for x, y in zip(V["dense"], V["ours-exact"])]
            per_dense[f"{a} {b}"] = d
            print(f"  ours-exact minus dense: {B.fmt(d)}")
        for arm in ("ours", "ours-exact", "ours-step"):
            dens = []
            for s in SEEDS:
                p = path(a, b, arm, s)
                if os.path.exists(p):
                    m, live, budget = end_density(p)
                    dens.append(m)
                    if arm != "ours" and live is not None and live != budget:
                        bad.append(f"{a} {b} seed {s}: live {live} vs budget {budget}")
            if dens:
                print(f"  {arm:10s} mean layer density at the end {st.mean(dens):.4f} (target 0.1000)")
    if len(per_fix) == len(B.BENCHES):
        print(f"\nPOOLED ours-exact minus ours:  {X.fmt(per_fix)}")
    if len(per_dense) == len(B.BENCHES):
        print(f"POOLED ours-exact minus dense: {X.fmt(per_dense)}")
    if len(per_step) == len(B.BENCHES):
        print(f"POOLED ours-step minus ours:   {X.fmt(per_step)}")
    print("\nBUDGET CHECK (ours-exact, ours-step): " + ("every run ends exactly at its budget" if not bad else "MISMATCH: " + "; ".join(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for arm in ARMS:
            argv = command("mlp", "pmnist", arm, 0, "PLAN.json")
            print(f"  {arm:10s}: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))
        print(f"  runs: {len(jobs())}")
        return
    if not a.report:
        js = jobs()
        todo = [j for j in js if not os.path.exists(j[4])]
        print(f"BUDGET PILOT: {len(js)} runs, {len(js) - len(todo)} done, {len(todo)} to go", flush=True)
        n = [0]

        def one(j):
            msg = run(j)
            n[0] += 1
            print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {j[2]} seed {j[3]}: {msg}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))
    report()


if __name__ == "__main__":
    main()
