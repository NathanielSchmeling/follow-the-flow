"""
Laptop screen: three ways to remove the first-layer handicap on permuted MNIST (pmnist_diag.py found that the final
method's first-layer wiring starts every task at chance and is rebuilt within the task). Post hoc: chosen after
newbase_study.py, er_followup_study.py and pmnist_diag.py. Tuning seeds only (100-102); whatever is carried forward is
confirmed later on all five benchmarks and fresh seeds 15-19.

Every arm is the final method (confirm/mlp_pmnist settings) with one first-layer change (plasticity_expr.py flags;
all off by default), four settings each, all on seeds 100-102:
  fast     faster first-layer turnover:     --zeta_first {0.1, 0.2, 0.4, 0.8}      (other layers keep zeta 0.05)
  noinput  first-layer score without input activity: --first_score noinput, with --zeta_first {0.05, 0.1, 0.2, 0.4}
  denser   more density in the first layer at the same total: --first_density {0.11, 0.12, 0.135, 0.15}
           (the two other hidden layers then share the rest: about 0.085, 0.069, 0.047, 0.024)
  final    the final method itself on the same seeds (reference)
Reported: mean over seeds 100-102 for every setting, each arm's best, its difference to the final method (paired over
the three seeds), and, as the target, L2 + effective rank's stage-B mean on the same seeds (newbase_study.py, 87.93).
CARRY FORWARD (fixed now): the arm whose best setting has the highest mean, if it beats the final method on all three
seeds; otherwise none.

  python pmnist_screen.py --lanes 3
  python pmnist_screen.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "pmnist_screen"
SEEDS = [100, 101, 102]
ARMS = {
    "final": [{}],
    "fast": [{"zeta_first": z} for z in (0.1, 0.2, 0.4, 0.8)],
    "noinput": [{"first_score": "noinput", "zeta_first": z} for z in (0.05, 0.1, 0.2, 0.4)],
    "denser": [{"first_density": f} for f in (0.11, 0.12, 0.135, 0.15)],
}
TARGET = 87.93      # L2 + effective rank, stage-B mean over seeds 100-102 (newbase_study.py)


def fmtv(v):
    return v if isinstance(v, str) else f"{v:g}"


def tag(c):
    return "_".join(f"{k}{fmtv(v)}" for k, v in sorted(c.items())) or "final"


def final_cfg():
    return json.load(open(os.path.join("confirm", "mlp_pmnist", "final_seed5.json")))["sweep_config"]


def path(arm, c, s):
    return os.path.join(ROOT, f"{arm}__{tag(c)}__s{s}.json")


def final_of(p):
    acc = json.load(open(p))["acc"]
    k = max(1, len(acc) // 10)
    return 100 * st.mean(acc[-k:])


def command(c, s, out, extra):
    cfg = dict(final_cfg(), **c)
    return [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", "flow-dst", "--benchmark", "pmnist",
            "--tasks", "400", "--images_per_task", "10000", "--lr", "0.1", "--seed", str(s), "--out", out,
            "--verbose"] + [x for k, v in cfg.items() for x in (f"--{k}", fmtv(v))] + extra


def run(job, extra):
    arm, c, s = job
    out = path(arm, c, s)
    if os.path.exists(out):
        return
    os.makedirs(ROOT, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"screen_{arm}__{tag(c)}__s{s}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(command(c, s, out, extra), stdout=f, stderr=subprocess.STDOUT)
    msg = f"FAILED (exit {rc}), see {log}" if rc else f"done in {(time.time() - t0) / 60:.1f} min, {final_of(out):.2f}%"
    print(f"  {arm} {tag(c)} seed {s}: {msg}", flush=True)


def report():
    vals = {}
    for arm, cfgs in ARMS.items():
        for c in cfgs:
            ps = [path(arm, c, s) for s in SEEDS]
            if all(os.path.exists(p) for p in ps):
                vals[(arm, tag(c))] = {s: final_of(p) for s, p in zip(SEEDS, ps)}
    fin = vals.get(("final", "final"))
    print("PERMUTED-MNIST SCREEN (final accuracy, mean over seeds 100-102)")
    print(f"  target: L2 + effective rank {TARGET:.2f}")
    if fin:
        print(f"  final method {st.mean(fin.values()):.2f}  (seeds: " + ", ".join(f"{v:.2f}" for v in fin.values()) + ")")
    best = {}
    for arm, cfgs in ARMS.items():
        if arm == "final":
            continue
        print(f"  {arm}:")
        for c in cfgs:
            v = vals.get((arm, tag(c)))
            if v is None:
                print(f"    {tag(c):40s} not complete")
                continue
            d = f"   vs final {st.mean(v[s] - fin[s] for s in SEEDS):+.2f}, better on " \
                f"{sum(v[s] > fin[s] for s in SEEDS)}/3" if fin else ""
            print(f"    {tag(c):40s} {st.mean(v.values()):.2f}{d}")
            if arm not in best or st.mean(v.values()) > st.mean(best[arm][1].values()):
                best[arm] = (tag(c), v)
    if fin and len(best) == len(ARMS) - 1 and all(len(vals) for vals in [vals]):
        arm, (t, v) = max(best.items(), key=lambda kv: st.mean(kv[1][1].values()))
        wins = all(v[s] > fin[s] for s in SEEDS)
        print(f"\nBEST: {arm} ({t}) {st.mean(v.values()):.2f}, vs final {st.mean(v[s] - fin[s] for s in SEEDS):+.2f}, "
              f"vs target {st.mean(v.values()) - TARGET:+.2f}")
        print("CARRY FORWARD: " + (f"{arm} -> full protocol on all five benchmarks, fresh seeds 15-19" if wins
                                   else "none (the best arm does not beat the final method on all three seeds)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if not a.report:
        jobs = [(arm, c, s) for arm, cfgs in ARMS.items() for c in cfgs for s in SEEDS]
        todo = [j for j in jobs if not os.path.exists(path(*j))]
        print(f"PERMUTED-MNIST SCREEN: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(lambda j: run(j, extra), todo))
    report()


if __name__ == "__main__":
    main()
