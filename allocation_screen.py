"""
Allocation screen at an exact budget (after budget_pilot.py). Tuning seeds only (100-102): a design decision, no claims.

Why: holding each layer's connection count exact (--exact_budget --trim_every_step) cost our method about 3.5 points on
the development seeds. In the drifting runs the connections had not grown evenly: on permuted MNIST the first layer ended
near 17% density but the hidden-to-hidden layers near 25-35%. Fairness requires only that the TOTAL number of weights
match the dense baseline, so this screen asks whether a different split of the same total -- a sparser first layer and
denser hidden layers -- recovers part of the loss. (pmnist_screen.py tried only the opposite direction, a denser first
layer, with the drifting method, on permuted MNIST.)

Arms, MLP benchmarks (the CNN's drift grew all layers about evenly), the final method's settings otherwise unchanged:
  exact-fD   --exact_budget --trim_every_step --first_density fD, fD in {0.12, 0.10 (uniform), 0.075, 0.05, 0.03}
             (CIFAR-10: 0.11 instead of 0.12, whose first layer holds 86% of the connections);
             the two hidden-to-hidden layers share the rest of the same total (printed by --plan)
  drift      the original method, whose budget drifts (reference: how much of the gap is recovered)
Reported per benchmark: mean over seeds 100-102, each allocation minus uniform (paired) and minus drift, and the
realized end densities (every exact run must end exactly at its budget).
READING (fixed now): allocation is worth tuning on a benchmark if its best non-uniform setting beats uniform on all three
seeds; it is worth making part of the method if that holds on at least two of the three benchmarks.

  python allocation_screen.py --plan
  python allocation_screen.py --lanes 8
  python allocation_screen.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B

ROOT = "alloc_screen"
SEEDS = [100, 101, 102]
BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar")]
FIRSTS = {"pmnist": [0.12, 0.10, 0.075, 0.05, 0.03], "rlmnist": [0.12, 0.10, 0.075, 0.05, 0.03],
          "lpcifar": [0.11, 0.10, 0.075, 0.05, 0.03]}   # CIFAR: 0.12 would leave the hidden layers a negative density
IN_DIM = {"pmnist": 784, "rlmnist": 784, "lpcifar": 3072}


def arms(b):
    return [f"exact-{f:g}" for f in FIRSTS[b]] + ["drift"]


def command(a, b, arm, seed, out):
    import swap_study as S
    argv = S.command(a, b, "l2er", {}, seed, out, [])
    if arm == "drift":
        return argv
    f = float(arm.split("-")[1])
    return argv + ["--exact_budget", "--trim_every_step", "--first_density", f"{f:g}"]


def other_density(b, f, width=256, d=0.1):
    n0, nh = IN_DIM[b] * width, width * width
    return (d * (n0 + 2 * nh) - f * n0) / (2 * nh)


def path(a, b, arm, s):
    return os.path.join(ROOT, f"{a}_{b}", f"{arm}__s{s}.json")


def log_of(out):
    return os.path.join("logs", "alloc_" + out.replace(os.sep, "_").replace(".json", ".txt"))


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
    return [(a, b, arm, s, path(a, b, arm, s)) for a, b in BENCHES for arm in arms(b) for s in SEEDS]


def vals(a, b, arm):
    ps = [path(a, b, arm, s) for s in SEEDS]
    return [B.final_of(p) for p in ps] if all(os.path.exists(p) for p in ps) else None


def report():
    print("ALLOCATION SCREEN at an exact budget (tuning seeds 100-102; final accuracy)")
    worth, bad = [], []
    for a, b in BENCHES:
        V = {arm: vals(a, b, arm) for arm in arms(b)}
        print(f"\n[{a.upper()} {b}]   drift (reference): " + (f"{st.mean(V['drift']):.2f}" if V["drift"] else "-"))
        uni = V["exact-0.1"]
        best = None
        for f in FIRSTS[b]:
            arm = f"exact-{f:g}"
            v = V[arm]
            if not v:
                print(f"  first {f:<6g} not complete")
                continue
            line = f"  first {f:<6g} hidden {other_density(b, f):.3f}   {st.mean(v):6.2f}"
            if uni and f != 0.10:
                d = [x - y for x, y in zip(v, uni)]
                wins = sum(x > 0 for x in d)
                line += f"   minus uniform {st.mean(d):+.2f} ({wins}/3 seeds)"
                if best is None or st.mean(v) > best[1]:
                    best = (f, st.mean(v), wins)
            if V["drift"]:
                line += f"   minus drift {st.mean(x - y for x, y in zip(v, V['drift'])):+.2f}"
            print(line)
            for s in SEEDS:
                r = json.load(open(path(a, b, arm, s)))
                if r.get("live") is not None and r["live"] != r.get("budget"):
                    bad.append(f"{b} {arm} seed {s}")
        if best and uni:
            ok = best[2] == 3 and best[1] > st.mean(uni)
            worth.append(ok)
            print(f"  best non-uniform: first {best[0]:g} ({best[1]:.2f}); "
                  + ("BEATS uniform on all three seeds" if ok else "does not beat uniform on all three seeds"))
    if len(worth) == len(BENCHES):
        print(f"\nREADING: allocation worth making part of the method: "
              f"{'YES' if sum(worth) >= 2 else 'no'} ({sum(worth)} of {len(BENCHES)} benchmarks)")
    print("BUDGET CHECK: " + ("every exact run ends exactly at its budget" if not bad else "MISMATCH: " + "; ".join(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for b in ("pmnist", "lpcifar"):
            print(f"  {b}: " + ", ".join(f"first {f:g} -> hidden {other_density(b, f):.3f}" for f in FIRSTS[b]))
        for arm in ("exact-0.05", "drift"):
            argv = command("mlp", "pmnist", arm, 100, "PLAN.json")
            print(f"  {arm:10s}: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))
        print(f"  runs: {len(jobs())}")
        return
    if not a.report:
        js = jobs()
        todo = [j for j in js if not os.path.exists(j[4])]
        print(f"ALLOCATION SCREEN: {len(js)} runs, {len(js) - len(todo)} done, {len(todo)} to go", flush=True)
        n = [0]

        def one(j):
            msg = run(j)
            n[0] += 1
            print(f"  [{n[0]}/{len(todo)}] {j[1]} {j[2]} seed {j[3]}: {msg}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))
    report()


if __name__ == "__main__":
    main()
