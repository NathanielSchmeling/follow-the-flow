"""
Short laptop screen: does permuted MNIST want a narrower, denser network than the label benchmarks? (post hoc, after
pmnist_diag.py and pmnist_screen.py; tuning seeds only)

Picture to test: permuted MNIST changes the INPUT every task, so the relearning sits in the first layer and it wants few
units that each see many pixels (as the dense competitor: 41 units x 784 pixels); random-label MNIST changes the
LABELS, so it wants many hidden units (our width 256 at 10%). At a fixed weight budget, narrowing the sparse network
raises its density and moves the budget toward the first layer:
    width 256: density 0.100, 78 pixels per first-layer unit, first layer 55% of the weights (our method)
    width 128: density 0.262, 205 pixels, 72%
    width  96: density 0.376, 295 pixels, 78%
    width  64: density 0.611, 479 pixels, 84%
(same total weights as study.n_weights(784, 256, 0.1), uniform density across the sparse layers)

The final method at its confirmed settings for each benchmark, only width and density changed, nothing re-tuned.
SHORT runs: permuted MNIST 100 tasks (of 400), random-label MNIST 50 tasks (of 200); seeds 100-102. For reference, the
best dense method of each benchmark (newbase_study.py's selection) on the same short runs.
READING (fixed now): the picture HOLDS if on permuted MNIST some narrower width beats width 256 on all three seeds
while on random-label MNIST width 256 beats every narrower width on all three seeds. It FAILS if narrower is worse on
both (as in the earlier convolutional width test) or better on both.

  python width_screen.py --lanes 8
  python width_screen.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import study

ROOT = "width_screen"
SEEDS = [100, 101, 102]
TASKS = {"pmnist": 100, "rlmnist": 50}
WIDTHS = [256, 128, 96, 64]


def density_for(w):
    b = study.n_weights(784, 256, 0.1)
    lo, hi = 1e-4, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if study.n_weights(784, w, m) < b else (lo, m)
    return round(m, 4)


def final_cfg(bench):
    return json.load(open(os.path.join("confirm", f"mlp_{bench}", "final_seed5.json")))["sweep_config"]


def fmtv(v):
    return v if isinstance(v, str) else f"{v:g}"


def path(bench, name, s):
    return os.path.join(ROOT, f"{bench}__{name}__s{s}.json")


def final_of(p):
    acc = json.load(open(p))["acc"]
    k = max(1, len(acc) // 10)
    return 100 * st.mean(acc[-k:])


def jobs(extra):
    out = []
    for bench, n in TASKS.items():
        base = study.BENCH[bench]["args"]
        short = ["--tasks", str(n)]
        for w in WIDTHS:
            cmd = [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", "flow-dst"] + base \
                + [x for k, v in final_cfg(bench).items() for x in (f"--{k}", fmtv(v))] \
                + ["--width", str(w), "--density", f"{density_for(w):g}"] + short
            for s in SEEDS:
                p = path(bench, f"w{w}", s)
                out.append((f"{bench} width {w} seed {s}", cmd + ["--seed", str(s), "--out", p, "--verbose"] + extra, p))
        try:
            import newbase_study as N, budget_study as B
            bd = N.best_dense_all("mlp", bench)
            new = bd[0] in N.NEW
            bb = N.b_best("mlp", bench, bd[0]) if new else B.b_best("mlp", bench, bd[0])
            cmdf = N.command if new else B.command
            for s in SEEDS:
                p = path(bench, f"dense-{bd[0]}", s)
                out.append((f"{bench} dense {bd[0]} seed {s}", cmdf("mlp", bench, bd[0], bb[1], s, p, short + extra), p))
        except Exception as e:                     # reference only
            print(f"(no dense reference for {bench}: {e})")
    return out


def run(job):
    label, argv, out = job
    if os.path.exists(out):
        return
    os.makedirs(ROOT, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "width_" + os.path.basename(out).replace(".json", ".txt"))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT)
    msg = f"FAILED (exit {rc}), see {log}" if rc else f"done in {(time.time() - t0) / 60:.1f} min, {final_of(out):.2f}%"
    print(f"  {label}: {msg}", flush=True)


def report():
    print("WIDTH SCREEN (short runs; final accuracy, mean over seeds 100-102)")
    verdict = {}
    for bench, n in TASKS.items():
        print(f"\n  {bench} ({n} tasks)")
        vals = {}
        for name in [f"w{w}" for w in WIDTHS]:
            ps = [path(bench, name, s) for s in SEEDS]
            if all(os.path.exists(p) for p in ps):
                vals[name] = {s: final_of(p) for s, p in zip(SEEDS, ps)}
        dense = [f.split("__")[1] for f in os.listdir(ROOT) if f.startswith(f"{bench}__dense-")] if os.path.isdir(ROOT) else []
        for name in sorted(set(dense)):
            ps = [path(bench, name, s) for s in SEEDS]
            if all(os.path.exists(p) for p in ps):
                vals[name] = {s: final_of(p) for s, p in zip(SEEDS, ps)}
        ref = vals.get("w256")
        for name, v in vals.items():
            extra = ""
            if ref and name != "w256":
                extra = f"   vs width 256 {st.mean(v[s] - ref[s] for s in SEEDS):+.2f}, better on " \
                        f"{sum(v[s] > ref[s] for s in SEEDS)}/3"
            label = f"width {name[1:]:>3s} (density {density_for(int(name[1:])):.3f})" if name.startswith("w") \
                else name.replace("dense-", "best dense: ")
            print(f"    {label:32s} {st.mean(v.values()):6.2f}{extra}")
        if ref and all(f"w{w}" in vals for w in WIDTHS):
            narrower = [vals[f"w{w}"] for w in WIDTHS if w != 256]
            if bench == "pmnist":
                verdict[bench] = any(all(v[s] > ref[s] for s in SEEDS) for v in narrower)
            else:
                verdict[bench] = all(all(ref[s] > v[s] for s in SEEDS) for v in narrower)
    if len(verdict) == 2:
        print("\nREADING: the picture " + ("HOLDS: permuted MNIST gains from a narrower, denser network and random-label "
                                         "MNIST loses" if all(verdict.values()) else
                                         f"does NOT hold (narrower better on permuted MNIST: {verdict['pmnist']}; "
                                         f"width 256 best on random-label MNIST: {verdict['rlmnist']})"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if not a.report:
        js = jobs(extra)
        todo = [j for j in js if not os.path.exists(j[2])]
        print(f"WIDTH SCREEN: {len(js)} runs, {len(js) - len(todo)} done, {len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(run, todo))
    report()


if __name__ == "__main__":
    main()
