"""
CNN: is a convolutional "connection" one weight or one whole kernel? (third attempt at CNN memorization)

In an MLP the link between two units is one weight, so the full method rewires single weights. In a convolution the
link between an input channel and an output channel is a whole 3x3 kernel; rewiring single weights inside kernels
breaks the spatial patterns the kernels exist to learn. Two pre-declared variants, at the same weight budget as every
earlier sparse network (21.6k):

  kernel   the full method with kernel-level flow rewiring in the convolutional layers: each (input -> output channel)
           kernel is one connection, flow = mean|output-channel gradient| x sum|kernel| x mean|input-channel activity|;
           the lowest-flow kernels are withdrawn (never a filter's last) and the same number regrown at random channel
           pairs; unit resets give a reset channel new random incoming kernels. Fully connected layers unchanged.
           Width/density is a tuned setting (same budget): channels x1.0 at 10%, x0.67 at 24%, x0.5 at 45%
           (second-layer filters see ~3/32, ~5/21, ~7/16 input channels).
  hybrid   dense convolutions (channels x0.336, as the size-matched dense baselines) maintained by unit resets, and
           sparse flow-rewired fully connected layers (width 128 at 22%).

Protocol (fixed before any run):
  Both CNN benchmarks. flow's tuned learning rate, L2 and turnover on each benchmark (cnn_study.py --extended).
  Tuning on THREE seeds (100, 101, 102; mean final accuracy), because single-seed tuning misled twice on this task:
    kernel  width {x1.0, x0.67, x0.5} x reset rate {1.6e-5, 1.6e-4}
    hybrid  reset rate {1.6e-5, 1.6e-4, 1.6e-3}
  The best setting of each variant on evaluation seeds 0-4.
  GATE for each variant: on random-label CIFAR-10 it beats the current full method (interval above zero) AND on
  label-shuffled CIFAR-10 it is not significantly worse (interval not entirely below zero). Also reported: each
  variant vs continual backprop, the best dense method and flow alone.
  Whatever happens, the paper reports this as the third attempt to improve CNN memorization. Any design adopted after
  this round is confirmed once on fresh seeds (5-9) before it is reported as a result.

  python kernel_study.py --lanes 4
  python kernel_study.py --report
"""
import argparse, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cnn_study as CS
import combo_study as K
from cnn_expr import count_weights, density_for_budget

ROOT = "kernel_study"
BENCHES = ["rlcifar", "lpcifar"]
TUNE_SEEDS = [100, 101, 102]
BUDGET = count_weights(1.0, 0.1)
WIDTHS = [1.0, 0.67, 0.5]


def variants():
    """name -> list of (tag, args)"""
    kern = []
    for m in WIDTHS:
        d = density_for_budget(BUDGET, m)
        for r in (1.6e-5, 1.6e-4):
            kern.append((f"w{m:g}_d{d:.3f}_rr{r:g}", ["--granularity", "kernel", "--sparse_mult", f"{m:g}",
                                                       "--density", f"{d:.4f}", "--unit_reset_rate", f"{r:g}"]))
    dh = density_for_budget(BUDGET, 0.336, [3, 4], fc_width=128)
    hyb = [(f"rr{r:g}", ["--hybrid", "--hybrid_conv_mult", "0.336", "--hybrid_fc_width", "128",
                         "--density", f"{dh:.4f}", "--unit_reset_rate", f"{r:g}"]) for r in (1.6e-5, 1.6e-4, 1.6e-3)]
    return {"kernel": kern, "hybrid": hyb}


def flow_args(bench):
    cfg = CS.best(bench, "flow", ext=True)
    if cfg is None:
        return None
    return [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")] + ["--grow_init", "0.25"]


def command(bench, args, seed, out, extra):
    return [sys.executable, os.path.join(HERE, "cnn_expr.py"), "--method", "flow-dst", "--seed", str(seed),
            "--out", out, "--verbose"] + CS.BENCH[bench] + flow_args(bench) + args + extra


def tpath(bench, var, tag, seed):
    return os.path.join(ROOT, bench, "tune", f"{var}__{tag}__s{seed}.json")


def fpath(bench, var, seed):
    return os.path.join(ROOT, bench, "final", f"{var}_seed{seed}.json")


def run(cmd, out):
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "kernel_" + out.replace(os.sep, "_").replace(".json", ".txt"))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {K.final_of(out):.1f}%"


def run_all(jobs, lanes, title):
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(*j)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {os.path.basename(j[1])}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def tune_score(bench, var, tag):
    ps = [tpath(bench, var, tag, s) for s in TUNE_SEEDS]
    return st.mean(K.final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def best(bench, var):
    rows = [(tune_score(bench, var, tag), tag, args) for tag, args in variants()[var]]
    if any(r[0] is None for r in rows):
        return None
    return max(rows, key=lambda r: r[0])


def finals(f, seeds):
    return {s: K.final_of(f(s)) for s in seeds if os.path.exists(f(s))}


def interval(d):
    h = K.T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def report(seeds):
    K.EXT = True
    src = K.CNN(ext=True)
    diffs = {}
    for bench in BENCHES:
        print(f"\n[CNN {bench}]  tuning (mean final accuracy over seeds {TUNE_SEEDS})")
        for var, cfgs in variants().items():
            for tag, _ in cfgs:
                sc = tune_score(bench, var, tag)
                print(f"    {var:7s} {tag:28s} " + (f"{sc:6.2f}" if sc is not None else " (not complete)"))
        base, bd = src.baselines(bench, seeds)
        full = finals(lambda s: K.path("cnn", bench, "final_ext", f"seed{s}.json"), seeds)
        rows = {"full method (weight-level)": full, **base}
        for var in variants():
            b = best(bench, var)
            if b:
                rows[f"{var} ({b[1]})"] = finals(lambda s: fpath(bench, var, s), seeds)
        print(f"  evaluation seeds (best size-matched dense: {bd})")
        for n in sorted(rows, key=lambda n: -st.mean(rows[n].values()) if rows[n] else 0):
            v = list(rows[n].values())
            if v:
                print(f"    {n:42s} n={len(v)}  {st.mean(v):6.2f} ± {st.stdev(v) if len(v) > 1 else 0:4.2f}")
        for var in variants():
            b = best(bench, var)
            if not b:
                continue
            fin = finals(lambda s: fpath(bench, var, s), seeds)
            for other, vals in [("full method", full), (bd, base.get(bd, {})), ("cbp", base.get("cbp", {})),
                                ("flow", base.get("flow", {}))]:
                ss = sorted(set(fin) & set(vals))
                d = [fin[s] - vals[s] for s in ss]
                if len(d) > 1:
                    print(f"    {var} - {other:12s}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {K.ci(d)}")
                    if other == "full method":
                        diffs[(var, bench)] = d
    print()
    for var in variants():
        a, b = diffs.get((var, "rlcifar")), diffs.get((var, "lpcifar"))
        if not a or not b or len(a) < len(seeds) or len(b) < len(seeds):
            print(f"GATE {var}: not complete")
            continue
        ok = interval(a)[0] > 0 and interval(b)[1] >= 0
        print(f"GATE {var}: {'PASSED' if ok else 'not passed'}  (random-label vs full method {st.mean(a):+.2f}, "
              f"interval {interval(a)[0]:+.2f} to {interval(a)[1]:+.2f}; label-shuffled {st.mean(b):+.2f}, "
              f"interval {interval(b)[0]:+.2f} to {interval(b)[1]:+.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    seeds = list(range(a.seeds))
    if not a.report:
        for bench in BENCHES:
            if flow_args(bench) is None:
                print(f"[{bench}] flow's tuned setting unavailable (run cnn_study.py --extended first); skipped")
                continue
            jobs = [(command(bench, args, s, tpath(bench, var, tag, s), extra), tpath(bench, var, tag, s))
                    for var, cfgs in variants().items() for tag, args in cfgs for s in TUNE_SEEDS]
            run_all(jobs, a.lanes, f"[{bench}] tuning both variants on seeds {TUNE_SEEDS}")
            jobs = []
            for var in variants():
                b = best(bench, var)
                if b is None:
                    print(f"[{bench}] {var}: tuning incomplete (a run failed?)")
                    continue
                jobs += [(command(bench, b[2], s, fpath(bench, var, s), extra), fpath(bench, var, s)) for s in seeds]
            run_all(jobs, a.lanes, f"[{bench}] best setting of each variant on seeds {seeds}")
    report(seeds)


if __name__ == "__main__":
    main()
