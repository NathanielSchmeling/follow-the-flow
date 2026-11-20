"""
Robustness check: do the full method's results depend on how the connection budget is split across layers?

All earlier runs gave every sparse layer the same density (10%, "uniform"). Original SET (Mocanu et al. 2018) and
RigL (Evci et al. 2020) default to Erdos-Renyi(-Kernel) allocation instead ("erk": layers with few weights get higher
density, large layers lower, same total budget). Densities under ERK at the same budget:
  CNN        conv2 8.1%, conv3 3.9%, fc1 14.2%, fc2 22.7%
  MLP MNIST  input layer 8.3%, hidden layers 12.6%
  MLP CIFAR  input layer 8.9%, hidden layers 16.5%

Protocol (fixed before any run): the full method (flow rewiring + L2 + unit resets) with ERK allocation, at exactly
the settings selected for uniform allocation on each benchmark (combo_study.py --extended; no re-tuning, which, if
anything, favors uniform), on evaluation seeds 0-4 of all five benchmarks.
Reported: ERK vs uniform (paired, per benchmark and pooled), ERK vs the best size-matched dense method and vs
continual backprop, and the same pre-specified reading as combo_study.py applied to the ERK results
("works everywhere": pooled interval above zero, no benchmark whose interval lies below zero).
The paper's method stays uniform whatever happens; ERK is reported as a robustness check.

  python alloc_study.py --lanes 4
  python alloc_study.py --report
"""
import argparse, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combo_study as K

ROOT = "alloc_study"
BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar"), ("cnn", "rlcifar")]


def path(arch, bench, s):
    return os.path.join(ROOT, f"{arch}_{bench}", f"seed{s}.json")


def finals(f, seeds):
    return {s: K.final_of(f(s)) for s in seeds if os.path.exists(f(s))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    seeds = list(range(a.seeds))
    K.EXT = True
    srcs = {"mlp": K.MLP(), "cnn": K.CNN(ext=True)}
    if not a.report:
        jobs = []
        for arch, bench in BENCHES:
            cfg = K.best_combo(srcs[arch], bench)
            if cfg is None:
                print(f"[{arch} {bench}] the full method's tuned setting is unavailable (run combo_study.py --extended); skipped")
                continue
            jobs += [(srcs[arch].command(bench, cfg, s, path(arch, bench, s), extra + ["--allocation", "erk"]),
                      path(arch, bench, s), dict(cfg, allocation="erk")) for s in seeds]
        K.run_all(jobs, a.lanes, "full method with ERK allocation, settings tuned for uniform")

    pooled = {"ERK vs uniform (full method)": [], "ERK full method vs best dense": []}
    verdicts = []
    for arch, bench in BENCHES:
        src = srcs[arch]
        erk = finals(lambda s: path(arch, bench, s), seeds)
        if not erk:
            continue
        uni = finals(lambda s: K.path(arch, bench, "final_ext", f"seed{s}.json"), seeds)
        base, bd = src.baselines(bench, seeds)
        print(f"\n[{arch.upper()} {bench}]  best size-matched dense (tuning seed): {bd}")
        rows = {"full method, ERK": erk, "full method, uniform": uni, **base}
        for n in sorted(rows, key=lambda n: -st.mean(rows[n].values()) if rows[n] else 0):
            v = list(rows[n].values())
            if v:
                print(f"    {n:22s} n={len(v)}  {st.mean(v):6.2f} ± {st.stdev(v) if len(v) > 1 else 0:4.2f}")
        for other, vals, key in [("uniform", uni, "ERK vs uniform (full method)"), (bd, base.get(bd, {}), "ERK full method vs best dense"),
                                 ("cbp", base.get("cbp", {}), None)]:
            ss = sorted(set(erk) & set(vals))
            d = [erk[s] - vals[s] for s in ss]
            if len(d) > 1:
                print(f"    ERK - {other:10s}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {K.ci(d)}")
                if key:
                    pooled[key].append(d)
                if key == "ERK full method vs best dense":
                    h = K.T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
                    verdicts.append((f"{arch} {bench}", st.mean(d) + h < 0))
    print("\nAll benchmarks together:")
    for k, ds in pooled.items():
        d = [x for dd in ds for x in dd]
        if len(d) > 1:
            print(f"  {k:32s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs, "
                  f"ahead on {sum(st.mean(dd) > 0 for dd in ds)}/{len(ds)} benchmarks  {K.ci(d)}")
    d = [x for dd in pooled["ERK full method vs best dense"] for x in dd]
    if len(verdicts) == 5 and len(d) > 1:
        h = K.T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
        below = [v[0] for v in verdicts if v[1]]
        print(f"\nPre-specified reading with ERK: {'WORKS EVERYWHERE' if st.mean(d) - h > 0 and not below else 'does not work everywhere'}"
              f" (benchmarks significantly below the best dense: {', '.join(below) or 'none'})")


if __name__ == "__main__":
    main()
