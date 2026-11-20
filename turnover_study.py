"""
Rewiring speed x reset speed (fourth attempt at CNN memorization).

The full method's unit-reset rate was tuned with rewiring turnover fixed at flow's own tuned value (20% per round on
CNN random-label CIFAR-10, the highest value in its grid, chosen without resets). Continual backprop wins that task
with frequent resets (1.6e-3 per step), a rate at which our method collapses (28%). Hypothesis: rewiring and resets
both discard learned structure, and fast rewiring plus fast resets forget too much at once; slower rewiring may let
the method use stronger resets.

Protocol (fixed before any run):
  Joint grid: turnover zeta {0.02, 0.05, 0.2} x reset rate {1.6e-5, 1.6e-4, 1.6e-3}, everything else at flow's tuned
  setting (the original full-method setting is one of the 9 cells). Tuning on THREE seeds (100, 101, 102; mean final
  accuracy); the best cell on evaluation seeds 0-4.
  PHASE 1 GATE (CNN random-label CIFAR-10): the jointly tuned method beats the current full method on the evaluation
  seeds with a 95% interval above zero. (If the original cell is selected, the gate fails by construction.)
  PHASE 2 (only if the gate passes): the same joint grid on the other four benchmarks, because it changes how the method
  is tuned; reported against the current full method and the best dense method on all five, pooled, with the
  "works everywhere" reading of combo_study.py. A design adopted after this is confirmed once on fresh seeds (5-9).
  Every number is reported whichever way it comes out; this is the fourth attempt on this benchmark.

Needs cnn_study.py --extended and combo_study.py --extended results.

  python turnover_study.py --lanes 4
  python turnover_study.py --report
"""
import argparse, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combo_study as K

ROOT = "turnover_study"
TUNE_SEEDS = [100, 101, 102]
ZETAS = [0.02, 0.05, 0.2]
RATES = [1.6e-5, 1.6e-4, 1.6e-3]
GATE = ("cnn", "rlcifar")
OTHERS = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar")]


def sources():
    K.EXT = True
    return {"mlp": K.MLP(), "cnn": K.CNN(ext=True)}


def cells(src, bench):
    base = src.flow_cfg(bench)
    return None if base is None else [dict(base, zeta=z, unit_reset_rate=r) for z in ZETAS for r in RATES]


def tpath(arch, bench, cfg, s):
    return os.path.join(ROOT, f"{arch}_{bench}", "tune", f"{K.tag(cfg)}__s{s}.json")


def fpath(arch, bench, s):
    return os.path.join(ROOT, f"{arch}_{bench}", "final", f"seed{s}.json")


def score(arch, bench, cfg):
    ps = [tpath(arch, bench, cfg, s) for s in TUNE_SEEDS]
    return st.mean(K.final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def best(src, arch, bench):
    cs = cells(src, bench)
    if cs is None:
        return None
    rows = [(score(arch, bench, c), c) for c in cs]
    return None if any(r[0] is None for r in rows) else max(rows, key=lambda r: r[0])[1]


def run_bench(src, arch, bench, seeds, lanes, extra):
    cs = cells(src, bench)
    if cs is None:
        print(f"[{arch} {bench}] flow's tuned setting unavailable (run the earlier studies first); skipped")
        return False
    K.run_all([(src.command(bench, c, s, tpath(arch, bench, c, s), extra), tpath(arch, bench, c, s), c)
               for c in cs for s in TUNE_SEEDS], lanes, f"[{arch} {bench}] joint grid on seeds {TUNE_SEEDS}")
    b = best(src, arch, bench)
    if b is None:
        print(f"[{arch} {bench}] tuning incomplete (a run failed?)")
        return False
    K.run_all([(src.command(bench, b, s, fpath(arch, bench, s), extra), fpath(arch, bench, s), b) for s in seeds],
              lanes, f"[{arch} {bench}] best cell zeta {b['zeta']:g}, reset rate {b['unit_reset_rate']:g} on seeds {seeds}")
    return True


def finals(f, seeds):
    return {s: K.final_of(f(s)) for s in seeds if os.path.exists(f(s))}


def interval(d):
    h = K.T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def gate(srcs, seeds):
    arch, bench = GATE
    new = finals(lambda s: fpath(arch, bench, s), seeds)
    old = finals(lambda s: K.path(arch, bench, "final_ext", f"seed{s}.json"), seeds)
    d = [new[s] - old[s] for s in sorted(set(new) & set(old))]
    if len(d) < len(seeds):
        return None
    return st.mean(d) > 0 and interval(d)[0] > 0


def report(srcs, seeds):
    pooled = {"joint vs current full method": [], "joint vs best dense": []}
    verdicts = []
    for arch, bench in [GATE] + OTHERS:
        src = srcs[arch]
        cs = cells(src, bench)
        if cs is None or all(score(arch, bench, c) is None for c in cs):
            continue
        print(f"\n[{arch.upper()} {bench}]  tuning: mean final accuracy over seeds {TUNE_SEEDS}")
        print("    zeta \\ reset rate " + "".join(f"{r:>10g}" for r in RATES))
        for z in ZETAS:
            row = [score(arch, bench, dict(src.flow_cfg(bench), zeta=z, unit_reset_rate=r)) for r in RATES]
            print(f"    {z:<18g} " + "".join(f"{x:10.2f}" if x is not None else "         -" for x in row))
        b = best(src, arch, bench)
        if b is None:
            continue
        print(f"  best cell: zeta {b['zeta']:g}, reset rate {b['unit_reset_rate']:g}")
        new = finals(lambda s: fpath(arch, bench, s), seeds)
        old = finals(lambda s: K.path(arch, bench, "final_ext", f"seed{s}.json"), seeds)
        base, bd = src.baselines(bench, seeds)
        rows = {"jointly tuned": new, "current full method": old, **base}
        for n in sorted(rows, key=lambda n: -st.mean(rows[n].values()) if rows[n] else 0):
            v = list(rows[n].values())
            if v:
                print(f"    {n:20s} n={len(v)}  {st.mean(v):6.2f} ± {st.stdev(v) if len(v) > 1 else 0:4.2f}")
        for other, vals, key in [("current full method", old, "joint vs current full method"),
                                 (bd, base.get(bd, {}), "joint vs best dense"), ("cbp", base.get("cbp", {}), None)]:
            d = [new[s] - vals[s] for s in sorted(set(new) & set(vals))]
            if len(d) > 1:
                print(f"    joint - {other:20s}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {K.ci(d)}")
                if key:
                    pooled[key].append(d)
                if key == "joint vs best dense":
                    verdicts.append((f"{arch} {bench}", interval(d)[1] < 0))
    g = gate(srcs, seeds)
    print(f"\nGATE (CNN random-label CIFAR-10: jointly tuned beats the current full method, interval above zero): "
          + ("not complete" if g is None else ("PASSED -> phase 2" if g else "not passed -> the method stays as published")))
    if len(pooled["joint vs best dense"]) > 1:
        print("\nAll benchmarks run so far:")
        for k, ds in pooled.items():
            d = [x for dd in ds for x in dd]
            print(f"  {k:30s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs  {K.ci(d)}")
        if len(verdicts) == 5:
            d = [x for dd in pooled["joint vs best dense"] for x in dd]
            below = [v[0] for v in verdicts if v[1]]
            ok = interval(d)[0] > 0 and not below
            print(f"\nPre-specified reading for the jointly tuned method: {'WORKS EVERYWHERE' if ok else 'does not work everywhere'}"
                  f" (benchmarks significantly below the best dense: {', '.join(below) or 'none'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    seeds = list(range(a.seeds))
    srcs = sources()
    if not a.report:
        arch, bench = GATE
        if run_bench(srcs[arch], arch, bench, seeds, a.lanes, extra):
            if gate(srcs, seeds):
                print("\nGATE PASSED: the joint grid on the other four benchmarks")
                for arch2, bench2 in OTHERS:
                    run_bench(srcs[arch2], arch2, bench2, seeds, a.lanes, extra)
            else:
                print("\nGate not passed: phase 2 is not run")
    report(srcs, seeds)


if __name__ == "__main__":
    main()
