"""
Fresh-seed confirmation of the final method (agreed before turnover_study.py ran).

The final method = flow rewiring + L2 + unit resets with rewiring turnover and reset rate tuned JOINTLY
(turnover_study.py; each benchmark's best cell on tuning seeds 100-102). It was adopted after four attempts on CNN
random-label CIFAR-10 using evaluation seeds 0-4, so its results there are development results. This study runs it,
and the baselines, ONCE on seeds 5-9, which no earlier run has used. These are the confirmatory numbers.

Per benchmark (all five), at the settings already selected (nothing is re-tuned):
  final       the jointly tuned full method (turnover_study.py)
  best dense  the best size-matched dense method chosen on the tuning seed in the original studies
  cbp         continual backprop (if it is not already the best dense method)
Protocol (fixed before any run): PRIMARY = final vs best dense, per benchmark and pooled over the 25 benchmark-seed
pairs, with the "works everywhere" reading (pooled interval above zero, no benchmark whose interval is below zero).
Also reported: final vs continual backprop. Reported whichever way it comes out; no further changes to the method
are made on the basis of these seeds.

  python confirm_study.py --lanes 4
  python confirm_study.py --report
"""
import argparse, json, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combo_study as K
import turnover_study as T
import cnn_study as CS

ROOT = "confirm"
SEEDS = [5, 6, 7, 8, 9]
BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar"), ("cnn", "rlcifar")]


def path(arch, bench, name, s):
    return os.path.join(ROOT, f"{arch}_{bench}", f"{name}_seed{s}.json")


def dense_command(src, arch, bench, name, s, out, extra):
    if arch == "cnn":
        return CS.command(bench, name, CS.best(bench, name, ext=True), s, out, extra)
    S2 = src.S2
    cfg = S2.best(bench, name)
    return [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", S2.METHODS[name][0], "--seed",
            str(s), "--out", out, "--verbose"] + S2.BENCH[bench]["args"] + S2.fixed_args(name, bench) \
        + [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")] + extra


def plan(srcs):
    """{(arch, bench): {name: (kind, cfg)}}"""
    out = {}
    for arch, bench in BENCHES:
        src = srcs[arch]
        final = T.best(src, arch, bench)
        _, bd = src.baselines(bench, [0])
        if final is None or bd is None:
            print(f"[{arch} {bench}] earlier results missing; skipped")
            continue
        names = {"final": final, bd: None}
        names.setdefault("cbp", None)
        out[(arch, bench)] = (names, bd)
    return out


def finals(arch, bench, name):
    return {s: K.final_of(path(arch, bench, name, s)) for s in SEEDS if os.path.exists(path(arch, bench, name, s))}


def interval(d):
    h = K.T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    K.EXT = True
    srcs = {"mlp": K.MLP(), "cnn": K.CNN(ext=True)}
    P = plan(srcs)
    if not a.report:
        jobs = []
        for s in SEEDS:                                   # seeds outer: partial results stay balanced
            for (arch, bench), (names, bd) in P.items():
                src = srcs[arch]
                for name, cfg in names.items():
                    out = path(arch, bench, name, s)
                    if name == "final":
                        jobs.append((src.command(bench, cfg, s, out, extra), out, cfg))
                    else:
                        jobs.append((dense_command(src, arch, bench, name, s, out, extra), out, {"method": name}))
        K.run_all(jobs, a.lanes, f"confirmation on fresh seeds {SEEDS}")

    pooled, verdicts, pooled_cbp = [], [], []
    for (arch, bench), (names, bd) in P.items():
        print(f"\n[{arch.upper()} {bench}]  best dense (tuning seed): {bd};  final method: zeta "
              f"{names['final']['zeta']:g}, reset rate {names['final']['unit_reset_rate']:g}")
        R = {n: finals(arch, bench, n) for n in names}
        for n in sorted(R, key=lambda n: -st.mean(R[n].values()) if R[n] else 0):
            v = list(R[n].values())
            if v:
                print(f"    {n:8s} n={len(v)}  {st.mean(v):6.2f} ± {st.stdev(v) if len(v) > 1 else 0:4.2f}")
        for other in dict.fromkeys([bd, "cbp"]):
            d = [R["final"][s] - R[other][s] for s in SEEDS if s in R["final"] and s in R[other]]
            if len(d) > 1:
                print(f"    final - {other:7s}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {K.ci(d)}")
                if other == bd:
                    pooled.append(d)
                    verdicts.append((f"{arch} {bench}", interval(d)[1] < 0, len(d) == len(SEEDS)))
                if other == "cbp":
                    pooled_cbp.append(d)
    if pooled:
        print("\nAll benchmarks (fresh seeds 5-9):")
        for label, ds in (("final vs best dense", pooled), ("final vs continual backprop", pooled_cbp)):
            d = [x for dd in ds for x in dd]
            if len(d) > 1:
                print(f"  {label:28s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs, "
                      f"ahead on {sum(st.mean(dd) > 0 for dd in ds)}/{len(ds)} benchmarks  {K.ci(d)}")
        if len(verdicts) == len(BENCHES) and all(v[2] for v in verdicts):
            d = [x for dd in pooled for x in dd]
            below = [v[0] for v in verdicts if v[1]]
            ok = interval(d)[0] > 0 and not below
            print(f"\nCONFIRMATION (pre-specified reading): {'WORKS EVERYWHERE' if ok else 'does not work everywhere'}"
                  f" (benchmarks significantly below the best dense: {', '.join(below) or 'none'})")


if __name__ == "__main__":
    main()
