"""
Do unit resets and flow rewiring interfere? A follow-up to combo_study.py.

Hypothesis (written before any run): when a unit is reset, its outgoing weights start at zero. Flow = input activity
x |weight| x output gradient, so those connections score near zero, and once their protection (--maturity, 200 steps)
ends, rewiring may withdraw them before they have grown: the fresh unit is cut off ("orphaned"). This would explain
why reset rates that work for dense continual backprop (1.6e-3) wrecked the sparse network (36% vs 87% on CNN
random-label CIFAR-10), and why the full method only tied continual backprop there.

Fix tested: protect a reset unit's new incoming and its outgoing connections from withdrawal for longer
(--reset_protect P steps instead of 200).

PHASE 1, CNN random-label CIFAR-10 (rules fixed in advance)
  a. Diagnostics, tuning seed, original protection (200 steps), reset rates {1.6e-5, 1.6e-4, 1.6e-3}: the share of
     withdrawn connections that leave a recently reset unit, and the share of reset units orphaned once protection ends.
     Mechanism supported if both rise with the reset rate.
  b. Fix, tuning seed: P in {1000, 4000} x rate {1.6e-5, 1.6e-4, 1.6e-3}, flow's tuned setting otherwise; the best of
     the 6 runs on seeds 0-4.
  GATE: the fix is adopted only if (fixed full method) - (original full method) on the evaluation seeds has a mean above
  zero AND a 95% interval above zero. Also reported: fixed full method vs continual backprop, and the diagnostics.
PHASE 2 (only if the gate passes): the same fix grid on the other four benchmarks; report the fixed full method vs the
  original full method and vs the best dense method on all five, pooled, with the same "works everywhere" reading as
  combo_study.py. Every number is reported whichever way it comes out.

Needs the results of cnn_study.py --extended and combo_study.py --extended (it reuses flow's tuned settings and the
original full method's evaluation runs).

  python reset_study.py --lanes 4          # phase 1, then phase 2 if the gate passes (resumable)
  python reset_study.py --report
"""
import argparse, json, math, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combo_study as K

ROOT, TUNE_SEED = "reset_study", 100
DIAG_RATES = [1.6e-5, 1.6e-4, 1.6e-3]
PROTECT = [1000, 4000]
GATE = ("cnn", "rlcifar")
OTHERS = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar")]


def sources():
    K.EXT = True
    return {"mlp": K.MLP(), "cnn": K.CNN(ext=True)}


def p(arch, bench, kind, name):
    return os.path.join(ROOT, f"{arch}_{bench}", kind, name)


def fix_cfgs(src, bench):
    base = src.flow_cfg(bench)
    return None if base is None else [dict(base, unit_reset_rate=r, reset_protect=P) for P in PROTECT for r in DIAG_RATES]


def best_fix(src, arch, bench):
    cfgs = fix_cfgs(src, bench)
    if cfgs is None:
        return None
    ps = [p(arch, bench, "tune", f"{K.tag(c)}.json") for c in cfgs]
    if not all(os.path.exists(x) for x in ps):
        return None
    return max(zip(cfgs, ps), key=lambda cp: K.final_of(cp[1]))[0]


def run_fix(src, arch, bench, seeds, lanes, extra, diag):
    cfgs = fix_cfgs(src, bench)
    if cfgs is None:
        print(f"[{arch} {bench}] flow's tuned setting unavailable (run the earlier studies first); skipped")
        return False
    jobs = []
    if diag:
        base = src.flow_cfg(bench)
        jobs += [(src.command(bench, c, TUNE_SEED, x, extra), x, c) for r in DIAG_RATES
                 for c in [dict(base, unit_reset_rate=r)] for x in [p(arch, bench, "diag", f"{K.tag(c)}.json")]]
    jobs += [(src.command(bench, c, TUNE_SEED, x, extra), x, c)
             for c in cfgs for x in [p(arch, bench, "tune", f"{K.tag(c)}.json")]]
    K.run_all(jobs, lanes, f"[{arch} {bench}] " + ("diagnostics + " if diag else "") + "tuning the protection fix")
    b = best_fix(src, arch, bench)
    if b is None:
        print(f"[{arch} {bench}] tuning incomplete (a run failed?)")
        return False
    K.run_all([(src.command(bench, b, s, x, extra), x, b) for s in seeds for x in [p(arch, bench, "final", f"seed{s}.json")]],
              lanes, f"[{arch} {bench}] best fix {K.tag(b)} on seeds {seeds}")
    return True


def finals(path_of, seeds):
    return {s: K.final_of(path_of(s)) for s in seeds if os.path.exists(path_of(s))}


def compare(a, b):
    ss = sorted(set(a) & set(b))
    return [a[s] - b[s] for s in ss]


def interval(d):
    h = K.T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def gate_passed(srcs, seeds):
    arch, bench = GATE
    fixed = finals(lambda s: p(arch, bench, "final", f"seed{s}.json"), seeds)
    orig = finals(lambda s: K.path(arch, bench, "final_ext", f"seed{s}.json"), seeds)
    d = compare(fixed, orig)
    if len(d) < len(seeds):
        return None
    lo, _ = interval(d)
    return st.mean(d) > 0 and lo > 0


def diag_table(arch, bench, src):
    base = src.flow_cfg(bench)
    print(f"  diagnostics (tuning seed): reset rate, protection -> final acc, withdrawn connections leaving a recently "
          f"reset unit, reset units orphaned after protection")
    rows = [(r, 200, p(arch, bench, "diag", f"{K.tag(dict(base, unit_reset_rate=r))}.json")) for r in DIAG_RATES] + \
           [(r, P, p(arch, bench, "tune", f"{K.tag(dict(base, unit_reset_rate=r, reset_protect=P))}.json"))
            for P in PROTECT for r in DIAG_RATES]
    for r, P, x in rows:
        if not os.path.exists(x):
            print(f"    rate {r:<8g} protect {P:<5d}  (not run)")
            continue
        j = json.load(open(x))
        lg = j.get("rewire_log", {})
        w = lg.get("withdrawn_from_reset", 0) / max(lg.get("pruned", 1), 1) * 100
        o = lg.get("orphaned", 0) / max(lg.get("orphan_checked", 0), 1) * 100
        print(f"    rate {r:<8g} protect {P:<5d}  {K.final_of(x):6.2f}%   withdrawn from reset units {w:5.1f}%   "
              f"orphaned {o:5.1f}% (of {lg.get('orphan_checked', 0)})   units reset {lg.get('units_reset', 0)}")


def report(srcs, seeds):
    pooled = {"fixed vs original full method": [], "fixed vs best dense": []}
    benches = [GATE] + OTHERS
    verdicts = []
    for arch, bench in benches:
        src = srcs[arch]
        fixed = finals(lambda s: p(arch, bench, "final", f"seed{s}.json"), seeds)
        if not fixed and (arch, bench) != GATE:
            continue
        print(f"\n[{arch.upper()} {bench}]")
        if (arch, bench) == GATE:
            diag_table(arch, bench, src)
        b = best_fix(src, arch, bench)
        if b is None:
            print("  fix tuning incomplete")
            continue
        print(f"  best fix on the tuning seed: rate {b['unit_reset_rate']:g}, protect {b['reset_protect']}")
        orig = finals(lambda s: K.path(arch, bench, "final_ext", f"seed{s}.json"), seeds)
        base, bd = src.baselines(bench, seeds)
        rows = {"fixed full method": fixed, "original full method": orig, **base}
        for n in sorted(rows, key=lambda n: -st.mean(rows[n].values()) if rows[n] else 0):
            v = list(rows[n].values())
            if v:
                print(f"    {n:22s} n={len(v)}  {st.mean(v):6.2f} ± {st.stdev(v) if len(v) > 1 else 0:4.2f}")
        for other, vals, key in [("original full method", orig, "fixed vs original full method"),
                                 (bd, base.get(bd, {}), "fixed vs best dense"), ("cbp", base.get("cbp", {}), None)]:
            d = compare(fixed, vals)
            if len(d) > 1:
                print(f"    fixed - {other:20s}: {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}  {K.ci(d)}")
                if key:
                    pooled[key].append(d)
                if key == "fixed vs best dense":
                    lo, hi = interval(d)
                    verdicts.append((f"{arch} {bench}", hi < 0))
    g = gate_passed(srcs, seeds)
    print(f"\nGATE (CNN random-label CIFAR-10: fixed beats original full method, interval above zero): "
          + ("not complete" if g is None else ("PASSED -> phase 2" if g else "not passed -> the method stays as published")))
    if len(pooled["fixed vs best dense"]) > 1:
        print("\nAll benchmarks run so far (each seed of each benchmark is one pair):")
        for k, ds in pooled.items():
            d = [x for dd in ds for x in dd]
            print(f"  {k:32s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs  {K.ci(d)}")
        if len(verdicts) == 5:
            d = [x for dd in pooled["fixed vs best dense"] for x in dd]
            lo, _ = interval(d)
            below = [v[0] for v in verdicts if v[1]]
            print(f"\nPre-specified reading for the fixed method: "
                  f"{'WORKS EVERYWHERE' if lo > 0 and not below else 'does not work everywhere'}"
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
        if run_fix(srcs[arch], arch, bench, seeds, a.lanes, extra, diag=True):
            if gate_passed(srcs, seeds):
                print("\nGATE PASSED: running the fix on the other four benchmarks")
                for arch2, bench2 in OTHERS:
                    run_fix(srcs[arch2], arch2, bench2, seeds, a.lanes, extra, diag=False)
            else:
                print("\nGate not passed: phase 2 is not run (see the report)")
    report(srcs, seeds)


if __name__ == "__main__":
    main()
