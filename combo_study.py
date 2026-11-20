"""
Flow rewiring + unit resets: does adding continual backprop's unit replacement to flow rewiring beat the best
existing fix on every benchmark?

Three ways a network loses the ability to learn, and the fix for each in the combined method:
  weight values grow or freeze  -> L2 (already part of flow rewiring)
  connections go stale          -> flow rewiring (withdraw low-flow connections, regrow at random)
  whole units die               -> unit resets (continual backprop's mechanism: replace the lowest-utility units)

Five benchmarks, all results reused from the earlier studies:
  MLP  pmnist, rlmnist, lpcifar   (study.py / study2.py results in study/ and study2/)
  CNN  lpcifar, rlcifar           (cnn_study.py results in cnn_study/; the grid-extended settings, so run
                                   python cnn_study.py --benchmarks rlcifar lpcifar --extended   first)

Protocol (fixed before any combined run, the same "stack" protocol as study.py):
  The combined method = flow rewiring at its tuned best setting on that benchmark + unit resets, with the reset
  rate tuned on seed 100 over {1.6e-4, 1.6e-3, 6.4e-3} per step (continual backprop's grid; 0 is NOT a
  candidate, so the combination is always tested, never silently reduced to flow alone). The best rate is run on
  evaluation seeds 0-4. Final accuracy = mean online accuracy over the last 10% of tasks.
  PRIMARY    combined vs the best size-matched dense method (chosen on the tuning seed, as in each earlier
             study), per benchmark and pooled over the 25 benchmark-seed pairs.
  SECONDARY  combined vs flow alone (do the resets add anything?); combined vs continual backprop.
  Reading:   "works everywhere" = pooled interval above zero AND no benchmark whose interval is below zero.
  Every number is reported whichever way it comes out.

  python combo_study.py --lanes 4                      # everything (resumable); MLP and CNN
  python combo_study.py --only mlp                     # just the MLP benchmarks (no CNN extension needed)
  python combo_study.py --report

Reset-rate extension (--extended), fixed before any extended run, the same rule as cnn_study.py --extended: where
the best reset rate is at an edge of the grid, add ONE step beyond it (1.6e-5 below, 2.56e-2 above), re-pick the
best rate on the tuning seed, and rerun the evaluation seeds only where the best rate changed (results in
final_ext/; the original results stay in final/). No second extension. Every number is reported.
  python combo_study.py --extended --lanes 4
  python combo_study.py --extended --report
"""
import argparse, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT, TUNE_SEED = "combo", 100
RATES = [1.6e-4, 1.6e-3, 6.4e-3]
RATE_BELOW, RATE_ABOVE = 1.6e-5, 2.56e-2
EXT = False                     # set by --extended
MLP_BENCH, CNN_BENCH = ["pmnist", "rlmnist", "lpcifar"], ["lpcifar", "rlcifar"]
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20,
       12: 2.18, 13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 20: 2.09, 21: 2.08,
       22: 2.07, 23: 2.07, 24: 2.06, 25: 2.06, 26: 2.06, 27: 2.05, 28: 2.05, 29: 2.05}


def g(v):
    return f"{v:g}"


def tag(cfg):
    return "_".join(f"{k}{g(v)}" for k, v in cfg.items())


def final_of(path):
    acc = json.load(open(path))["acc"]
    k = max(1, len(acc) // 10)
    return sum(acc[-k:]) / k * 100


def ci(d):
    if len(d) < 2:
        return ""
    h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    m = st.mean(d)
    return f"[{m - h:+.2f}, {m + h:+.2f}]" + ("  excludes 0" if abs(m) > h else "")


# ------------------------------------------------------------------------------------- the earlier studies
class MLP:
    """Reads study.py / study2.py results; runs plasticity_expr.py."""
    arch = "mlp"

    def __init__(self):
        import study, study2
        self.S, self.S2 = study, study2

    def flow_cfg(self, bench):
        return self.S2.best(bench, "flow")

    def baselines(self, bench, seeds):
        """{name: {seed: final}} for flow, every size-matched dense method, and the name of the best dense."""
        S2, out, tuned = self.S2, {}, {}
        for n in ["flow"] + self.S.DENSE_MATCHED:
            c = S2.best(bench, n)
            if c is None:
                continue
            if n != "flow":
                tuned[n] = S2.score(bench, n, c)
            for s in seeds:
                p = S2.final_file(bench, n, c, s)
                if os.path.exists(p) and json.load(open(p)).get("sweep_config") == c:
                    out.setdefault(n, {})[s] = final_of(p)
        return out, (max(tuned, key=tuned.get) if tuned else None)

    def command(self, bench, cfg, seed, out, extra):
        return [sys.executable, os.path.join(HERE, "plasticity_expr.py"), "--method", "flow-dst", "--seed", str(seed),
                "--out", out, "--verbose"] + self.S.BENCH[bench]["args"] \
            + [x for k, v in cfg.items() for x in (f"--{k}", g(v))] + extra


class CNN:
    """Reads cnn_study.py results (grid-extended settings unless --original); runs cnn_expr.py."""
    arch = "cnn"

    def __init__(self, ext=True):
        import cnn_study
        self.C, self.ext = cnn_study, ext

    def flow_cfg(self, bench):
        if self.ext and self.C.ext_configs(bench, "flow") is None:
            return None
        return self.C.best(bench, "flow", ext=self.ext)

    def baselines(self, bench, seeds):
        C = self.C
        R = C.load_final(bench, self.ext)
        out = {n: {s: v["final"] for s, v in R[n].items() if s in seeds} for n in ["flow"] + C.DENSE_MATCHED if n in R}
        tuned = {n: C.final_acc(C.tune_path(bench, n, C.best(bench, n, self.ext)))
                 for n in C.DENSE_MATCHED if C.best(bench, n, self.ext)}
        return out, (max(tuned, key=tuned.get) if tuned else None)

    def command(self, bench, cfg, seed, out, extra):
        C = self.C
        return [sys.executable, os.path.join(HERE, "cnn_expr.py"), "--method", "flow-dst", "--seed", str(seed),
                "--out", out, "--verbose"] + C.BENCH[bench] + C.fixed_args("flow") \
            + [x for k, v in cfg.items() for x in (f"--{k}", g(v))] + extra


# ------------------------------------------------------------------------------------- running
def path(arch, bench, kind, name):
    return os.path.join(ROOT, f"{arch}_{bench}", kind, name)


def run(cmd, out, cfg):
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "combo_" + out.replace(os.sep, "_").replace(".json", ".txt"))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    r = json.load(open(out))
    r["study_name"], r["sweep_config"] = "flow+resets", cfg
    json.dump(r, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    return f"done in {(time.time() - t0) / 60:.1f} min, final {final_of(out):.1f}%"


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


def tune_cfgs(src, bench, ext=None):
    ext = EXT if ext is None else ext
    base = src.flow_cfg(bench)
    if base is None:
        return None
    cfgs = [dict(base, unit_reset_rate=r) for r in RATES]
    if ext:
        b = best_combo(src, bench, ext=False)
        if b is None:
            return None
        if b["unit_reset_rate"] == RATES[0]:
            cfgs.append(dict(base, unit_reset_rate=RATE_BELOW))
        elif b["unit_reset_rate"] == RATES[-1]:
            cfgs.append(dict(base, unit_reset_rate=RATE_ABOVE))
    return cfgs


def final_dir():
    return "final_ext" if EXT else "final"


def best_combo(src, bench, ext=None):
    cfgs = tune_cfgs(src, bench, ext)
    if cfgs is None:
        return None
    ps = [path(src.arch, bench, "tune", f"{tag(c)}.json") for c in cfgs]
    if not all(os.path.exists(p) for p in ps):
        return None
    return max(zip(cfgs, ps), key=lambda cp: final_of(cp[1]))[0]


def run_bench(src, bench, seeds, lanes, extra):
    cfgs = tune_cfgs(src, bench)
    if cfgs is None:
        print(f"[{src.arch} {bench}] flow's tuned setting not available"
              + (" (run cnn_study.py --extended first)" if src.arch == "cnn" else "") + "; skipped")
        return
    run_all([(src.command(bench, c, TUNE_SEED, p, extra), p, c)
             for c in cfgs for p in [path(src.arch, bench, "tune", f"{tag(c)}.json")]],
            lanes, f"[{src.arch} {bench}] tune the reset rate on top of flow's best setting {tag(src.flow_cfg(bench))}")
    b = best_combo(src, bench)
    if b is None:
        print(f"[{src.arch} {bench}] tuning incomplete (a run failed?); skipped")
        return
    if EXT and b == best_combo(src, bench, ext=False):      # best rate unchanged: reuse the original runs
        import shutil
        for s in seeds:
            src_p, dst = path(src.arch, bench, "final", f"seed{s}.json"), path(src.arch, bench, "final_ext", f"seed{s}.json")
            if os.path.exists(src_p) and not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(src_p, dst)
    run_all([(src.command(bench, b, s, p, extra), p, b) for s in seeds
             for p in [path(src.arch, bench, final_dir(), f"seed{s}.json")]], lanes,
            f"[{src.arch} {bench}] reset rate {g(b['unit_reset_rate'])} on seeds {seeds}")


# ------------------------------------------------------------------------------------- report
def report(sources, seeds):
    pooled = {"PRIMARY  combined vs best dense": [], "combined vs flow alone": [], "combined vs continual backprop": []}
    verdicts = []
    for src, benches in sources:
        for bench in benches:
            label = f"{src.arch.upper()} {bench}"
            cfgs = tune_cfgs(src, bench)
            if cfgs is None:
                print(f"\n[{label}] not ready (flow's tuned setting unavailable)")
                continue
            print(f"\n[{label}] tuning seed {TUNE_SEED}: flow's best setting {tag(src.flow_cfg(bench))} + resets")
            for c in cfgs:
                p = path(src.arch, bench, "tune", f"{tag(c)}.json")
                print(f"  reset rate {g(c['unit_reset_rate']):7s} " + (f"{final_of(p):6.2f}" if os.path.exists(p) else "  (not run)"))
            b = best_combo(src, bench)
            if b is None:
                continue
            if EXT:
                o = best_combo(src, bench, ext=False)
                print(f"  best reset rate: {g(o['unit_reset_rate'])} -> {g(b['unit_reset_rate'])}"
                      + ("   CHANGED" if o != b else "   (unchanged)"))
            combo = {s: final_of(p) for s in seeds for p in [path(src.arch, bench, final_dir(), f"seed{s}.json")]
                     if os.path.exists(p)}
            base, bd = src.baselines(bench, seeds)
            rows = {"flow + resets": combo, **base}
            print(f"  evaluation seeds (best size-matched dense, chosen on the tuning seed: {bd})")
            for n in sorted(rows, key=lambda n: -st.mean(rows[n].values()) if rows[n] else 0):
                v = list(rows[n].values())
                if v:
                    print(f"    {n:14s} n={len(v)}  {st.mean(v):6.2f} ± {st.stdev(v) if len(v) > 1 else 0:4.2f}")
            for other, key in [(bd, "PRIMARY  combined vs best dense"), ("flow", "combined vs flow alone"),
                               ("cbp", "combined vs continual backprop")]:
                if other in base and combo:
                    ss = sorted(set(combo) & set(base[other]))
                    d = [combo[s] - base[other][s] for s in ss]
                    if d:
                        print(f"    {key:34s} (vs {other}): {st.mean(d):+6.2f}, better on "
                              f"{sum(x > 0 for x in d)}/{len(d)}  {ci(d)}")
                        pooled[key].append(d)
                        if key.startswith("PRIMARY") and len(d) > 1:
                            h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
                            verdicts.append((label, st.mean(d), st.mean(d) + h < 0))
    print("\nAll benchmarks together (each seed of each benchmark is one pair):")
    for k, ds in pooled.items():
        d = [x for dd in ds for x in dd]
        if d:
            print(f"  {k:34s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)} pairs, "
                  f"ahead on {sum(st.mean(dd) > 0 for dd in ds)}/{len(ds)} benchmarks  {ci(d)}")
    d = [x for dd in pooled["PRIMARY  combined vs best dense"] for x in dd]
    if len(verdicts) == 5 and len(d) > 1:
        h = T95.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
        below = [v[0] for v in verdicts if v[2]]
        ok = st.mean(d) - h > 0 and not below
        print(f"\nPre-specified reading: {'WORKS EVERYWHERE' if ok else 'does not work everywhere'}"
              f" (pooled interval {'above' if st.mean(d) - h > 0 else 'not above'} zero; "
              f"benchmarks significantly below the best dense: {', '.join(below) or 'none'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["mlp", "cnn"], help="run/report one architecture")
    ap.add_argument("--original", action="store_true", help="CNN: use the original (not grid-extended) settings")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--extended", action="store_true", help="the one-time reset-rate extension (see docstring)")
    a, extra = ap.parse_known_args()
    global EXT
    EXT = a.extended
    if extra and extra[0] == "--":
        extra = extra[1:]
    seeds = list(range(a.seeds))
    sources = []
    if a.only != "cnn":
        sources.append((MLP(), MLP_BENCH))
    if a.only != "mlp":
        sources.append((CNN(ext=not a.original), CNN_BENCH))
    if not a.report:
        for src, benches in sources:
            for b in benches:
                run_bench(src, b, seeds, a.lanes, extra)
    report(sources, seeds)


if __name__ == "__main__":
    main()
