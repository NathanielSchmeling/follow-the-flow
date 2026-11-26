"""
Re-tuning at an exact budget (after budget_pilot.py and allocation_screen.py). Tuning seeds only (100-102): this
selects settings, it makes no claims. The claims come from the re-run of every comparison on fresh seeds afterwards.

Why: unit resets let the connection count drift upward (budget_drift.py). With --exact_budget --trim_every_step every
layer holds exactly its initial connection count after every step, so a reset now costs extra withdrawals: the knobs
that set how much the network forgets per step (turnover zeta, reset rate rho) and where its connections sit
(first-layer density, the other layers sharing the rest of the same total) were all tuned for the drifting method and
must be tuned again. The overall density stays 10% (fixed by the comparison, never tuned).

Grid (fixed now, before any run), around the final method's settings (confirm/, sweep_config) with the exact budget on:
  MLP  first_density (3 values around allocation_screen.py's best) x zeta x {1/2, 1, 2} x rho x {1/3, 1, 3} = 27
         pmnist  {0.105, 0.12, 0.135}     rlmnist {0.02, 0.03, 0.04}     lpcifar {0.06, 0.075, 0.09}
  CNN  zeta x {1/2, 1, 2} x rho x {1/3, 1, 3} = 9 (its drift grew all layers about evenly; no allocation knob)
  (if the final method sets a separate first-layer turnover, zeta_first, it is scaled with zeta.)
  Every setting on seeds 100, 101, 102. ONE-STEP EXTENSION: for each knob whose best value sits at an edge of its range,
  one more step beyond that edge (first_density by the same spacing, zeta x2 or /2, rho x3 or /3), with the other
  knobs at their best; a first_density that leaves the other layers below 1% density is skipped.
  CRASHED = FAILED: a setting with any run that exits with an error or ends non-finite cannot be selected.
  SELECTION: the highest mean final accuracy over the three seeds. Written to exact_tuning/selected.json, which the
  confirmation re-run reads; nothing else is changed (learning rate, L2, effective-rank and the rest stay as confirmed).
Also reported: the selected setting minus the final method's own settings at an exact budget (uniform allocation;
the allocation screen's arm), and the drift reference, per benchmark; and a budget check (every run ends exactly at
its budget).

  python exact_tuning_study.py --plan
  python exact_tuning_study.py --lanes 8        # grid, then the extensions, then the report
  python exact_tuning_study.py --report
"""
import argparse, itertools, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B

ROOT = "exact_tuning"
SEEDS = [100, 101, 102]
BENCHES = B.BENCHES                                       # 3 MLP + 2 CNN benchmarks
FIRSTS = {"pmnist": [0.105, 0.12, 0.135], "rlmnist": [0.02, 0.03, 0.04], "lpcifar": [0.06, 0.075, 0.09]}
ZETA_F, RHO_F = [0.5, 1, 2], [1 / 3, 1, 3]
IN_DIM = {"pmnist": 784, "rlmnist": 784, "lpcifar": 3072}
WIDTH, DENSITY = 256, 0.1
EXACT = ["--exact_budget", "--trim_every_step"]
DEFAULT_ZETA = 0.05                                       # plasticity_expr.py / cnn_expr.py default


def r3(x):
    return float(f"{x:.3g}")


# ------------------------------------------------------------------------------------------------ settings
def base(a, b):
    import swap_study as S
    cfg = S.final_cfg(a, b)
    if cfg is None:
        sys.exit(f"confirm/{a}_{b}/ has no final runs: cannot read the final method's settings")
    if not cfg.get("unit_reset_rate"):
        sys.exit(f"{a} {b}: the final method has no unit resets; nothing to re-tune")
    return cfg


def other_density(b, f):
    n0, nh = IN_DIM[b] * WIDTH, WIDTH * WIDTH
    return (DENSITY * (n0 + 2 * nh) - f * n0) / (2 * nh)


def knobs(a, b):
    """{knob: list of grid values}; a setting is a dict over these knobs"""
    c = base(a, b)
    z0, r0 = c.get("zeta", DEFAULT_ZETA), c["unit_reset_rate"]
    k = {"zeta": [r3(z0 * f) for f in ZETA_F], "unit_reset_rate": [r3(r0 * f) for f in RHO_F]}
    if a == "mlp":
        k = {"first_density": FIRSTS[b], **k}
    return k


def grid(a, b):
    k = knobs(a, b)
    return [dict(zip(k, v)) for v in itertools.product(*k.values())]


def step_out(knob, vals, at_max):
    if knob == "first_density":
        d = vals[1] - vals[0]
        return round(vals[-1] + d, 4) if at_max else round(vals[0] - d, 4)
    ratio = vals[-1] / vals[-2]
    return r3(vals[-1] * ratio) if at_max else r3(vals[0] / ratio)


def valid(a, b, s):
    if a == "mlp":
        f = s["first_density"]
        return f > 0 and other_density(b, f) >= 0.01
    return True


def extensions(a, b, best):
    out = []
    for knob, vals in knobs(a, b).items():
        if best[knob] in (vals[0], vals[-1]):
            s = dict(best, **{knob: step_out(knob, vals, best[knob] == vals[-1])})
            if valid(a, b, s):
                out.append(s)
    return out


def tag(s):
    return "_".join(f"{k}{v:g}" for k, v in sorted(s.items()))


def flags(a, b, s):
    """command-line overrides for setting s on top of the final method's settings"""
    c = base(a, b)
    out = dict(s)
    if c.get("zeta_first", -1) is not None and c.get("zeta_first", -1) >= 0:
        out["zeta_first"] = r3(c["zeta_first"] * s["zeta"] / c.get("zeta", DEFAULT_ZETA))
    return out


# ------------------------------------------------------------------------------------------------ running
def path(a, b, s, seed):
    return os.path.join(ROOT, f"{a}_{b}", f"{tag(s)}__s{seed}.json")


def failed_marker(p):
    return p + ".failed"


def command(a, b, s, seed, out):
    import swap_study as S
    return S.command(a, b, "l2er", flags(a, b, s), seed, out, EXACT)


def log_of(out):
    return os.path.join("logs", "xtune_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def run(job):
    a, b, s, seed, out = job
    if os.path.exists(out) or os.path.exists(failed_marker(out)):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(command(a, b, s, seed, out), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(out):
        open(failed_marker(out), "w").write(f"exit {rc}\n")
        if os.path.exists(out):
            os.remove(out)
        return f"FAILED (exit {rc}), see {log_of(out)} -- this setting counts as failed"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.2f}%"


def run_all(jobs, lanes, title):
    todo = [j for j in jobs if not (os.path.exists(j[4]) or os.path.exists(failed_marker(j[4])))]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {tag(j[2])} seed {j[3]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


# ------------------------------------------------------------------------------------------------ scoring
def score(a, b, s):
    """mean final accuracy over the seeds; 'failed' if any run crashed or is non-finite; None if not complete"""
    v = []
    for seed in SEEDS:
        p = path(a, b, s, seed)
        if os.path.exists(failed_marker(p)):
            return "failed"
        if not os.path.exists(p):
            return None
        x = B.final_of(p)
        if not math.isfinite(x):
            return "failed"
        v.append(x)
    return st.mean(v)


def best_of(a, b, settings):
    rows = [(score(a, b, s), s) for s in settings]
    if any(r[0] is None for r in rows):
        return None
    ok = [r for r in rows if r[0] != "failed"]
    return max(ok, key=lambda r: r[0]) if ok else ("failed", None)


def all_settings(a, b):
    """grid + extensions (extensions known only once the grid is complete)"""
    g = grid(a, b)
    best = best_of(a, b, g)
    if best is None or best[1] is None:
        return g, False
    return g + [s for s in extensions(a, b, best[1]) if s not in g], True


def jobs(phase):
    out = []
    for a, b in BENCHES:
        if phase == "grid":
            ss = grid(a, b)
        else:
            ss, ready = all_settings(a, b)
            ss = ss[len(grid(a, b)):] if ready else []
        out += [(a, b, s, seed, path(a, b, s, seed)) for s in ss for seed in SEEDS]
    return out


def reference(a, b, arm):
    """the allocation screen's / budget pilot's runs on the same tuning seeds, when present (MLP only)"""
    if a != "mlp":
        return None
    ps = [os.path.join("alloc_screen", f"{a}_{b}", f"{arm}__s{s}.json") for s in SEEDS]
    return [B.final_of(p) for p in ps] if all(os.path.exists(p) for p in ps) else None


def seed_vals(a, b, s):
    return [B.final_of(path(a, b, s, seed)) for seed in SEEDS]


def report():
    print("EXACT-BUDGET TUNING (tuning seeds 100-102; final accuracy, mean over seeds)")
    selected, bad, incomplete, nfail = {}, [], [], 0
    for a, b in BENCHES:
        ss, ready = all_settings(a, b)
        print(f"\n[{a.upper()} {b}]  final method's settings: "
              + ", ".join(f"{k} {base(a, b).get(k, DEFAULT_ZETA if k == 'zeta' else None)}" for k in ("zeta", "unit_reset_rate")))
        rows = [(score(a, b, s), s) for s in ss]
        for sc, s in sorted(rows, key=lambda r: -r[0] if isinstance(r[0], float) else 1e9):
            label = "extension" if s not in grid(a, b) else ""
            shown = f"{sc:6.2f}" if isinstance(sc, float) else f"{str(sc):>6s}"
            print(f"  {tag(s):55s} {shown}  {label}")
            if sc == "failed":
                nfail += 1
            if isinstance(sc, float):
                for seed in SEEDS:
                    r = json.load(open(path(a, b, s, seed)))
                    if r.get("live") is not None and r["live"] != r.get("budget"):
                        bad.append(f"{b} {tag(s)} seed {seed}")
        best = best_of(a, b, ss)
        if not ready or best is None:
            incomplete.append(f"{a} {b}")
            print("  (not complete)")
            continue
        if best[1] is None:
            print("  every setting failed")
            continue
        sel = flags(a, b, best[1])
        selected[f"{a}_{b}"] = sel
        v = seed_vals(a, b, best[1])
        k = knobs(a, b)
        edge = [kn for kn in k if best[1][kn] not in k[kn][1:-1]]
        print(f"  SELECTED {tag(best[1])}: {best[0]:.2f}  (seeds {', '.join(f'{x:.2f}' for x in v)})"
              + (f"  [at or beyond a grid edge: {', '.join(edge)}]" if edge else ""))
        for arm, name in (("exact-0.1", "final settings, exact, uniform"), ("drift", "drifting method")):
            ref = reference(a, b, arm)
            if ref:
                d = [x - y for x, y in zip(v, ref)]
                print(f"  selected minus {name}: {st.mean(d):+.2f} ({sum(x > 0 for x in d)}/3 seeds)")
    os.makedirs(ROOT, exist_ok=True)
    if not incomplete:
        json.dump(selected, open(os.path.join(ROOT, "selected.json"), "w"), indent=1)
        print(f"\nSELECTED SETTINGS written to {os.path.join(ROOT, 'selected.json')}")
    else:
        print(f"\nnot complete: {', '.join(incomplete)}")
    print(f"FAILED settings: {nfail}")
    print("BUDGET CHECK: " + ("every run ends exactly at its budget" if not bad else "MISMATCH: " + "; ".join(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        n = 0
        for ar, b in BENCHES:
            k = knobs(ar, b)
            print(f"  {ar} {b}: " + "  ".join(f"{kn} {v}" for kn, v in k.items()))
            if ar == "mlp":
                print("      other layers' density: " + ", ".join(f"{f:g} -> {other_density(b, f):.3f}" for f in FIRSTS[b]))
            n += len(grid(ar, b)) * len(SEEDS)
        s0 = grid("mlp", "pmnist")[0]
        argv = command("mlp", "pmnist", s0, 100, "PLAN.json")
        print("  example: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))
        print(f"  grid runs: {n}  (+ up to {sum(len(knobs(ar, b)) for ar, b in BENCHES) * len(SEEDS)} for extensions)")
        return
    if not a.report:
        run_all(jobs("grid"), a.lanes, "EXACT TUNING, grid")
        run_all(jobs("ext"), a.lanes, "EXACT TUNING, one-step extensions")
    report()


if __name__ == "__main__":
    main()
