"""
The confirmation at an exact budget: every claim of the paper, re-run once on fresh seeds (pre-registered here, before
any of its runs; after exact_tuning_study.py).

Why: unit resets let the connection count of every earlier run of our method drift upward (budget_drift.py), so none of
the paper's comparisons were at the same weight budget. From here on, every run of our method holds each layer at exactly
its initial connection count after every step (--exact_budget --trim_every_step). The base method was re-tuned for this
(exact_tuning_study.py, exact_tuning/selected.json); this study re-tunes what depends on it the same way, then runs every
comparison on seeds 60-64, which no study has used. Every run here also measures the trainability probe at the end
(probe.py, on a copy; the main run is unchanged), so one set of runs answers every question.

TUNING (seeds 100-102; a setting with a crashed or non-finite run counts as failed and cannot be selected):
  T1  the extended version (ours + Smooth-Leaky + effective rank) at an exact budget: its Smooth-Leaky and effective-rank
      settings stay as selected (swap_study.py, er_followup_study.py); first-layer density, turnover and reset rate are
      tuned exactly as exact_tuning_study.py tuned the base method, centred on the base method's new selection:
        MLP  first_density {c - s, c, c + s} (s = that study's spacing: 0.015, 0.01, 0.015; a value leaving the other
             layers below 1% density is dropped and the grid shifted one step down) x zeta x {1/2, 1, 2} x rho x {1/3, 1, 3}
        CNN  zeta x {1/2, 1, 2} x rho x {1/3, 1, 3}
      one-step extension at an edge, as there.
  T2  the withdrawal-rule ablations (random, magnitude, |w*g|): only the rule changes; each variant's turnover is tuned
      over {zeta/3, zeta, 3 zeta} around the base method's new zeta, one step further (x3 or /3) at an edge, as in
      review_study.py; all other settings are the base method's new ones. (static has no turnover.)
EVALUATION (seeds 60-64), every benchmark, every run with the probe:
  ours        the base method at exact_tuning/selected.json
  ext         the extended version at T1's selection
  static, random, magnitude, wg   the ablations (T2)
  dense       the best dense method overall (newbase_study.py's selection among all eight), the best established
              dense method, continual backprop, Smooth-Leaky, L2 + effective rank, AdamO, each at its selected setting
              (the dense methods have no sparse mask, so their earlier settings stand; they are re-run on the new seeds)
  MLP only    ours+noinput, ext+noinput: the first-layer refinement (--first_score noinput), no re-tuning
READINGS (fixed now; paired over seeds; per benchmark 95% t-intervals; pooled = hierarchical bootstrap over benchmarks
then seeds, as stats_extra.py; reported whichever way they come out):
  R1  PRIMARY, for ours and for ext: minus the best dense method overall. WORKS EVERYWHERE = pooled interval above zero
      and no benchmark significantly below zero. Also: minus continual backprop and minus each dense method.
  R2  ablations: ours minus static (rewiring matters) and ours minus random, magnitude and wg (the flow score matters),
      pooled interval above zero; a benchmark where a variant is significantly better than ours is reported as such.
  R3  first-layer refinement, per version: adopted only if, on permuted MNIST, version+noinput minus version has its
      t-interval above zero and no MLP benchmark is significantly worse. If adopted, R1 is also reported with it
      (the refinement on the MLP benchmarks, the version as is on the CNN).
  R4  probe at the end, for ours and ext: MORE TRAINABLE THAN EVERY DENSE METHOD = on every benchmark, against every dense
      method, the paired difference lies above zero (score: ours minus theirs, primary; loss: theirs minus ours, the
      metric of Lyle et al., secondary). A diverged run counts at chance. Seeds won are also reported.
  BUDGET CHECK: every run of a sparse arm ends exactly at its budget.
No method is changed on the basis of these seeds.
ADDED AFTER THE RESULTS WERE SEEN (report only, no new runs): R1b, each version minus the best established dense method
(budget_study.py's selection, without the 2026 remedies), the comparison of the paper's earlier Table 1.

  python exact_confirm_study.py --plan
  python exact_confirm_study.py --lanes 8        # tuning, extensions, evaluation, then the report
  python exact_confirm_study.py --report
"""
import argparse, itertools, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import stats_extra as SX
import exact_tuning_study as XT

ROOT = "exact_confirm"
TUNE = [100, 101, 102]
EVAL = [60, 61, 62, 63, 64]
BENCHES = B.BENCHES
EXACT = ["--exact_budget", "--trim_every_step"]
PROBE = ["--probe"]
SPACING = {"pmnist": 0.015, "rlmnist": 0.01, "lpcifar": 0.015}
VARIANTS = {"static": ("static", []), "random": ("set", ["--prune_random"]), "magnitude": ("set", []),
            "wg": ("grad-dst", [])}
REWIRING = ["random", "magnitude", "wg"]
SPARSE = ["ours", "ext", "static"] + REWIRING + ["ours+noinput", "ext+noinput"]


def r3(x):
    return float(f"{x:.3g}")


# ------------------------------------------------------------------------------------------------ settings
def selected_base(a, b):
    p = os.path.join(XT.ROOT, "selected.json")
    if not os.path.exists(p):
        sys.exit(f"{p} not found: run exact_tuning_study.py --report first")
    s = json.load(open(p)).get(f"{a}_{b}")
    if s is None:
        sys.exit(f"{p} has no selection for {a} {b}")
    return {k: v for k, v in s.items() if k != "zeta_first"}      # knobs only; zeta_first is derived (XT.flags)


def ext_fixed(a, b):
    """the extended version's own settings (Smooth-Leaky + effective rank), unchanged"""
    import er_followup_study as E
    bb = E.b_best(a, b, "sl+er")
    if bb is None:
        sys.exit(f"erfollow/{a}_{b}: the extended version's settings were not found")
    return E.full_cfg(a, b, "sl+er", bb[1])[1]


def ext_knobs(a, b):
    c = selected_base(a, b)
    k = {"zeta": [r3(c["zeta"] * f) for f in XT.ZETA_F], "unit_reset_rate": [r3(c["unit_reset_rate"] * f) for f in XT.RHO_F]}
    if a == "mlp":
        f0, sp = c["first_density"], SPACING[b]
        vals = [round(f0 + i * sp, 4) for i in (-1, 0, 1)]
        while not XT.valid(a, b, {"first_density": vals[-1]}):
            vals = [round(vals[0] - sp, 4)] + vals[:-1]
        k = {"first_density": vals, **k}
    return k


def grid(knobs):
    return [dict(zip(knobs, v)) for v in itertools.product(*knobs.values())]


def extensions(a, b, knobs, best):
    out = []
    for kn, vals in knobs.items():
        if best[kn] in (vals[0], vals[-1]):
            s = dict(best, **{kn: XT.step_out(kn, vals, best[kn] == vals[-1])})
            if XT.valid(a, b, s):
                out.append(s)
    return out


def abl_zetas(a, b):
    z = selected_base(a, b)["zeta"]
    return [r3(z / 3), r3(z), r3(z * 3)]


# ------------------------------------------------------------------------------------------------ commands
def with_method(argv, method):
    i = argv.index("--method")
    return argv[:i + 1] + [method] + argv[i + 2:]


def ours_argv(a, b, knobs, seed, out, extra):
    import swap_study as S
    return S.command(a, b, "l2er", XT.flags(a, b, knobs), seed, out, EXACT + extra)


def ext_argv(a, b, knobs, seed, out, extra):
    import swap_study as S
    return S.command(a, b, "sleaky", dict(ext_fixed(a, b), **XT.flags(a, b, knobs)), seed, out, EXACT + extra)


def variant_argv(a, b, arm, zeta, seed, out, extra):
    method, vx = VARIANTS[arm]
    knobs = selected_base(a, b) if zeta is None else dict(selected_base(a, b), zeta=zeta)
    return with_method(ours_argv(a, b, knobs, seed, out, extra), method) + vx


def dense_set(a, b):
    """{name: argv builder (seed, out)}: the dense methods of the comparison, at their selected settings"""
    import newbase_study as N
    names = list(N.NEW)
    bd = N.best_dense_all(a, b)
    est = B.best_dense(a, b)
    for m in ([bd[0]] if bd else []) + ([est] if est else []) + (["cbp"] if "cbp" in B.METHODS[a] else []):
        if m not in names:
            names.append(m)
    out = {}
    for m in names:
        new = m in N.NEW
        bb = N.b_best(a, b, m) if new else B.b_best(a, b, m)
        if bb is None:
            sys.exit(f"{a} {b}: no selected setting for the dense method {m}")
        cmd = N.command if new else B.command
        out[f"dense:{m}"] = lambda s, o, m=m, c=bb[1], cmd=cmd: cmd(a, b, m, c, s, o, PROBE)
    return out, (f"dense:{bd[0]}" if bd else None)


# ------------------------------------------------------------------------------------------------ files and running
def tpath(a, b, arm, knobs, seed):
    return os.path.join(ROOT, f"{a}_{b}", "tune", f"{arm}__{XT.tag(knobs)}__s{seed}.json")


def epath(a, b, name, seed):
    return os.path.join(ROOT, f"{a}_{b}", "eval", f"{name.replace(':', '-')}__s{seed}.json")


def failed(p):
    return os.path.exists(p + ".failed")


def log_of(out):
    return os.path.join("logs", "xconf_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def run(job):
    label, argv, out = job
    if os.path.exists(out) or failed(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(out):
        open(out + ".failed", "w").write(f"exit {rc}\n")
        if os.path.exists(out):
            os.remove(out)
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.2f}%"


def run_all(jobs, lanes, title):
    todo = [j for j in jobs if not (os.path.exists(j[2]) or failed(j[2]))]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


# ------------------------------------------------------------------------------------------------ tuning
def tscore(a, b, arm, knobs):
    v = []
    for s in TUNE:
        p = tpath(a, b, arm, knobs, s)
        if failed(p):
            return "failed"
        if not os.path.exists(p):
            return None
        x = B.final_of(p)
        if not math.isfinite(x):
            return "failed"
        v.append(x)
    return st.mean(v)


def best_of(a, b, arm, settings):
    rows = [(tscore(a, b, arm, s), s) for s in settings]
    if any(r[0] is None for r in rows):
        return None
    ok = [r for r in rows if r[0] != "failed"]
    return max(ok, key=lambda r: r[0]) if ok else ("failed", None)


def ext_settings(a, b, with_ext):
    k = ext_knobs(a, b)
    g = grid(k)
    if not with_ext:
        return g
    best = best_of(a, b, "ext", g)
    if best is None or best[1] is None:
        return g
    return g + [s for s in extensions(a, b, k, best[1]) if s not in g]


def abl_settings(a, b, arm, with_ext):
    zs = abl_zetas(a, b)
    g = [{"zeta": z} for z in zs]
    if not with_ext:
        return g
    best = best_of(a, b, arm, g)
    if best is None or best[1] is None:
        return g
    z = best[1]["zeta"]
    if z == zs[0]:
        g.append({"zeta": r3(zs[0] / 3)})
    elif z == zs[-1] and zs[-1] * 3 <= 0.9:
        g.append({"zeta": r3(zs[-1] * 3)})
    return g


def tune_jobs(with_ext):
    out = []
    for a, b in BENCHES:
        for s in ext_settings(a, b, with_ext):
            for seed in TUNE:
                p = tpath(a, b, "ext", s, seed)
                out.append((f"{a} {b} ext {XT.tag(s)} seed {seed}", ext_argv(a, b, s, seed, p, []), p))
        for arm in REWIRING:
            for s in abl_settings(a, b, arm, with_ext):
                for seed in TUNE:
                    p = tpath(a, b, arm, s, seed)
                    out.append((f"{a} {b} {arm} {XT.tag(s)} seed {seed}",
                                variant_argv(a, b, arm, s["zeta"], seed, p, []), p))
    return out


def sel_ext(a, b):
    best = best_of(a, b, "ext", ext_settings(a, b, True))
    return None if best is None or best[1] is None else best


def sel_zeta(a, b, arm):
    best = best_of(a, b, arm, abl_settings(a, b, arm, True))
    return None if best is None or best[1] is None else best[1]["zeta"]


# ------------------------------------------------------------------------------------------------ evaluation
def eval_methods(a, b):
    """{name: argv builder (seed, out)}, or None for an arm whose tuning is not complete"""
    out = {"ours": lambda s, o: ours_argv(a, b, selected_base(a, b), s, o, PROBE)}
    e = sel_ext(a, b)
    out["ext"] = None if e is None else (lambda s, o, k=e[1]: ext_argv(a, b, k, s, o, PROBE))
    out["static"] = lambda s, o: variant_argv(a, b, "static", None, s, o, PROBE)
    for arm in REWIRING:
        z = sel_zeta(a, b, arm)
        out[arm] = None if z is None else (lambda s, o, arm=arm, z=z: variant_argv(a, b, arm, z, s, o, PROBE))
    if a == "mlp":
        out["ours+noinput"] = lambda s, o: ours_argv(a, b, selected_base(a, b), s, o, PROBE + ["--first_score", "noinput"])
        out["ext+noinput"] = None if e is None else \
            (lambda s, o, k=e[1]: ext_argv(a, b, k, s, o, PROBE + ["--first_score", "noinput"]))
    dense, _ = dense_set(a, b)
    out.update(dense)
    return out


def eval_jobs():
    out = []
    for a, b in BENCHES:
        for name, mk in eval_methods(a, b).items():
            if mk is None:
                continue
            for s in EVAL:
                p = epath(a, b, name, s)
                out.append((f"{a} {b} {name} seed {s}", mk(s, p), p))
    return out


def main_run(lanes):
    run_all(tune_jobs(False), lanes, "TUNING (T1 extended version, T2 ablation turnover; seeds 100-102)")
    run_all(tune_jobs(True), lanes, "TUNING, one-step extensions")
    run_all(eval_jobs(), lanes, "EVALUATION on fresh seeds 60-64")


# ------------------------------------------------------------------------------------------------ report
def load(a, b, name):
    ps = [epath(a, b, name, s) for s in EVAL]
    return [json.load(open(p)) for p in ps] if all(os.path.exists(p) for p in ps) else None


def _final(r):
    acc = r["acc"]
    k = max(1, len(acc) // 10)
    x = sum(acc[-k:]) / k * 100
    return x if math.isfinite(x) else 10.0                 # a diverged run counts at chance


def pscore(r):
    return 100 * r.get("probe", {}).get("1", 0.1)


def ploss(r):
    c = r.get("probe_loss", {}).get("1")
    return c[-1] if c and math.isfinite(c[-1]) else 2.302585


def sig_above(d):
    return B.interval(d)[0] > 0


def sig_below(d):
    return B.interval(d)[1] < 0


def pooled_line(per):
    m, lo, hi = SX.hboot(per)
    return f"{SX.fmt(per)}", lo > 0


def works_everywhere(per):
    _, ok = pooled_line(per)
    below = [k for k, d in per.items() if sig_below(d)]
    return ok and not below, below


def report():
    print("CONFIRMATION AT AN EXACT BUDGET (fresh seeds 60-64; final accuracy = mean over the last 10% of tasks)")
    print("\nTUNING (seeds 100-102)")
    for a, b in BENCHES:
        e = sel_ext(a, b)
        zs = {arm: sel_zeta(a, b, arm) for arm in REWIRING}
        nfail = sum(1 for s in ext_settings(a, b, True) if tscore(a, b, "ext", s) == "failed")
        print(f"  {a} {b:8s} ext: " + (f"{XT.tag(e[1])} ({e[0]:.2f})" if e else "not complete")
              + (f", {nfail} failed settings" if nfail else "")
              + "   ablation turnover: " + ", ".join(f"{k} {v:g}" if v else f"{k} -" for k, v in zs.items()))
    R, best, bad = {}, {}, []
    for a, b in BENCHES:
        ms = eval_methods(a, b)
        _, bd = dense_set(a, b)
        best[(a, b)] = bd
        R[(a, b)] = {n: load(a, b, n) for n in ms if ms[n] is not None}
        print(f"\n[{a.upper()} {b}]   best dense method overall: {bd}")
        print(f"  {'arm':22s}{'final %':>9s}{'probe score':>13s}{'probe loss':>12s}")
        for n, rs in R[(a, b)].items():
            if rs is None:
                print(f"  {n:22s} not complete")
                continue
            print(f"  {n:22s}{st.mean(_final(r) for r in rs):9.2f}{st.mean(pscore(r) for r in rs):13.1f}"
                  f"{st.mean(ploss(r) for r in rs):12.3f}")
            if n in SPARSE:
                for s, r in zip(EVAL, rs):
                    if r.get("live") is None or r["live"] != r.get("budget"):
                        bad.append(f"{a} {b} {n} seed {s} (live {r.get('live')}, budget {r.get('budget')})")

    def diff(a, b, x, y, f=_final):
        rx, ry = R[(a, b)].get(x), R[(a, b)].get(y)
        return None if rx is None or ry is None else [f(p) - f(q) for p, q in zip(rx, ry)]

    # R1
    print("\nR1 (PRIMARY): each version minus the best dense method overall")
    for v in ("ours", "ext"):
        per = {}
        for a, b in BENCHES:
            d = diff(a, b, v, best[(a, b)])
            if d is not None:
                per[f"{a} {b}"] = d
                print(f"  {v:4s} {a} {b:8s} {B.fmt(d)}")
        if len(per) == len(BENCHES):
            ok, below = works_everywhere(per)
            print(f"  {v} POOLED {SX.fmt(per)}")
            print(f"  {v}: " + ("WORKS EVERYWHERE" if ok else "does not work everywhere"
                                + (f" (significantly below on {', '.join(below)})" if below else " (pooled interval not above zero)")))
    print("\n  also, each version minus every dense method (per benchmark; * = interval above zero, ! = below)")
    for v in ("ours", "ext"):
        for a, b in BENCHES:
            cells = []
            for n in R[(a, b)]:
                if not n.startswith("dense:"):
                    continue
                d = diff(a, b, v, n)
                if d is not None:
                    cells.append(f"{n[6:]} {st.mean(d):+.2f}{'*' if sig_above(d) else '!' if sig_below(d) else ''}")
            print(f"  {v:4s} {a} {b:8s} " + "  ".join(cells))
        per = {f"{a} {b}": diff(a, b, v, "dense:cbp") for a, b in BENCHES}
        if all(per.values()):
            print(f"  {v} minus continual backprop, POOLED {SX.fmt(per)}")

    # R1b, added after the results above were seen (no new runs)
    print("\nR1b (ADDED AFTER THE RESULTS WERE SEEN; no new runs): each version minus the best ESTABLISHED dense method")
    print("  (the best of budget_study.py's re-tuned methods, without the 2026 remedies: the comparison of the paper's")
    print("  earlier Table 1, which reported +14.0 pooled with the drifting budget)")
    for v in ("ours", "ext"):
        per = {}
        for a, b in BENCHES:
            est = B.best_dense(a, b)
            d = diff(a, b, v, f"dense:{est}") if est else None
            if d is not None:
                per[f"{a} {b}"] = d
                print(f"  {v:4s} {a} {b:8s} vs {est:7s} {B.fmt(d)}")
        if len(per) == len(BENCHES):
            ok, below = works_everywhere(per)
            above = sum(sig_above(d) for d in per.values())
            print(f"  {v} POOLED {SX.fmt(per)}")
            print(f"  {v}: " + ("WORKS EVERYWHERE" if ok else "does not work everywhere")
                  + f"; significantly better on {above} of {len(per)} benchmarks"
                  + (f", significantly worse on {', '.join(below)}" if below else ""))

    # R2
    print("\nR2: ours minus each ablation (positive = the full method is better)")
    for arm in ["static"] + REWIRING:
        per = {}
        for a, b in BENCHES:
            d = diff(a, b, "ours", arm)
            if d is not None:
                per[f"{a} {b}"] = d
                flag = "   <- the variant is significantly BETTER here" if sig_below(d) else ""
                print(f"  {arm:9s} {a} {b:8s} {B.fmt(d)}{flag}")
        if len(per) == len(BENCHES):
            line, ok = pooled_line(per)
            print(f"  {arm:9s} POOLED {line}   -> " + (("rewiring matters" if arm == "static" else "the flow score matters")
                                                       + " (interval above zero)" if ok else "not shown"))

    # R3
    print("\nR3: first-layer refinement (version+noinput minus version, MLP benchmarks)")
    adopted = {}
    for v in ("ours", "ext"):
        ds = {b: diff("mlp", b, f"{v}+noinput", v) for a, b in BENCHES if a == "mlp"}
        if not all(x is not None for x in ds.values()):
            print(f"  {v}: not complete")
            continue
        for b, d in ds.items():
            print(f"  {v:4s} {b:8s} {B.fmt(d)}")
        ok = sig_above(ds["pmnist"]) and not any(sig_below(d) for d in ds.values())
        adopted[v] = ok
        print(f"  {v}: refinement " + ("ADOPTED" if ok else "not adopted"))
        if ok:
            per = {}
            for a, b in BENCHES:
                d = diff(a, b, f"{v}+noinput" if a == "mlp" else v, best[(a, b)])
                if d is not None:
                    per[f"{a} {b}"] = d
                    print(f"    {v} with the refinement minus best dense, {a} {b:8s} {B.fmt(d)}")
            if len(per) == len(BENCHES):
                okw, below = works_everywhere(per)
                print(f"    POOLED {SX.fmt(per)}  -> " + ("WORKS EVERYWHERE" if okw else "does not work everywhere"))

    # R4
    print("\nR4: probe at the end of training, each version against every dense method (positive = ours more trainable)")
    for v in ("ours", "ext"):
        miss = {"score": [], "loss": []}
        n_cmp = 0
        for a, b in BENCHES:
            for n in R[(a, b)]:
                if not n.startswith("dense:"):
                    continue
                ds = diff(a, b, v, n, pscore)
                dl = diff(a, b, n, v, ploss)
                if ds is None or dl is None:
                    continue
                n_cmp += 1
                print(f"  {v:4s} {a} {b:8s} vs {n[6:]:8s} score {B.fmt(ds):44s} loss {B.fmt(dl)}")
                if not sig_above(ds):
                    miss["score"].append(f"{a} {b} vs {n[6:]}")
                if not sig_above(dl):
                    miss["loss"].append(f"{a} {b} vs {n[6:]}")
        for m, label in (("score", "probe score (primary)"), ("loss", "Lyle et al. loss (secondary)")):
            print(f"  {v}, {label}: " + ("MORE TRAINABLE THAN EVERY DENSE METHOD AT THE END" if not miss[m] else
                                         f"not shown for {len(miss[m])} of {n_cmp} comparisons: " + "; ".join(miss[m])))

    print("\nBUDGET CHECK (every sparse arm): " + ("every run ends exactly at its budget" if not bad else
                                                   "MISMATCH: " + "; ".join(bad)))


def plan():
    nt = len(tune_jobs(False))
    print(f"  tuning runs: {nt}  (+ one-step extensions)")
    for a, b in BENCHES:
        k = ext_knobs(a, b)
        print(f"  {a} {b}: ext grid " + "  ".join(f"{kn} {v}" for kn, v in k.items())
              + f"   ablation zetas {abl_zetas(a, b)}")
        ms = eval_methods(a, b)
        print(f"      evaluation arms: " + ", ".join(ms))
    n_eval = sum(len(eval_methods(a, b)) for a, b in BENCHES) * len(EVAL)
    print(f"  evaluation runs: {n_eval} (seeds 60-64)")
    s = {"first_density": selected_base("mlp", "pmnist")["first_density"], **selected_base("mlp", "pmnist")}
    for name, argv in (("ours", ours_argv("mlp", "pmnist", s, 60, "PLAN.json", PROBE)),
                       ("ext (first grid point)", ext_argv("mlp", "pmnist", grid(ext_knobs("mlp", "pmnist"))[0], 100,
                                                            "PLAN.json", [])),
                       ("magnitude", variant_argv("mlp", "pmnist", "magnitude", abl_zetas("mlp", "pmnist")[0], 100,
                                                  "PLAN.json", []))):
        print(f"  {name}: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan()
        return
    if not a.report:
        main_run(a.lanes)
    report()


if __name__ == "__main__":
    main()
