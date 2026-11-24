"""
Analyses requested in review, from existing results only (no runs). Run from the project folder.

  1. Pooled claims with a hierarchical bootstrap (benchmarks, then seeds, resampled) and medians, next to the pooled
     t-interval used in the paper: our method vs the best established dense method, vs continual backprop and vs the
     re-tuned best dense method (seeds 5-9); vs each 2026 remedy (seeds 5-9); the extended version vs the best of all
     eight dense methods (seeds 10-14).
  2. Every method that has runs on the fresh seeds 5-9, per benchmark: mean +- s.d. and our method minus it.
  3. The settings actually used by our method (seeds 5-9) and the extended version (seeds 10-14), read from the run
     files, for the hyperparameter table.
  4. Run time per run (minutes, from the run files) and, where recorded, the number of weights.

  python analysis_review.py
"""
import json, os, statistics as st, sys, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import stats_extra as X

BENCHES = B.BENCHES
CONFIRM = [5, 6, 7, 8, 9]
FRESH_EXT = [10, 11, 12, 13, 14]
KEYS = ["method", "width", "density", "lr", "batch", "sparse_l2", "zeta", "update_every", "maturity", "grow_init",
        "unit_reset_rate", "reset_protect", "swap_act", "sl_s", "sl_l", "sl_u", "swap_er", "er_every", "first_score",
        "n_params"]


def section(title, fn):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
    try:
        fn()
    except Exception:
        print("  could not be computed:")
        traceback.print_exc(limit=2)


def cpath(a, b, name, s):
    return os.path.join("confirm", f"{a}_{b}", f"{name}_seed{s}.json")


def confirm_vals(a, b, name):
    v = {s: B.final_of(cpath(a, b, name, s)) for s in CONFIRM if os.path.exists(cpath(a, b, name, s))}
    return v if len(v) == len(CONFIRM) else None


def retuned_vals(a, b, m):
    bb = B.b_best(a, b, m)
    if bb is None:
        return None
    v = {s: B.final_of(B.path(a, b, m, bb[1], s, "confirm")) for s in CONFIRM
         if os.path.exists(B.path(a, b, m, bb[1], s, "confirm"))}
    return v if len(v) == len(CONFIRM) else None


def newconf(a, b, m):
    import newbase_study as N
    try:
        return N.conf(a, b, m, True)[0]
    except TypeError:                                          # no tuning results for this remedy
        return None


def pooled(label, per):
    if len(per) < len(BENCHES):
        print(f"  {label}: incomplete ({len(per)} of {len(BENCHES)} benchmarks)")
        return
    allv = [x for d in per.values() for x in d]
    print(f"  {label}")
    print(f"    pooled t-interval (as in the paper): {B.fmt(allv)}")
    print(f"    {X.fmt(per)}")
    for k, d in per.items():
        print(f"      {k:14s} {B.fmt(d)}")


def part1():
    per_best, per_cbp, per_re = {}, {}, {}
    for a, b in BENCHES:
        ours = confirm_vals(a, b, "final")
        if ours is None:
            continue
        old = B.old_best_dense(a, b)
        for name, store in ((old, per_best), ("cbp", per_cbp)):
            v = confirm_vals(a, b, name)
            if v:
                store[f"{a} {b}"] = [ours[s] - v[s] for s in CONFIRM]
        bd = B.best_dense(a, b)
        v = retuned_vals(a, b, bd) if bd else None
        if v:
            per_re[f"{a} {b}"] = [ours[s] - v[s] for s in CONFIRM]
    pooled("our method minus the best established dense method (seeds 5-9, Table 1)", per_best)
    pooled("our method minus continual backprop (seeds 5-9)", per_cbp)
    pooled("our method minus the re-tuned best dense method (seeds 5-9)", per_re)
    import newbase_study as N
    for m in N.NEW:
        per = {}
        for a, b in BENCHES:
            ours = confirm_vals(a, b, "final")
            v = newconf(a, b, m)
            if ours and v:
                per[f"{a} {b}"] = [ours[s] - v[s] for s in CONFIRM]
        pooled(f"our method minus {m} (seeds 5-9, Table 2)", per)
    import er_followup_study as E
    per = {}
    for a, b in BENCHES:
        try:
            meths, dense = E.fresh_methods(a, b)
        except TypeError:                                      # missing tuning results
            continue
        x, y = E.fresh_vals(a, b, "sl+er"), (E.fresh_vals(a, b, dense) if dense else None)
        if x and y:
            per[f"{a} {b}"] = [x[s] - y[s] for s in FRESH_EXT]
    pooled("extended version minus the best of eight dense methods (seeds 10-14, Table 4)", per)


def part2():
    import newbase_study as N
    for a, b in BENCHES:
        ours = confirm_vals(a, b, "final")
        print(f"\n  [{a.upper()} {b}]  seeds 5-9")
        if ours is None:
            print("    final method's runs not found")
            continue
        rows = []
        d = os.path.join("confirm", f"{a}_{b}")
        names = sorted({f.rsplit("_seed", 1)[0] for f in os.listdir(d) if f.endswith(".json")}) if os.path.isdir(d) else []
        for n in names:
            v = confirm_vals(a, b, n)
            if v and n != "final":
                rows.append((f"{n} (original tuning)", v))
        for m in B.METHODS[a]:
            v = retuned_vals(a, b, m)
            if v:
                rows.append((f"{m} (re-tuned)", v))
        for m in N.NEW:
            v = newconf(a, b, m)
            if v:
                rows.append((f"{m} (2026)", v))
        print(f"    {'final (ours)':28s} {st.mean(ours.values()):6.2f} +- {st.stdev(ours.values()):5.2f}")
        for n, v in rows:
            diff = [ours[s] - v[s] for s in CONFIRM]
            print(f"    {n:28s} {st.mean(v.values()):6.2f} +- {st.stdev(v.values()):5.2f}   ours minus it {B.fmt(diff)}")


def settings_of(p):
    r = json.load(open(p))
    cfg = dict(r.get("sweep_config") or {})
    return {k: r.get(k, cfg.get(k)) for k in KEYS if r.get(k, cfg.get(k)) is not None}


def part3():
    import er_followup_study as E
    for a, b in BENCHES:
        print(f"\n  [{a.upper()} {b}]")
        p = cpath(a, b, "final", 5)
        print("    ours:     " + (str(settings_of(p)) if os.path.exists(p) else "not found"))
        q = E.cpath(a, b, "sl+er", 10)
        print("    extended: " + (str(settings_of(q)) if os.path.exists(q) else "not found"))


def part4():
    import er_followup_study as E
    for a, b in BENCHES:
        out = []
        d = os.path.join("confirm", f"{a}_{b}")
        names = sorted({f.rsplit("_seed", 1)[0] for f in os.listdir(d) if f.endswith(".json")}) if os.path.isdir(d) else []
        for n in names:
            rs = [json.load(open(cpath(a, b, n, s))) for s in CONFIRM if os.path.exists(cpath(a, b, n, s))]
            mins = [r["minutes"] for r in rs if "minutes" in r]
            dev = {r.get("device") for r in rs if r.get("device")}
            npar = {r.get("n_params") for r in rs if r.get("n_params")}
            if mins:
                out.append(f"{n} {st.mean(mins):.1f} min" + (f" ({', '.join(sorted(dev))})" if dev else "")
                           + (f", {sorted(npar)[0]} weights" if npar else ""))
        rs = [json.load(open(E.cpath(a, b, "sl+er", s))) for s in FRESH_EXT if os.path.exists(E.cpath(a, b, "sl+er", s))]
        mins = [r["minutes"] for r in rs if "minutes" in r]
        if mins:
            out.append(f"extended {st.mean(mins):.1f} min")
        print(f"  [{a.upper()} {b}]  " + ("; ".join(out) if out else "no run times recorded"))


if __name__ == "__main__":
    section("1. POOLED CLAIMS: hierarchical bootstrap and medians", part1)
    section("2. EVERY METHOD WITH RUNS ON THE FRESH SEEDS 5-9", part2)
    section("3. SETTINGS USED (for the hyperparameter table)", part3)
    section("4. RUN TIME PER RUN", part4)
