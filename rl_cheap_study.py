"""
Cheap forgetting on a schedule, with every lesson of the earlier RL studies applied (follow-up to rescore.py).

Where things stand on the normalized scale (rescore.py): on single games the anchored method ties L2 toward init, the
best method; when games switch, periodic resets of everything but the convolutional layer were the best of all methods
(above L2 toward init). Every way of deciding WHEN to forget from the network's state failed, frequent forgetting
collapses Breakout, and the old relative score rewarded forgetting often. Design: our method (rewiring + unit resets,
with the anchor) between scheduled resets of the later layers only (the convolutional features are kept, so relearning
is cheaper), with the amount of each kind of forgetting tuned jointly.

Lessons applied (fixed before any run):
  1 scoring: rescore.py's per-game normalized scale (0 = plain DQN, 1 = best mean of any method in the original
    studies) for tuning, gate and report; switching uses all five games (the normalized scale is stable on Freeway).
  2 joint tuning: reset interval x anchor strength x unit-reset rate together (forgetting shares one budget).
  3 dropped: convolutional unit resets and the dormancy-driven rate (no measurable effect in rl_fix_study.py).
  4 later-layer resets only; schedules, not state-based triggers; intervals weighted toward rarer resets.
  5 three tuning seeds (100-102); one-step extension rule for any interval or strength selected at a grid edge.
  6 competitors tuned the same way AND with the same budget: each gets 12 settings (as many as the method), on the
    same three seeds, with the same scale and extension rule: L2 toward init, periodic resets, and periodic resets of
    the later layers alone.

Protocol:
  TUNING on seeds 100-102, single games and switching; tuning score = mean of the single-game and switching normalized
  scores (0 = plain DQN on the same seeds).
    method        interval {2e5, 4e5, 8e5} updates x anchor {1e-5, 1e-4} x unit-reset rate {1.6e-5, 1.6e-4}
    later resets  periodic resets of everything but the convolutional layer, 12 intervals from 5e4 to 1.2e6 updates
    resets        full periodic resets, the same 12 intervals
    L2 init       12 strengths from 1e-6 to 5e-3
    Extension (one step, every arm): a value selected at the edge of its grid adds the next value beyond it.
  EVALUATION on seeds 0-4, both settings: the four at their selections, and ablations of the method (not re-tuned):
    no_reset (no scheduled resets), no_ours (dense network, no rewiring or unit resets: L2 toward init + later resets),
    no_anchor (L2 toward zero instead of toward the starting values).
  GATE (both parts):
    (a) PRIMARY: overall score per seed (mean of the single-game and switching normalized scores) beats L2 toward init,
        periodic resets and later-layer resets, each 95% interval (5 paired seeds) above zero;
    (b) in each setting, not significantly below any of the three (game-seed pairs).
  If the gate passes, CONFIRMATION on fresh seeds 5-9 for plain DQN, the three competitors and the method in both
  settings, plus single-game Freeway and Seaquest (scale for these two: 0 = plain DQN, 1 = best of the five arms);
  same reading. Development after the earlier RL studies; reported as such, whichever way it goes.

  python rl_cheap_study.py --lanes 4
  python rl_cheap_study.py --report
"""
import argparse, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_reset_combo_study as X
import rl_trigger_study as T
import rescore as R

ROOT = "rl_cheap"
TUNE, EVAL, CONFIRM = [100, 101, 102], RC.EVAL_SEEDS, [5, 6, 7, 8, 9]
GAMES, SW, HELDOUT = R.GAMES, R.SW_GAMES, ["freeway", "seaquest"]
INTERVALS = [200_000, 400_000, 800_000]
ANCHORS, RATES = [1e-5, 1e-4], [1.6e-5, 1.6e-4]
# EQUAL BUDGET: each competitor gets as many settings as the method (12), on the same seeds, scale and extension rule
C_INTERVALS = [50_000, 75_000, 100_000, 150_000, 200_000, 250_000, 300_000, 400_000, 500_000, 600_000, 800_000, 1_200_000]
L2S = [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]
METHODS = {"ours": "full2", "later": "reset", "reset": "reset", "l2init": "l2init"}   # arm -> method name


# --------------------------------------------------------------------------------------------- settings
def ours_base():
    return dict(X.base_cfg(), conv_reset=0, adaptive=0, reset_part="mlp")


def step_out(vals, best, below, above):
    """one-step extension: the value beyond the edge if the best value sits at an edge of the original grid"""
    if best == min(vals):
        return [below]
    if best == max(vals):
        return [above]
    return []


def grid(arm, extend=True):
    if arm == "ours":
        cfgs = [dict(ours_base(), full_reset_every=n, anchor_l2=l, unit_reset_rate=r)
                for n in INTERVALS for l in ANCHORS for r in RATES]
    elif arm == "later":
        cfgs = [{"reset_every": n, "reset_part": "mlp"} for n in C_INTERVALS]
    elif arm == "reset":
        cfgs = [{"reset_every": n} for n in C_INTERVALS]
    else:
        cfgs = [{"l2init": v} for v in L2S]
    b = select(arm, cfgs) if extend else None
    if b is None:
        return cfgs
    b = b[1]
    if arm == "ours":
        extra = [dict(b, full_reset_every=n) for n in step_out(INTERVALS, b["full_reset_every"], 100_000, 1_600_000)]
        extra += [dict(b, anchor_l2=l) for l in step_out(ANCHORS, b["anchor_l2"], 1e-6, 1e-3)]
        extra += [dict(b, unit_reset_rate=r) for r in step_out(RATES, b["unit_reset_rate"], 1.6e-6, 1.6e-3)]
    elif arm in ("later", "reset"):
        extra = [dict(b, reset_every=n) for n in step_out(C_INTERVALS, b["reset_every"], 25_000, 1_600_000)]
    else:
        extra = [{"l2init": v} for v in step_out(L2S, b["l2init"], 5e-7, 1e-2)]
    return cfgs + extra


def tag(arm, c):
    keys = ("full_reset_every", "anchor_l2", "unit_reset_rate", "reset_every", "l2init")
    return f"{arm}__{RC.tag({k: v for k, v in c.items() if k in keys})}"      # the arm name says which reset


# ------------------------------------------------------------------------------------------ directories
def d_single(tagdir, label, g):
    return os.path.join(ROOT, tagdir, "single", f"{label}_{g}")


def d_switch(tagdir, label):
    return os.path.join(ROOT, tagdir, "switching", label)


# ------------------------------------------------------------------------------------------------ scale
_SCALE = None


def scale():
    global _SCALE
    if _SCALE is None:
        S = {k: R.load_single(*v) for k, v in R.single_arms().items()}
        Z = {k: R.load_switch(*v) for k, v in R.switch_arms().items()}
        S = {k: v for k, v in S.items() if v is not None}
        Z = {k: v for k, v in Z.items() if v is not None}
        _SCALE = (R.refs(S, GAMES), R.refs(Z, SW))
    return _SCALE


def per_seed(v, ref, games, seeds, base=None):
    """normalized score per seed, averaged over games (base: per-game plain-DQN means replacing the scale's 0)"""
    return {s: st.mean(R.norm(v[g][s], g, ref, None if base is None else base[g]) for g in games) for s in seeds}


def dqn_tune():
    h = R.load_single(lambda g: d_single("tune", "dqn", g), "dqn", TUNE)
    z = R.load_switch(d_switch("tune", "dqn"), "dqn", TUNE)
    if h is None or z is None:
        return None
    return {g: st.mean(h[g].values()) for g in GAMES}, {g: st.mean(z[g].values()) for g in SW}


def tune_score(arm, c):
    RS, RZ = scale()
    base = dqn_tune()
    m = METHODS[arm]
    h = R.load_single(lambda g: d_single("tune", tag(arm, c), g), m, TUNE)
    z = R.load_switch(d_switch("tune", tag(arm, c)), m, TUNE)
    if base is None or h is None or z is None:
        return None
    a = st.mean(per_seed(h, RS, GAMES, TUNE, base[0]).values())
    b = st.mean(per_seed(z, RZ, SW, TUNE, base[1]).values())
    return (a + b) / 2, a, b


def select(arm, cfgs=None):
    cfgs = cfgs if cfgs is not None else grid(arm)
    rows = [(tune_score(arm, c), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else max(rows, key=lambda r: r[0][0])


# --------------------------------------------------------------------------------------------------- jobs
def jobs_for(label, m, c, seeds, tagdir, games=GAMES, switching=True):
    j = [T.h_job(f"cheap {tagdir} single {label}", m, c, seeds, lambda g: d_single(tagdir, label, g),
                 os.path.join(ROOT, tagdir, "single", f"{label}_{{game}}"), games=games)]
    if switching:
        j.append(T.s_job(f"cheap {tagdir} switching {label}", m, c, seeds, d_switch(tagdir, label)))
    return j


def ablations(c):
    return {"no_reset": dict(c, full_reset_every=0),
            "no_ours": dict(c, density=1.0, unit_reset_rate=0),
            "no_anchor": dict(c, anchor=0)}


def run_all(a, extra):
    if X.base_cfg() is None:
        print("rl_fix_study.py results are needed")
        return
    for _ in range(2):                                   # second pass: one-step extensions, if any
        jobs = jobs_for("dqn", "dqn", {}, TUNE, "tune")
        for arm in METHODS:
            for c in grid(arm):
                jobs += jobs_for(tag(arm, c), METHODS[arm], c, TUNE, "tune")
        RC.run_all(jobs, a.lanes, extra, "TUNING (seeds 100-102, single games + switching)")
    sel = {arm: select(arm) for arm in METHODS}
    if any(v is None for v in sel.values()):
        print("tuning incomplete (a run failed?)")
        return
    lanes = min(a.lanes, RC.EVAL_LANES_MAX)
    jobs = []
    for arm in METHODS:
        jobs += jobs_for(arm, METHODS[arm], sel[arm][1], EVAL, "eval")
    for ab, c in ablations(sel["ours"][1]).items():
        jobs += jobs_for(ab, "full2", c, EVAL, "eval")
    RC.run_all(jobs, lanes, extra, "EVALUATION (seeds 0-4): selections and ablations")
    g = gate(EVAL, "eval")
    if not g or not all(g[:2]):
        print("\nGate not passed: no confirmation runs")
        return
    print("\nGATE PASSED: confirmation on fresh seeds 5-9 (+ held-out single games)")
    arms = [("dqn", "dqn", {})] + [(arm, METHODS[arm], sel[arm][1]) for arm in METHODS]
    jobs = []
    for lab, m, c in arms:
        jobs += jobs_for(lab, m, c, CONFIRM, "confirm")
        jobs += jobs_for(lab, m, c, CONFIRM, "heldout", games=HELDOUT, switching=False)
    RC.run_all(jobs, lanes, extra, "CONFIRMATION (fresh seeds 5-9)")


# ------------------------------------------------------------------------------------------------- reading
def load_arm(label, m, seeds, tagdir):
    if label == "dqn" and tagdir == "eval":
        return (R.load_single(lambda g: RC.eval_dir("dqn", g), "dqn", seeds),
                R.load_switch(RC.sw_dir("dqn"), "dqn", seeds))
    return (R.load_single(lambda g: d_single(tagdir, label, g), m, seeds),
            R.load_switch(d_switch(tagdir, label), m, seeds))


def interval(d):
    t = {4: 2.78, 9: 2.26, 14: 2.14, 19: 2.09, 24: 2.06}.get(len(d) - 1, 2.0)
    h = t * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def overall(v, seeds):
    RS, RZ = scale()
    a, b = per_seed(v[0], RS, GAMES, seeds), per_seed(v[1], RZ, SW, seeds)
    return {s: (a[s] + b[s]) / 2 for s in seeds}


def fmt(d):
    lo, hi = interval(d)
    return (f"{st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}], better on {sum(x > 0 for x in d)}/{len(d)}"
            + ("  excludes 0" if lo > 0 or hi < 0 else ""))


def gate(seeds, tagdir):
    RS, RZ = scale()
    A = {lab: load_arm(lab, METHODS[lab], seeds, tagdir) for lab in METHODS}
    if any(v[0] is None or v[1] is None for v in A.values()):
        return None
    me = overall(A["ours"], seeds)
    prim, sec, rows = True, True, []
    for k in ("l2init", "reset", "later"):
        o = overall(A[k], seeds)
        d = [me[s] - o[s] for s in seeds]
        prim &= interval(d)[0] > 0
        ds = [R.norm(A["ours"][0][g][s], g, RS) - R.norm(A[k][0][g][s], g, RS) for g in GAMES for s in seeds]
        dz = [R.norm(A["ours"][1][g][s], g, RZ) - R.norm(A[k][1][g][s], g, RZ) for g in SW for s in seeds]
        sec &= interval(ds)[1] >= 0 and interval(dz)[1] >= 0
        rows.append((k, d, ds, dz))
    return prim, sec, rows


def report():
    RS, RZ = scale()
    print("TUNING (seeds 100-102): combined / single games / switching, normalized, vs plain DQN on the same seeds")
    for arm in METHODS:
        for c in grid(arm):
            r = tune_score(arm, c)
            print(f"  {tag(arm, c):62s} " + ("  ".join(f"{x:+.3f}" for x in r) if r else "-"))
        b = select(arm)
        print(f"    -> selected: {tag(arm, b[1]) if b else '-'}")
    sel = {arm: select(arm) for arm in METHODS}
    if any(v is None for v in sel.values()):
        return
    labels = ["dqn"] + list(METHODS) + list(ablations(sel["ours"][1]))
    meth = dict(METHODS, dqn="dqn", no_reset="full2", no_ours="full2", no_anchor="full2")
    A = {lab: load_arm(lab, meth[lab], EVAL, "eval") for lab in labels}
    A = {k: v for k, v in A.items() if v[0] is not None and v[1] is not None}
    if "ours" in A:
        print("\nEVALUATION (seeds 0-4), normalized: single games per game | switching per game | single, switching, overall")
        for k, v in A.items():
            ps, pz = R.profile(v[0], RS, GAMES)[0], R.profile(v[1], RZ, SW)[0]
            o = overall(v, EVAL)
            print(f"  {k:10s} " + " ".join(f"{ps[g]:6.2f}" for g in GAMES) + "  | " + " ".join(f"{pz[g]:6.2f}" for g in SW)
                  + f"  | {st.mean(ps.values()):6.3f} {st.mean(pz.values()):6.3f} {st.mean(o.values()):6.3f}")
        me = overall(A["ours"], EVAL)
        print("  ours vs each: overall (5 paired seeds) | single games | switching (game-seed pairs)")
        for k, v in A.items():
            if k == "ours":
                continue
            o = overall(v, EVAL)
            ds = [R.norm(A["ours"][0][g][s], g, RS) - R.norm(v[0][g][s], g, RS) for g in GAMES for s in EVAL]
            dz = [R.norm(A["ours"][1][g][s], g, RZ) - R.norm(v[1][g][s], g, RZ) for g in SW for s in EVAL]
            print(f"    vs {k:10s} {fmt([me[s] - o[s] for s in EVAL])}  |  {fmt(ds)}  |  {fmt(dz)}")
    g = gate(EVAL, "eval")
    print("\nGATE: " + ("not complete" if g is None else
                        f"(a) overall above L2 init, resets and later resets: {'yes' if g[0] else 'no'};  (b) not "
                        f"significantly below any in either setting: {'yes' if g[1] else 'no'}  -> "
                        f"{'PASSED' if g[0] and g[1] else 'not passed'}"))
    c = gate(CONFIRM, "confirm")
    if c is not None:
        print("\nCONFIRMATION (fresh seeds 5-9)")
        for k, d, ds, dz in c[2]:
            print(f"  ours vs {k:7s} overall {fmt(d)}  |  single {fmt(ds)}  |  switching {fmt(dz)}")
        H = {lab: R.load_single(lambda g, lab=lab: d_single("heldout", lab, g), meth[lab], CONFIRM, HELDOUT)
             for lab in ["dqn"] + list(METHODS)}
        if all(v is not None for v in H.values()):
            ref = {g: (st.mean(H["dqn"][g].values()), max(st.mean(v[g].values()) for v in H.values())) for g in HELDOUT}
            for k in ("l2init", "reset", "later"):
                d = [R.norm(H["ours"][g][s], g, ref) - R.norm(H[k][g][s], g, ref) for g in HELDOUT for s in CONFIRM]
                print(f"  held-out single games (Freeway, Seaquest), ours vs {k:7s} {fmt(d)}")
        print(f"  -> {'CONFIRMED' if c[0] and c[1] else 'not confirmed'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        run_all(a, extra)
    report()


if __name__ == "__main__":
    main()
