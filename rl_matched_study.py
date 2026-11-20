"""
RL at a matched weight budget (follow-up to rl_cheap_study.py).

The paper's claim is about learning ability at a FIXED WEIGHT BUDGET: in the supervised studies every dense baseline was
shrunk to the sparse network's number of weights. The RL studies did not do this: our sparse networks (width 256, 25% of
the hidden connections) were compared with full-width dense networks, which have about four times as many hidden-layer
weights. This study repeats the last RL comparison the way the supervised studies were designed. We chose this framing
after seeing the full-width results; the paper says so and reports both.

Matched size: dense networks of width 76 (84,214 weights in the fully connected part) against the sparse network's
83,974 (the convolutional layer is identical); rounding favors the dense networks.

Protocol (fixed before any run; everything else as in rl_cheap_study.py: normalized scale, tuning seeds 100-102 in both
settings, combined tuning score, one-step extension rule, gate on the overall score):
  OUR METHOD: rl_cheap_study.py's selection and its evaluation runs (seeds 0-4) are reused unchanged (anchored method with
  later-layer resets; tuned over 12 settings on the same seeds and scale).
  SIZE-MATCHED DENSE ARMS (width 76), each tuned over 12 settings, the same budget as ours:
    l2init   L2 toward init, 12 strengths 1e-6 .. 5e-3
    reset    periodic full resets, 12 intervals 5e4 .. 1.2e6 updates
    later    periodic resets of everything but the convolutional layer, the same 12 intervals
    cbp      continual backpropagation, 12 replacement rates 5e-6 .. 2e-2 per step
    combo    the best combination found at full width, without our method: anchor + later-layer resets (interval
             {2e5, 4e5, 8e5, 1.6e6} x anchor {1e-5, 1e-4, 1e-3})
    dqn      plain DQN at width 76 (no setting to tune; reported)
  EVALUATION on seeds 0-4 in both settings.
  GATE (both parts): (a) PRIMARY: our method's overall score beats every size-matched arm (l2init, reset, later, cbp,
  combo), each 95% interval (5 paired seeds) above zero; (b) not significantly below any of them in either setting.
  If the gate passes, CONFIRMATION on fresh seeds 5-9 for our method and every size-matched arm, single games and
  switching, plus single-game Freeway and Seaquest; same reading. Reported whichever way it goes, next to the
  full-width results.

  python rl_matched_study.py --lanes 8
  python rl_matched_study.py --report
"""
import argparse, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_cheap_study as CH
import rl_trigger_study as T
import rescore as R

ROOT = "rl_matched"
WIDTH = 76
TUNE, EVAL, CONFIRM, HELDOUT = CH.TUNE, CH.EVAL, CH.CONFIRM, CH.HELDOUT
GAMES, SW = R.GAMES, R.SW_GAMES
CBP_RATES = [5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
COMBO_INTERVALS, COMBO_ANCHORS = [200_000, 400_000, 800_000, 1_600_000], [1e-5, 1e-4, 1e-3]
ARMS = {"l2init": "l2init", "reset": "reset", "later": "reset", "cbp": "cbp", "combo": "full2"}   # arm -> method


def combo_base():
    return dict(CH.ours_base(), density=1.0, unit_reset_rate=0)


def grid(arm, extend=True):
    W = {"width": WIDTH}
    if arm == "l2init":
        cfgs = [dict(W, l2init=v) for v in CH.L2S]
    elif arm == "reset":
        cfgs = [dict(W, reset_every=n) for n in CH.C_INTERVALS]
    elif arm == "later":
        cfgs = [dict(W, reset_every=n, reset_part="mlp") for n in CH.C_INTERVALS]
    elif arm == "cbp":
        cfgs = [dict(W, unit_reset_rate=r) for r in CBP_RATES]
    else:
        cfgs = [dict(combo_base(), width=WIDTH, full_reset_every=n, anchor_l2=l)
                for n in COMBO_INTERVALS for l in COMBO_ANCHORS]
    b = select(arm, cfgs) if extend else None
    if b is None:
        return cfgs
    b = b[1]
    so = CH.step_out
    if arm == "l2init":
        extra = [dict(b, l2init=v) for v in so(CH.L2S, b["l2init"], 5e-7, 1e-2)]
    elif arm in ("reset", "later"):
        extra = [dict(b, reset_every=n) for n in so(CH.C_INTERVALS, b["reset_every"], 25_000, 1_600_000)]
    elif arm == "cbp":
        extra = [dict(b, unit_reset_rate=r) for r in so(CBP_RATES, b["unit_reset_rate"], 2e-6, 5e-2)]
    else:
        extra = [dict(b, full_reset_every=n) for n in so(COMBO_INTERVALS, b["full_reset_every"], 100_000, 3_200_000)]
        extra += [dict(b, anchor_l2=l) for l in so(COMBO_ANCHORS, b["anchor_l2"], 1e-6, 1e-2)]
    return cfgs + extra


def tag(arm, c):
    keys = ("full_reset_every", "anchor_l2", "unit_reset_rate", "reset_every", "l2init")
    return f"{arm}__{RC.tag({k: v for k, v in c.items() if k in keys}) or 'default'}"


def d_single(tagdir, label, g):
    return os.path.join(ROOT, tagdir, "single", f"{label}_{g}")


def d_switch(tagdir, label):
    return os.path.join(ROOT, tagdir, "switching", label)


def tune_score(arm, c):
    RS, RZ = CH.scale()
    base = CH.dqn_tune()                                   # plain DQN (full width) on the tuning seeds: the scale's 0
    h = R.load_single(lambda g: d_single("tune", tag(arm, c), g), ARMS[arm], TUNE)
    z = R.load_switch(d_switch("tune", tag(arm, c)), ARMS[arm], TUNE)
    if base is None or h is None or z is None:
        return None
    a = st.mean(CH.per_seed(h, RS, GAMES, TUNE, base[0]).values())
    b = st.mean(CH.per_seed(z, RZ, SW, TUNE, base[1]).values())
    return (a + b) / 2, a, b


def select(arm, cfgs=None):
    cfgs = cfgs if cfgs is not None else grid(arm)
    rows = [(tune_score(arm, c), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else max(rows, key=lambda r: r[0][0])


def jobs_for(label, m, c, seeds, tagdir, games=GAMES, switching=True):
    j = [T.h_job(f"matched {tagdir} single {label}", m, c, seeds, lambda g: d_single(tagdir, label, g),
                 os.path.join(ROOT, tagdir, "single", f"{label}_{{game}}"), games=games)]
    if switching:
        j.append(T.s_job(f"matched {tagdir} switching {label}", m, c, seeds, d_switch(tagdir, label)))
    return j


def run_all(a, extra):
    if CH.select("ours") is None:
        print("rl_cheap_study.py results are needed (our method's selection and evaluation runs)")
        return
    for _ in range(2):                                     # second pass: one-step extensions, if any
        jobs = []
        for arm in ARMS:
            for c in grid(arm):
                jobs += jobs_for(tag(arm, c), ARMS[arm], c, TUNE, "tune")
        RC.run_all(jobs, a.lanes, extra, "TUNING, size-matched dense arms (seeds 100-102, single games + switching)")
    sel = {arm: select(arm) for arm in ARMS}
    if any(v is None for v in sel.values()):
        print("tuning incomplete (a run failed?)")
        return
    lanes = min(a.lanes, RC.EVAL_LANES_MAX + 2)
    jobs = jobs_for("dqn", "dqn", {"width": WIDTH}, EVAL, "eval")
    for arm in ARMS:
        jobs += jobs_for(arm, ARMS[arm], sel[arm][1], EVAL, "eval")
    RC.run_all(jobs, lanes, extra, "EVALUATION (seeds 0-4): size-matched dense arms")
    g = gate(EVAL, "eval")
    if not g or not (g[0] and g[1]):
        print("\nGate not passed: no confirmation runs")
        return
    print("\nGATE PASSED: confirmation on fresh seeds 5-9 (+ held-out single games)")
    ours = CH.select("ours")[1]
    arms = [("ours", "full2", ours), ("dqn", "dqn", {"width": WIDTH})] + [(arm, ARMS[arm], sel[arm][1]) for arm in ARMS]
    jobs = []
    for lab, m, c in arms:
        jobs += jobs_for(lab, m, c, CONFIRM, "confirm")
        jobs += jobs_for(lab, m, c, CONFIRM, "heldout", games=HELDOUT, switching=False)
    RC.run_all(jobs, lanes, extra, "CONFIRMATION (fresh seeds 5-9)")


def load(label, m, seeds, tagdir):
    if label == "ours" and tagdir == "eval":                # reused from rl_cheap_study.py
        return (R.load_single(lambda g: CH.d_single("eval", "ours", g), "full2", seeds),
                R.load_switch(CH.d_switch("eval", "ours"), "full2", seeds))
    return (R.load_single(lambda g: d_single(tagdir, label, g), m, seeds),
            R.load_switch(d_switch(tagdir, label), m, seeds))


def diffs(A, B, seeds):
    RS, RZ = CH.scale()
    me, o = CH.overall(A, seeds), CH.overall(B, seeds)
    ds = [R.norm(A[0][g][s], g, RS) - R.norm(B[0][g][s], g, RS) for g in GAMES for s in seeds]
    dz = [R.norm(A[1][g][s], g, RZ) - R.norm(B[1][g][s], g, RZ) for g in SW for s in seeds]
    return [me[s] - o[s] for s in seeds], ds, dz


def gate(seeds, tagdir):
    O = load("ours", "full2", seeds, tagdir)
    A = {arm: load(arm, ARMS[arm], seeds, tagdir) for arm in ARMS}
    if O[0] is None or O[1] is None or any(v[0] is None or v[1] is None for v in A.values()):
        return None
    prim, sec, rows = True, True, []
    for arm, v in A.items():
        d, ds, dz = diffs(O, v, seeds)
        prim &= CH.interval(d)[0] > 0
        sec &= CH.interval(ds)[1] >= 0 and CH.interval(dz)[1] >= 0
        rows.append((arm, d, ds, dz))
    return prim, sec, rows


def report():
    RS, RZ = CH.scale()
    print(f"TUNING, size-matched dense arms (width {WIDTH}; seeds 100-102): combined / single / switching, normalized")
    for arm in ARMS:
        for c in grid(arm):
            r = tune_score(arm, c)
            print(f"  {tag(arm, c):58s} " + ("  ".join(f"{x:+.3f}" for x in r) if r else "-"))
        b = select(arm)
        print(f"    -> selected: {tag(arm, b[1]) if b else '-'}")
    o = CH.select("ours")
    print(f"  our method (rl_cheap_study.py, reused): {CH.tag('ours', o[1]) if o else '-'}  "
          + ("  ".join(f"{x:+.3f}" for x in o[0]) if o else ""))
    sel = {arm: select(arm) for arm in ARMS}
    if any(v is None for v in sel.values()):
        return
    labels = {"ours": "full2", "dqn": "dqn", **ARMS}
    E = {lab: load(lab, m, EVAL, "eval") for lab, m in labels.items()}
    E = {k: v for k, v in E.items() if v[0] is not None and v[1] is not None}
    F = {lab: CH.load_arm(lab, CH.METHODS.get(lab, "dqn"), EVAL, "eval") for lab in ("l2init", "reset", "later")}
    F["no_ours (combo)"] = CH.load_arm("no_ours", "full2", EVAL, "eval")
    F["dqn"] = CH.load_arm("dqn", "dqn", EVAL, "eval")
    if "ours" in E:
        print(f"\nEVALUATION (seeds 0-4), normalized: single games per game | switching per game | single, switching, overall")
        print(f"  size-matched (dense width {WIDTH}; ours: sparse width 256 at 25%):")
        for k, v in E.items():
            ps, pz = R.profile(v[0], RS, GAMES)[0], R.profile(v[1], RZ, SW)[0]
            ov = CH.overall(v, EVAL)
            print(f"    {k:8s} " + " ".join(f"{ps[g]:6.2f}" for g in GAMES) + "  | " + " ".join(f"{pz[g]:6.2f}" for g in SW)
                  + f"  | {st.mean(ps.values()):6.3f} {st.mean(pz.values()):6.3f} {st.mean(ov.values()):6.3f}")
        print("  full width (dense width 256, about 4x our hidden weights; rl_cheap_study.py):")
        for k, v in F.items():
            if v[0] is None or v[1] is None:
                continue
            ov = CH.overall(v, EVAL)
            print(f"    {k:16s} single {R.profile(v[0], RS, GAMES)[1]:6.3f}  switching {R.profile(v[1], RZ, SW)[1]:6.3f}"
                  f"  overall {st.mean(ov.values()):6.3f}")
        print("  ours vs each size-matched arm: overall (5 paired seeds) | single games | switching (game-seed pairs)")
        for k, v in E.items():
            if k == "ours":
                continue
            d, ds, dz = diffs(E["ours"], v, EVAL)
            print(f"    vs {k:8s} {CH.fmt(d)}  |  {CH.fmt(ds)}  |  {CH.fmt(dz)}")
    g = gate(EVAL, "eval")
    print("\nGATE: " + ("not complete" if g is None else
                        f"(a) overall above every size-matched arm: {'yes' if g[0] else 'no'};  (b) not significantly "
                        f"below any in either setting: {'yes' if g[1] else 'no'}  -> "
                        f"{'PASSED' if g[0] and g[1] else 'not passed'}"))
    c = gate(CONFIRM, "confirm")
    if c is not None:
        print("\nCONFIRMATION (fresh seeds 5-9)")
        for k, d, ds, dz in c[2]:
            print(f"  ours vs {k:8s} overall {CH.fmt(d)}  |  single {CH.fmt(ds)}  |  switching {CH.fmt(dz)}")
        H = {lab: R.load_single(lambda g, lab=lab: d_single("heldout", lab, g), m, CONFIRM, HELDOUT)
             for lab, m in labels.items()}
        if all(v is not None for v in H.values()):
            ref = {g: (st.mean(H["dqn"][g].values()), max(st.mean(v[g].values()) for v in H.values())) for g in HELDOUT}
            for k in ARMS:
                dd = [R.norm(H["ours"][g][s], g, ref) - R.norm(H[k][g][s], g, ref) for g in HELDOUT for s in CONFIRM]
                print(f"  held-out single games (Freeway, Seaquest), ours vs {k:8s} {CH.fmt(dd)}")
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
