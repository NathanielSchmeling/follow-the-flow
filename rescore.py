"""
Re-scores every finished RL study on a per-game normalized scale, without new runs.

Why: every tuning score, gate and pooled comparison so far averaged RELATIVE differences to a reference method. Plain DQN
scores about 0.5 on Asterix, so a method reaching 3 counts as +500% and swamps a -40% collapse on Breakout: the averages
reward forgetting often.

Scale (fixed before looking at any re-scored number): for each game and setting,
  0 = plain DQN's mean score, 1 = the best mean score of any method on that game in that setting across all five RL
  studies (evaluation seeds 0-4; switching: second-cycle scores). A method's score on a game is (x - DQN) / (best - DQN);
  every game weighs the same. Comparisons are paired over game-seed pairs in these units (95% t intervals).
Tuning grids are re-scored the same way (0 = plain DQN on the tuning seeds, 1 = the same best score), and the setting each
study would have selected is shown next to the one it did select.

  python rescore.py              (in the myco folder, with the results of all five studies)
"""
import math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_fix_study as F
import rl_reset_combo_study as X
import rl_trigger_study as T
import rl_twin_study as W

GAMES, SEEDS, TUNE = RC.GAMES, RC.EVAL_SEEDS, RC.TUNE_SEEDS
SW_GAMES = ["breakout", "space_invaders", "asterix", "freeway", "seaquest"]


# ----------------------------------------------------------------------------------------------------- loading
def single_arms():
    """label -> (dir function of game, method name in the result files)"""
    A = {m: ((lambda g, m=m: RC.eval_dir(m, g)), m) for m in RC.METHODS}
    A["fix: anchored (full2)"] = ((lambda g: F.edir("full2", g)), "full2")
    for n in F.ABLATIONS:
        A[f"fix: full2 {n}"] = ((lambda g, n=n: F.edir(f"full2_{n}", g)), "full2")
    A["combo: + full resets"] = ((lambda g: X.hdir("eval", "combo", g)), "full2")
    for lab in ("main", "tderr", "fixed_anchor", "no_ours", "schedule"):
        A[f"trigger: {lab}"] = ((lambda g, lab=lab: T.e_single(lab, g)), "full2")
    for lab, m in (("main", "full2"), ("altnet", "dqn"), ("schedule", "full2"), ("no_ours", "full2"), ("td", "full2")):
        A[f"twin: {lab}"] = ((lambda g, lab=lab: W.e_single(lab, g)), m)
    return A


def switch_arms():
    """label -> (directory, method name)"""
    A = {m: (RC.sw_dir(m), m) for m in ("dqn", "full", "l2init", "reset")}
    A["fix: anchored (full2)"] = (X.swdir("switching", "full2"), "full2")
    A["combo: + full resets"] = (X.swdir("switching", "combo"), "full2")
    for lab in ("main", "tderr", "fixed_anchor", "no_ours", "schedule"):
        A[f"trigger: {lab}"] = (T.e_switch(lab), "full2")
    for lab, m in (("main", "full2"), ("altnet", "dqn"), ("schedule", "full2"), ("no_ours", "full2"), ("td", "full2"),
                   ("reset_conv", "reset"), ("reset_mlp", "reset")):
        A[f"twin: {lab}"] = (W.e_switch(lab), m)
    return A


def load_single(dir_fn, m, seeds=SEEDS, games=GAMES):
    out = {g: RC.scores(dir_fn(g), m, seeds) for g in games}
    return out if all(len(out[g]) == len(seeds) for g in games) else None


def load_switch(d, m, seeds=SEEDS):
    V = X.sw_load(d, m, seeds)
    return None if V is None else {g: {s: V[s][g][-1] for s in seeds} for g in SW_GAMES}


# --------------------------------------------------------------------------------------------------- scale
def refs(data, games):
    """per game: (plain DQN mean, best mean of any method)"""
    R = {}
    for g in games:
        means = [st.mean(v[g].values()) for v in data.values()]
        R[g] = (st.mean(data["dqn"][g].values()), max(means))
    return R


def norm(x, g, R, base=None):
    lo, hi = R[g]
    lo = lo if base is None else base
    return (x - lo) / (hi - lo) if hi != lo else 0.0


def profile(v, R, games, seeds=SEEDS):
    """per game mean normalized score, and the overall mean"""
    per = {g: st.mean(norm(v[g][s], g, R) for s in seeds) for g in games}
    return per, st.mean(per.values())


def interval(d):
    t = {4: 2.78, 9: 2.26, 14: 2.14, 19: 2.09, 24: 2.06}.get(len(d) - 1, 2.0)
    h = t * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def diff(a, b, R, games, seeds=SEEDS):
    """a minus b in normalized units, paired over game-seed pairs"""
    d = [norm(a[g][s], g, R) - norm(b[g][s], g, R) for g in games for s in seeds]
    lo, hi = interval(d)
    return st.mean(d), lo, hi, sum(x > 0 for x in d), len(d)


def fmt(r):
    m, lo, hi, k, n = r
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}], better on {k}/{n}" + ("  excludes 0" if lo > 0 or hi < 0 else "")


# ---------------------------------------------------------------------------------------------------- tuning
def tune_single(dir_fn, m, R):
    base = load_single(lambda g: RC.tune_dir("dqn", {}, g), "dqn", TUNE)
    v = load_single(dir_fn, m, TUNE)
    if base is None or v is None:
        return None
    return st.mean(norm(v[g][s], g, R, st.mean(base[g].values())) for g in GAMES for s in TUNE)


def tune_switch(d, m, R, games):
    base = load_switch(T.t_switch("dqn", {}), "dqn", TUNE)
    v = load_switch(d, m, TUNE)
    if base is None or v is None:
        return None
    return st.mean(norm(v[g][s], g, R, st.mean(base[g].values())) for g in games for s in TUNE)


def show_grid(title, rows, old):
    rows = [(lab, x) for lab, x in rows if x is not None]
    if not rows:
        return
    best = max(rows, key=lambda r: r[1])[0]
    print(f"  {title}: " + "   ".join(f"{lab} {x:+.3f}" for lab, x in rows))
    print(f"      selected then: {old};  on the normalized scale: {best}" + ("  (same)" if best == old else "  (DIFFERENT)"))


def main():
    S = {k: load_single(*v) for k, v in single_arms().items()}
    S = {k: v for k, v in S.items() if v is not None}
    Z = {k: load_switch(*v) for k, v in switch_arms().items()}
    Z = {k: v for k, v in Z.items() if v is not None}
    if "dqn" not in S or "dqn" not in Z:
        print("rl_compare.py results (single games and switching) are needed")
        return
    RS, RZ = refs(S, GAMES), refs(Z, SW_GAMES)
    NF = [g for g in SW_GAMES if g != "freeway"]
    print("SCALE: 0 = plain DQN mean, 1 = best mean of any method (seeds 0-4)")
    print("  single games:  " + "  ".join(f"{g} {RS[g][0]:.2f}..{RS[g][1]:.2f}" for g in GAMES))
    print("  switching:     " + "  ".join(f"{g} {RZ[g][0]:.2f}..{RZ[g][1]:.2f}" for g in SW_GAMES))

    print("\nSINGLE GAMES (seeds 0-4): normalized score per game and mean, best first")
    print("  " + "method".ljust(26) + "".join(g[:12].rjust(13) for g in GAMES) + "        mean")
    for k, v in sorted(S.items(), key=lambda kv: -profile(kv[1], RS, GAMES)[1]):
        per, m = profile(v, RS, GAMES)
        print("  " + k.ljust(26) + "".join(f"{per[g]:13.3f}" for g in GAMES) + f"   {m:9.3f}")

    print("\nSWITCHING (seeds 0-4, second cycle): normalized score per game; mean over all games | without Freeway")
    print("  " + "method".ljust(26) + "".join(g[:10].rjust(11) for g in SW_GAMES) + "     all  no-Frwy")
    for k, v in sorted(Z.items(), key=lambda kv: -profile(kv[1], RZ, SW_GAMES)[1]):
        per, m = profile(v, RZ, SW_GAMES)
        print("  " + k.ljust(26) + "".join(f"{per[g]:11.3f}" for g in SW_GAMES)
              + f"  {m:6.3f}  {profile(v, RZ, NF)[1]:6.3f}")

    print("\nKEY COMPARISONS, normalized units (difference of mean normalized score; paired over game-seed pairs)")
    print("  single games, against L2 toward init and periodic resets:")
    for k in S:
        if k in ("l2init", "reset", "dqn"):
            continue
        print(f"    {k:26s} vs L2 init {fmt(diff(S[k], S['l2init'], RS, GAMES))}   vs resets {fmt(diff(S[k], S['reset'], RS, GAMES))}")
    print("  switching, without Freeway | all games, against periodic resets and L2 toward init:")
    for k in Z:
        if k in ("l2init", "reset", "dqn"):
            continue
        print(f"    {k:26s} vs resets {fmt(diff(Z[k], Z['reset'], RZ, NF))}   vs L2 init {fmt(diff(Z[k], Z['l2init'], RZ, NF))}"
              f"   | all games vs resets {fmt(diff(Z[k], Z['reset'], RZ, SW_GAMES))}")

    print("\nGATES, re-read on the normalized scale (as fixed before each study, with normalized differences)")
    def single_vs(a, b):
        return diff(S[a], S[b], RS, GAMES) if a in S and b in S else None
    def switch_vs(a, b):
        return diff(Z[a], Z[b], RZ, NF) if a in Z and b in Z else None
    rows = [("comparison: full method beats L2 init (single)", single_vs("full", "l2init"), "above"),
            ("fix: anchored beats L2 init (single)", single_vs("fix: anchored (full2)", "l2init"), "above"),
            ("combo (a): beats resets (switching)", switch_vs("combo: + full resets", "reset"), "above"),
            ("combo (b): not worse than L2 init (single)", single_vs("combo: + full resets", "l2init"), "not below"),
            ("trigger (a): beats resets (switching)", switch_vs("trigger: main", "reset"), "above"),
            ("trigger (a): beats L2 init (switching)", switch_vs("trigger: main", "l2init"), "above"),
            ("trigger (b): not worse than L2 init (single)", single_vs("trigger: main", "l2init"), "not below"),
            ("twin (a): beats resets (switching)", switch_vs("twin: main", "reset"), "above"),
            ("twin (a): beats L2 init (switching)", switch_vs("twin: main", "l2init"), "above"),
            ("twin (b): not worse than L2 init (single)", single_vs("twin: main", "l2init"), "not below")]
    for lab, r, need in rows:
        if r is None:
            continue
        ok = r[1] > 0 if need == "above" else r[2] >= 0
        print(f"  {lab:46s} {fmt(r)}  -> {'met' if ok else 'not met'}")

    print("\nTUNING, re-scored (single games: mean normalized score on the tuning seeds; combined = mean with switching"
          " without Freeway)")
    for m, cfgs in RC.METHODS.items():
        rows = [(RC.tag(c), tune_single(lambda g, c=c, m=m: RC.tune_dir(m, c, g), m, RS)) for c in cfgs]
        b = RC.best(m)
        show_grid(f"comparison {m}", rows, RC.tag(b[1]) if b else "-")
    rows = [(RC.tag(c), tune_single(lambda g, c=c: F.tdir("full2", c, g) if not (c in RC.METHODS.get("full2", []))
                                     else RC.tune_dir("full2", c, g), "full2", RS)) for c in F.full2_cfgs()]
    b = F.f2_best()
    show_grid("fix: anchored", rows, RC.tag(b[1]) if b else "-")
    rows = [(f"every {n}", tune_single(lambda g, n=n: X.tdir(n, g), "full2", RS)) for n in X.INTERVALS]
    show_grid("combo: + full resets", rows, f"every {X.best_n()}")

    def combined(d_single, d_switch, m):
        a, b = tune_single(d_single, m, RS), tune_switch(d_switch, m, RZ, NF)
        return None if a is None or b is None else (a + b) / 2
    short = lambda c: RC.tag({k: v for k, v in c.items() if k in ("layer_reset", "anchor_l2", "probe_margin",
                                                                   "twin_refresh", "twin_margin", "reset_every", "l2init")})
    rows = [(short(c), combined(lambda g, c=c: T.t_single("full2", c, g), T.t_switch("full2", c), "full2"))
            for c in T.main_cfgs()]
    b = T.sel_main()
    show_grid("trigger", rows, short(b[1]) if b else "-")
    for m, grid, sel in (("reset", T.RESET_GRID, T.sel_reset()), ("l2init", T.L2_GRID, T.sel_l2())):
        rows = [(short(c), combined(lambda g, c=c, m=m: T.t_single(m, c, g), T.t_switch(m, c), m)) for c in grid]
        show_grid(f"competitor {m} (combined)", rows, short(sel[1]) if sel else "-")
    for m, cfgs, sel in (("full2", W.main_cfgs(), W.sel_main()), ("dqn", W.alt_cfgs(), W.sel_alt())):
        rows = [(short(c), combined(lambda g, c=c, m=m: W.t_single(m, c, g), W.t_switch(m, c), m)) for c in cfgs]
        show_grid("twin" if m == "full2" else "twin: AltNet", rows, short(sel[1]) if sel else "-")


if __name__ == "__main__":
    main()
