"""
Our method + triggered replacement of the later layers (follow-up to rl_compare.py, rl_fix_study.py and
rl_reset_combo_study.py).

What the earlier studies showed: every forgetting tool on a FIXED schedule was good in one setting and bad in the other
(the anchor: best on single games, weak when switching; periodic full resets: best when switching, destructive on single
games; our method + full resets: top tier when switching, erratic on single games). The two settings need opposite
amounts of forgetting, so the timing has to follow the network's state. Design ("full2" + --layer_reset, all in
minatar_dqn.py):
  our method (rewiring + unit resets) always on        keeps capacity usable
  anchor (pull toward starting values) always on       soft forgetting
  replacement of the last n layers when triggered      hard forgetting of the value estimates; the convolutional
                                                       features are kept; the fresh layers first train in the background,
                                                       so performance does not collapse at the swap
  trigger (probe): every 10k updates a fresh copy of the last n layers trains for 2k updates on replay data; it replaces
  the current layers if its TD loss on the newest 1000 transitions (held out) is lower by the margin, i.e. if a blank slate
  learns the present better than what was learned. The anchors of swapped layers move to the fresh copy's start values.

Protocol (fixed before any run):
  Settings: SINGLE = rl_compare.py's single-game setting (breakout, space_invaders, asterix; 200k steps; 8 updates per
  step); SWITCHING = rl_compare.py's switching setting (5 games x 2 cycles, 100k steps per visit, 4 updates per step).
  Fixed in advance: our method's settings (rl_fix_study.py's selection), probe every 10k updates, 2k background updates,
  1000 held-out newest transitions.
  TUNING on seeds 100-101 in BOTH settings, jointly over the settings that interact:
    layers replaced {1: output, 2: + second hidden, 3: + first hidden} x anchor strength {1e-5, 1e-4}
    x probe margin {0, 0.1, 0.3}  (18 settings)
  Tuning score = mean of (single-game score, switching score); single-game score as in rl_compare.py; switching score =
  mean relative difference to plain DQN of second-cycle scores over games other than Freeway and seeds.
  FAIRNESS: the main competitors are re-tuned on the same combined score: periodic resets {1e5, 2e5, 4e5} updates and L2
  toward init {1e-5, 1e-4, 1e-3, 1e-2} (their single-game tuning runs are reused; switching tuning runs added).
  EVALUATION on seeds 0-4 in both settings: the selected setting, the competitors at their (possibly new) selections, and
  ablations at the selected setting (not re-tuned):
    schedule        same swaps at fixed times: every U / (m + 1) updates, m = the selected method's mean number of swaps
                    per network in that setting (control for timing)
    tderr           TD-error spike trigger (fires when the window TD loss doubles against its running mean), same swap
    fixed_anchor    anchors stay at the original start values after a swap
    no_ours         dense network (width 256), no rewiring, no unit resets: anchor + triggered replacement only
  GATE (both parts): (a) SWITCHING, second cycle without Freeway: beats periodic resets AND L2 toward init, each 95%
  interval above zero; (b) SINGLE: not significantly worse than L2 toward init (interval not entirely below zero).
  If the gate passes, CONFIRMATION on fresh seeds 5-9: single games and switching for plain DQN, L2 toward init, periodic
  resets and the method; plus single-game runs on Freeway and Seaquest (seen in tuning only inside the switching cycle).
  Same two-part reading; the held-out games are reported.
  Development after seeing the earlier RL results; reported as such, whichever way it goes.

  python rl_trigger_study.py --lanes 4
  python rl_trigger_study.py --report
"""
import argparse, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_fix_study as F
import rl_reset_combo_study as X
from minatar_pilot import rel

ROOT = "rl_trig"
GAMES, TUNE_SEEDS, EVAL_SEEDS, CONFIRM_SEEDS = RC.GAMES, RC.TUNE_SEEDS, RC.EVAL_SEEDS, [5, 6, 7, 8, 9]
HELDOUT = ["freeway", "seaquest"]
LAYERS, ANCHORS, MARGINS = [1, 2, 3], [1e-5, 1e-4], [0.0, 0.1, 0.3]
RESET_GRID = [{"reset_every": n} for n in (100_000, 200_000, 400_000)]
L2_GRID = [{"l2init": v} for v in (1e-5, 1e-4, 1e-3, 1e-2)]
U_SINGLE = (RC.STEPS - 5000) * RC.RR                     # updates per network (training starts after 5000 steps)
U_SWITCH = (5 * 2 * 100_000 - 5000) * 4
ABLATIONS = {"tderr": {"trigger": "tderr"}, "fixed_anchor": {"anchor_relocate": 0},
             "no_ours": {"density": 1.0, "unit_reset_rate": 0, "conv_reset": 0, "adaptive": 0}}


def main_cfgs():
    base = X.base_cfg()
    return [dict(base, layer_reset=n, anchor_l2=l, probe_margin=m) for n in LAYERS for l in ANCHORS for m in MARGINS]


def name(m, c):
    return f"{m}__{RC.tag(c)}"


# ----------------------------------------------------------------------------------------------- directories
def t_single(m, c, g):
    if m == "dqn":
        return RC.tune_dir("dqn", {}, g)
    if m in RC.METHODS and c in RC.METHODS[m]:
        return RC.tune_dir(m, c, g)
    if m == "l2init":
        return F.tdir("l2init", c, g)
    return os.path.join(ROOT, "tune", "single", f"{name(m, c)}_{g}")


def t_switch(m, c):
    return os.path.join(ROOT, "tune", "switching", name(m, c))


def e_single(label, g, seeds_tag="eval"):
    return os.path.join(ROOT, seeds_tag, "single", f"{label}_{g}")


def e_switch(label, seeds_tag="eval"):
    return os.path.join(ROOT, seeds_tag, "switching", label)


# ------------------------------------------------------------------------------------------------- scoring
def single_score(m, c):
    tot = []
    for g in GAMES:
        base = RC.scores(RC.tune_dir("dqn", {}, g), "dqn", TUNE_SEEDS)
        mine = RC.scores(t_single(m, c, g), m, TUNE_SEEDS)
        if len(base) < len(TUNE_SEEDS) or len(mine) < len(TUNE_SEEDS):
            return None
        tot += [rel(base[s], mine[s]) for s in TUNE_SEEDS]
    return st.mean(tot)


def switch_score(m, c):
    base = X.sw_load(t_switch("dqn", {}), "dqn", TUNE_SEEDS)
    mine = X.sw_load(t_switch(m, c), m, TUNE_SEEDS)
    if base is None or mine is None:
        return None
    return st.mean(X.sw_diffs(base, mine, TUNE_SEEDS, freeway=False))


def combined(m, c):
    a, b = single_score(m, c), switch_score(m, c)
    return None if a is None or b is None else (a + b) / 2


def select(m, cfgs):
    rows = [(combined(m, c), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else max(rows, key=lambda r: r[0])


def sel_main():
    return select("full2", main_cfgs())


def sel_reset():
    return select("reset", RESET_GRID)


def sel_l2():
    return select("l2init", L2_GRID)


# --------------------------------------------------------------------------------------------------- jobs
def cfg_args(c):
    return [x for k, v in c.items() for x in (f"--{k}", v if isinstance(v, str) else (str(v) if isinstance(v, int) else f"{v:g}"))]


def h_job(label, m, c, seeds, dirs_fn, out, games=GAMES):
    return (label, [dirs_fn(g) for g in games], m, seeds,
            ["--method", m, "--replay_ratio", str(RC.RR), "--stack_games", "--games", *games, "--cycles", "1",
             "--visit_steps", str(RC.STEPS), "--seeds", *map(str, seeds), "--out_dir", out] + cfg_args(c))


def s_job(label, m, c, seeds, d):
    return (label, [d], m, seeds, ["--method", m] + X.SW_ARGS + ["--seeds", *map(str, seeds), "--out_dir", d] + cfg_args(c))


def competitor_dirs(m, c):
    """evaluation directories (seeds 0-4) of a competitor: rl_compare.py's runs if its selection did not change"""
    if c == RC.best(m)[1]:
        return (lambda g: RC.eval_dir(m, g)), RC.sw_dir(m)
    lab = name(m, c)
    return (lambda g: e_single(lab, g)), e_switch(lab)


def swaps_per_net(d, m, seeds):
    """mean number of layer swaps per network in finished runs (layer_swaps counts all networks of a process)"""
    vals = []
    for s in seeds:
        p = os.path.join(d, f"{m}_seed{s}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            vals.append(r["layer_swaps"] / len(r["stacked_with"]))
    return st.mean(vals) if vals else None


def schedule_cfgs(mcfg):
    m1 = swaps_per_net(e_single("main", GAMES[0]), "full2", EVAL_SEEDS)
    m2 = swaps_per_net(e_switch("main"), "full2", EVAL_SEEDS)
    if m1 is None or m2 is None:
        return None
    mk = lambda U, m: dict(mcfg, trigger="schedule", layer_reset_every=int(U / (m + 1)))
    return mk(U_SINGLE, m1), mk(U_SWITCH, m2), m1, m2


def run_all(a, extra):
    if X.base_cfg() is None:
        print("rl_fix_study.py results are needed")
        return
    lanes = min(a.lanes, RC.EVAL_LANES_MAX)
    jobs = [h_job(f"trig tune single {name('full2', c)}", "full2", c, TUNE_SEEDS,
                  lambda g, c=c: t_single("full2", c, g), os.path.join(ROOT, "tune", "single", f"{name('full2', c)}_{{game}}"))
            for c in main_cfgs()]
    jobs += [s_job(f"trig tune switching {name(m, c)}", m, c, TUNE_SEEDS, t_switch(m, c))
             for m, cfgs in (("full2", main_cfgs()), ("dqn", [{}]), ("reset", RESET_GRID), ("l2init", L2_GRID))
             for c in cfgs]
    RC.run_all(jobs, a.lanes, extra, "TUNING (seeds 100-101, single games + switching)")
    M, R, L = sel_main(), sel_reset(), sel_l2()
    if not (M and R and L):
        print("tuning incomplete (a run failed?)")
        return
    mc = M[1]
    jobs = [h_job("trig eval single main", "full2", mc, EVAL_SEEDS, lambda g: e_single("main", g),
                  os.path.join(ROOT, "eval", "single", "main_{game}")),
            s_job("trig eval switching main", "full2", mc, EVAL_SEEDS, e_switch("main"))]
    for m, sel in (("reset", R), ("l2init", L)):
        if sel[1] != RC.best(m)[1]:
            lab = name(m, sel[1])
            jobs += [h_job(f"trig eval single {lab}", m, sel[1], EVAL_SEEDS, lambda g, lab=lab: e_single(lab, g),
                           os.path.join(ROOT, "eval", "single", f"{lab}_{{game}}")),
                     s_job(f"trig eval switching {lab}", m, sel[1], EVAL_SEEDS, e_switch(lab))]
    for ab, x in ABLATIONS.items():
        c = dict(mc, **x)
        jobs += [h_job(f"trig eval single {ab}", "full2", c, EVAL_SEEDS, lambda g, ab=ab: e_single(ab, g),
                       os.path.join(ROOT, "eval", "single", f"{ab}_{{game}}")),
                 s_job(f"trig eval switching {ab}", "full2", c, EVAL_SEEDS, e_switch(ab))]
    RC.run_all(jobs, lanes, extra, "EVALUATION (seeds 0-4): selected setting, competitors, ablations")
    sc = schedule_cfgs(mc)
    if sc:
        c1, c2, m1, m2 = sc
        print(f"schedule control: {m1:.2f} swaps per network on single games -> every {c1['layer_reset_every']} updates; "
              f"{m2:.2f} when switching -> every {c2['layer_reset_every']}")
        RC.run_all([h_job("trig eval single schedule", "full2", c1, EVAL_SEEDS, lambda g: e_single("schedule", g),
                          os.path.join(ROOT, "eval", "single", "schedule_{game}")),
                    s_job("trig eval switching schedule", "full2", c2, EVAL_SEEDS, e_switch("schedule"))],
                   lanes, extra, "EVALUATION (seeds 0-4): schedule control")
    g = gate()
    if not g or not all(g):
        print("\nGate not passed: no confirmation runs")
        return
    print("\nGATE PASSED: confirmation on fresh seeds 5-9 (+ held-out single games)")
    arms = (("dqn", {}), ("l2init", L[1]), ("reset", R[1]), ("full2", mc))
    jobs = [h_job(f"trig confirm single {m}", m, c, CONFIRM_SEEDS, lambda g, m=m: e_single(m, g, "confirm"),
                  os.path.join(ROOT, "confirm", "single", f"{m}_{{game}}")) for m, c in arms]
    jobs += [s_job(f"trig confirm switching {m}", m, c, CONFIRM_SEEDS, e_switch(m, "confirm")) for m, c in arms]
    jobs += [h_job(f"trig confirm heldout {m}", m, c, CONFIRM_SEEDS, lambda g, m=m: e_single(m, g, "confirm_heldout"),
                   os.path.join(ROOT, "confirm_heldout", "single", f"{m}_{{game}}"), games=HELDOUT) for m, c in arms]
    RC.run_all(jobs, lanes, extra, "CONFIRMATION (fresh seeds 5-9)")


# --------------------------------------------------------------------------------------------------- report
def arms_eval():
    """label -> (single dir fn, method, switching dir)"""
    M, R, L = sel_main(), sel_reset(), sel_l2()
    out = {"dqn": ((lambda g: RC.eval_dir("dqn", g)), "dqn", RC.sw_dir("dqn"))}
    for m, sel in (("reset", R), ("l2init", L)):
        h, s = competitor_dirs(m, sel[1])
        out[m] = (h, m, s)
    out["full"] = ((lambda g: RC.eval_dir("full", g)), "full", RC.sw_dir("full"))
    out["full2"] = ((lambda g: F.edir("full2", g)), "full2", X.swdir("switching", "full2"))
    out["main"] = ((lambda g: e_single("main", g)), "full2", e_switch("main"))
    for ab in list(ABLATIONS) + ["schedule"]:
        out[ab] = ((lambda g, ab=ab: e_single(ab, g)), "full2", e_switch(ab))
    return out


def gate():
    if not (sel_main() and sel_reset() and sel_l2()):
        return None
    A = arms_eval()
    H = {k: X.ev(A[k][0], A[k][1], EVAL_SEEDS) for k in ("main", "l2init")}
    S = {k: X.sw_load(A[k][2], A[k][1], EVAL_SEEDS) for k in ("main", "reset", "l2init")}
    if not all(X.complete(v, EVAL_SEEDS) for v in H.values()) or any(v is None for v in S.values()):
        return None
    a = all(X.interval(X.sw_diffs(S[k], S["main"], EVAL_SEEDS, False))[0] > 0 for k in ("reset", "l2init"))
    b = X.interval(X.h_pooled(H["l2init"], H["main"], EVAL_SEEDS))[1] >= 0
    return a, b


def report():
    print("TUNING (seeds 100-101): single-game score / switching score (without Freeway) / combined, vs plain DQN")
    pct = lambda x: f"{100 * x:+.0f}%" if x is not None else "-"
    for m, cfgs in (("full2", main_cfgs()), ("reset", RESET_GRID), ("l2init", L2_GRID)):
        for c in cfgs:
            lab = RC.tag({k: v for k, v in c.items() if k in ("layer_reset", "anchor_l2", "probe_margin", "reset_every",
                                                                "l2init")})
            print(f"  {m:6s} {lab:44s} {pct(single_score(m, c)):>6s} {pct(switch_score(m, c)):>6s} {pct(combined(m, c)):>6s}")
    M, R, L = sel_main(), sel_reset(), sel_l2()
    if not (M and R and L):
        return
    print(f"  selected: method layers {M[1]['layer_reset']}, anchor {M[1]['anchor_l2']:g}, margin {M[1]['probe_margin']:g};"
          f"  periodic resets {RC.tag(R[1])};  L2 toward init {RC.tag(L[1])}")
    A = arms_eval()
    H = {k: X.ev(v[0], v[1], EVAL_SEEDS) for k, v in A.items()}
    H = {k: v for k, v in H.items() if X.complete(v, EVAL_SEEDS)}
    S = {k: X.sw_load(v[2], v[1], EVAL_SEEDS) for k, v in A.items()}
    S = {k: v for k, v in S.items() if v is not None}
    if "main" in H:
        print("\nSINGLE GAMES (seeds 0-4): mean score in the last 25% of the run; main vs each (pooled, 95% interval)")
        for k, v in H.items():
            line = "  " + k.ljust(13) + "".join(f"{st.mean(v[g].values()):9.2f} ±{st.stdev(v[g].values()):5.2f}" for g in GAMES)
            if k != "main":
                line += "   main vs this: " + X.fmt(X.h_pooled(v, H["main"], EVAL_SEEDS))
            print(line)
    if "main" in S:
        games = list(S["main"][EVAL_SEEDS[0]].keys())
        print("\nSWITCHING (seeds 0-4): second-cycle raw score (mean over seeds); main vs each (all games | without Freeway)")
        for k, V in S.items():
            line = "  " + k.ljust(13) + "".join(f"{X.nmean([V[s][g][-1] for s in V]):8.2f}" for g in games)
            if k != "main":
                line += f"   {X.fmt(X.sw_diffs(V, S['main'], EVAL_SEEDS))}  |  {X.fmt(X.sw_diffs(V, S['main'], EVAL_SEEDS, False))}"
            print(line)
        for k, lab in (("main", "single"), ("main", "switching")):
            d = e_single("main", GAMES[0]) if lab == "single" else e_switch("main")
            m = swaps_per_net(d, "full2", EVAL_SEEDS)
            if m is not None:
                print(f"  swaps per network ({lab}): {m:.2f}")
    g = gate()
    print("\nGATE: " + ("not complete" if g is None else
                        f"(a) switching beats periodic resets and L2 toward init (without Freeway): {'yes' if g[0] else 'no'};"
                        f"  (b) single games not significantly worse than L2 toward init: {'yes' if g[1] else 'no'}"
                        f"  -> {'PASSED' if all(g) else 'not passed'}"))
    C = {m: (X.ev(lambda g, m=m: e_single(m, g, "confirm"), m, CONFIRM_SEEDS),
             X.sw_load(e_switch(m, "confirm"), m, CONFIRM_SEEDS),
             {g: RC.scores(e_single(m, g, "confirm_heldout"), m, CONFIRM_SEEDS) for g in HELDOUT})
         for m in ("dqn", "l2init", "reset", "full2")}
    if all(X.complete(v[0], CONFIRM_SEEDS) and v[1] is not None and all(len(v[2][g]) == 5 for g in HELDOUT)
           for v in C.values()):
        print("\nCONFIRMATION (fresh seeds 5-9)")
        for k in ("dqn", "l2init", "reset"):
            print(f"  single games, method vs {k:7s} {X.fmt(X.h_pooled(C[k][0], C['full2'][0], CONFIRM_SEEDS))}")
        for k in ("dqn", "l2init", "reset"):
            print(f"  switching, method vs {k:7s} {X.fmt(X.sw_diffs(C[k][1], C['full2'][1], CONFIRM_SEEDS))}  |  without "
                  f"Freeway {X.fmt(X.sw_diffs(C[k][1], C['full2'][1], CONFIRM_SEEDS, False))}")
        for k in ("dqn", "l2init", "reset"):
            d = [rel(C[k][2][g][s], C["full2"][2][g][s]) for g in HELDOUT for s in CONFIRM_SEEDS]
            print(f"  held-out single games (Freeway, Seaquest), method vs {k:7s} {X.fmt(d)}")
        ok = all(X.interval(X.sw_diffs(C[k][1], C["full2"][1], CONFIRM_SEEDS, False))[0] > 0 for k in ("reset", "l2init")) \
            and X.interval(X.h_pooled(C["l2init"][0], C["full2"][0], CONFIRM_SEEDS))[1] >= 0
        print(f"  -> {'CONFIRMED' if ok else 'not confirmed'}")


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
