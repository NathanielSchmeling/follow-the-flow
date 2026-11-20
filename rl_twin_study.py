"""
Our method in an evidence-gated twin (follow-up to rl_compare.py, rl_fix_study.py, rl_reset_combo_study.py and
rl_trigger_study.py).

Lessons from the triggered layer replacement: (1) its test compared TD losses against the current network's own targets,
which favors the current network; (2) a fresh copy trained for 2k updates is a weak challenger; (3) forgetting has to reach
the convolutional features when games switch (only methods that reset them did well there). Design (minatar_dqn.py --twin
gated, both agents running the anchored method "full2" at its tuned setting):
  two networks per slot learn from every replay batch; one acts (active), the other trains in the background (candidate).
  Every 10k updates both predict the newest finished episodes of the current game, scored against the ACTUAL discounted
  returns (neither network's targets). If the candidate is better by the margin, it auditions: it acts for 5 episodes (at
  most 5000 steps); if their mean return is at least the active network's recent mean in the same game, the swap is kept
  and the old network is re-initialized as the new candidate (whole network, convolutional layer included); otherwise the
  old network takes back over. A candidate that has not won within R updates is re-initialized.

Protocol (fixed before any run):
  Settings and scoring as in rl_trigger_study.py (single games and switching; combined tuning score = mean of the single-
  game score and the switching score without Freeway, against plain DQN).
  TUNING on seeds 100-101, both settings: R in {1e5, 2e5, 4e5} updates x margin in {0, 0.1} (6 settings).
  BASELINE AltNet (Maheshwari et al. 2025), twin plain-DQN networks with the candidate taking over every R updates, R in
  {1e5, 2e5, 4e5} tuned the same way. Periodic resets and L2 toward init at their selections from rl_trigger_study.py's
  combined-score re-tuning (their runs are reused).
  EVALUATION on seeds 0-4, both settings: the selected setting, AltNet, and ablations at the selected setting:
    schedule   the candidate takes over every R updates, no test (AltNet's protocol + our method): does the gate matter?
    no_ours    dense networks (width 256), no rewiring, no unit resets: is our method needed?
    td         TD loss against the active network's targets instead of actual returns: was lesson 1 real?
  Lesson-3 check, switching only: periodic resets of the convolutional layer only, and of everything but it.
  GATE (both parts): (a) switching, second cycle without Freeway: beats periodic resets AND L2 toward init, 95% intervals
  above zero; (b) single games: not significantly worse than L2 toward init.
  If the gate passes, CONFIRMATION on fresh seeds 5-9 for plain DQN, L2 toward init, periodic resets, AltNet and the method:
  single games, switching, and single-game Freeway and Seaquest. Same reading; AltNet and the held-out games reported.
  Development after seeing the earlier RL results; reported as such, whichever way it goes.

  python rl_twin_study.py --lanes 4
  python rl_twin_study.py --report
"""
import argparse, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_reset_combo_study as X
import rl_trigger_study as T
from minatar_pilot import rel

ROOT = "rl_twin"
GAMES, TUNE_SEEDS, EVAL_SEEDS, CONFIRM_SEEDS, HELDOUT = RC.GAMES, RC.TUNE_SEEDS, RC.EVAL_SEEDS, T.CONFIRM_SEEDS, T.HELDOUT
REFRESH, MARGINS = [100_000, 200_000, 400_000], [0.0, 0.1]


def main_cfgs():
    return [dict(X.base_cfg(), twin="gated", twin_refresh=r, twin_margin=m) for r in REFRESH for m in MARGINS]


def alt_cfgs():
    return [{"twin": "schedule", "twin_refresh": r} for r in REFRESH]


ARMS = {"main": "full2", "altnet": "dqn"}               # label -> method passed to minatar_dqn.py


def name(m, c):
    return f"{m}__{RC.tag({k: v for k, v in c.items() if k in ('twin_refresh', 'twin_margin')})}"


def t_single(m, c, g):
    return os.path.join(ROOT, "tune", "single", f"{name(m, c)}_{g}")


def t_switch(m, c):
    return os.path.join(ROOT, "tune", "switching", name(m, c))


def e_single(label, g, tag="eval"):
    return os.path.join(ROOT, tag, "single", f"{label}_{g}")


def e_switch(label, tag="eval"):
    return os.path.join(ROOT, tag, "switching", label)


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
    base = X.sw_load(T.t_switch("dqn", {}), "dqn", TUNE_SEEDS)
    mine = X.sw_load(t_switch(m, c), m, TUNE_SEEDS)
    return None if base is None or mine is None else st.mean(X.sw_diffs(base, mine, TUNE_SEEDS, freeway=False))


def combined(m, c):
    a, b = single_score(m, c), switch_score(m, c)
    return None if a is None or b is None else (a + b) / 2


def select(m, cfgs):
    rows = [(combined(m, c), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else max(rows, key=lambda r: r[0])


def sel_main():
    return select("full2", main_cfgs())


def sel_alt():
    return select("dqn", alt_cfgs())


def ablations(mc):
    return {"schedule": dict(mc, twin="schedule"),
            "no_ours": dict(mc, density=1.0, unit_reset_rate=0, conv_reset=0, adaptive=0),
            "td": dict(mc, twin_crit="td")}


def h_job(label, m, c, seeds, dirs_fn, out, games=GAMES):
    return (label, [dirs_fn(g) for g in games], m, seeds,
            ["--method", m, "--replay_ratio", str(RC.RR), "--stack_games", "--games", *games, "--cycles", "1",
             "--visit_steps", str(RC.STEPS), "--seeds", *map(str, seeds), "--out_dir", out] + T.cfg_args(c))


def s_job(label, m, c, seeds, d):
    return (label, [d], m, seeds, ["--method", m] + X.SW_ARGS + ["--seeds", *map(str, seeds), "--out_dir", d]
            + T.cfg_args(c))


def both(label, m, c, seeds, tag="eval"):
    return [h_job(f"twin {tag} single {label}", m, c, seeds, lambda g: e_single(label, g, tag),
                  os.path.join(ROOT, tag, "single", f"{label}_{{game}}")),
            s_job(f"twin {tag} switching {label}", m, c, seeds, e_switch(label, tag))]


def run_all(a, extra):
    if X.base_cfg() is None or T.sel_reset() is None or T.sel_l2() is None:
        print("results of rl_fix_study.py and rl_trigger_study.py are needed")
        return
    jobs = []
    for m, cfgs in (("full2", main_cfgs()), ("dqn", alt_cfgs())):
        for c in cfgs:
            jobs.append(h_job(f"twin tune single {name(m, c)}", m, c, TUNE_SEEDS, lambda g, m=m, c=c: t_single(m, c, g),
                              os.path.join(ROOT, "tune", "single", f"{name(m, c)}_{{game}}")))
            jobs.append(s_job(f"twin tune switching {name(m, c)}", m, c, TUNE_SEEDS, t_switch(m, c)))
    RC.run_all(jobs, a.lanes, extra, "TUNING (seeds 100-101, single games + switching)")
    M, AL = sel_main(), sel_alt()
    if not (M and AL):
        print("tuning incomplete (a run failed?)")
        return
    lanes = min(a.lanes, RC.EVAL_LANES_MAX)
    jobs = both("main", "full2", M[1], EVAL_SEEDS) + both("altnet", "dqn", AL[1], EVAL_SEEDS)
    for ab, c in ablations(M[1]).items():
        jobs += both(ab, "full2", c, EVAL_SEEDS)
    rs = T.sel_reset()[1]
    for part in ("conv", "mlp"):
        jobs.append(s_job(f"twin eval switching reset_{part}", "reset", dict(rs, reset_part=part), EVAL_SEEDS,
                          e_switch(f"reset_{part}")))
    RC.run_all(jobs, lanes, extra, "EVALUATION (seeds 0-4): selected setting, AltNet, ablations, lesson-3 check")
    g = gate()
    if not g or not all(g):
        print("\nGate not passed: no confirmation runs")
        return
    print("\nGATE PASSED: confirmation on fresh seeds 5-9 (+ held-out single games)")
    arms = (("dqn", "dqn", {}), ("l2init", "l2init", T.sel_l2()[1]), ("reset", "reset", rs),
            ("altnet", "dqn", AL[1]), ("main", "full2", M[1]))
    jobs = []
    for lab, m, c in arms:
        jobs += both(lab, m, c, CONFIRM_SEEDS, "confirm")
        jobs.append(h_job(f"twin confirm heldout {lab}", m, c, CONFIRM_SEEDS, lambda g, lab=lab: e_single(lab, g, "heldout"),
                          os.path.join(ROOT, "heldout", "single", f"{lab}_{{game}}"), games=HELDOUT))
    RC.run_all(jobs, lanes, extra, "CONFIRMATION (fresh seeds 5-9)")


def arms_eval():
    """label -> (single dir fn or None, method, switching dir)"""
    out = {"dqn": ((lambda g: RC.eval_dir("dqn", g)), "dqn", RC.sw_dir("dqn"))}
    for m, sel in (("reset", T.sel_reset()), ("l2init", T.sel_l2())):
        h, s = T.competitor_dirs(m, sel[1])
        out[m] = (h, m, s)
    out["full2"] = ((lambda g: T.F.edir("full2", g)), "full2", X.swdir("switching", "full2"))
    out["trigger"] = ((lambda g: T.e_single("main", g)), "full2", T.e_switch("main"))
    for lab, m in (("main", "full2"), ("altnet", "dqn"), ("schedule", "full2"), ("no_ours", "full2"), ("td", "full2")):
        out[lab] = ((lambda g, lab=lab: e_single(lab, g)), m, e_switch(lab))
    for part in ("conv", "mlp"):
        out[f"reset_{part}"] = (None, "reset", e_switch(f"reset_{part}"))
    return out


def gate():
    if not (sel_main() and sel_alt() and T.sel_reset() and T.sel_l2()):
        return None
    A = arms_eval()
    H = {k: X.ev(A[k][0], A[k][1], EVAL_SEEDS) for k in ("main", "l2init")}
    S = {k: X.sw_load(A[k][2], A[k][1], EVAL_SEEDS) for k in ("main", "reset", "l2init")}
    if not all(X.complete(v, EVAL_SEEDS) for v in H.values()) or any(v is None for v in S.values()):
        return None
    a = all(X.interval(X.sw_diffs(S[k], S["main"], EVAL_SEEDS, False))[0] > 0 for k in ("reset", "l2init"))
    b = X.interval(X.h_pooled(H["l2init"], H["main"], EVAL_SEEDS))[1] >= 0
    return a, b


def twin_stats(paths):
    """mean per network of swaps kept, auditions failed, refreshes"""
    rows = []
    for p in paths:
        if os.path.exists(p):
            r = json.load(open(p))
            k = len(r["stacked_with"])
            rows.append((r["twin_swaps"] / k, r["twin_auditions"][1] / k, r["twin_refreshes"] / k))
    return tuple(st.mean(x) for x in zip(*rows)) if rows else None


def report():
    pct = lambda x: f"{100 * x:+.0f}%" if x is not None else "-"
    print("TUNING (seeds 100-101): single-game score / switching score (without Freeway) / combined, vs plain DQN")
    for lab, m, cfgs in (("method", "full2", main_cfgs()), ("AltNet", "dqn", alt_cfgs())):
        for c in cfgs:
            print(f"  {lab:6s} {name(m, c).split('__')[1]:34s} {pct(single_score(m, c)):>6s} {pct(switch_score(m, c)):>6s} "
                  f"{pct(combined(m, c)):>6s}")
    M, AL = sel_main(), sel_alt()
    if not (M and AL):
        return
    print(f"  selected: method refresh {M[1]['twin_refresh']}, margin {M[1]['twin_margin']:g};  AltNet refresh "
          f"{AL[1]['twin_refresh']};  periodic resets {RC.tag(T.sel_reset()[1])};  L2 toward init {RC.tag(T.sel_l2()[1])}")
    A = arms_eval()
    H = {k: X.ev(v[0], v[1], EVAL_SEEDS) for k, v in A.items() if v[0] is not None}
    H = {k: v for k, v in H.items() if X.complete(v, EVAL_SEEDS)}
    S = {k: X.sw_load(v[2], v[1], EVAL_SEEDS) for k, v in A.items()}
    S = {k: v for k, v in S.items() if v is not None}
    if "main" in H:
        print("\nSINGLE GAMES (seeds 0-4): mean score in the last 25% of the run; main vs each (pooled, 95% interval)")
        for k, v in H.items():
            line = "  " + k.ljust(10) + "".join(f"{st.mean(v[g].values()):9.2f} ±{st.stdev(v[g].values()):5.2f}" for g in GAMES)
            if k != "main":
                line += "   main vs this: " + X.fmt(X.h_pooled(v, H["main"], EVAL_SEEDS))
            print(line)
    if "main" in S:
        games = list(S["main"][EVAL_SEEDS[0]].keys())
        print("\nSWITCHING (seeds 0-4): second-cycle raw score (mean over seeds); main vs each (all games | without Freeway)")
        for k, V in S.items():
            line = "  " + k.ljust(10) + "".join(f"{X.nmean([V[s][g][-1] for s in V]):8.2f}" for g in games)
            if k != "main":
                line += f"   {X.fmt(X.sw_diffs(V, S['main'], EVAL_SEEDS))}  |  {X.fmt(X.sw_diffs(V, S['main'], EVAL_SEEDS, False))}"
            print(line)
        if "reset" in S:
            print("  lesson-3 check (switching, without Freeway), full periodic resets vs partial:")
            for part in ("conv", "mlp"):
                if f"reset_{part}" in S:
                    print(f"    reset all vs reset {part} only: "
                          f"{X.fmt(X.sw_diffs(S[f'reset_{part}'], S['reset'], EVAL_SEEDS, False))}")
    print("\nTWIN ACTIVITY (per network: swaps kept / auditions failed / candidate refreshes)")
    for lab in ("main", "altnet", "schedule", "no_ours", "td"):
        for setting, paths in (("single", [os.path.join(e_single(lab, GAMES[0]), f"{ARMS.get(lab, 'full2')}_seed{s}.json")
                                           for s in EVAL_SEEDS]),
                               ("switching", [os.path.join(e_switch(lab), f"{ARMS.get(lab, 'full2')}_seed{s}.json")
                                              for s in EVAL_SEEDS])):
            r = twin_stats(paths)
            if r:
                print(f"  {lab:9s} {setting:9s} {r[0]:5.2f} / {r[1]:5.2f} / {r[2]:5.2f}")
    g = gate()
    print("\nGATE: " + ("not complete" if g is None else
                        f"(a) switching beats periodic resets and L2 toward init (without Freeway): {'yes' if g[0] else 'no'};"
                        f"  (b) single games not significantly worse than L2 toward init: {'yes' if g[1] else 'no'}"
                        f"  -> {'PASSED' if all(g) else 'not passed'}"))
    labs = {"dqn": "dqn", "l2init": "l2init", "reset": "reset", "altnet": "dqn", "main": "full2"}
    C = {lab: (X.ev(lambda g, lab=lab: e_single(lab, g, "confirm"), m, CONFIRM_SEEDS),
               X.sw_load(e_switch(lab, "confirm"), m, CONFIRM_SEEDS),
               {g: RC.scores(e_single(lab, g, "heldout"), m, CONFIRM_SEEDS) for g in HELDOUT})
         for lab, m in labs.items()}
    if all(X.complete(v[0], CONFIRM_SEEDS) and v[1] is not None and all(len(v[2][g]) == 5 for g in HELDOUT)
           for v in C.values()):
        print("\nCONFIRMATION (fresh seeds 5-9)")
        for k in ("dqn", "l2init", "reset", "altnet"):
            print(f"  single games, method vs {k:7s} {X.fmt(X.h_pooled(C[k][0], C['main'][0], CONFIRM_SEEDS))}")
        for k in ("dqn", "l2init", "reset", "altnet"):
            print(f"  switching, method vs {k:7s} {X.fmt(X.sw_diffs(C[k][1], C['main'][1], CONFIRM_SEEDS))}  |  without "
                  f"Freeway {X.fmt(X.sw_diffs(C[k][1], C['main'][1], CONFIRM_SEEDS, False))}")
        for k in ("dqn", "l2init", "reset", "altnet"):
            d = [rel(C[k][2][g][s], C["main"][2][g][s]) for g in HELDOUT for s in CONFIRM_SEEDS]
            print(f"  held-out single games (Freeway, Seaquest), method vs {k:7s} {X.fmt(d)}")
        ok = all(X.interval(X.sw_diffs(C[k][1], C["main"][1], CONFIRM_SEEDS, False))[0] > 0 for k in ("reset", "l2init")) \
            and X.interval(X.h_pooled(C["l2init"][0], C["main"][0], CONFIRM_SEEDS))[1] >= 0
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
