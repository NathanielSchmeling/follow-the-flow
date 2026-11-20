"""
RL fixes for the full method (follow-up to rl_compare.py, where the full method beat plain DQN on 15/15 game-seed pairs
but tied L2 Init: -6% [-16%, +5%]). Three fixes, each aimed at a specific gap of the RL port (minatar_dqn.py full2):

  conv reset   unit resets also cover the convolutional layer, which the RL port left dense and never refreshed
               (L2 Init and shrink-and-perturb act on every layer)
  anchor       L2 toward each weight's own starting value instead of toward zero, on every layer; regrown connections
               and reset units are anchored at their new start values (combines the two methods that won on different
               games: L2 Init on breakout and space_invaders, the full method on asterix)
  adaptive     the forgetting budget follows need: rewiring turnover and reset rate scale with each network's fraction
               of dormant units (rate = tuned rate x dormant fraction / 10%), instead of a fixed schedule

Setting: the same as rl_compare.py (breakout, space_invaders, asterix; 200k steps; 8 updates per step; width 256;
sparse methods at 25% density). Existing rl_compare.py results are reused; nothing there is re-run.

Protocol (fixed before any run):
  TUNING on seeds 100-101, tuning score as in rl_compare.py (mean relative difference to plain DQN):
    full2   turnover 0.1 (the full method's tuned value) x reset rate {1.6e-5, 1.6e-4} x anchor strength
            {1e-5, 1e-4, 1e-3} = 6 settings
    l2init  extended to 1e-5, because its selected value (1e-4) was the edge of its grid in rl_compare.py
    One-step extension rule (as in the supervised studies): if the best anchor strength of full2, or the best L2 Init
    strength, is the smallest value of its grid, one further value 10x smaller is tuned (once).
  EVALUATION of full2's best setting on seeds 0-4 (and of L2 Init if the extension changed its selected value).
  GATE (primary): full2 vs L2 Init (best by tuning score), paired over the 15 game-seed pairs as relative differences,
    95% interval above zero. Also reported: full2 vs the original full method and every rl_compare.py method.
  ABLATIONS (run whichever way the gate goes): full2's tuned setting with one fix removed at a time, seeds 0-4.
  If the gate passes:
    CONFIRMATION on fresh seeds 5-9: plain DQN, L2 Init and full2 at their selected settings. Reading: full2 vs L2 Init
      interval above zero. These are the numbers reported as the result; seeds 0-4 informed the design.
    SWITCHING: full2 in rl_compare.py's switching setting (seeds 0-4), against its plain DQN, full method, L2 Init and
      periodic reset runs (L2 Init re-run there if its selected value changed). Same report as rl_compare.py.
  This is development after seeing rl_compare.py's evaluation; the paper reports it as such, whichever way it goes.

  python rl_fix_study.py --lanes 4
  python rl_fix_study.py --report
"""
import argparse, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
from minatar_pilot import visits, rel, nmean

ROOT = "rl_fix"
GAMES, TUNE_SEEDS, EVAL_SEEDS, CONFIRM_SEEDS = RC.GAMES, RC.TUNE_SEEDS, RC.EVAL_SEEDS, [5, 6, 7, 8, 9]
RATES = [1.6e-5, 1.6e-4]
ANCHORS = [1e-5, 1e-4, 1e-3]
L2INIT_NEW = [1e-5]
ABLATIONS = {"no_conv_reset": {"conv_reset": 0}, "no_anchor": {"anchor": 0}, "no_adaptive": {"adaptive": 0}}


def full2_grid(anchors):
    return [{"zeta": 0.1, "unit_reset_rate": r, "anchor_l2": l} for r in RATES for l in anchors]


def tdir(m, cfg, g):
    return os.path.join(ROOT, "tune", f"{m}__{RC.tag(cfg)}_{g}")


def tune_score(m, cfg):
    """rl_compare.py's tuning score; runs from rl_compare.py are used where they exist."""
    tot = []
    for g in GAMES:
        base = RC.scores(RC.tune_dir("dqn", {}, g), "dqn", TUNE_SEEDS)
        d = RC.tune_dir(m, cfg, g) if m in RC.METHODS and cfg in RC.METHODS[m] else tdir(m, cfg, g)
        mine = RC.scores(d, m, TUNE_SEEDS)
        if len(base) < len(TUNE_SEEDS) or len(mine) < len(TUNE_SEEDS):
            return None
        tot += [rel(base[s], mine[s]) for s in TUNE_SEEDS]
    return st.mean(tot)


def extend(vals, key_best):
    """one-step extension below the smallest value, if the smallest is best"""
    return vals + [min(vals) / 10] if key_best == min(vals) else vals


def l2init_grid():
    vals = [c["l2init"] for c in RC.METHODS["l2init"]] + L2INIT_NEW
    b = best_of("l2init", [{"l2init": v} for v in vals])
    if b and b[1]["l2init"] == min(vals):
        vals = vals + [min(vals) / 10]
    return [{"l2init": v} for v in vals]


def full2_cfgs():
    anchors = list(ANCHORS)
    b = best_of("full2", full2_grid(anchors))
    if b and b[1]["anchor_l2"] == min(anchors):
        anchors = anchors + [min(anchors) / 10]
    return full2_grid(anchors)


def best_of(m, cfgs):
    rows = [(tune_score(m, c), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else max(rows, key=lambda r: r[0])


def l2_best():
    return best_of("l2init", l2init_grid())


def f2_best():
    return best_of("full2", full2_cfgs())


def edir(name, g, seeds_tag=""):
    return os.path.join(ROOT, "eval" + seeds_tag, f"{name}_{g}")


def l2_eval_dir(cfg, g):
    """L2 Init's evaluation: rl_compare.py's run if the selected value did not change"""
    if cfg == RC.best("l2init")[1]:
        return RC.eval_dir("l2init", g)
    return edir(f"l2init_{RC.tag(cfg)}", g)


def h_job(name, m, cfg, seeds, root_tag, dirs_fn):
    out = os.path.join(ROOT, root_tag, f"{name}_{{game}}")
    return (f"{root_tag} {name}", [dirs_fn(g) for g in GAMES], m, seeds,
            ["--method", m, "--replay_ratio", str(RC.RR), "--stack_games", "--games", *GAMES, "--cycles", "1",
             "--visit_steps", str(RC.STEPS), "--seeds", *map(str, seeds), "--out_dir", out] + RC.cfg_args(cfg))


def ev(dirs_fn, m, seeds):
    return {g: RC.scores(dirs_fn(g), m, seeds) for g in GAMES}


def complete(E, seeds):
    return all(len(E[g]) == len(seeds) for g in GAMES)


def pooled(base, mine, seeds):
    return [rel(base[g][s], mine[g][s]) for g in GAMES for s in seeds if s in base[g] and s in mine[g]]


def interval(d):
    t = {4: 2.78, 9: 2.26, 14: 2.14}.get(len(d) - 1, 2.1)
    h = t * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def gate():
    l2, f2 = l2_best(), f2_best()
    if not l2 or not f2:
        return None
    A = ev(lambda g: l2_eval_dir(l2[1], g), "l2init", EVAL_SEEDS)
    B = ev(lambda g: edir("full2", g), "full2", EVAL_SEEDS)
    if not complete(A, EVAL_SEEDS) or not complete(B, EVAL_SEEDS):
        return None
    d = pooled(A, B, EVAL_SEEDS)
    return interval(d)[0] > 0


def sw_dir(name):
    return os.path.join(ROOT, "switching", name)


def jobs_run(a, extra):
    # tuning: full2 grid and the L2 Init extension (twice: the extension rule may add one value to each)
    for _ in range(2):
        jobs = [h_job(f"full2__{RC.tag(c)}", "full2", c, TUNE_SEEDS, "tune", lambda g, c=c: tdir("full2", c, g))
                for c in full2_cfgs()]
        jobs += [h_job(f"l2init__{RC.tag(c)}", "l2init", c, TUNE_SEEDS, "tune", lambda g, c=c: tdir("l2init", c, g))
                 for c in l2init_grid() if c not in RC.METHODS["l2init"]]
        RC.run_all(jobs, a.lanes, extra, "TUNING (seeds 100-101)")
    l2, f2 = l2_best(), f2_best()
    if not l2 or not f2:
        print("tuning incomplete (a run failed?)")
        return
    lanes = min(a.lanes, RC.EVAL_LANES_MAX)
    jobs = [h_job("full2", "full2", f2[1], EVAL_SEEDS, "eval", lambda g: edir("full2", g))]
    if l2[1] != RC.best("l2init")[1]:
        jobs.append(h_job(f"l2init_{RC.tag(l2[1])}", "l2init", l2[1], EVAL_SEEDS, "eval",
                          lambda g: l2_eval_dir(l2[1], g)))
    jobs += [h_job(f"full2_{n}", "full2", dict(f2[1], **x), EVAL_SEEDS, "eval", lambda g, n=n: edir(f"full2_{n}", g))
             for n, x in ABLATIONS.items()]
    RC.run_all(jobs, lanes, extra, "EVALUATION + ABLATIONS (seeds 0-4)")
    if not gate():
        print("\nGate not passed: no confirmation or switching runs")
        return
    print("\nGATE PASSED: confirmation on fresh seeds 5-9, then switching")
    jobs = [h_job("dqn", "dqn", {}, CONFIRM_SEEDS, "confirm", lambda g: os.path.join(ROOT, "confirm", f"dqn_{g}")),
            h_job(f"l2init_{RC.tag(l2[1])}", "l2init", l2[1], CONFIRM_SEEDS, "confirm",
                  lambda g: os.path.join(ROOT, "confirm", f"l2init_{RC.tag(l2[1])}_{g}")),
            h_job("full2", "full2", f2[1], CONFIRM_SEEDS, "confirm", lambda g: os.path.join(ROOT, "confirm", f"full2_{g}"))]
    RC.run_all(jobs, lanes, extra, "CONFIRMATION (fresh seeds 5-9)")
    sw = [("full2", "full2", f2[1])]
    if l2[1] != RC.best("l2init")[1]:
        sw.append((f"l2init_{RC.tag(l2[1])}", "l2init", l2[1]))
    jobs = [(f"switching {n}", [sw_dir(n)], m, EVAL_SEEDS,
             ["--method", m, "--replay_ratio", "4", "--cycles", "2", "--visit_steps", "100000",
              "--seeds", *map(str, EVAL_SEEDS), "--out_dir", sw_dir(n)] + RC.cfg_args(c)) for n, m, c in sw]
    RC.run_all(jobs, a.lanes, extra, "SWITCHING (seeds 0-4)")


def line(name, E, base, seeds):
    s = "  " + name.ljust(22) + "".join(f"{st.mean(E[g].values()):9.2f} ±{st.stdev(E[g].values()):5.2f}" for g in GAMES)
    if base is not None:
        d = pooled(base, E, seeds)
        lo, hi = interval(d)
        s += f"   {100 * st.mean(d):+5.0f}% [{100 * lo:+.0f}%, {100 * hi:+.0f}%]"
    return s


def report():
    print("TUNING (seeds 100-101): mean relative difference to plain DQN")
    for m, cfgs in (("full2", full2_cfgs()), ("l2init", l2init_grid())):
        print(f"  {m}: " + "   ".join(f"{RC.tag(c)} " + (f"{100 * x:+.0f}%" if (x := tune_score(m, c)) is not None else "-")
                                     for c in cfgs))
    l2, f2 = l2_best(), f2_best()
    if not l2 or not f2:
        return
    print(f"  selected: full2 {RC.tag(f2[1])};  L2 Init {RC.tag(l2[1])}")
    dqn = ev(lambda g: RC.eval_dir("dqn", g), "dqn", EVAL_SEEDS)
    rows = {m: ev(lambda g, m=m: RC.eval_dir(m, g), m, EVAL_SEEDS) for m in RC.METHODS}
    if l2[1] != RC.best("l2init")[1]:
        rows[f"l2init ({RC.tag(l2[1])})"] = ev(lambda g: l2_eval_dir(l2[1], g), "l2init", EVAL_SEEDS)
    rows["full2"] = ev(lambda g: edir("full2", g), "full2", EVAL_SEEDS)
    for n in ABLATIONS:
        rows[f"full2 {n}"] = ev(lambda g, n=n: edir(f"full2_{n}", g), "full2", EVAL_SEEDS)
    rows = {k: v for k, v in rows.items() if complete(v, EVAL_SEEDS)}
    print(f"\nEVALUATION (seeds 0-4): mean score in the last 25% of the run;  vs plain DQN")
    print("  " + "method".ljust(22) + "".join(g[:14].rjust(16) for g in GAMES))
    for k, v in rows.items():
        print(line(k, v, dqn if k != "dqn" else None, EVAL_SEEDS))
    if "full2" in rows:
        f = rows["full2"]
        print("\nfull2 vs each (pooled relative difference over game-seed pairs, 95% interval):")
        for k, v in rows.items():
            if k != "full2":
                d = pooled(v, f, EVAL_SEEDS)
                lo, hi = interval(d)
                per = [st.mean(rel(v[g][s], f[g][s]) for s in EVAL_SEEDS) for g in GAMES]
                print(f"  vs {k:20s} " + "  ".join(f"{g[:8]} {100 * x:+5.0f}%" for g, x in zip(GAMES, per))
                      + f"   pooled {100 * st.mean(d):+.0f}% [{100 * lo:+.0f}%, {100 * hi:+.0f}%]"
                      + ("  excludes 0" if lo > 0 or hi < 0 else ""))
    g = gate()
    print(f"\nGATE (full2 vs L2 Init {RC.tag(l2[1])}, interval above zero): "
          + ("not complete" if g is None else ("PASSED" if g else "not passed")))
    C = {"dqn": ev(lambda g: os.path.join(ROOT, "confirm", f"dqn_{g}"), "dqn", CONFIRM_SEEDS),
         "l2init": ev(lambda g: os.path.join(ROOT, "confirm", f"l2init_{RC.tag(l2[1])}_{g}"), "l2init", CONFIRM_SEEDS),
         "full2": ev(lambda g: os.path.join(ROOT, "confirm", f"full2_{g}"), "full2", CONFIRM_SEEDS)}
    if all(complete(v, CONFIRM_SEEDS) for v in C.values()):
        print("\nCONFIRMATION (fresh seeds 5-9)")
        for k, v in C.items():
            print(line(k, v, C["dqn"] if k != "dqn" else None, CONFIRM_SEEDS))
        d = pooled(C["l2init"], C["full2"], CONFIRM_SEEDS)
        lo, hi = interval(d)
        print(f"  full2 vs L2 Init: {100 * st.mean(d):+.0f}% [{100 * lo:+.0f}%, {100 * hi:+.0f}%], better on "
              f"{sum(x > 0 for x in d)}/{len(d)}  -> {'FULL2 WINS (confirmed)' if lo > 0 else 'not confirmed'}")
    names = {"dqn": RC.sw_dir("dqn"), "full": RC.sw_dir("full"), "l2init": RC.sw_dir("l2init"),
             "reset": RC.sw_dir("reset"), "full2": sw_dir("full2")}
    if l2[1] != RC.best("l2init")[1]:
        names[f"l2init ({RC.tag(l2[1])})"] = sw_dir(f"l2init_{RC.tag(l2[1])}")
    R = {}
    for n, d in names.items():
        m = n.split()[0]
        runs = {s: os.path.join(d, f"{m}_seed{s}.json") for s in EVAL_SEEDS}
        if all(os.path.exists(p) for p in runs.values()):
            R[n] = {s: visits(json.load(open(p))) for s, p in runs.items()}
    if "full2" in R and "dqn" in R:
        games = list(next(iter(R["dqn"].values())).keys())
        print("\nSWITCHING (5 games x 2 cycles, 4 updates per step, seeds 0-4)")
        for n, V in R.items():
            ch = [nmean([rel(V[s][g][0], V[s][g][-1]) for s in V]) for g in games]
            print(f"  {n:16s} first -> second visit: " + "  ".join(f"{g[:8]} {100 * c:+4.0f}%" for g, c in zip(games, ch))
                  + f"   mean {100 * nmean(ch):+.0f}%")
        print("  second-cycle score relative to plain DQN / to full2:")
        for n, V in R.items():
            if n == "dqn":
                continue
            d = [rel(R["dqn"][s][g][-1], V[s][g][-1]) for g in games for s in EVAL_SEEDS
                 if not math.isnan(V[s][g][-1]) and not math.isnan(R["dqn"][s][g][-1])]
            s = f"    {n:16s} vs dqn {100 * st.mean(d):+5.0f}% [{100 * interval(d)[0]:+.0f}%, {100 * interval(d)[1]:+.0f}%]"
            if n != "full2":
                e = [rel(V[s2][g][-1], R["full2"][s2][g][-1]) for g in games for s2 in EVAL_SEEDS
                     if not math.isnan(V[s2][g][-1]) and not math.isnan(R["full2"][s2][g][-1])]
                s += f"   full2 vs {n}: {100 * st.mean(e):+.0f}% [{100 * interval(e)[0]:+.0f}%, {100 * interval(e)[1]:+.0f}%]"
            print(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        jobs_run(a, extra)
    report()


if __name__ == "__main__":
    main()
