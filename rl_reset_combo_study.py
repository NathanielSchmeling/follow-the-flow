"""
Our method + periodic full resets (follow-up to rl_compare.py and rl_fix_study.py).

Where things stood: on a single game (high replay ratio) the anchored method of rl_fix_study.py ("full2": flow rewiring,
unit resets incl. conv channels, pull toward starting values, adaptive rate) tied L2 toward init (+2%); when games
switch, periodic full resets were the best remedy (the original full method -13% against them without Freeway). The same
move that produced the supervised method -- add the strongest competitor's key ingredient to rewiring -- here means adding
periodic full resets to full2: every N updates the whole network restarts (fresh weights, sparse masks, anchors,
optimizer state and bookkeeping; the replay buffer is kept), and between resets full2 keeps it trainable.

Protocol (fixed before any run):
  Method: full2 at its tuned setting from rl_fix_study.py (nothing re-tuned) + --full_reset_every N.
  TUNING on seeds 100-101 in rl_compare.py's single-game setting (as every method, including periodic resets, was tuned):
    N in {100k, 200k, 400k} updates (periodic resets' own grid); tuning score as in rl_compare.py.
  EVALUATION on seeds 0-4: the best N in the single-game setting, and in rl_compare.py's switching setting; full2 without
    full resets is also run in the switching setting (it was not run there, and it isolates what the resets add).
  GATE (both parts required):
    (a) PRIMARY, switching: the combination beats periodic resets on second-cycle scores, relative difference over the
        game-seed pairs excluding Freeway (relative differences are unstable there, as found in rl_compare.py), 95%
        interval above zero;
    (b) single game: the combination is not significantly worse than L2 toward init (interval not entirely below zero).
  Also reported: every comparison with Freeway included, raw scores, the combination vs L2 toward init when switching,
  and vs full2.
  If the gate passes, CONFIRMATION on fresh seeds 5-9 in both settings: single game plain DQN, L2 toward init and the
  combination; switching plain DQN, periodic resets, L2 toward init and the combination, at their selected settings; the
  same two-part reading. These are the numbers reported as the result.
  This is development after seeing the earlier RL results; the paper reports it as such, whichever way it goes.

  python rl_reset_combo_study.py --lanes 4
  python rl_reset_combo_study.py --report
"""
import argparse, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_fix_study as F
from minatar_pilot import visits, rel, nmean

ROOT = "rl_combo"
GAMES, TUNE_SEEDS, EVAL_SEEDS, CONFIRM_SEEDS = RC.GAMES, RC.TUNE_SEEDS, RC.EVAL_SEEDS, [5, 6, 7, 8, 9]
INTERVALS = [100_000, 200_000, 400_000]
SW_ARGS = ["--replay_ratio", "4", "--cycles", "2", "--visit_steps", "100000"]


def base_cfg():
    b = F.f2_best()
    return None if b is None else dict(b[1])


def cfg(n):
    return dict(base_cfg(), full_reset_every=n)


def tdir(n, g):
    return os.path.join(ROOT, "tune", f"combo_every{n}_{g}")


def tune_score(n):
    tot = []
    for g in GAMES:
        base = RC.scores(RC.tune_dir("dqn", {}, g), "dqn", TUNE_SEEDS)
        mine = RC.scores(tdir(n, g), "full2", TUNE_SEEDS)
        if len(base) < len(TUNE_SEEDS) or len(mine) < len(TUNE_SEEDS):
            return None
        tot += [rel(base[s], mine[s]) for s in TUNE_SEEDS]
    return st.mean(tot)


def best_n():
    rows = [(tune_score(n), n) for n in INTERVALS]
    return None if any(r[0] is None for r in rows) else max(rows)[1]


def h_job(name, m, c, seeds, dirs_fn, out):
    return (name, [dirs_fn(g) for g in GAMES], m, seeds,
            ["--method", m, "--replay_ratio", str(RC.RR), "--stack_games", "--games", *GAMES, "--cycles", "1",
             "--visit_steps", str(RC.STEPS), "--seeds", *map(str, seeds), "--out_dir", out] + RC.cfg_args(c))


def sw_job(name, m, c, seeds, d):
    return (name, [d], m, seeds, ["--method", m] + SW_ARGS + ["--seeds", *map(str, seeds), "--out_dir", d] + RC.cfg_args(c))


def hdir(tagdir, name, g):
    return os.path.join(ROOT, tagdir, f"{name}_{g}")


def swdir(tagdir, name):
    return os.path.join(ROOT, tagdir, name)


def ev(dirs_fn, m, seeds):
    return {g: RC.scores(dirs_fn(g), m, seeds) for g in GAMES}


def complete(E, seeds):
    return all(len(E[g]) == len(seeds) for g in GAMES)


def interval(d):
    t = {3: 3.18, 4: 2.78, 9: 2.26, 14: 2.14, 19: 2.09, 24: 2.06}.get(len(d) - 1, 2.0)
    h = t * st.stdev(d) / math.sqrt(len(d))
    return st.mean(d) - h, st.mean(d) + h


def fmt(d):
    lo, hi = interval(d)
    return (f"{100 * st.mean(d):+5.0f}% [{100 * lo:+.0f}%, {100 * hi:+.0f}%], better on {sum(x > 0 for x in d)}/{len(d)}"
            + ("  excludes 0" if lo > 0 or hi < 0 else ""))


def h_pooled(base, mine, seeds):
    return [rel(base[g][s], mine[g][s]) for g in GAMES for s in seeds if s in base[g] and s in mine[g]]


def sw_load(d, m, seeds):
    runs = {s: os.path.join(d, f"{m}_seed{s}.json") for s in seeds}
    if not all(os.path.exists(p) for p in runs.values()):
        return None
    return {s: visits(json.load(open(p))) for s, p in runs.items()}


def sw_diffs(base, mine, seeds, freeway=True):
    games = [g for g in next(iter(base.values())) if freeway or g != "freeway"]
    return [rel(base[s][g][-1], mine[s][g][-1]) for g in games for s in seeds
            if not math.isnan(base[s][g][-1]) and not math.isnan(mine[s][g][-1])]


def gate_parts(seeds, h_combo_dir, h_l2_dir, sw_combo, sw_reset):
    """(switching part, single-game part); None if incomplete"""
    H = ev(h_combo_dir, "full2", seeds)
    L = ev(h_l2_dir, "l2init", seeds)
    S, R = sw_load(sw_combo, "full2", seeds), sw_load(sw_reset, "reset", seeds)
    if not complete(H, seeds) or not complete(L, seeds) or S is None or R is None:
        return None
    a = interval(sw_diffs(R, S, seeds, freeway=False))[0] > 0
    b = interval(h_pooled(L, H, seeds))[1] >= 0
    return a, b


def eval_gate():
    return gate_parts(EVAL_SEEDS, lambda g: hdir("eval", "combo", g), lambda g: RC.eval_dir("l2init", g),
                      swdir("switching", "combo"), RC.sw_dir("reset"))


def run_all(a, extra):
    if base_cfg() is None:
        print("rl_fix_study.py results are needed (its tuning selects the setting of full2)")
        return
    RC.run_all([h_job(f"combo tune every{n}", "full2", cfg(n), TUNE_SEEDS, lambda g, n=n: tdir(n, g),
                      os.path.join(ROOT, "tune", f"combo_every{n}_{{game}}")) for n in INTERVALS],
               a.lanes, extra, "TUNING (seeds 100-101)")
    n = best_n()
    if n is None:
        print("tuning incomplete (a run failed?)")
        return
    lanes = min(a.lanes, RC.EVAL_LANES_MAX)
    RC.run_all([h_job("combo eval", "full2", cfg(n), EVAL_SEEDS, lambda g: hdir("eval", "combo", g),
                      os.path.join(ROOT, "eval", "combo_{game}")),
                sw_job("combo switching", "full2", cfg(n), EVAL_SEEDS, swdir("switching", "combo")),
                sw_job("full2 switching", "full2", base_cfg(), EVAL_SEEDS, swdir("switching", "full2"))],
               lanes, extra, "EVALUATION (seeds 0-4): single game + switching")
    g = eval_gate()
    if not g or not all(g):
        print("\nGate not passed: no confirmation runs")
        return
    print("\nGATE PASSED: confirmation on fresh seeds 5-9")
    l2 = RC.best("l2init")[1]
    rs = RC.best("reset")[1]
    jobs = [h_job(f"combo confirm {m}", m, c, CONFIRM_SEEDS, lambda g, m=m: hdir("confirm", m, g),
                  os.path.join(ROOT, "confirm", f"{m}_{{game}}"))
            for m, c in (("dqn", {}), ("l2init", l2), ("full2", cfg(n)))]
    jobs += [sw_job(f"combo confirm switching {m}", m, c, CONFIRM_SEEDS, swdir("confirm_switching", m))
             for m, c in (("dqn", {}), ("reset", rs), ("l2init", l2), ("full2", cfg(n)))]
    RC.run_all(jobs, lanes, extra, "CONFIRMATION (fresh seeds 5-9)")


def report():
    print("TUNING (seeds 100-101): full2 + periodic full reset, mean relative difference to plain DQN")
    print("  " + "   ".join(f"every {n}: " + (f"{100 * x:+.0f}%" if (x := tune_score(n)) is not None else "-")
                            for n in INTERVALS))
    n = best_n()
    if n is None:
        return
    print(f"  selected: every {n} updates;  full2 setting {RC.tag(base_cfg())}")
    # single game
    rows = {m: ev(lambda g, m=m: RC.eval_dir(m, g), m, EVAL_SEEDS) for m in ("dqn", "reset", "l2init", "full")}
    rows["full2"] = ev(lambda g: F.edir("full2", g), "full2", EVAL_SEEDS)
    rows["combo"] = ev(lambda g: hdir("eval", "combo", g), "full2", EVAL_SEEDS)
    rows = {k: v for k, v in rows.items() if complete(v, EVAL_SEEDS)}
    if "combo" in rows:
        print("\nSINGLE GAME (seeds 0-4): mean score in the last 25% of the run")
        print("  " + "method".ljust(8) + "".join(g[:14].rjust(16) for g in GAMES))
        for k, v in rows.items():
            print("  " + k.ljust(8) + "".join(f"{st.mean(v[g].values()):9.2f} ±{st.stdev(v[g].values()):5.2f}" for g in GAMES))
        for k, v in rows.items():
            if k != "combo":
                per = [st.mean(rel(v[g][s], rows["combo"][g][s]) for s in EVAL_SEEDS) for g in GAMES]
                print(f"  combo vs {k:7s} " + "  ".join(f"{g[:8]} {100 * x:+5.0f}%" for g, x in zip(GAMES, per))
                      + "   pooled " + fmt(h_pooled(v, rows["combo"], EVAL_SEEDS)))
    # switching
    S = {"dqn": sw_load(RC.sw_dir("dqn"), "dqn", EVAL_SEEDS), "reset": sw_load(RC.sw_dir("reset"), "reset", EVAL_SEEDS),
         "l2init": sw_load(RC.sw_dir("l2init"), "l2init", EVAL_SEEDS), "full": sw_load(RC.sw_dir("full"), "full", EVAL_SEEDS),
         "full2": sw_load(swdir("switching", "full2"), "full2", EVAL_SEEDS),
         "combo": sw_load(swdir("switching", "combo"), "full2", EVAL_SEEDS)}
    S = {k: v for k, v in S.items() if v is not None}
    if "combo" in S or "full2" in S:
        games = list(next(iter(S.values()))[EVAL_SEEDS[0]].keys())
        print("\nSWITCHING (5 games x 2 cycles, 4 updates per step, seeds 0-4)")
        print("  change first -> second visit / second-cycle raw score (mean over seeds):")
        for k, V in S.items():
            ch = [nmean([rel(V[s][g][0], V[s][g][-1]) for s in V]) for g in games]
            raw = [nmean([V[s][g][-1] for s in V]) for g in games]
            print(f"    {k:7s} " + "  ".join(f"{g[:8]} {100 * c:+5.0f}% / {r:6.2f}" for g, c, r in zip(games, ch, raw)))
        for me in ("combo", "full2"):
            if me not in S:
                continue
            print(f"  {me} vs each, second cycle (all games | without freeway):")
            for k, V in S.items():
                if k != me:
                    print(f"    vs {k:7s} {fmt(sw_diffs(V, S[me], EVAL_SEEDS))}  |  {fmt(sw_diffs(V, S[me], EVAL_SEEDS, False))}")
    g = eval_gate()
    print("\nGATE: " + ("not complete" if g is None else
                        f"(a) switching, combo vs periodic resets without freeway, interval above zero: "
                        f"{'yes' if g[0] else 'no'};  (b) single game, not significantly worse than L2 toward init: "
                        f"{'yes' if g[1] else 'no'}  -> {'PASSED' if all(g) else 'not passed'}"))
    c = gate_parts(CONFIRM_SEEDS, lambda g: hdir("confirm", "full2", g), lambda g: hdir("confirm", "l2init", g),
                   swdir("confirm_switching", "full2"), swdir("confirm_switching", "reset"))
    if c is not None:
        H = {m: ev(lambda g, m=m: hdir("confirm", m, g), m, CONFIRM_SEEDS) for m in ("dqn", "l2init", "full2")}
        C = {m: sw_load(swdir("confirm_switching", m), m, CONFIRM_SEEDS) for m in ("dqn", "reset", "l2init", "full2")}
        print("\nCONFIRMATION (fresh seeds 5-9)")
        print("  single game: combo vs plain DQN " + fmt(h_pooled(H["dqn"], H["full2"], CONFIRM_SEEDS)))
        print("  single game: combo vs L2 toward init " + fmt(h_pooled(H["l2init"], H["full2"], CONFIRM_SEEDS)))
        for k in ("dqn", "reset", "l2init"):
            print(f"  switching: combo vs {k:7s} {fmt(sw_diffs(C[k], C['full2'], CONFIRM_SEEDS))}  |  without freeway "
                  f"{fmt(sw_diffs(C[k], C['full2'], CONFIRM_SEEDS, False))}")
        print(f"  -> {'COMBINATION CONFIRMED' if all(c) else 'not confirmed'}")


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
