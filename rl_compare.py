"""
The RL method comparison, in the setting where the gate pilot found plasticity loss and the full method passed its
pilot (rl_gate.py): MinAtar DQN with a high replay ratio (8 updates per environment step), breakout, space_invaders
and asterix, 200k environment steps each, all games and seeds of one method/setting stacked in one process.

Methods (minatar_dqn.py), each with its main setting tuned over 3 values:
  dqn      plain DQN                                    (nothing to tune)
  reset    periodic full reset                          reset_every {100k, 200k, 400k} updates
  redo     ReDo (dormant-unit resets)                   redo_tau {0.01, 0.025, 0.05}
  snp      shrink-and-perturb                           snp_wd {1e-4, 1e-3, 1e-2} (noise 1e-5)
  cbp      continual backprop (dense unit resets)       unit_reset_rate {1.6e-5, 1.6e-4, 1.6e-3}
  l2init   L2 toward the initial weights                l2init {1e-4, 1e-3, 1e-2}
  flow     flow rewiring alone (sparse 25%)             zeta {0.05, 0.1, 0.2}
  full     flow rewiring + L2 + unit resets (sparse 25%) zeta {0.05, 0.1} x unit_reset_rate {1.6e-5, 1.6e-4}
           (rewiring speed and reset speed tuned jointly, as turnover_study.py showed they interact; 4 settings
           instead of 3, stated in the paper)
All networks have width 256; the sparse methods (flow, full) use about 4x fewer weights in the hidden layers.

Protocol (fixed before any run):
  TUNING on seeds 100-101 (all 3 games). Tuning score of a setting = mean over games and seeds of
  (score - plain DQN's score) / max(|plain DQN's score|, 1), plain DQN on the same tuning seeds.
  EVALUATION of each method's best setting on seeds 0-4. Score = mean return in the last 25% of the run.
  PRIMARY: the full method vs the best other method (the non-full method with the highest tuning score), paired over
  the 15 game-seed pairs, as relative differences (other's score as the base); 95% interval. "Full method wins" if the
  interval is above zero. Also reported: the full method against every method, per game.
  FOLLOW-UP (--switching): the switching setting of rl_gate.py (five games, 2 cycles, 100k steps per visit, 4 updates
  per step) for plain DQN, the full method and the two best other methods in the evaluation (by mean relative score),
  at their tuned settings, seeds 0-4. Reported: change from first to second visit, and second-cycle scores relative to
  plain DQN.
  Every number is reported whichever way it comes out.

  python rl_compare.py --check            # ~5 min: GPU self-test of the CUDA-graph updates (run once)
  python rl_compare.py --lanes 4          # tuning, then evaluation (resumable)
  python rl_compare.py --report
  python rl_compare.py --switching --lanes 4
  python rl_compare.py --switching --report
"""
import argparse, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from minatar_pilot import visits, rel, nmean

ROOT = "rl_compare"
GAMES = ["breakout", "space_invaders", "asterix"]
TUNE_SEEDS, EVAL_SEEDS = [100, 101], [0, 1, 2, 3, 4]
STEPS, RR = 200_000, 8
EVAL_LANES_MAX = 3            # 15 networks per evaluation process need ~3 GB of GPU memory each


def grid(key, vals):
    return [{key: v} for v in vals]


METHODS = {
    "dqn": [{}],
    "reset": grid("reset_every", [100_000, 200_000, 400_000]),
    "redo": grid("redo_tau", [0.01, 0.025, 0.05]),
    "snp": grid("snp_wd", [1e-4, 1e-3, 1e-2]),
    "cbp": grid("unit_reset_rate", [1.6e-5, 1.6e-4, 1.6e-3]),
    "l2init": grid("l2init", [1e-4, 1e-3, 1e-2]),
    "flow": grid("zeta", [0.05, 0.1, 0.2]),
    "full": [{"zeta": z, "unit_reset_rate": r} for z in (0.05, 0.1) for r in (1.6e-5, 1.6e-4)],
}


def tag(cfg):
    return "default" if not cfg else "_".join(f"{k}{v:g}" for k, v in cfg.items())


def cfg_args(cfg):
    return [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")]


def tune_dir(m, cfg, g):
    return os.path.join(ROOT, "tune", f"{m}__{tag(cfg)}_{g}")


def eval_dir(m, g):
    return os.path.join(ROOT, "eval", f"{m}_{g}")


def sw_dir(m):
    return os.path.join(ROOT, "switching", m)


def h_args(m, cfg, seeds, out_template):
    return ["--method", m, "--replay_ratio", str(RR), "--stack_games", "--games", *GAMES, "--cycles", "1",
            "--visit_steps", str(STEPS), "--seeds", *map(str, seeds), "--out_dir", out_template] + cfg_args(cfg)


def done(dirs, method, seeds):
    return all(os.path.exists(os.path.join(d, f"{method}_seed{s}.json")) for d in dirs for s in seeds)


def run(name, dirs, method, seeds, args, extra):
    if done(dirs, method, seeds):
        return "skipped (done)"
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "rl_compare_" + name.replace(" ", "_") + ".txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "minatar_dqn.py"), "--verbose"] + args + extra,
                             stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def run_all(jobs, lanes, extra, title):
    todo = [j for j in jobs if not done(j[1], j[2], j[3])]
    print(f"{title}: {len(jobs)} processes, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)

    def one(j):
        print(f"  {j[0]}: {run(*j, extra)}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def scores(d, method, seeds):
    out = {}
    for s in seeds:
        p = os.path.join(d, f"{method}_seed{s}.json")
        if os.path.exists(p):
            out[s] = json.load(open(p))["scores"][0]
    return out


def tune_score(m, cfg):
    tot = []
    for g in GAMES:
        base = scores(tune_dir("dqn", {}, g), "dqn", TUNE_SEEDS)
        mine = scores(tune_dir(m, cfg, g), m, TUNE_SEEDS)
        if len(base) < len(TUNE_SEEDS) or len(mine) < len(TUNE_SEEDS):
            return None
        tot += [rel(base[s], mine[s]) for s in TUNE_SEEDS]
    return st.mean(tot)


def best(m):
    rows = [(tune_score(m, c), c) for c in METHODS[m]]
    if any(r[0] is None for r in rows):
        return None
    return max(rows, key=lambda r: r[0])


def eval_scores(m):
    return {g: scores(eval_dir(m, g), m, EVAL_SEEDS) for g in GAMES}


def ci(d):
    if len(d) < 2:
        return ""
    t = {4: 2.78, 9: 2.26, 14: 2.14}.get(len(d) - 1, 2.1)
    h = t * st.stdev(d) / math.sqrt(len(d))
    m = st.mean(d)
    return f"[{100 * (m - h):+.0f}%, {100 * (m + h):+.0f}%]" + ("  excludes 0" if abs(m) > h else "")


def pooled_rel(base, mine):
    """relative differences over game-seed pairs (base's score as the denominator)"""
    return [rel(base[g][s], mine[g][s]) for g in GAMES for s in EVAL_SEEDS if s in base[g] and s in mine[g]]


def report():
    print("TUNING (seeds 100-101): mean relative difference to plain DQN over games and seeds")
    bests = {}
    for m in METHODS:
        row = []
        for c in METHODS[m]:
            sc = tune_score(m, c)
            row.append(f"{tag(c)} {100 * sc:+.0f}%" if sc is not None else f"{tag(c)} -")
        b = best(m)
        if b:
            bests[m] = b
        print(f"  {m:7s} " + "   ".join(row) + (f"   -> best {tag(b[1])}" if b else ""))
    E = {m: eval_scores(m) for m in METHODS}
    E = {m: v for m, v in E.items() if all(len(v[g]) == len(EVAL_SEEDS) for g in GAMES)}
    if not E:
        return
    print(f"\nEVALUATION (seeds 0-4, best setting of each method): mean score in the last 25% of the run")
    print("  " + "method".ljust(8) + "".join(g.rjust(16) for g in GAMES) + "    vs plain DQN (pooled)")
    for m in E:
        line = "  " + m.ljust(8) + "".join(f"{st.mean(E[m][g].values()):10.2f} ±{st.stdev(E[m][g].values()):5.2f}" for g in GAMES)
        if "dqn" in E and m != "dqn":
            d = pooled_rel(E["dqn"], E[m])
            line += f"    {100 * st.mean(d):+6.0f}%, better on {sum(x > 0 for x in d)}/{len(d)}  {ci(d)}"
        print(line)
    others = {m: b for m, b in bests.items() if m not in ("full",)}
    if "full" in E and others:
        bo = max(others, key=lambda m: others[m][0])
        if bo in E:
            d = pooled_rel(E[bo], E["full"])
            lo_hi = ci(d)
            print(f"\nPRIMARY: full method vs the best other method by tuning score ({bo}): {100 * st.mean(d):+.0f}%, "
                  f"better on {sum(x > 0 for x in d)}/{len(d)} game-seed pairs  {lo_hi}")
            print(f"  -> {'FULL METHOD WINS' if 'excludes 0' in lo_hi and st.mean(d) > 0 else 'no clear win'}")
        print("\nFull method vs each method, per game (mean relative difference over seeds):")
        for m in E:
            if m == "full":
                continue
            per = [st.mean(rel(E[m][g][s], E["full"][g][s]) for s in EVAL_SEEDS) for g in GAMES]
            d = pooled_rel(E[m], E["full"])
            print(f"  vs {m:7s} " + "  ".join(f"{g} {100 * x:+5.0f}%" for g, x in zip(GAMES, per))
                  + f"   pooled {100 * st.mean(d):+.0f}%  {ci(d)}")


def switching_methods():
    E = {m: eval_scores(m) for m in METHODS}
    E = {m: v for m, v in E.items() if all(len(v[g]) == len(EVAL_SEEDS) for g in GAMES)}
    if "dqn" not in E or "full" not in E:
        return None
    rank = sorted((m for m in E if m not in ("dqn", "full")), key=lambda m: -st.mean(pooled_rel(E["dqn"], E[m])))
    return ["dqn", "full"] + rank[:2]


def switching_report():
    ms = switching_methods()
    if not ms:
        print("the evaluation is not complete")
        return
    R = {}
    for m in ms:
        runs = {s: json.load(open(os.path.join(sw_dir(m), f"{m}_seed{s}.json"))) for s in EVAL_SEEDS
                if os.path.exists(os.path.join(sw_dir(m), f"{m}_seed{s}.json"))}
        if len(runs) == len(EVAL_SEEDS):
            R[m] = {s: visits(r) for s, r in runs.items()}
    if not R:
        print("no switching results yet")
        return
    games = list(next(iter(next(iter(R.values())).values())).keys())
    print("SWITCHING (5 games x 2 cycles, 4 updates per step, seeds 0-4)")
    for m, V in R.items():
        ch = [nmean([rel(V[s][g][0], V[s][g][-1]) for s in V]) for g in games]
        print(f"  {m:7s} change first -> second visit: " + "  ".join(f"{g[:8]} {100 * c:+4.0f}%" for g, c in zip(games, ch))
              + f"   mean {100 * nmean(ch):+.0f}%")
    if "dqn" in R:
        print("  second-cycle score relative to plain DQN (game-seed pairs):")
        for m, V in R.items():
            if m == "dqn":
                continue
            d = [rel(R["dqn"][s][g][-1], V[s][g][-1]) for g in games for s in EVAL_SEEDS
                 if not math.isnan(V[s][g][-1]) and not math.isnan(R["dqn"][s][g][-1])]
            print(f"    {m:7s} {100 * st.mean(d):+6.0f}%, better on {sum(x > 0 for x in d)}/{len(d)}  {ci(d)}")
    print("  second-cycle raw scores (mean over seeds):")
    print("    " + "method".ljust(8) + "".join(g[:10].rjust(12) for g in games))
    for m, V in R.items():
        print("    " + m.ljust(8) + "".join(f"{nmean([V[s][g][-1] for s in V]):12.2f}" for g in games))
    if "full" in R:
        print("  full method vs each, second cycle (relative difference, other method's score as the base):")
        for m, V in R.items():
            if m == "full":
                continue
            per = [nmean([rel(V[s][g][-1], R["full"][s][g][-1]) for s in EVAL_SEEDS]) for g in games]
            for label, gs in (("all games", games), ("without freeway", [g for g in games if g != "freeway"])):
                d = [rel(V[s][g][-1], R["full"][s][g][-1]) for g in gs for s in EVAL_SEEDS
                     if not math.isnan(V[s][g][-1]) and not math.isnan(R["full"][s][g][-1])]
                print(f"    vs {m:7s} {label:16s} {100 * st.mean(d):+6.0f}%, better on {sum(x > 0 for x in d)}/{len(d)}  {ci(d)}")
            print("      per game: " + "  ".join(f"{g[:8]} {100 * x:+5.0f}%" for g, x in zip(games, per)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--switching", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if a.check:
        for m in ("dqn", "reset", "redo", "snp", "l2init"):
            print(f"[{m}]", flush=True)
            subprocess.call([sys.executable, os.path.join(HERE, "minatar_dqn.py"), "--method", m, "--check_graph",
                             "--stack_games", "--games", *GAMES, "--seeds", *map(str, TUNE_SEEDS), "--cycles", "1",
                             "--replay_ratio", str(RR)] + extra)
        return
    if a.switching:
        if not a.report:
            ms = switching_methods()
            if not ms:
                print("run the evaluation first")
                return
            print("switching follow-up for:", ", ".join(ms))
            jobs = []
            for m in ms:
                cfg = best(m)[1]
                jobs.append((f"switching {m}", [sw_dir(m)], m, EVAL_SEEDS,
                             ["--method", m, "--replay_ratio", "4", "--cycles", "2", "--visit_steps", "100000",
                              "--seeds", *map(str, EVAL_SEEDS), "--out_dir", sw_dir(m)] + cfg_args(cfg)))
            run_all(jobs, a.lanes, extra, "switching")
        switching_report()
        return
    if not a.report:
        jobs = [(f"tune {m} {tag(c)}", [tune_dir(m, c, g) for g in GAMES], m, TUNE_SEEDS,
                 h_args(m, c, TUNE_SEEDS, os.path.join(ROOT, "tune", f"{m}__{tag(c)}_{{game}}")))
                for m in METHODS for c in METHODS[m]]
        run_all(jobs, a.lanes, extra, "TUNING (seeds 100-101)")
        jobs = []
        for m in METHODS:
            b = best(m)
            if b is None:
                print(f"  {m}: tuning incomplete (a run failed?), skipped")
                continue
            jobs.append((f"eval {m}", [eval_dir(m, g) for g in GAMES], m, EVAL_SEEDS,
                         h_args(m, b[1], EVAL_SEEDS, os.path.join(ROOT, "eval", f"{m}_{{game}}"))))
        run_all(jobs, min(a.lanes, EVAL_LANES_MAX), extra, "EVALUATION (seeds 0-4)")
    report()


if __name__ == "__main__":
    main()
