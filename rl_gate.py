"""
RL gate pilot: find a laptop-sized reinforcement-learning setting where a plain agent clearly loses the ability to
learn, BEFORE testing any fix. Our four earlier RL pilots never showed plasticity loss, so the methods could not be
compared. This pilot pushes MinAtar DQN into the regime where plasticity loss is best documented: high replay
ratios (many gradient updates per environment step; Nikishin et al. 2022, D'Oro et al. 2023).

Two settings, seeds 0-2 stacked in one process (minatar_dqn.py), rules fixed before any run:

H  High replay ratio, one game at a time (breakout, space_invaders, asterix), 200k environment steps each.
     dqn        plain DQN, 8 updates per step
     reset      the same, but the whole network is re-initialized every 400k updates (buffer kept): the standard
                detector of plasticity loss at high replay ratios
     dqn-rr1    plain DQN, 1 update per step (reference only)
   Score = mean return of episodes in the last 25% of the run, averaged over seeds.
   GATE H PASSES if reset beats dqn by at least 10% (relative to dqn's score) in at least 2 of the 3 games.
   (If throwing the network away and relearning from the buffer beats steady training, the steadily trained network
   had lost some of its ability to learn.)

S  Switching games at a raised replay ratio: the five MinAtar games in a cycle, 100k steps per visit, 2 cycles,
   4 updates per step, plain DQN only.
   GATE S PASSES if plain DQN scores lower on its second visit to a game than on its first, on average over the five
   games (each change relative to the first-visit score) and in at least 3 of 5 games (the rule of minatar_pilot.py).

Only a setting whose gate passes is used for the method comparison (the full method: flow rewiring + L2 + unit
resets, against ReDo, shrink-and-perturb, L2 toward init and continual backprop), which is built only then.

  python rl_gate.py --check           # ~2 min: GPU self-test (CUDA-graph updates match normal ones)
  python rl_gate.py --time            # ~5-10 min: measures speed, estimates the total
  python rl_gate.py --lanes 4         # both settings (resumable: finished runs are kept)
  python rl_gate.py --only H          # one setting
  python rl_gate.py --report

PILOT (after both gates passed; rule fixed before the run): the full method (flow rewiring + L2 + unit resets; defaults
density 0.25, turnover 0.1 per 1000 updates, AdamW weight decay 0.01, unit reset rate 1.6e-5 per update) in setting H,
8 updates per step, seeds 0-2, same games and steps; compared with the gate's plain DQN and periodic-reset runs.
  GO-AHEAD for the full RL comparison if the full method beats plain DQN by at least 10% (relative) in at least 2 of
  the 3 games. Untuned and without the other fixes, so it can only say whether the method moves in the right direction.
  python rl_gate.py --pilot
  python rl_gate.py --pilot --report
"""
import argparse, json, math, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from minatar_pilot import visits, rel, nmean

ROOT = "rl_gate"
SEEDS = [0, 1, 2]
H_GAMES = ["breakout", "space_invaders", "asterix"]
H_STEPS, H_RR, H_RESET = 200_000, 8, 400_000
S_RR = 4
H_ARMS = {"dqn": ["--method", "dqn", "--replay_ratio", str(H_RR)],
          "reset": ["--method", "reset", "--replay_ratio", str(H_RR), "--reset_every", str(H_RESET)],
          "dqn-rr1": ["--method", "dqn", "--replay_ratio", "1"]}


def jobs(only):
    """(name, output dirs, args). Setting H: one process per arm trains all 3 games x 3 seeds (--stack_games)."""
    out = []
    if only in (None, "H"):
        for arm, args in H_ARMS.items():
            out.append((f"H {arm}", [os.path.join(ROOT, f"H_{g}_{arm}") for g in H_GAMES],
                        args + ["--stack_games", "--games", *H_GAMES, "--cycles", "1", "--visit_steps", str(H_STEPS),
                                "--out_dir", os.path.join(ROOT, "H_{game}_" + arm)]))
    if only in (None, "S"):
        d = os.path.join(ROOT, "S_dqn")
        out.append(("S switching dqn", [d],
                    ["--method", "dqn", "--replay_ratio", str(S_RR), "--cycles", "2", "--visit_steps", "100000",
                     "--out_dir", d]))
    return out


def done(dirs, method):
    return all(os.path.exists(os.path.join(d, f"{method}_seed{s}.json")) for d in dirs for s in SEEDS)


def method_of(args):
    return args[args.index("--method") + 1]


def run(name, d, args, extra):
    if done(d, method_of(args)):
        return "skipped (done)"
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "rl_gate_" + name.replace(" ", "_") + ".txt")
    cmd = [sys.executable, os.path.join(HERE, "minatar_dqn.py"), "--seeds", *map(str, SEEDS), "--verbose"] + args + extra
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def run_all(js, lanes, extra):
    todo = [j for j in js if not done(j[1], method_of(j[2]))]
    print(f"{len(js)} processes, {len(js) - len(todo)} done, {len(todo)} to go", flush=True)

    def one(j):
        print(f"  {j[0]}: {run(*j, extra)}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


PILOT_ARMS = {"full": ["--method", "full", "--replay_ratio", str(H_RR)]}


def pilot_jobs():
    return [(f"H {arm}", [os.path.join(ROOT, f"H_{g}_{arm}") for g in H_GAMES],
             args + ["--stack_games", "--games", *H_GAMES, "--cycles", "1", "--visit_steps", str(H_STEPS),
                     "--out_dir", os.path.join(ROOT, "H_{game}_" + arm)]) for arm, args in PILOT_ARMS.items()]


def pilot_report():
    print("\nPILOT: full method vs plain DQN and periodic reset, setting H (8 updates per step)")
    print("  " + "game".ljust(16) + "dqn".rjust(10) + "reset".rjust(10) + "full".rjust(10) + "   full vs dqn   full vs reset")
    wins, n = 0, 0
    for g in H_GAMES:
        sc = {}
        for arm, method in (("dqn", "dqn"), ("reset", "reset"), ("full", "full")):
            R = load(os.path.join(ROOT, f"H_{g}_{arm}"), method)
            sc[arm] = nmean([r["scores"][0] for r in R.values()]) if len(R) == len(SEEDS) else float("nan")
        if any(math.isnan(v) for v in sc.values()):
            print("  " + g.ljust(16) + "  (not complete)")
            continue
        n += 1
        ch = rel(sc["dqn"], sc["full"])
        wins += ch >= 0.10
        print("  " + g.ljust(16) + "".join(f"{sc[a]:10.2f}" for a in ("dqn", "reset", "full"))
              + f"   {100 * ch:+8.0f}%   {100 * rel(sc['reset'], sc['full']):+10.0f}%")
    if n == len(H_GAMES):
        print(f"  PILOT GO-AHEAD: {'PASSED' if wins >= 2 else 'not passed'} (full at least 10% better than dqn in {wins}/3 games)")


def check(extra):
    """GPU self-test of the CUDA-graph update for the two arms that use it."""
    for m in ("dqn", "reset"):
        print(f"[{m}]", flush=True)
        subprocess.call([sys.executable, os.path.join(HERE, "minatar_dqn.py"), "--method", m, "--check_graph",
                         "--stack_games", "--games", *H_GAMES, "--seeds", *map(str, SEEDS), "--cycles", "1",
                         "--replay_ratio", str(H_RR)] + extra)


def time_check(lanes, extra):
    """15k environment steps of each of the 4 processes, all 4 at once (as in the real run); extrapolates."""
    import tempfile
    tmp = tempfile.mkdtemp()
    probe = {name: (args, H_STEPS if name.startswith("H") else 1_000_000) for name, _, args in jobs(None)}
    rate = {}

    def one(item):
        name, (args, total) = item
        steps = 15_000
        args = [x.replace(ROOT, tmp) for x in args]
        args[args.index("--visit_steps") + 1] = str(steps)
        if "--cycles" in args:
            args[args.index("--cycles") + 1] = "1"
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.join(HERE, "minatar_dqn.py"), "--seeds", *map(str, SEEDS),
                              "--start_steps", "5000"] + args + extra,
                             stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if rc:
            print(f"  {name}: FAILED")
            return
        sec_per_step = (time.time() - t0) / steps
        rate[name] = sec_per_step * total / 3600
        print(f"  {name:18s} {1 / sec_per_step:7.0f} env steps/s -> about {rate[name]:.1f} h", flush=True)
    print(f"Timing 15k steps of each of the {len(probe)} processes, all at once...")
    with ThreadPoolExecutor(len(probe)) as ex:
        list(ex.map(one, probe.items()))
    if len(rate) == len(probe):
        print(f"\nEstimated wall time (all {len(probe)} processes in parallel): about {max(rate.values()):.1f} h; "
              f"run with --lanes {len(probe)}")


def load(d, method):
    return {s: json.load(open(os.path.join(d, f"{method}_seed{s}.json"))) for s in SEEDS
            if os.path.exists(os.path.join(d, f"{method}_seed{s}.json"))}


def report():
    print("\nSETTING H: high replay ratio (8 updates per step), one game at a time; score = last 25% of the run")
    print("  " + "game".ljust(16) + "dqn-rr1".rjust(10) + "dqn".rjust(10) + "reset".rjust(10) + "   reset vs dqn")
    wins, n = 0, 0
    for g in H_GAMES:
        sc = {}
        for arm in H_ARMS:
            R = load(os.path.join(ROOT, f"H_{g}_{arm}"), method_of(H_ARMS[arm]))
            sc[arm] = nmean([r["scores"][0] for r in R.values()]) if len(R) == len(SEEDS) else float("nan")
        if math.isnan(sc["dqn"]) or math.isnan(sc["reset"]):
            print("  " + g.ljust(16) + "  (not complete)")
            continue
        ch = rel(sc["dqn"], sc["reset"])
        n += 1
        wins += ch >= 0.10
        print("  " + g.ljust(16) + "".join(f"{sc[a]:10.2f}" for a in ("dqn-rr1", "dqn", "reset")) + f"   {100 * ch:+6.0f}%")
    if n == len(H_GAMES):
        print(f"  GATE H: {'PASSED' if wins >= 2 else 'not passed'} (reset at least 10% better in {wins}/3 games)")

    print("\nSETTING S: switching games, 4 updates per step, plain DQN")
    R = load(os.path.join(ROOT, "S_dqn"), "dqn")
    if len(R) < len(SEEDS):
        print("  (not complete)")
        return
    V = {s: visits(r) for s, r in R.items()}
    games = R[SEEDS[0]]["games"]
    changes = []
    for g in games:
        first = nmean([V[s][g][0] for s in V])
        last = nmean([V[s][g][-1] for s in V])
        ch = nmean([rel(V[s][g][0], V[s][g][-1]) for s in V])
        changes.append(ch)
        print(f"  {g:16s} first visit {first:7.2f}   second visit {last:7.2f}   {100 * ch:+6.0f}%")
    changes = [c for c in changes if not math.isnan(c)]
    dead = st.mean(r["dead"][-1] for r in R.values()) * 100
    ok = st.mean(changes) < 0 and sum(c < 0 for c in changes) >= 3
    print(f"  average change {100 * st.mean(changes):+.0f}%, worse in {sum(c < 0 for c in changes)}/5 games; "
          f"dead hidden units at the end {dead:.1f}%")
    print(f"  GATE S: {'PASSED' if ok else 'not passed'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--only", choices=["H", "S"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--check", action="store_true", help="GPU self-test of the CUDA-graph updates")
    ap.add_argument("--pilot", action="store_true", help="the full-method pilot in setting H")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if a.check:
        check(extra)
        return
    if a.time:
        time_check(a.lanes, extra)
        return
    if a.pilot:
        if not a.report:
            run_all(pilot_jobs(), a.lanes, extra)
        pilot_report()
        return
    if not a.report:
        run_all(jobs(a.only), a.lanes, extra)
    report()


if __name__ == "__main__":
    main()
