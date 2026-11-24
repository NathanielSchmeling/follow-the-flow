"""
Warm start with the paper's methods (pre-registered here, before any run; added after the paper's main studies).

QUESTION. When data arrives in chunks and a network keeps training instead of being retrained from scratch, it generalizes
worse (Ash & Adams 2020); shrink-and-perturb (S&P) before each new chunk is the known partial fix. Does our method help,
and does it win with S&P's help? An earlier exploratory run (flow rewiring only, no unit resets, 3 seeds, untuned) is not
used.

SETUP (warmstart_expr.py): CIFAR-10, a 40,000-image stream in 10 chunks, 10 passes over all data so far after each chunk,
test accuracy on 10,000 held-out images; MLP, SGD, batch 16, at the paper's weight budget (sparse width 256 at 10%,
dense size-matched width 30). Three methods, each in three modes:
  dense  L2 (backpropagation with L2, its re-tuned MLP label-shuffled CIFAR-10 setting from budget_study.py)
  ours   the final method, at its MLP label-shuffled CIFAR-10 setting (swap_study.final_cfg)
  ext    ours + Smooth-Leaky + effective rank, at its MLP label-shuffled CIFAR-10 setting (er_followup_study.py)
  modes  fresh (retrained from scratch every chunk), warm, snp (warm + S&P before each new chunk)
TUNING on seeds 100-102 (mean final test accuracy), the method's other settings unchanged:
  stage L  learning rate {0.01, 0.03, 0.1} for every method in modes fresh and warm, one step beyond an edge
           (0.003 or 0.3) if the best lies there
  stage S  for mode snp, at the method's tuned warm learning rate: shrink {0.4, 0.6, 0.8} x noise {1e-3, 1e-2}, one step
           beyond an edge of either (shrink 0.2 or 0.9; noise 3e-4 or 3e-2) if the best lies there
EVALUATION: each of the 9 arms once at its tuned setting on seeds 0-4; paired differences over seeds, 95% t-intervals.
READING (fixed now):
  precondition  the dense warm-start penalty exists: dense fresh minus dense warm, interval above zero. If not, (b) cannot
                be answered and is reported as such.
  (a) PRIMARY   our method with S&P beats dense with S&P: ours-snp minus dense-snp, interval above zero
  (b)           our method shrinks the warm-start penalty: (dense fresh - dense warm) - (ours fresh - ours warm), above zero
  the same for the extended version; also reported: each S&P arm minus dense retrained from scratch, and the mean test
  accuracy over all chunks. Whatever comes out is reported in the paper's appendix.

  python warmstart_study.py --plan
  python warmstart_study.py --lanes 8
  python warmstart_study.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B

ROOT = "warmstart2"
ARCH, BENCH = "mlp", "lpcifar"
METHODS = ["dense", "ours", "ext"]
MODES = ["fresh", "warm", "snp"]
TUNE = [100, 101, 102]
EVAL = [0, 1, 2, 3, 4]
LRS, LR_EXT = [0.01, 0.03, 0.1], {0.01: 0.003, 0.1: 0.3}
SHRINKS, SHRINK_EXT = [0.4, 0.6, 0.8], {0.4: 0.2, 0.8: 0.9}
NOISES, NOISE_EXT = [1e-3, 1e-2], {1e-3: 3e-4, 1e-2: 3e-2}


# ------------------------------------------------------------------------------------------------ the paper's settings
def base_command(method, seed, out):
    """argv of the paper's study for this method (plasticity_expr.py), at its selected MLP label-shuffled CIFAR-10 setting"""
    if method == "dense":
        bb = B.b_best(ARCH, BENCH, "l2")
        if bb is None:
            sys.exit("budget_study.py results for MLP lpcifar L2 not found")
        return B.command(ARCH, BENCH, "l2", bb[1], seed, out, [])
    import swap_study as S
    if method == "ours":
        if S.final_cfg(ARCH, BENCH) is None:
            sys.exit("confirm/mlp_lpcifar/final_seed5.json not found: cannot recover the final method's settings")
        return S.command(ARCH, BENCH, "l2er", {}, seed, out, [])
    import er_followup_study as E
    bb = E.b_best(ARCH, BENCH, "sl+er")
    if bb is None:
        sys.exit("er_followup_study.py results for MLP lpcifar sl+er not found")
    return E.arm_command(ARCH, BENCH, "sl+er", bb[1], seed, out, [])


def command(method, mode, cfg, seed, out):
    argv = base_command(method, seed, out)
    argv = [os.path.join(HERE, "warmstart_expr.py") if x.endswith("plasticity_expr.py") else x for x in argv]
    extra = ["--mode", mode, "--lr", f"{cfg['lr']:g}"]
    if mode == "snp":
        extra += ["--shrink", f"{cfg['shrink']:g}", "--noise", f"{cfg['noise']:g}"]
    return argv + extra


# ------------------------------------------------------------------------------------------------ files and scores
def tag(cfg):
    return "_".join(f"{k}{v:g}" for k, v in sorted(cfg.items()))


def path(method, mode, cfg, seed, stage):
    return os.path.join(ROOT, stage, f"{method}_{mode}__{tag(cfg)}__s{seed}.json")


def log_of(out):
    return os.path.join("logs", "warm2_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def crashed(out):
    if os.path.exists(out) or not os.path.exists(log_of(out)):
        return False
    with open(log_of(out)) as f:
        t = f.read()
    return "Traceback" in t or "diverged" in t


def final(p):
    return 100 * json.load(open(p))["final_test"]


def score(method, mode, cfg, stage):
    ps = [path(method, mode, cfg, s, stage) for s in TUNE]
    if any(crashed(p) for p in ps):
        return float("-inf")                                   # a crashed or diverged setting counts as failed
    return st.mean(final(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def best(method, mode, cfgs, stage):
    rows = [(score(method, mode, c, stage), c) for c in cfgs]
    if any(r[0] is None for r in rows):
        return None
    return max(rows, key=lambda r: r[0])


# ------------------------------------------------------------------------------------------------ the grids
def lr_cfgs(method, mode):
    cfgs = [{"lr": x} for x in LRS]
    b = best(method, mode, cfgs, "L")
    if b is not None and b[1]["lr"] in LR_EXT:
        cfgs.append({"lr": LR_EXT[b[1]["lr"]]})
    return cfgs


def lr_best(method, mode):
    b = best(method, mode, lr_cfgs(method, mode), "L")
    return None if b is None else b[1]["lr"]


def snp_cfgs(method):
    lr = lr_best(method, "warm")
    if lr is None:
        return None
    cfgs = [{"lr": lr, "shrink": s, "noise": n} for s in SHRINKS for n in NOISES]
    b = best(method, "snp", cfgs, "S")
    if b is not None:
        s, n = b[1]["shrink"], b[1]["noise"]
        if s in SHRINK_EXT:
            cfgs.append({"lr": lr, "shrink": SHRINK_EXT[s], "noise": n})
        if n in NOISE_EXT:
            cfgs.append({"lr": lr, "shrink": s, "noise": NOISE_EXT[n]})
    return cfgs


def selected(method, mode):
    if mode == "snp":
        cfgs = snp_cfgs(method)
        b = None if cfgs is None else best(method, "snp", cfgs, "S")
        return None if b is None else b[1]
    lr = lr_best(method, mode)
    return None if lr is None else {"lr": lr}


# ------------------------------------------------------------------------------------------------ running
def run(job):
    method, mode, cfg, seed, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(command(method, mode, cfg, seed, out), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, test {final(out):.2f}%"


def run_all(jobs, lanes, title):
    bad = [j for j in jobs if crashed(j[4])]
    todo = [j for j in jobs if not os.path.exists(j[4]) and j not in bad]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo) - len(bad)} done, {len(bad)} failed (not retried), "
          f"{len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {tag(j[2])} seed {j[3]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def stage_L_jobs(with_ext):
    out = []
    for m in METHODS:
        for mode in ("fresh", "warm"):
            cfgs = lr_cfgs(m, mode) if with_ext else [{"lr": x} for x in LRS]
            out += [(m, mode, c, s, path(m, mode, c, s, "L")) for c in cfgs for s in TUNE]
    return out


def stage_S_jobs():
    out = []
    for m in METHODS:
        cfgs = snp_cfgs(m) or []
        out += [(m, "snp", c, s, path(m, "snp", c, s, "S")) for c in cfgs for s in TUNE]
    return out


def eval_jobs():
    out = []
    for m in METHODS:
        for mode in MODES:
            c = selected(m, mode)
            if c is not None:
                out += [(m, mode, c, s, path(m, mode, c, s, "E")) for s in EVAL]
    return out


def main_run(lanes):
    run_all(stage_L_jobs(False), lanes, "STAGE L, learning rate (seeds 100-102)")
    run_all(stage_L_jobs(True), lanes, "STAGE L, one-step extensions")
    run_all(stage_S_jobs(), lanes, "STAGE S, shrink-and-perturb (seeds 100-102)")
    run_all(stage_S_jobs(), lanes, "STAGE S, one-step extensions")
    run_all(eval_jobs(), lanes, "EVALUATION (seeds 0-4)")


# ------------------------------------------------------------------------------------------------ report
def vals(m, mode, key="final"):
    c = selected(m, mode)
    if c is None:
        return None
    ps = [path(m, mode, c, s, "E") for s in EVAL]
    if not all(os.path.exists(p) for p in ps):
        return None
    if key == "final":
        return [final(p) for p in ps]
    return [100 * st.mean(json.load(open(p))["test_acc"]) for p in ps]


def report():
    print("WARM START (MLP, CIFAR-10 in 10 chunks; test accuracy after the last chunk, seeds 0-4)")
    V = {(m, mode): vals(m, mode) for m in METHODS for mode in MODES}
    A = {(m, mode): vals(m, mode, "mean") for m in METHODS for mode in MODES}
    print(f"  {'arm':14s}{'setting':34s}{'final test %':>14s}{'mean over chunks':>18s}")
    for (m, mode), v in V.items():
        c = selected(m, mode)
        s = f"{st.mean(v):6.2f} +- {st.stdev(v):4.2f}" if v else "not complete"
        a = f"{st.mean(A[(m, mode)]):8.2f}" if A[(m, mode)] else ""
        print(f"  {m + ' ' + mode:14s}{tag(c) if c else '-':34s}{s:>14s}{a:>18s}")
    if any(v is None for v in V.values()):
        return

    def d(x, y):
        return [a - b for a, b in zip(V[x], V[y])]
    pen = d(("dense", "fresh"), ("dense", "warm"))
    print("\n  precondition, dense warm-start penalty (fresh - warm): " + B.fmt(pen))
    pre = B.interval(pen)[0] > 0
    for m, label in (("ours", "our method"), ("ext", "extended version")):
        a = d((m, "snp"), ("dense", "snp"))
        own = d((m, "fresh"), (m, "warm"))
        b = [p - o for p, o in zip(pen, own)]
        print(f"\n  {label}:")
        print(f"    (a) {m}-snp minus dense-snp:                      {B.fmt(a)}")
        print(f"    (b) penalty dense minus penalty {m} ({m} penalty {st.mean(own):+.2f}): {B.fmt(b)}")
        print(f"    {m}-snp minus dense retrained from scratch:     {B.fmt(d((m, 'snp'), ('dense', 'fresh')))}")
        print(f"    {m}-warm minus dense-warm:                       {B.fmt(d((m, 'warm'), ('dense', 'warm')))}")
        print(f"    READING (a): {label + ' WINS warm start with S&P' if B.interval(a)[0] > 0 else 'not shown to win'}"
              f";  (b): " + (("SHRINKS the penalty" if B.interval(b)[0] > 0 else "does not shrink it measurably")
                             if pre else "not answerable (no dense penalty)"))


def plan():
    for m in METHODS:
        argv = command(m, "warm", {"lr": 0.03}, 0, "PLAN.json")
        print(f"  {m:6s}: " + " ".join(os.path.basename(x) if x.endswith(".py") else x for x in argv[1:]))
    print(f"  runs: stage L {len(stage_L_jobs(False))} (+ up to 18 extensions), stage S 54 (+ up to 18), "
          f"evaluation {len(METHODS) * len(MODES) * len(EVAL)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan()
        return
    if not a.report:
        main_run(a.lanes)
    report()


if __name__ == "__main__":
    main()
