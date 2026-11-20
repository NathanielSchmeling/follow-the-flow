"""
Is connection-level rewiring complementary to the newest remedies? The final method with one ingredient swapped for
its 2026 counterpart (newbase.py): ours + X.

Protocol (fixed before newbase_study.py's results were seen):
  WHICH X: the stronger of the two remedies that fit our method's slots --
      sleaky  Smooth-Leaky in place of ReLU (the activation slot)
      l2er    the effective-rank step added to our own L2 (the weight-regularizer slot)
    AdamO is excluded: its orthogonality target is not defined for a weight matrix with 90% of its entries held at
    zero, and its Adam update would replace our SGD. "Stronger" = the smaller pooled mean of (final - X) over the 25
    benchmark-seed pairs of newbase_study.py's evaluation (seeds 5-9). Fixed by rule, so the choice is not made by
    looking at which swap helps.
  OURS + X: the final method at its confirmed settings per benchmark (confirm/, nothing re-tuned), with X's own
    settings tuned exactly as X was tuned as a baseline (budget_study.py / newbase_study.py protocol):
      sleaky  stage A (seed 100): s {0.25, 0.6, 1.5, 4} x (l, u) {(0.01, 0.05), (0.3, 0.8), (0.5, 1.0), (0.7, 1.0)} = 16
              stage B (seeds 100-102): s x {1/2, 1, 2} x l x {1/2, 1, 1.5} (l capped at u), one-step extension
      l2er    stage A: our L2 {3e-4, 1e-3, 3e-3, 1e-2} x beta {1e-4, 1e-3, 1e-2, 1e-1} = 16
              stage B: L2 x {1/2, 1, 2} x beta x {1/3, 1, 3}, one-step extension
    (the learning rate stays at the final method's; the no-learning-rate grids are used on every benchmark).
  EVALUATION: ours + X at its selected setting on seeds 5-9, paired with the final method's and X's runs.
  QUESTIONS, reported whichever way they come out:
    (1) does X help our method?        ours + X minus final, per benchmark and pooled (95% t-intervals)
    (2) does rewiring add on top of X? ours + X minus X, per benchmark and pooled
    "Complementary" = both pooled intervals above zero and neither has a benchmark significantly below zero.
    (3) added before any swap run, after newbase_study.py's results: is ours + X the best method everywhere?
        ours + X minus the best dense method overall (newbase_study.py's selection), with the "works everywhere"
        reading of budget_study.py.
  The final method stays the paper's main, confirmed method; ours + X is reported as an extension.

  python swap_study.py --plan
  python swap_study.py --lanes 8
  python swap_study.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import newbase_study as N

ROOT = "swap"
CANDIDATES = ["sleaky", "l2er"]
BENCHES, SEED_A, SEEDS_B, CONFIRM = B.BENCHES, B.SEED_A, B.SEEDS_B, B.CONFIRM


# ------------------------------------------------------------------------------------------------ which X
def gaps():
    """{candidate: list of (final - candidate) over benchmark-seed pairs} from newbase_study.py's evaluation"""
    out = {}
    for m in CANDIDATES:
        d = []
        for a, b in BENCHES:
            ours = B.confirm_runs(a, b, "final")
            if not N.b_best(a, b, m) or len(ours) < len(CONFIRM):
                return None
            v, _ = N.conf(a, b, m, True)
            if v is None:
                return None
            d += [ours[s] - v[s] for s in CONFIRM]
        out[m] = d
    return out


def choose():
    g = gaps()
    return None if g is None else min(g, key=lambda m: st.mean(g[m]))


# ------------------------------------------------------------------------------------------------ settings
def final_cfg(arch, bench):
    p = os.path.join("confirm", f"{arch}_{bench}", f"final_seed{CONFIRM[0]}.json")
    if not os.path.exists(p):
        return None
    cfg = json.load(open(p)).get("sweep_config")
    if cfg is None:
        sys.exit(f"{p} has no sweep_config: cannot recover the final method's settings")
    return cfg


def stage_a(x):
    if x == "sleaky":
        return N.pairs_grid(None, [0.25, 0.6, 1.5, 4], [(0.01, 0.05), (0.3, 0.8), (0.5, 1.0), (0.7, 1.0)])
    return B.grid(sparse_l2=[3e-4, 1e-3, 3e-3, 1e-2], swap_er=[1e-4, 1e-3, 1e-2, 1e-1])


def steps(x):
    return {"sleaky": [("sl_s", [0.5, 1, 2]), ("sl_l", [0.5, 1, 1.5])],
            "l2er": [("sparse_l2", [0.5, 1, 2]), ("swap_er", [1 / 3, 1, 3])]}[x]


def path(arch, bench, x, cfg, seed, stage):
    return os.path.join(ROOT, f"{arch}_{bench}", stage, f"ours+{x}__{B.tag(cfg)}__s{seed}.json")


def score(arch, bench, x, cfg, seeds, stage):
    ps = [path(arch, bench, x, cfg, s, stage) for s in seeds]
    return st.mean(B.final_of(p) for p in ps) if all(os.path.exists(p) for p in ps) else None


def a_best(arch, bench, x):
    rows = [(score(arch, bench, x, c, [SEED_A], "a"), c) for c in stage_a(x)]
    return None if any(r[0] is None for r in rows) else B.best_of(rows)[1]


def b_cfgs(arch, bench, x, with_ext=True):
    b = a_best(arch, bench, x)
    if b is None:
        return None
    cfgs = N.fix(B.around(b, steps(x)))
    if not with_ext:
        return cfgs
    rows = [(score(arch, bench, x, c, SEEDS_B, "b"), c) for c in cfgs]
    if any(r[0] is None for r in rows):
        return cfgs
    return cfgs + [c for c in N.fix(B.extension(b, steps(x), B.best_of(rows)[1])) if c not in cfgs]


def b_best(arch, bench, x):
    cfgs = b_cfgs(arch, bench, x)
    if cfgs is None:
        return None
    rows = [(score(arch, bench, x, c, SEEDS_B, "b"), c) for c in cfgs]
    return None if any(r[0] is None for r in rows) else B.best_of(rows)


# ------------------------------------------------------------------------------------------------ running
def command(arch, bench, x, cfg, seed, out, extra):
    import combo_study as K
    src = K.MLP() if arch == "mlp" else K.CNN(ext=True)
    full = dict(final_cfg(arch, bench), **cfg)            # X's settings override the final method's (sparse_l2)
    swap = ["--swap_act", "sleaky"] if x == "sleaky" else []
    return src.command(bench, full, seed, out, swap + extra)


def run(job, extra):
    arch, bench, x, cfg, seed, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", "swap_" + out.replace(os.sep, "_").replace(".json", ".txt"))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(command(arch, bench, x, cfg, seed, out, extra), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        return f"FAILED (exit {rc}), see {log}"
    r = json.load(open(out))
    r["sweep_config"] = dict(final_cfg(arch, bench), **cfg)
    r["swap"] = x
    json.dump(r, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.1f}%"


def run_all(jobs, lanes, extra, title):
    todo = [j for j in jobs if not os.path.exists(j[5])]
    print(f"{title}: {len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go", flush=True)
    n = [0]

    def one(j):
        msg = run(j, extra)
        n[0] += 1
        print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} ours+{j[2]} {B.tag(j[3])} seed {j[4]}: {msg}", flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(one, todo))


def main_run(x, lanes, extra):
    run_all([(a, b, x, c, SEED_A, path(a, b, x, c, SEED_A, "a")) for a, b in BENCHES for c in stage_a(x)],
            lanes, extra, f"STAGE A, ours+{x} (seed 100)")
    for ext in (False, True):
        jobs = [(a, b, x, c, s, path(a, b, x, c, s, "b")) for a, b in BENCHES
                for c in b_cfgs(a, b, x, ext) or [] for s in SEEDS_B]
        run_all(jobs, lanes, extra, f"STAGE B{' one-step extensions' if ext else ''}, ours+{x} (seeds 100-102)")
    jobs = []
    for a, b in BENCHES:
        bb = b_best(a, b, x)
        if bb:
            jobs += [(a, b, x, bb[1], s, path(a, b, x, bb[1], s, "confirm")) for s in CONFIRM]
    run_all(jobs, lanes, extra, f"EVALUATION, ours+{x} (seeds 5-9)")


# ------------------------------------------------------------------------------------------------ report
def report(x):
    g = gaps()
    print("WHICH X (newbase_study.py, seeds 5-9): pooled final minus each candidate")
    for m in CANDIDATES:
        print(f"  {m:7s} {B.fmt(g[m])}" if g else f"  {m:7s} -")
    print(f"  -> ours + {x}\n")
    q1, q2, v1, v2, q3, v3 = [], [], [], [], [], []
    for a, b in BENCHES:
        print(f"[{a.upper()} {b}]  final method: {B.tag(final_cfg(a, b))}")
        ab, bb = a_best(a, b, x), b_best(a, b, x)
        print(f"  stage A best: {B.tag(ab) if ab else '-'}   stage B best: "
              + (f"{B.tag(bb[1])}  mean over seeds 100-102 {bb[0]:.2f}" if bb else "-"))
        if not bb:
            continue
        p = lambda s: path(a, b, x, bb[1], s, "confirm")
        mine = {s: B.final_of(p(s)) for s in CONFIRM if os.path.exists(p(s))}
        ours = B.confirm_runs(a, b, "final")
        other, _ = N.conf(a, b, x, True)
        if len(mine) < len(CONFIRM) or other is None or len(ours) < len(CONFIRM):
            print("  evaluation incomplete")
            continue
        d1 = [mine[s] - ours[s] for s in CONFIRM]
        d2 = [mine[s] - other[s] for s in CONFIRM]
        q1.append(d1)
        q2.append(d2)
        v1.append((f"{a} {b}", B.interval(d1)[1] < 0))
        v2.append((f"{a} {b}", B.interval(d2)[1] < 0))
        print(f"  seeds 5-9: ours+{x} {st.mean(mine.values()):.2f}   final {st.mean(ours.values()):.2f}   "
              f"{x} {st.mean(other.values()):.2f}")
        print(f"    (1) ours+{x} - final: {B.fmt(d1)}")
        print(f"    (2) ours+{x} - {x}:    {B.fmt(d2)}")
        bd = N.best_dense_all(a, b)
        if bd:
            dv, _ = N.conf(a, b, bd[0], bd[1])
            if dv:
                d3 = [mine[s] - dv[s] for s in CONFIRM]
                q3.append(d3)
                v3.append((f"{a} {b}", B.interval(d3)[1] < 0))
                print(f"    (3) ours+{x} - best dense overall ({bd[0]}): {B.fmt(d3)}")
    if len(q1) == len(BENCHES):
        p1, p2 = [y for d in q1 for y in d], [y for d in q2 for y in d]
        print(f"\nALL BENCHMARKS (25 benchmark-seed pairs)")
        print(f"  (1) does {x} help our method?        ours+{x} - final {B.fmt(p1)}; "
              f"significantly worse on: {', '.join(n for n, w in v1 if w) or 'none'}")
        print(f"  (2) does rewiring add on top of {x}? ours+{x} - {x} {B.fmt(p2)}; "
              f"significantly worse on: {', '.join(n for n, w in v2 if w) or 'none'}")
        ok = B.interval(p1)[0] > 0 and B.interval(p2)[0] > 0 and not any(w for _, w in v1 + v2)
        print(f"\nREADING: {'COMPLEMENTARY' if ok else 'not shown to be complementary'}")
        if len(q3) == len(BENCHES):
            p3 = [y for d in q3 for y in d]
            below = [n for n, w in v3 if w]
            ok3 = B.interval(p3)[0] > 0 and not below
            print(f"  (3) ours+{x} vs best dense overall {B.fmt(p3)}: "
                  f"{'WORKS EVERYWHERE' if ok3 else 'does not work everywhere'} "
                  f"(significantly below on: {', '.join(below) or 'none'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    x = choose()
    if a.plan or x is None:
        g = gaps()
        if g is None:
            print("newbase_study.py's evaluation is not complete: the swap (sleaky or l2er) cannot be chosen yet")
        else:
            for m in CANDIDATES:
                print(f"  final - {m:7s} {B.fmt(g[m])}")
            print(f"-> ours + {x}")
        missing = [f"{ar}_{be}" for ar, be in BENCHES if final_cfg(ar, be) is None]
        print("final method's settings (confirm/): " + ("found" if not missing else f"MISSING for {missing}"))
        print(f"runs: stage A {len(BENCHES) * 16}, stage B {len(BENCHES) * 27} plus up to {len(BENCHES) * 6} "
              f"extensions, evaluation {len(BENCHES) * len(CONFIRM)}")
        return
    if not a.report:
        main_run(x, a.lanes, extra)
    report(x)


if __name__ == "__main__":
    main()
