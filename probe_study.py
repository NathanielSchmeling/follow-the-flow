"""
Does our method keep its ability to learn, measured directly? (trainability probe, probe.py)

Why: late accuracy, the paper's metric, cannot separate keeping plasticity from other effects on three benchmarks --
label-shuffled CIFAR-10 (later tasks reuse features learned earlier), random-label MNIST (our method is near the
ceiling) -- and on convolutional random-label CIFAR-10 our method's accuracy declines slightly. The probe measures the
ability to learn directly: at 0%, 10%, 50% and 100% of training a copy of the learner is trained on random labels for
500 fresh images (10 passes); its score is the mean online accuracy over the passes. Retention = probe at the end minus
probe at the start (a freshly initialized network). Added after all earlier studies; nothing is tuned here.

RUNS (seeds 5-9, every method at its selected settings, with --probe; the main runs repeat the existing ones, which the
report checks):
  final                 our final method (confirm/)
  ours+sleaky           with Smooth-Leaky (swap_study.py's selection)
  ours+sleaky+er        with Smooth-Leaky and the effective-rank step (er_followup_study.py's selection)
  sleaky, l2er, adamo   the 2026 remedies (newbase_study.py's selections)
  established best      the re-tuned best established dense method of the benchmark (budget_study.py)
  cbp                   re-tuned continual backpropagation (budget_study.py)
A run that diverged has no probe after the divergence; those probes count as chance (10%).
READING (fixed before any run), separately for 'final' and for 'ours+sleaky+er':
  KEEPS PLASTICITY AT LEAST AS WELL AS EVERY DENSE METHOD = on every benchmark, its retention minus each dense
  method's retention (paired over seeds, 95% t-interval) is not significantly below zero;
  BETTER THAN EVERY DENSE METHOD = additionally every such interval lies above zero.
Also reported: probe scores at every point, retention pooled over benchmarks, and late accuracy against the existing
runs of the same seeds; and, as a SECONDARY measure, the metric of Lyle et al. (2023): the probe's training loss over its
last pass, with loss retention = loss at the start minus loss at the end (negative = plasticity lost), and the same two
readings computed on it. The primary readings above stay the ones on the probe score.

  python probe_study.py --plan
  python probe_study.py --lanes 8
  python probe_study.py --report
"""
import argparse, glob, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import newbase_study as N
import swap_study as S
import er_followup_study as E

ROOT = "probe"
SEEDS = [5, 6, 7, 8, 9]
BENCHES = B.BENCHES
POINTS = ["0", "0.1", "0.5", "1"]
OURS = ["final", "ours+sleaky", "ours+sleaky+er"]
DENSE_NEW = ["sleaky", "l2er", "adamo"]


def methods(arch, bench):
    """{name: (argv builder (seed, out) -> list, kind)}; kind: 'ours' or 'dense'"""
    out = {"final": (lambda s, o: S.command(arch, bench, "l2er", {}, s, o, ["--probe"]), "ours")}
    sl = S.b_best(arch, bench, "sleaky")
    if sl:
        out["ours+sleaky"] = (lambda s, o, c=sl[1]: S.command(arch, bench, "sleaky", c, s, o, ["--probe"]), "ours")
    se = E.b_best(arch, bench, "sl+er")
    if se:
        out["ours+sleaky+er"] = (lambda s, o, c=se[1]: E.arm_command(arch, bench, "sl+er", c, s, o, ["--probe"]), "ours")
    for m in DENSE_NEW:
        bb = N.b_best(arch, bench, m)
        if bb:
            out[m] = (lambda s, o, m=m, c=bb[1]: N.command(arch, bench, m, c, s, o, ["--probe"]), "dense")
    olds = []
    est = B.best_dense(arch, bench)
    if est:
        olds.append(est)
    if "cbp" in B.METHODS[arch] and "cbp" not in olds:
        olds.append("cbp")
    for m in olds:
        bb = B.b_best(arch, bench, m)
        if bb:
            out[f"{m} (re-tuned)"] = (lambda s, o, m=m, c=bb[1]: B.command(arch, bench, m, c, s, o, ["--probe"]), "dense")
    return out


def path(arch, bench, name, s):
    return os.path.join(ROOT, f"{arch}_{bench}", f"{name.replace(' ', '_').replace('(', '').replace(')', '')}__s{s}.json")


def log_of(out):
    return os.path.join("logs", "probe_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def crashed(out):
    if os.path.exists(out) or not os.path.exists(log_of(out)):
        return False
    with open(log_of(out)) as f:
        return "Traceback" in f.read()


def existing(arch, bench, name, s):
    """the earlier run of the same method and seed, for the check that the main run is repeated"""
    cell = f"{arch}_{bench}"
    pats = {"final": [os.path.join("confirm", cell, f"final_seed{s}.json")],
            "ours+sleaky": glob.glob(os.path.join("swap", cell, "confirm", f"ours+sleaky__*__s{s}.json"))}
    if name in DENSE_NEW:
        pats[name] = glob.glob(os.path.join("newbase", cell, "confirm", f"{name}__*__s{s}.json"))
    if name.endswith("(re-tuned)"):
        m = name.split()[0]
        pats[name] = glob.glob(os.path.join("budget", cell, "confirm", f"{m}__*__s{s}.json"))
    fs = [f for f in pats.get(name, []) if os.path.exists(f)]
    return fs[0] if fs else None


def late(acc):
    k = max(1, len(acc) // 10)
    return 100 * st.mean(acc[-k:])


# ------------------------------------------------------------------------------------------------ running
def jobs():
    out = []
    for a, b in BENCHES:
        for name, (mk, _) in methods(a, b).items():
            for s in SEEDS:
                p = path(a, b, name, s)
                out.append((f"{a} {b} {name} seed {s}", mk(s, p), p))
    return out


def run(job):
    label, argv, out = job
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(argv, stdout=f, stderr=subprocess.STDOUT)
    msg = f"FAILED (exit {rc}), see {log_of(out)}" if rc else f"done in {(time.time() - t0) / 60:.1f} min"
    print(f"  {label}: {msg}", flush=True)


def plan():
    total = 0
    for a, b in BENCHES:
        ms = methods(a, b)
        total += len(ms) * len(SEEDS)
        print(f"  {a} {b}: " + ", ".join(ms))
    print(f"runs: {total} (seeds 5-9)")
    missing = [f"{a}_{b}" for a, b in BENCHES if len(methods(a, b)) < 7]
    print("earlier studies' selections (swap/, erfollow/, newbase/, budget/): "
          + ("found" if not missing else f"INCOMPLETE for {missing}"))


# ------------------------------------------------------------------------------------------------ report
def load(arch, bench, name):
    v = {}
    for s in SEEDS:
        p = path(arch, bench, name, s)
        if os.path.exists(p):
            r = json.load(open(p))
            v[s] = r
    return v if len(v) == len(SEEDS) else None


def pscore(r, pt):
    return 100 * r.get("probe", {}).get(pt, 0.1)       # missing (diverged) = chance


def ploss(r, pt):
    """the probe's loss over its last pass; missing (diverged) = the loss of chance-level guessing, ln 10"""
    c = r.get("probe_loss", {}).get(pt)
    return c[-1] if c else 2.302585


def report():
    verdict = {o: [] for o in OURS}
    verdict_loss = {o: [] for o in OURS}
    pooled = {}
    for a, b in BENCHES:
        ms = methods(a, b)
        R = {n: load(a, b, n) for n in ms}
        print(f"\n[{a.upper()} {b}]  probe score (mean accuracy over 10 passes on 500 random labels, %)")
        print(f"  {'method':26s}" + "".join(f"{('at ' + p):>9s}" for p in ["0%", "10%", "50%", "100%"])
              + f"{'retention':>11s}{'late acc':>10s}  check vs earlier run")
        ret, lret = {}, {}
        for n, v in R.items():
            if v is None:
                print(f"  {n:26s} not complete")
                continue
            sc = {pt: st.mean(pscore(v[s], pt) for s in SEEDS) for pt in POINTS}
            ret[n] = {s: pscore(v[s], "1") - pscore(v[s], "0") for s in SEEDS}
            lret[n] = {s: ploss(v[s], "0") - ploss(v[s], "1") for s in SEEDS}
            lt = st.mean(late(v[s]["acc"]) for s in SEEDS)
            diffs = []
            for s in SEEDS:
                e = existing(a, b, n, s)
                if e:
                    diffs.append(abs(late(json.load(open(e))["acc"]) - late(v[s]["acc"])))
            chk = f"max |diff| {max(diffs):.2f} ({len(diffs)} runs)" if diffs else "-"
            div = sum(1 for s in SEEDS if len(v[s].get("probe", {})) < len(POINTS))
            print(f"  {n:26s}" + "".join(f"{sc[p]:9.1f}" for p in POINTS) + f"{st.mean(ret[n].values()):+11.1f}"
                  f"{lt:10.2f}  {chk}" + (f"  ({div} diverged: later probes at chance)" if div else "")
                  + f"   [Lyle: probe loss {st.mean(ploss(v[s], '0') for s in SEEDS):.3f} -> "
                  f"{st.mean(ploss(v[s], '1') for s in SEEDS):.3f}]")
            pooled.setdefault(n, []).extend(ret[n][s] for s in SEEDS)
        for o in OURS:
            if o not in ret:
                continue
            print(f"  {o} retention minus each dense method's:")
            for n, (_, kind) in ms.items():
                if kind != "dense" or n not in ret:
                    continue
                d = [ret[o][s] - ret[n][s] for s in SEEDS]
                lo, hi = B.interval(d)
                verdict[o].append((f"{a} {b}", n, lo, hi))
                dl = [lret[o][s] - lret[n][s] for s in SEEDS]
                verdict_loss[o].append((f"{a} {b}", n) + tuple(B.interval(dl)))
                print(f"    vs {n:22s} {B.fmt(d)}   [Lyle loss retention: {B.fmt(dl)}]")
    print("\nRETENTION pooled over benchmarks (probe at the end minus at the start, points)")
    for n, v in pooled.items():
        print(f"  {n:26s} {st.mean(v):+6.1f}  ({len(v)} runs)")
    print("\nREADING")
    for label, V in (("probe score (primary)", verdict), ("Lyle et al. loss (secondary)", verdict_loss)):
        print(f" on the {label}:")
        _reading(V)


def _reading(verdict):
    for o in OURS:
        rows = verdict[o]
        if len(rows) == 0:
            continue
        below = [f"{c} vs {n}" for c, n, lo, hi in rows if hi < 0]
        notabove = [f"{c} vs {n}" for c, n, lo, hi in rows if lo <= 0]
        if o in ("final", "ours+sleaky+er"):
            print(f"  {o}: " + ("KEEPS PLASTICITY AT LEAST AS WELL AS EVERY DENSE METHOD" if not below else
                                "does not keep plasticity as well as every dense method (significantly below: "
                                + "; ".join(below) + ")")
                  + ("; BETTER THAN EVERY DENSE METHOD" if not notabove and not below else ""))
        else:
            print(f"  {o} (reported only): significantly below on {len(below)} of {len(rows)} comparisons")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan()
        return
    if not a.report:
        js = jobs()
        bad = [j for j in js if crashed(j[2])]
        todo = [j for j in js if not os.path.exists(j[2]) and j not in bad]
        print(f"PROBE STUDY: {len(js)} runs, {len(js) - len(todo) - len(bad)} done, {len(bad)} crashed (not retried), "
              f"{len(todo)} to go", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(run, todo))
    report()


if __name__ == "__main__":
    main()
