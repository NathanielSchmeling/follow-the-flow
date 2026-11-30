"""
What does periodic rewiring itself add? (pre-registered here, before any of its runs; after exact_confirm_study.py and a
review that asked how much of the probe and accuracy advantage comes from the wide sparse network rather than rewiring.)

exact_confirm_study.py's "static" arm differs from our method in two ways at once: no periodic rewiring AND a random
post-reset correction. This study adds the arms that separate them, and the missing control of the extended version,
all on the fresh seeds 60-64, every run with the probe, every setting at the version's selection (nothing re-tuned):
  ours-norewire   our method with turnover zeta = 0: no periodic rewiring, the post-reset correction still by flow
  ext-norewire    the extended version with zeta = 0: the same for it
  ext-static      the extended version with the fixed-mask method: no periodic rewiring, random correction
  5 benchmarks x 3 arms x 5 seeds = 75 runs; the other arms are reused from exact_confirm/ on the same seeds.
With zeta = 0 and an exact budget after every step, rewiring withdraws and regrows nothing; only the correction acts.
READINGS (fixed now; paired 95% t-intervals per benchmark, hierarchical bootstrap pooled; uncorrected):
  P1  periodic rewiring, correction held at flow: ours minus ours-norewire and ext minus ext-norewire, probe score
      (primary) and final accuracy, per benchmark and pooled.
  P2  the extended version without periodic rewiring against the dense methods: does ext-norewire also have a higher
      probe score than every dense method run on these seeds (the 23 comparisons of exact_confirm_study.py R4)?
  P3  the correction rule with no periodic rewiring: ours-norewire minus static and ext-norewire minus ext-static.
  Also reported: the architecture step, static minus the best established and the best overall dense method.
Whatever comes out is reported; no method is changed on the basis of these seeds.

  python exact_rewire_control.py --plan
  python exact_rewire_control.py --lanes 8
  python exact_rewire_control.py --report
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import stats_extra as SX
import exact_confirm_study as C

ROOT = "exact_rewire"
SEEDS = C.EVAL
BENCHES = C.BENCHES
ARMS = ["ours-norewire", "ext-norewire", "ext-static"]


def ext_knobs(a, b):
    e = C.sel_ext(a, b)
    if e is None:
        sys.exit("exact_confirm/: the extended version's tuning is not complete")
    return dict(e[1])


def command(a, b, arm, seed, out):
    if arm == "ours-norewire":
        return C.ours_argv(a, b, dict(C.selected_base(a, b), zeta=0.0), seed, out, C.PROBE)
    if arm == "ext-norewire":
        return C.ext_argv(a, b, dict(ext_knobs(a, b), zeta=0.0), seed, out, C.PROBE)
    return C.with_method(C.ext_argv(a, b, ext_knobs(a, b), seed, out, C.PROBE), "static")


def path(a, b, arm, s):
    return os.path.join(ROOT, f"{a}_{b}", f"{arm}__s{s}.json")


def log_of(out):
    return os.path.join("logs", "xrew_" + out.replace(os.sep, "_").replace(".json", ".txt"))


def run(job):
    a, b, arm, s, out = job
    if os.path.exists(out):
        return "skipped (done)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    t0 = time.time()
    with open(log_of(out), "w") as f:
        rc = subprocess.call(command(a, b, arm, s, out), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(out):
        return f"FAILED (exit {rc}), see {log_of(out)}"
    return f"done in {(time.time() - t0) / 60:.1f} min, final {B.final_of(out):.2f}%"


def jobs():
    return [(a, b, arm, s, path(a, b, arm, s)) for a, b in BENCHES for arm in ARMS for s in SEEDS]


def load(a, b, arm):
    if arm in ARMS:
        ps = [path(a, b, arm, s) for s in SEEDS]
        return [json.load(open(p)) for p in ps] if all(os.path.exists(p) for p in ps) else None
    return C.load(a, b, arm)


def report():
    print("REWIRING CONTROL (fresh seeds 60-64; probe score primary, final accuracy secondary)")
    R, bad = {}, []
    for a, b in BENCHES:
        names = ["ours", "ext", "static"] + ARMS + [n for n in C.eval_methods(a, b) if n.startswith("dense:")]
        R[(a, b)] = {n: load(a, b, n) for n in names}
        for arm in ARMS:
            for s, r in zip(SEEDS, R[(a, b)][arm] or []):
                if r.get("live") is None or r["live"] != r.get("budget"):
                    bad.append(f"{a} {b} {arm} seed {s}")
        print(f"\n[{a.upper()} {b}]  " + "  ".join(
            f"{n} {st.mean(C._final(r) for r in rs):.2f}/{st.mean(C.pscore(r) for r in rs):.1f}"
            for n, rs in R[(a, b)].items() if rs and not n.startswith("dense:")) + "   (final % / probe score)")

    def diff(a, b, x, y, f):
        rx, ry = R[(a, b)].get(x), R[(a, b)].get(y)
        return None if rx is None or ry is None else [f(p) - f(q) for p, q in zip(rx, ry)]

    def block(title, x, y):
        print(f"\n{title}")
        for f, name in ((C.pscore, "probe score"), (C._final, "final accuracy")):
            per = {}
            for a, b in BENCHES:
                d = diff(a, b, x, y, f)
                if d is not None:
                    per[f"{a} {b}"] = d
                    print(f"  {name:14s} {a} {b:8s} {B.fmt(d)}")
            if len(per) == len(BENCHES):
                print(f"  {name:14s} POOLED {SX.fmt(per)}")

    block("P1: periodic rewiring, correction held at flow -- ours minus ours-norewire", "ours", "ours-norewire")
    block("P1: periodic rewiring, correction held at flow -- ext minus ext-norewire", "ext", "ext-norewire")
    block("P3: the correction rule without periodic rewiring -- ours-norewire minus static (flow vs random)",
          "ours-norewire", "static")
    block("P3: the correction rule without periodic rewiring -- ext-norewire minus ext-static (flow vs random)",
          "ext-norewire", "ext-static")

    print("\nP2: each arm against every dense method run on these seeds (probe score; 23 comparisons)")
    for arm in ("ext", "ext-norewire", "ext-static", "ours", "ours-norewire", "static"):
        n_ok, n_cmp, miss = 0, 0, []
        for a, b in BENCHES:
            for n in R[(a, b)]:
                if not n.startswith("dense:"):
                    continue
                d = diff(a, b, arm, n, C.pscore)
                if d is None:
                    continue
                n_cmp += 1
                if C.sig_above(d):
                    n_ok += 1
                else:
                    miss.append(f"{b} vs {n[6:]}")
        print(f"  {arm:14s} higher than the dense method in {n_ok} of {n_cmp}"
              + (f"; not shown: {', '.join(miss)}" if miss else ""))

    print("\nArchitecture step: static (sparse, same units and weights, no periodic rewiring) minus dense")
    for a, b in BENCHES:
        _, bd = C.dense_set(a, b)
        est = f"dense:{C.B.best_dense(a, b)}"
        for ref in (est, bd):
            ds = diff(a, b, "static", ref, C.pscore)
            dacc = diff(a, b, "static", ref, C._final)
            if ds is not None:
                print(f"  {a} {b:8s} vs {ref[6:]:8s} probe {B.fmt(ds):44s} accuracy {B.fmt(dacc)}")
    print("\nBUDGET CHECK: " + ("every run ends exactly at its budget" if not bad else "MISMATCH: " + "; ".join(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for arm in ARMS:
            argv = command("mlp", "pmnist", arm, 60, "PLAN.json")
            print(f"  {arm:14s}: " + " ".join(os.path.basename(t) if t.endswith(".py") else t for t in argv[1:]))
        print(f"  runs: {len(jobs())}")
        return
    if not a.report:
        js = jobs()
        todo = [j for j in js if not os.path.exists(j[4])]
        print(f"REWIRING CONTROL: {len(js)} runs, {len(js) - len(todo)} done, {len(todo)} to go", flush=True)
        n = [0]

        def one(j):
            msg = run(j)
            n[0] += 1
            print(f"  [{n[0]}/{len(todo)}] {j[0]} {j[1]} {j[2]} seed {j[3]}: {msg}", flush=True)
        with ThreadPoolExecutor(a.lanes) as ex:
            list(ex.map(one, todo))
    report()


if __name__ == "__main__":
    main()
