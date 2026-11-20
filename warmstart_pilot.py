"""
Warm-start pilot: can a network keep training as data accumulates without falling behind
retraining from scratch?  CIFAR-10 in 10 chunks of 4,000 images; after each chunk, 30 epochs on
all data so far; test on 10k held-out images.  Seeds 0-2 (stacked, warmstart.py).

  python warmstart_pilot.py            # all 8 methods, resumable
  python warmstart_pilot.py --report

Go-ahead rule, written before the runs:
  plain warm-starting ("warm") ends at least 1 point below retraining from scratch ("fresh") on
  test accuracy after the last chunk, on average and on at least 2 of 3 seeds. Otherwise the
  warm-start penalty does not appear in this setup and the comparisons below mean little.
Main questions: does flow (sparse, warm, rewired) close the gap to "fresh"? does it beat
shrink-and-perturb ("snp"), the standard fix? is it rewiring or sparsity (vs "static")?
"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "warmstart"
METHODS = ["fresh", "warm", "snp", "flow", "flow-fresh", "static", "fresh-small", "warm-small",
           "snp-small", "flow-snp", "flow-pulse", "flow-forage", "static-snp"]   # last five: combinations
SEEDS = [0, 1, 2]


def path(m, s):
    return os.path.join(OUT, f"{m}_seed{s}.json")


def run(m, seeds, extra):
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", f"warmstart_{m}.txt")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(HERE, "warmstart.py"), "--method", m,
                              "--seeds", *map(str, seeds), "--out_dir", OUT, "--verbose"] + extra,
                             stdout=f, stderr=subprocess.STDOUT)
    return f"done in {(time.time() - t0) / 60:.1f} min" if rc == 0 else f"FAILED (exit {rc}), see {log}"


def report():
    R = {m: {s: json.load(open(path(m, s))) for s in SEEDS if os.path.exists(path(m, s))} for m in METHODS}
    R = {m: v for m, v in R.items() if v}
    if not R:
        print("no results yet")
        return
    nch = len(next(iter(next(iter(R.values())).values()))["test"])
    print("\nTest accuracy (%) after each chunk, mean of seeds:")
    print("  " + "method".ljust(12) + "".join(f"{i + 1:>7d}" for i in range(nch)) + "   weights")
    for m, runs in R.items():
        v = list(runs.values())
        row = [st.mean(r["test"][i] for r in v) for i in range(nch)]
        w = v[0]["width"]
        d = v[0]["density"]
        nw = d * (3072 * w + 2 * w * w) + 10 * w + 3 * w + 10
        print("  " + m.ljust(12) + "".join(f"{x:7.2f}" for x in row) + f"   {nw / 1000:6.0f}k")

    def cmp(a, b, label):
        if a in R and b in R:
            ss = sorted(set(R[a]) & set(R[b]))
            d = [R[a][s]["test"][-1] - R[b][s]["test"][-1] for s in ss]
            print(f"  {a:11s} - {b:11s} {st.mean(d):+6.2f}, better on {sum(x > 0 for x in d)}/{len(d)}   [{label}]")
            return d
    print("\nAfter the last chunk, paired by seed:")
    d = cmp("warm", "fresh", "go-ahead: the warm-start penalty (should be <= -1)")
    if d is not None:
        ok = st.mean(d) <= -1 and sum(x < 0 for x in d) >= 2
        print(f"  GO-AHEAD RULE: {'PASSED - warm-starting falls behind here' if ok else 'FAILED - no clear warm-start penalty'}")
    cmp("snp", "fresh", "standard fix vs retraining")
    cmp("flow", "fresh", "flow warm vs dense retraining (10x the weights)")
    cmp("flow", "warm", "flow vs plain warm start (dense, 10x weights)")
    cmp("flow", "snp", "flow vs the standard fix")
    cmp("flow", "flow-fresh", "flow warm vs retraining the same sparse net")
    cmp("flow", "static", "rewiring vs sparsity alone")
    cmp("flow", "warm-small", "flow vs size-matched dense warm start")
    cmp("flow", "fresh-small", "flow vs size-matched dense retraining")
    cmp("warm-small", "fresh-small", "warm-start penalty at small size")
    print("\nCombinations (fungal foraging response), after the last chunk:")
    for m in ("flow-forage", "flow-pulse", "flow-snp"):
        cmp(m, "fresh", f"{m} vs dense retraining (10x the weights): match = the practical claim")
        cmp(m, "snp", f"{m} vs the standard fix on the 10x dense net")
        cmp(m, "flow-fresh", f"{m} vs retraining the same sparse net")
    cmp("flow-snp", "static-snp", "rewiring's contribution, both with shrink-and-perturb")
    cmp("flow-snp", "snp-small", "flow+snp vs size-matched dense snp")
    cmp("flow-pulse", "flow-snp", "the exploration burst's contribution")
    cmp("flow-forage", "flow-pulse", "selective (flow-ranked) vs uniform shrinking")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        jobs = [(m, [s for s in SEEDS if not os.path.exists(path(m, s))]) for m in METHODS]
        jobs = [j for j in jobs if j[1]]
        print(f"{len(jobs)} processes to run: " + ", ".join(m for m, _ in jobs), flush=True)

        def one(j):
            print(f"  {j[0]} seeds {j[1]}: {run(*j, extra)}", flush=True)
        with ThreadPoolExecutor(max(1, a.parallel)) as ex:
            list(ex.map(one, jobs))
    report()


if __name__ == "__main__":
    main()
