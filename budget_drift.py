"""
How far the number of live connections drifts from the budget during a run (review: "fixed weight budget" under unit
resets). Unit resets redraw a unit's incoming connections at density d, so a layer's connection count is kept only in
expectation; rewiring itself keeps it exactly. Every run recorded each sparse layer's density after every task; this
reads those records (no runs) for our method (confirmation, seeds 5-9) and the extended version (seeds 10-14).

Reports per benchmark: the target density, the density of the sparse layers (weighted by layer size) after the first
and the last task, the largest deviation from the target over the run, and what the end-of-run deviation means in weights
relative to the whole network's budget.

  python budget_drift.py
"""
import json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BENCHES = [("mlp", "pmnist"), ("mlp", "rlmnist"), ("mlp", "lpcifar"), ("cnn", "lpcifar"), ("cnn", "rlcifar")]
IN_DIM = {"pmnist": 784, "rlmnist": 784, "lpcifar": 3072}


def runs(a, b):
    out = {}
    out["ours"] = [os.path.join("confirm", f"{a}_{b}", f"final_seed{s}.json") for s in range(5, 10)]
    try:
        import er_followup_study as E
        out["extended"] = [E.cpath(a, b, "sl+er", s) for s in range(10, 15)]
    except Exception:
        pass
    return out


def layer_sizes(a, b, r, nlayers):
    if a == "mlp":
        w = r.get("width", 256)
        return [IN_DIM[b] * w] + [w * w] * (nlayers - 1)
    return None                                            # CNN: weight by layer only if sizes are known; else plain mean


def summary(paths, a, b):
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        D = r.get("dens") or []
        if not D:
            continue
        D = [list(d.values()) if isinstance(d, dict) else list(d) for d in D]
        sizes = layer_sizes(a, b, r, len(D[0])) or [1] * len(D[0])
        tot = sum(sizes)
        series = [sum(x * s for x, s in zip(d, sizes)) / tot for d in D]
        target = r.get("density", 0.1)
        sparse_weights = target * tot if a == "mlp" else None
        rows.append(dict(target=target, first=series[0], last=series[-1],
                         maxdev=max(abs(x - target) for x in series) / target,
                         lastdev=(series[-1] - target) / target,
                         per_layer_last=[round(x, 4) for x in D[-1]],
                         extra_weights=(series[-1] - target) * tot if a == "mlp" else None,
                         n_params=r.get("n_params")))
    return rows


def main():
    print("LIVE-CONNECTION DRIFT (sparse layers; density weighted by layer size for the MLPs, plain mean for the CNN)")
    for a, b in BENCHES:
        for name, paths in runs(a, b).items():
            rows = summary(paths, a, b)
            if not rows:
                print(f"  {a} {b} {name}: no density records found")
                continue
            msg = (f"  {a} {b:8s} {name:9s} target {rows[0]['target']:.3f}  after task 1 "
                   f"{st.mean(x['first'] for x in rows):.4f}  at the end {st.mean(x['last'] for x in rows):.4f}  "
                   f"end deviation {100 * st.mean(x['lastdev'] for x in rows):+.2f}% "
                   f"(seeds {', '.join(f'{100 * x['lastdev']:+.2f}' for x in rows)})  "
                   f"largest deviation in a run {100 * max(x['maxdev'] for x in rows):.2f}%")
            if rows[0]["extra_weights"] is not None:
                msg += f"  = {st.mean(x['extra_weights'] for x in rows):+.0f} weights"
            print(msg)
            print(f"      per layer at the end (seed {5 if name == 'ours' else 10}): {rows[0]['per_layer_last']}")


if __name__ == "__main__":
    main()
