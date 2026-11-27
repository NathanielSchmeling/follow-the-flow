"""
Data for the paper's figures and tables from the exact-budget confirmation (exact_confirm_study.py, seeds 60-64).
No runs: reads exact_confirm/*/eval and writes figures_data/exact_data.json with, per benchmark and arm, the per-seed
final accuracy, probe score and probe loss, run time (minutes), the last density record, and the mean learning curve (online accuracy per task, over seeds).

  python make_exact_data.py
"""
import json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_confirm_study as C

OUT = os.path.join("figures_data", "exact_data.json")


def main():
    D = {}
    for a, b in C.BENCHES:
        cell = {"best_dense": None, "best_established": None, "arms": {}}
        _, bd = C.dense_set(a, b)
        cell["best_dense"] = bd
        est = C.B.best_dense(a, b)
        cell["best_established"] = f"dense:{est}" if est else None
        for name in C.eval_methods(a, b):
            rs = C.load(a, b, name)
            if rs is None:
                continue
            curves = [r["acc"] for r in rs]
            n = min(len(c) for c in curves)
            cell["arms"][name] = dict(
                final=[C._final(r) for r in rs],
                probe_score=[C.pscore(r) for r in rs],
                probe_loss=[C.ploss(r) for r in rs],
                minutes=[r.get("minutes") for r in rs],
                dens_last=[(r.get("dens") or [None])[-1] for r in rs],
                curve=[100 * st.mean(c[i] for c in curves) for i in range(n)])
        D[f"{a}_{b}"] = cell
        print(f"  {a} {b}: {len(cell['arms'])} arms")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(D, open(OUT, "w"))
    print(f"wrote {OUT} ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    main()
