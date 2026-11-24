"""Data for the learning-curves figure: online accuracy over the task sequence (mean of 5 seeds, 10-task moving
average) for each method and MLP benchmark, from the raw run files. Writes curves_data.json; the figure itself is drawn
by make_figures_icml.py (which typesets its text with pdflatex in Times, as ICML requires).
Run from the folder that holds study/ and study2/:  python make_curves_icml.py"""
import json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study2 as S


def runs(bench, name):
    c = S.best(bench, name)
    return [json.load(open(S.final_file(bench, name, c, s))) for s in range(5)
            if os.path.exists(S.final_file(bench, name, c, s))]


def smooth(a, k=10):
    return [st.mean(a[max(0, i - k + 1):i + 1]) for i in range(len(a))]


best = {"pmnist": "snp", "rlmnist": "l2init", "lpcifar": "cbp"}
out = {}
for bench in ["pmnist", "rlmnist", "lpcifar"]:
    out[bench] = {}
    for name in ["bp", best[bench], "recipe", "flow", "cbp-full"]:
        R = runs(bench, name)
        cs = [smooth([x * 100 for x in r["acc"]]) for r in R]
        L = min(len(c) for c in cs)
        out[bench][name] = {"seeds": len(R), "mean": [round(st.mean(c[i] for c in cs), 3) for i in range(L)]}
    out[bench]["best"] = best[bench]
json.dump(out, open("curves_data.json", "w"))
print("wrote curves_data.json:", {b: {n: v["seeds"] for n, v in d.items() if isinstance(v, dict)} for b, d in out.items()})
