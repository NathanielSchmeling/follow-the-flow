"""
Stopping check for the one comparison settled by replication (added after probe_rep2_study.py; no new runs).

Ours + Smooth-Leaky + effective rank against Smooth-Leaky on convolutional random-label CIFAR-10, probe at the end of
training, over every seed of the three studies that ran it: probe_end_study.py (15-19), probe_rep_study.py (20-29) and
probe_rep2_study.py (30-49). Because the second replication was run after the first left the loss unresolved, this
checks that the conclusion does not depend on when we stopped: per study and over all 35 seeds, how many seeds ours wins
and the exact two-sided sign test, on the probe score and on the probe loss. A diverged run counts at chance.

  python probe_pooled.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import budget_study as B
import probe_study as P
from probe_rep2_study import sign_test

CELL = ("cnn", "rlcifar")
STUDIES = [("probe_end_study (15-19)", range(15, 20)), ("probe_rep_study (20-29)", range(20, 30)),
           ("probe_rep2_study (30-49)", range(30, 50))]
OURS, THEIRS = "ours+sleaky+er", "sleaky"


def diffs(seeds):
    o = {s: json.load(open(P.path(*CELL, OURS, s))) for s in seeds}
    d = {s: json.load(open(P.path(*CELL, THEIRS, s))) for s in seeds}
    score = [P.pscore(o[s], "1") - P.pscore(d[s], "1") for s in seeds]     # positive = ours more trainable
    loss = [P.ploss(d[s], "1") - P.ploss(o[s], "1") for s in seeds]       # positive = ours more trainable
    div = sum(1 for s in seeds if "1" not in d[s].get("probe", {}))
    return score, loss, div


def main():
    missing = [(n, s) for _, ss in STUDIES for s in ss for n in (OURS, THEIRS) if not os.path.exists(P.path(*CELL, n, s))]
    if missing:
        print(f"missing {len(missing)} result files, e.g. {P.path(*CELL, *missing[0])}")
        return
    print("CNN random-label CIFAR-10, probe at the end of training: ours + Smooth-Leaky + ER minus Smooth-Leaky")
    print("(positive = ours more trainable; sign test = seeds ours wins / seeds not tied, exact two-sided)\n")
    all_s, all_l, all_div = [], [], 0
    for name, ss in STUDIES:
        sc, lo, div = diffs(list(ss))
        all_s += sc; all_l += lo; all_div += div
        for label, d in (("score", sc), ("loss ", lo)):
            w, n, p = sign_test(d)
            print(f"  {name:26s} {label} {B.fmt(d):46s} sign {w}/{n}, p = {p:.2g}")
        print(f"  {'':26s} Smooth-Leaky diverged on {div} of {len(ss)} seeds\n")
    for label, d in (("score", all_s), ("loss ", all_l)):
        w, n, p = sign_test(d)
        print(f"  {'ALL 35 SEEDS (15-49)':26s} {label} {B.fmt(d):46s} sign {w}/{n}, p = {p:.2g}")
    print(f"  {'':26s} Smooth-Leaky diverged on {all_div} of 35 seeds")


if __name__ == "__main__":
    main()
