"""
Evaluates the settings that the normalized scale (rescore.py) would have selected where it differs from the original
selection, so that the re-scored comparisons rest on runs rather than on the tuning seeds alone.

The selections (from rescore.py's tuning section; fixed before any run):
  periodic resets            every 400k updates   (was 200k; also the combined-score competitor selection)
  flow rewiring alone        turnover 0.05        (was 0.2)
  original full method       turnover 0.05, unit-reset rate 1.6e-5  (was 0.1, 1.6e-4)
  full2 + full resets        every 400k           (was 200k)
  triggered replacement      last two layers, anchor 1e-4, margin 0  (was the output layer only)
  evidence-gated twin        refresh 200k, margin 0.1  (was 100k, margin 0)
Each is run on evaluation seeds 0-4 in the single-game setting and, where the study used it, the switching setting
(flow was not run when switching). Reported on rescore.py's scale (fixed from the original studies; scores can exceed
1), next to the original selection, and against L2 toward init and periodic resets; the pre-registered gates are read
again with the new selections. Nothing else changes.

  python rl_reselect.py --lanes 4
  python rl_reselect.py --report
"""
import argparse, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_compare as RC
import rl_reset_combo_study as X
import rl_trigger_study as T
import rescore as R

ROOT = "rl_reselect"
SEEDS = RC.EVAL_SEEDS
NF = [g for g in R.SW_GAMES if g != "freeway"]


def selections():
    """label -> (method, new setting, switching too?, original single arm label, original switching arm label)"""
    base = X.base_cfg()
    return {
        "reset": ("reset", {"reset_every": 400_000}, True, "reset", "reset"),
        "flow": ("flow", {"zeta": 0.05}, False, "flow", None),
        "full": ("full", {"zeta": 0.05, "unit_reset_rate": 1.6e-5}, True, "full", "full"),
        "combo": ("full2", dict(base, full_reset_every=400_000), True, "combo: + full resets", "combo: + full resets"),
        "trigger": ("full2", dict(base, layer_reset=2, anchor_l2=1e-4, probe_margin=0.0), True, "trigger: main",
                    "trigger: main"),
        "twin": ("full2", dict(base, twin="gated", twin_refresh=200_000, twin_margin=0.1), True, "twin: main",
                 "twin: main"),
    }


def h_dir(lab, g):
    return os.path.join(ROOT, "single", f"{lab}_{g}")


def s_dir(lab):
    return os.path.join(ROOT, "switching", lab)


def run_all(a, extra):
    jobs = []
    for lab, (m, c, sw, _, _) in selections().items():
        jobs.append(T.h_job(f"reselect single {lab}", m, c, SEEDS, lambda g, lab=lab: h_dir(lab, g),
                            os.path.join(ROOT, "single", f"{lab}_{{game}}")))
        if sw:
            jobs.append(T.s_job(f"reselect switching {lab}", m, c, SEEDS, s_dir(lab)))
    RC.run_all(jobs, min(a.lanes, RC.EVAL_LANES_MAX), extra, "RE-SELECTED SETTINGS (seeds 0-4)")


def report():
    S = {k: R.load_single(*v) for k, v in R.single_arms().items()}
    S = {k: v for k, v in S.items() if v is not None}
    Z = {k: R.load_switch(*v) for k, v in R.switch_arms().items()}
    Z = {k: v for k, v in Z.items() if v is not None}
    RS, RZ = R.refs(S, R.GAMES), R.refs(Z, R.SW_GAMES)
    NS = {lab: R.load_single(lambda g, lab=lab: h_dir(lab, g), m) for lab, (m, *_r) in selections().items()}
    NZ = {lab: R.load_switch(s_dir(lab), m) for lab, (m, c, sw, *_r) in selections().items() if sw}
    print("RE-SELECTED SETTINGS (seeds 0-4), on rescore.py's scale; original selection in brackets")
    print("  single games:      breakout  space_inv  asterix   mean     [orig mean]   vs L2 init                       "
          "vs periodic resets (orig)")
    for lab, (m, c, sw, o1, o2) in selections().items():
        v = NS.get(lab)
        if v is None:
            print(f"    {lab:9s} not complete")
            continue
        per, mean = R.profile(v, RS, R.GAMES)
        orig = R.profile(S[o1], RS, R.GAMES)[1] if o1 in S else float("nan")
        print(f"    {lab:9s} " + "".join(f"{per[g]:10.3f}" for g in R.GAMES) + f"  {mean:6.3f}   [{orig:6.3f}]   "
              f"{R.fmt(R.diff(v, S['l2init'], RS, R.GAMES))}   {R.fmt(R.diff(v, S['reset'], RS, R.GAMES))}")
    print("  switching, mean over games without Freeway [orig];  vs L2 init and vs periodic resets (orig), without Freeway:")
    for lab, (m, c, sw, o1, o2) in selections().items():
        if not sw:
            continue
        v = NZ.get(lab)
        if v is None:
            print(f"    {lab:9s} not complete")
            continue
        mean = R.profile(v, RZ, NF)[1]
        orig = R.profile(Z[o2], RZ, NF)[1] if o2 in Z else float("nan")
        print(f"    {lab:9s} {mean:6.3f} [{orig:6.3f}]   vs L2 init {R.fmt(R.diff(v, Z['l2init'], RZ, NF))}   "
              f"vs resets {R.fmt(R.diff(v, Z['reset'], RZ, NF))}")
    if NS.get("reset") is not None and NZ.get("reset") is not None:
        print("  periodic resets at the new selection as the competitor:")
        for lab in ("full", "combo", "trigger", "twin"):
            if NS.get(lab) is not None:
                print(f"    {lab:9s} single vs new resets {R.fmt(R.diff(NS[lab], NS['reset'], RS, R.GAMES))}")
            if NZ.get(lab) is not None:
                print(f"    {lab:9s} switching vs new resets {R.fmt(R.diff(NZ[lab], NZ['reset'], RZ, NF))}")
    print("\nGATES with the new selections (normalized; switching without Freeway; competitors: L2 toward init, and "
          "periodic resets at the better of the two selections in that setting)")

    def best_reset(setting):
        if setting == "single":
            c = [S["reset"]] + ([NS["reset"]] if NS.get("reset") else [])
            return max(c, key=lambda v: R.profile(v, RS, R.GAMES)[1])
        c = [Z["reset"]] + ([NZ["reset"]] if NZ.get("reset") else [])
        return max(c, key=lambda v: R.profile(v, RZ, NF)[1])
    rows = [("comparison: full beats L2 init (single)", NS.get("full"), S["l2init"], "s", "above"),
            ("combo (a): beats resets (switching)", NZ.get("combo"), best_reset("z"), "z", "above"),
            ("combo (b): not worse than L2 init (single)", NS.get("combo"), S["l2init"], "s", "not below"),
            ("trigger (a): beats resets (switching)", NZ.get("trigger"), best_reset("z"), "z", "above"),
            ("trigger (a): beats L2 init (switching)", NZ.get("trigger"), Z["l2init"], "z", "above"),
            ("trigger (b): not worse than L2 init (single)", NS.get("trigger"), S["l2init"], "s", "not below"),
            ("twin (a): beats resets (switching)", NZ.get("twin"), best_reset("z"), "z", "above"),
            ("twin (a): beats L2 init (switching)", NZ.get("twin"), Z["l2init"], "z", "above"),
            ("twin (b): not worse than L2 init (single)", NS.get("twin"), S["l2init"], "s", "not below")]
    for lab, a, b, setting, need in rows:
        if a is None:
            continue
        r = R.diff(a, b, RS, R.GAMES) if setting == "s" else R.diff(a, b, RZ, NF)
        ok = r[1] > 0 if need == "above" else r[2] >= 0
        print(f"  {lab:46s} {R.fmt(r)}  -> {'met' if ok else 'not met'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not a.report:
        run_all(a, extra)
    report()


if __name__ == "__main__":
    main()
