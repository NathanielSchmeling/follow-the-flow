"""
Did batching continual backprop's unit replacement change its results? (rl_matched_study.py, CBP arm)

Midway through the size-matched study, CBP's per-unit replacement loop was replaced by a batched version
(minatar_dqn.py, reset_units_batched; test_cbp_batched.py checks that both make the same replacements) and all 12 CBP
settings were rerun with it. The 9 settings that had finished with the loop were kept in rl_matched_cbp_loop/. Both
versions use the same seeds, so environment, initialization and exploration are identical; only the random draws of
the replacement weights (and the choice among units with tied utility) differ. This compares the two on the tuning
seeds, on the study's normalized scale:
  - per setting: combined / single / switching tuning score, loop vs batched;
  - per run (setting x game x seed): batched minus loop, with a 95% interval (no systematic change expected);
  - whether the loop runs would have selected a different CBP setting among these 9.

  python cbp_loop_check.py
"""
import os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_cheap_study as CH
import rl_matched_study as MS
import rescore as R

OLD = "rl_matched_cbp_loop"


def load(c, old):
    lab = MS.tag("cbp", c)
    if old:
        h = R.load_single(lambda g: os.path.join(OLD, "single", f"{lab}_{g}"), "cbp", MS.TUNE)
        z = R.load_switch(os.path.join(OLD, "switching", lab), "cbp", MS.TUNE)
    else:
        h = R.load_single(lambda g: MS.d_single("tune", lab, g), "cbp", MS.TUNE)
        z = R.load_switch(MS.d_switch("tune", lab), "cbp", MS.TUNE)
    return h, z


def score(h, z, base, RS, RZ):
    a = st.mean(CH.per_seed(h, RS, MS.GAMES, MS.TUNE, base[0]).values())
    b = st.mean(CH.per_seed(z, RZ, MS.SW, MS.TUNE, base[1]).values())
    return (a + b) / 2, a, b


def main():
    RS, RZ = CH.scale()
    base = CH.dqn_tune()
    rows, ds, dz = [], [], []
    print("CBP, loop vs batched replacement (tuning seeds 100-102; combined / single / switching, normalized)")
    for c in MS.grid("cbp", extend=False):
        old, new = load(c, True), load(c, False)
        if None in old or None in new:
            print(f"  {MS.tag('cbp', c):34s} loop runs not complete (stopped when the loop was replaced)")
            continue
        so, sn = score(*old, base, RS, RZ), score(*new, base, RS, RZ)
        rows.append((c, so, sn))
        print(f"  {MS.tag('cbp', c):34s} loop " + " ".join(f"{x:+.3f}" for x in so)
              + "   batched " + " ".join(f"{x:+.3f}" for x in sn) + f"   difference {sn[0] - so[0]:+.3f}")
        ds += [R.norm(new[0][g][s], g, RS) - R.norm(old[0][g][s], g, RS) for g in MS.GAMES for s in MS.TUNE]
        dz += [R.norm(new[1][g][s], g, RZ) - R.norm(old[1][g][s], g, RZ) for g in MS.SW for s in MS.TUNE]
    if not rows:
        print("no complete loop runs found in", OLD)
        return
    print(f"\n  per run, batched minus loop ({len(rows)} settings):")
    print(f"    single games  ({len(ds)} runs): {CH.fmt(ds)}")
    print(f"    switching     ({len(dz)} runs): {CH.fmt(dz)}")
    diffs = [sn[0] - so[0] for _, so, sn in rows]
    print(f"    per setting, combined score: mean {st.mean(diffs):+.3f}, mean absolute {st.mean(map(abs, diffs)):.3f}")
    bo = max(rows, key=lambda r: r[1][0])
    bn = max(rows, key=lambda r: r[2][0])
    print(f"  best of these {len(rows)} settings: loop {MS.tag('cbp', bo[0])}, batched {MS.tag('cbp', bn[0])}")
    sel = MS.select("cbp")
    print(f"  selected in the study (all 12 settings, batched): {MS.tag('cbp', sel[1]) if sel else '-'}")


if __name__ == "__main__":
    main()
