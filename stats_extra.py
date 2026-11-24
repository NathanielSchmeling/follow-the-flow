"""
Statistics added after review (no runs): pooled effects that respect the benchmark structure.

hboot(d)   d = {benchmark: [paired difference per seed]}. Hierarchical bootstrap: resample benchmarks with replacement,
           then seeds within each resampled benchmark, and take the mean over all resampled pairs. Returns (mean, lo,
           hi) with a 95% percentile interval. Unlike the pooled t-interval, it does not treat the benchmark-seed pairs
           as independent observations: the variation between benchmarks enters the interval.
median(d)  the median paired difference over all pairs, and the median of the per-benchmark means.
"""
import random
import statistics as st


def hboot(d, reps=10000, seed=0):
    rng = random.Random(seed)
    keys = list(d)
    means = []
    for _ in range(reps):
        vals = []
        for k in (rng.choice(keys) for _ in keys):
            xs = d[k]
            vals += [rng.choice(xs) for _ in xs]
        means.append(sum(vals) / len(vals))
    means.sort()
    allv = [x for k in keys for x in d[k]]
    return st.mean(allv), means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def median(d):
    allv = [x for k in d for x in d[k]]
    return st.median(allv), st.median(st.mean(v) for v in d.values())


def fmt(d):
    m, lo, hi = hboot(d)
    md, mb = median(d)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}] (hierarchical bootstrap); median pair {md:+.2f}, median benchmark {mb:+.2f}"
