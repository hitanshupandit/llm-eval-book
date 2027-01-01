"""Day 10 drill (part 2): how often do 95% intervals cover, with small eval sets?

For an accuracy p and an eval set of n questions, simulates 20,000 eval runs
and reports the share of nominal 95% intervals that contain the true p, for:
  Wald (CLT)   phat +/- 1.96 * sqrt(phat(1-phat)/n)
  Wilson       score interval
  Jeffreys     Bayesian interval: Beta(c + 1/2, n - c + 1/2) quantiles
  Bootstrap    percentile bootstrap (2,000 resamples; fewer runs, it is slow)
High accuracies and small n are where the CLT interval fails.
Run with: python day10_small_n.py   (needs numpy and scipy)
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(61)
z = stats.norm.ppf(0.975)

def wald(c, n):
    p = c / n
    h = z * np.sqrt(p * (1 - p) / n)
    return p - h, p + h

def wilson(c, n):
    p = c / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - h, centre + h

def jeffreys(c, n):
    lo = np.where(c == 0, 0.0, stats.beta.ppf(0.025, c + 0.5, n - c + 0.5))
    hi = np.where(c == n, 1.0, stats.beta.ppf(0.975, c + 0.5, n - c + 0.5))
    return lo, hi

print("Coverage of nominal 95% intervals (target 0.950)")
print(f"  {'n':>4s} {'p':>5s} {'Wald':>6s} {'Wilson':>7s} {'Jeffreys':>9s} {'Bootstrap':>10s}")
for n in (20, 50, 100, 500):
    for p in (0.70, 0.90, 0.97):
        c = rng.binomial(n, p, 20_000)
        cov = []
        for f in (wald, wilson, jeffreys):
            lo, hi = f(c, n)
            cov.append(np.mean((lo <= p) & (p <= hi)))
        # bootstrap on 500 runs only
        cb = rng.binomial(n, p, 500)
        hits = 0
        for ci in cb:
            x = np.r_[np.ones(ci), np.zeros(n - ci)]
            bm = rng.choice(x, (2000, n), replace=True).mean(axis=1)
            lo, hi = np.quantile(bm, [0.025, 0.975])
            hits += lo <= p <= hi
        cov.append(hits / len(cb))
        print(f"  {n:4d} {p:5.2f} " + " ".join(f"{v:{w}.3f}" for v, w in zip(cov, (6, 7, 9, 10))))

print("\nOne small eval: 19/20 correct")
for name, f in (("Wald", wald), ("Wilson", wilson), ("Jeffreys", jeffreys)):
    lo, hi = f(np.array(19), 20)
    print(f"  {name:8s} [{float(lo):.3f}, {float(hi):.3f}]")
