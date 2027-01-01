"""Day 6 drill (part 2): prediction-powered inference for a judged pass rate.

You have N = 5,000 production answers scored by an LLM judge and a random
n = 200 of them also labelled by humans. Three estimators of the true pass rate:
  1. humans only     mean of the 200 human labels
  2. judge only      mean of the 5,000 judge labels (cheap but biased)
  3. PPI             judge mean on all N, plus the mean human-minus-judge
                     "rectifier" on the n labelled items
  4. PPI++           as PPI, but the judge term is scaled by a data-chosen
                     lambda that minimises variance (lambda = 0 is humans only)
Repeats the experiment 2,000 times and reports bias, interval width and
coverage of nominal 95% intervals.
Run with: python day06_ppi.py   (needs numpy and scipy)
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(44)
N, n, reps, p_true = 5000, 200, 2000, 0.55
tpr, tnr = 0.95, 0.60              # the same lenient judge as Part A
z = stats.norm.ppf(0.975)

def one_run():
    y = (rng.uniform(size=N) < p_true).astype(float)                 # truth (humans)
    f = np.where(y == 1, rng.uniform(size=N) < tpr,
                 rng.uniform(size=N) > tnr).astype(float)             # judge
    lab = rng.choice(N, n, replace=False)
    yl, fl = y[lab], f[lab]
    out = {}
    # 1. humans only
    m = yl.mean(); se = yl.std(ddof=1) / np.sqrt(n)
    out["humans only"] = (m, se)
    # 2. judge only (the 'naive' SE ignores the judge's bias)
    m = f.mean(); se = f.std(ddof=1) / np.sqrt(N)
    out["judge only"] = (m, se)
    # 3. PPI: theta = mean_N(f) + mean_n(y - f)
    rect = yl - fl
    m = f.mean() + rect.mean()
    se = np.sqrt(f.var(ddof=1) / N + rect.var(ddof=1) / n)
    out["PPI"] = (m, se)
    # 4. PPI++: theta = lam*mean_N(f) + mean_n(y - lam*f), lam chosen to cut variance
    c = np.cov(yl, fl)[0, 1]
    lam = c / ((1 + n / N) * fl.var(ddof=1))
    lam = float(np.clip(lam, 0, 1))
    rect2 = yl - lam * fl
    m = lam * f.mean() + rect2.mean()
    se = np.sqrt(lam**2 * f.var(ddof=1) / N + rect2.var(ddof=1) / n)
    out["PPI++"] = (m, se)
    return out, lam

res = {k: [] for k in ["humans only", "judge only", "PPI", "PPI++"]}
lams = []
for _ in range(reps):
    o, lam = one_run(); lams.append(lam)
    for k, v in o.items():
        res[k].append(v)

print(f"True pass rate {p_true}; {N:,} judged answers, {n} human-labelled; {reps:,} replications")
print(f"  {'estimator':12s} {'mean est.':>9s} {'bias':>7s} {'avg 95% CI width':>17s} {'coverage':>9s}")
for k, v in res.items():
    a = np.array(v); m, se = a[:, 0], a[:, 1]
    cover = np.mean(np.abs(m - p_true) <= z * se)
    print(f"  {k:12s} {m.mean():9.3f} {m.mean() - p_true:+7.3f} {np.mean(2 * z * se):17.3f} {cover:9.3f}")
print(f"  average PPI++ lambda {np.mean(lams):.2f}")
eff = (np.mean([s for _, s in res['humans only']]) / np.mean([s for _, s in res['PPI++']])) ** 2
print(f"  PPI++ is worth about {eff:.2f}x the human labels (ratio of variances)")
