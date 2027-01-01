"""Day 10 drill: an eval score is an estimate, so give it a standard error.

Simulates two models answering the same 400-question eval set, with
5 samples per question (temperature > 0), and shows:
  A. naive vs. question-clustered standard errors for one model's accuracy
  B. Wald, Wilson and bootstrap intervals with only 60 questions
  C. paired vs. unpaired comparison of two models on the same questions
  D. how many questions you need to detect a 3-point difference
  E. a five-model shortlist scored on 20 questions: what the ranking supports
Run with: python day10_eval_stats.py   (needs numpy and scipy)
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(2026)

# ---------- simulate an eval set ----------
# Each question has a latent difficulty; model B is slightly better than A.
n_q, k = 400, 5
difficulty = rng.normal(0, 1.5, n_q)
p_a = 1 / (1 + np.exp(-(0.8 - difficulty)))
p_b = 1 / (1 + np.exp(-(1.0 - difficulty)))
# Draws: correct[q, s] for s = 1..k samples per question
# The two models' errors are correlated (they find the same questions hard) but
# not identical: 75% of draws share a random number, 25% are independent.
u = rng.uniform(size=(n_q, k))
u_b = np.where(rng.uniform(size=(n_q, k)) < 0.75, u, rng.uniform(size=(n_q, k)))
correct_a = (u < p_a[:, None]).astype(float)
correct_b = (u_b < p_b[:, None]).astype(float)

# ===== Part A: clustered standard errors =====
print("Part A: one model, 400 questions x 5 samples")
y = correct_a
acc = y.mean()
n_obs = y.size
se_naive = np.sqrt(acc * (1 - acc) / n_obs)          # pretends 2,000 independent draws
q_means = y.mean(axis=1)
se_cluster = q_means.std(ddof=1) / np.sqrt(n_q)       # questions are the unit
icc_design_effect = (se_cluster / se_naive) ** 2
print(f"  accuracy                      {acc:.3f}")
print(f"  naive SE (2,000 iid draws)    {se_naive:.4f}")
print(f"  clustered SE (400 questions)  {se_cluster:.4f}")
print(f"  design effect                 {icc_design_effect:.2f}  "
      f"(effective n = {n_obs / icc_design_effect:.0f})")

# ===== Part B: small-sample intervals =====
print("\nPart B: 60 questions, one sample each, 95% intervals")
sub = rng.choice(n_q, 60, replace=False)
x = correct_a[sub, 0]
n, phat = len(x), x.mean()
z = stats.norm.ppf(0.975)
wald = (phat - z * np.sqrt(phat * (1 - phat) / n), phat + z * np.sqrt(phat * (1 - phat) / n))
centre = (phat + z**2 / (2 * n)) / (1 + z**2 / n)
half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
wilson = (centre - half, centre + half)
boot = np.array([rng.choice(x, n, replace=True).mean() for _ in range(10_000)])
bs = tuple(np.quantile(boot, [0.025, 0.975]))
print(f"  accuracy {phat:.3f}")
for name, ci in [("Wald", wald), ("Wilson", wilson), ("Bootstrap", bs)]:
    print(f"  {name:9s} [{ci[0]:.3f}, {ci[1]:.3f}]  width {ci[1] - ci[0]:.3f}")

# ===== Part C: paired vs. unpaired comparison =====
print("\nPart C: model B vs. model A on the same 400 questions (first sample)")
a, b = correct_a[:, 0], correct_b[:, 0]
diff = b.mean() - a.mean()
se_unpaired = np.sqrt(a.var(ddof=1) / n_q + b.var(ddof=1) / n_q)
d = b - a
se_paired = d.std(ddof=1) / np.sqrt(n_q)
n10 = int(((a == 1) & (b == 0)).sum())   # A right, B wrong
n01 = int(((a == 0) & (b == 1)).sum())   # A wrong, B right
mcnemar_p = stats.binomtest(n01, n01 + n10, 0.5).pvalue
print(f"  accuracy A {a.mean():.3f}, B {b.mean():.3f}, difference {diff:+.3f}")
print(f"  unpaired SE {se_unpaired:.4f}  -> z = {diff / se_unpaired:.2f}")
print(f"  paired SE   {se_paired:.4f}  -> z = {diff / se_paired:.2f}")
print(f"  discordant pairs: A-only {n10}, B-only {n01}; exact McNemar p = {mcnemar_p:.4f}")

# ===== Part D: sample size for a 3-point difference =====
print("\nPart D: questions needed to detect +3 points (alpha 0.05, power 0.8)")
p0, delta = 0.70, 0.03
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
var_unpaired = p0 * (1 - p0) + (p0 + delta) * (1 - p0 - delta)
n_unpaired = (za + zb) ** 2 * var_unpaired / delta**2
for disc in (0.20, 0.10):          # share of questions where the models disagree
    # paired: Var(d) = disc - delta^2
    n_paired = (za + zb) ** 2 * (disc - delta**2) / delta**2
    print(f"  paired, {disc:.0%} discordant: {n_paired:,.0f} questions")
print(f"  unpaired (independent sets): {n_unpaired:,.0f} questions per model")

# ===== Part E: ranking five models on 20 questions =====
print("\nPart E: five models, 20 questions each, Wilson 95% intervals")
def wilson(c, n, z=1.96):
    p = c / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half
for name, c in [("model 1", 18), ("model 2", 17), ("model 3", 16), ("model 4", 13), ("model 5", 11)]:
    lo, hi = wilson(c, 20)
    print(f"  {name}: {c}/20 = {c / 20:.0%}  [{lo:.2f}, {hi:.2f}]")
print("  P(model 1 tops the table | all five are truly 80%):",
      f"{np.mean([(lambda s: s[0] == s.max() and (s[0] > s[1:]).all())(rng.binomial(20, 0.8, 5)) for _ in range(20_000)]):.3f}")
