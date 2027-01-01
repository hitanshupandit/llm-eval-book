"""Day 6 drill: validating an LLM judge against humans, and two judge biases.

The 'judge' here is simulated so the script runs offline and is reproducible;
the point is the measurement, which is the same with a real judge.
  A. judge vs. human labels: confusion matrix, TPR/TNR, kappa, and the bias
     in the pass rate the judge reports
  B. correcting the pass rate using the validation sample (Rogan-Gladen)
  C. position bias in pairwise judging, and the swap-and-average fix
  D. G-Eval-style probability-weighted scores vs. the single sampled score
Run with: python day06_judge.py   (needs numpy only)
"""
import numpy as np

rng = np.random.default_rng(4)

# ===== Part A: agreement with humans =====
n = 300
human = (rng.uniform(size=n) < 0.70).astype(int)          # 70% of answers truly pass
# The judge is lenient: catches most passes, misses many failures.
tpr_true, tnr_true = 0.95, 0.60
judge = np.where(human == 1, rng.uniform(size=n) < tpr_true, rng.uniform(size=n) > tnr_true).astype(int)
tp = int(((judge == 1) & (human == 1)).sum()); fn = int(((judge == 0) & (human == 1)).sum())
fp = int(((judge == 1) & (human == 0)).sum()); tn = int(((judge == 0) & (human == 0)).sum())
po = (tp + tn) / n
pe = ((tp + fp) / n) * ((tp + fn) / n) + ((tn + fn) / n) * ((tn + fp) / n)
kappa = (po - pe) / (1 - pe)
tpr, tnr = tp / (tp + fn), tn / (tn + fp)
print("Part A: judge vs. human on 300 labelled answers")
print(f"  confusion: TP {tp}, FN {fn}, FP {fp}, TN {tn}")
print(f"  agreement {po:.3f}, Cohen's kappa {kappa:.3f}")
print(f"  judge TPR {tpr:.3f}, TNR {tnr:.3f}")
print(f"  human pass rate {human.mean():.3f}, judge pass rate {judge.mean():.3f}")

# ===== Part B: correcting the judge's pass rate on unlabelled data =====
N = 5000
truth_big = (rng.uniform(size=N) < 0.55).astype(int)       # new traffic, worse model
judge_big = np.where(truth_big == 1, rng.uniform(size=N) < tpr_true,
                     rng.uniform(size=N) > tnr_true).astype(int)
raw = judge_big.mean()
corrected = (raw + tnr - 1) / (tpr + tnr - 1)               # Rogan-Gladen estimator
print("\nPart B: 5,000 unlabelled production answers (true pass rate 0.55)")
print(f"  judge's raw pass rate        {raw:.3f}")
print(f"  corrected with Part A rates  {corrected:.3f}")

# ===== Part C: position bias =====
m = 500
quality_gap = rng.normal(0, 1, m)            # >0 means answer X is truly better than Y
position_pull = 0.6                          # judge favours whichever answer is shown first
def prefers_first(gap):                      # P(judge picks the first-shown answer)
    return rng.uniform(size=gap.size) < 1 / (1 + np.exp(-(1.5 * gap + position_pull)))
x_first = prefers_first(quality_gap)         # X shown first: picks X if True
y_first = prefers_first(-quality_gap)        # Y shown first: picks Y if True
picks_x_order1 = x_first
picks_x_order2 = ~y_first
consistent = (picks_x_order1 == picks_x_order2).mean()
truth_x = quality_gap > 0
print("\nPart C: pairwise judging of 500 answer pairs")
print(f"  first-shown answer wins {np.mean(np.r_[x_first, y_first]):.3f} of the time")
print(f"  verdict unchanged when order is swapped: {consistent:.3f}")
print(f"  accuracy, X always shown first: {np.mean(picks_x_order1 == truth_x):.3f}")
both = picks_x_order1 & picks_x_order2
neither = ~picks_x_order1 & ~picks_x_order2
decided = both | neither
print(f"  accuracy on order-consistent pairs ({decided.mean():.0%} of pairs): "
      f"{np.mean(both[decided] == truth_x[decided]):.3f}; the rest count as ties")

# ===== Part D: probability-weighted scores =====
print("\nPart D: a 1-5 score from the judge's token probabilities")
probs = np.array([0.02, 0.08, 0.40, 0.45, 0.05])       # P(score = 1..5) for one answer
scores = np.arange(1, 6)
weighted = float(probs @ scores)
draws = rng.choice(scores, size=10, p=probs)
print(f"  expected score {weighted:.2f}; ten sampled scores: {draws.tolist()}")
print(f"  sampled-score SD {draws.std(ddof=1):.2f} vs. 0 for the expectation (given fixed probabilities)")
