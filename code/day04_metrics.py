"""Day 4 drill: rule-based metrics and human agreement, from scratch.

  A. exact match, token F1, BLEU-2 and ROUGE-L on four answer pairs,
     showing why n-gram overlap rewards wording rather than meaning
  B. Cohen's kappa for two human raters, and why raw agreement misleads
Run with: python day04_metrics.py   (needs numpy only)
"""
from collections import Counter
import math
import numpy as np

def toks(s):
    return s.lower().replace(".", "").replace(",", "").split()

def exact_match(pred, ref):
    return float(toks(pred) == toks(ref))

def token_f1(pred, ref):
    p, r = Counter(toks(pred)), Counter(toks(ref))
    overlap = sum((p & r).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)

def bleu2(pred, ref):
    """Sentence BLEU with uni- and bigram precision, add-one smoothing, brevity penalty."""
    p, r = toks(pred), toks(ref)
    logs = []
    for n in (1, 2):
        pn = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
        rn = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        clipped = sum((pn & rn).values())
        logs.append(math.log((clipped + 1) / (sum(pn.values()) + 1)))
    bp = 1.0 if len(p) > len(r) else math.exp(1 - len(r) / max(len(p), 1))
    return bp * math.exp(sum(logs) / 2)

def rouge_l(pred, ref):
    """F-measure based on the longest common subsequence."""
    p, r = toks(pred), toks(ref)
    dp = [[0] * (len(r) + 1) for _ in range(len(p) + 1)]
    for i in range(len(p)):
        for j in range(len(r)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if p[i] == r[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)

ref = "Refunds for bereavement fares must be requested before travel."
cases = {
    "verbatim":        "Refunds for bereavement fares must be requested before travel.",
    "paraphrase":      "You need to ask for the bereavement refund ahead of your trip.",
    "wrong but close": "Refunds for bereavement fares can be requested after travel.",
    "off-topic":       "Our lounge opens at six in the morning.",
}
print("Part A: reference =", repr(ref))
print(f"  {'candidate':16s} {'EM':>4s} {'F1':>5s} {'BLEU-2':>7s} {'ROUGE-L':>8s}")
for name, c in cases.items():
    print(f"  {name:16s} {exact_match(c, ref):4.0f} {token_f1(c, ref):5.2f} "
          f"{bleu2(c, ref):7.2f} {rouge_l(c, ref):8.2f}")

# ---------- Part B: Cohen's kappa ----------
def cohen_kappa(r1, r2):
    cats = sorted(set(r1) | set(r2))
    n = len(r1)
    po = np.mean(np.array(r1) == np.array(r2))
    pe = sum((r1.count(c) / n) * (r2.count(c) / n) for c in cats)
    return po, pe, (po - pe) / (1 - pe)

rng = np.random.default_rng(3)
n = 200
truth = rng.uniform(size=n) < 0.9            # 90% of answers are acceptable
def rater(acc):
    flip = rng.uniform(size=n) > acc
    return [int(t ^ f) for t, f in zip(truth, flip)]
h1, h2 = rater(0.90), rater(0.90)
po, pe, k = cohen_kappa(h1, h2)
print("\nPart B: two human raters label 200 answers pass/fail (90% truly pass)")
print(f"  raw agreement {po:.3f}, chance agreement {pe:.3f}, Cohen's kappa {k:.3f}")
always_pass = [1] * n
po2, pe2, k2 = cohen_kappa(h1, always_pass)
print(f"  rater 1 vs. a rater who always says pass: agreement {po2:.3f}, kappa {k2:.3f}")
