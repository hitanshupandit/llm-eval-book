"""Day 8 drill: a permutation test for benchmark contamination.

Idea (exchangeability): if a model never saw a benchmark, the published order
of its items is no more likely to it than any shuffled order. A model that
memorised the file assigns the canonical order a higher log-likelihood.
Here the 'model' is simulated: the log-likelihood of a sequence of items is a
sum of per-item terms plus a bonus for each adjacent pair that appears in the
order the model memorised. We compute the canonical order's log-likelihood
and compare it with 999 random shuffles.
  A. a clean model           (no memorisation)
  B. a contaminated model    (small bonus for memorised adjacencies)
Run with: python day08_contamination.py   (needs numpy only)
"""
import numpy as np

rng = np.random.default_rng(55)
n_items = 200
item_ll = rng.normal(-60, 8, n_items)          # log-likelihood of each item alone

def seq_ll(order, bonus):
    """Sum of item terms plus `bonus` for each adjacent pair in canonical order."""
    adj = np.sum(np.diff(order) == 1)          # pairs (i, i+1) kept adjacent
    return item_ll[order].sum() + bonus * adj + rng.normal(0, 2)   # small noise

def perm_test(bonus, n_perm=999):
    canon = np.arange(n_items)
    t0 = seq_ll(canon, bonus)
    t = np.array([seq_ll(rng.permutation(n_items), bonus) for _ in range(n_perm)])
    p = (1 + np.sum(t >= t0)) / (n_perm + 1)
    return t0, t, p

for label, bonus in (("A. clean model", 0.0), ("B. contaminated model", 0.15)):
    t0, t, p = perm_test(bonus)
    print(f"{label}: canonical log-lik {t0:,.1f}; shuffles mean {t.mean():,.1f} "
          f"(sd {t.std():.1f}); permutation p = {p:.3f}")
