"""Day 11 drill: retrieval metrics on a toy RAG retriever.

Five queries, each with a set of relevant chunk IDs and a ranked list returned
by two retrievers. Part A computes hit rate@k, precision@k, recall@k, MRR and
nDCG@k; Part B computes a rank-weighted 'contextual precision' of the kind
DeepEval reports.
Run with: python day11_retrieval.py   (needs numpy only)
"""
import numpy as np

relevant = {
    "q1": {"c3"},
    "q2": {"c7", "c8"},
    "q3": {"c1", "c4", "c9"},
    "q4": {"c2"},
    "q5": {"c5", "c6"},
}
dense = {     # ranked chunk IDs
    "q1": ["c3", "c9", "c1", "c4", "c2"],
    "q2": ["c1", "c7", "c2", "c8", "c3"],
    "q3": ["c4", "c2", "c5", "c1", "c6"],
    "q4": ["c6", "c5", "c3", "c7", "c8"],
    "q5": ["c5", "c6", "c1", "c2", "c3"],
}
hybrid = {
    "q1": ["c3", "c1", "c9", "c2", "c4"],
    "q2": ["c7", "c8", "c1", "c2", "c3"],
    "q3": ["c4", "c1", "c9", "c2", "c5"],
    "q4": ["c5", "c2", "c3", "c7", "c8"],
    "q5": ["c6", "c1", "c5", "c2", "c3"],
}

def metrics(ranked, rel, k):
    top = ranked[:k]
    hits = [c in rel for c in top]
    hit = float(any(hits))
    prec = sum(hits) / k
    rec = sum(hits) / len(rel)
    rr = next((1 / (i + 1) for i, c in enumerate(ranked) if c in rel), 0.0)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return hit, prec, rec, rr, dcg / idcg

k = 3
print(f"Per-query metrics at k = {k} (dense retriever)")
print(f"  {'query':5s} {'hit':>4s} {'P@k':>5s} {'R@k':>5s} {'RR':>5s} {'nDCG':>5s}")
for q in relevant:
    h, p, r, rr, nd = metrics(dense[q], relevant[q], k)
    print(f"  {q:5s} {h:4.0f} {p:5.2f} {r:5.2f} {rr:5.2f} {nd:5.2f}")

print(f"\nAverages over 5 queries at k = {k}")
print(f"  {'retriever':9s} {'Hit':>5s} {'P@k':>5s} {'R@k':>5s} {'MRR':>5s} {'nDCG':>5s}")
for name, sysrank in [("dense", dense), ("hybrid", hybrid)]:
    m = np.array([metrics(sysrank[q], relevant[q], k) for q in relevant]).mean(axis=0)
    print(f"  {name:9s} " + " ".join(f"{v:5.2f}" for v in m))

# ===== Part B: rank-weighted "contextual precision" =====
# DeepEval-style contextual precision is a weighted average of precision@k taken
# at the ranks where a relevant chunk appears (the same idea as average precision,
# AP, but normalised by the number of relevant chunks *retrieved*). It rewards
# putting the relevant chunks first.
def contextual_precision(ranked, rel):
    hits, total = 0, 0.0
    for i, c in enumerate(ranked):
        if c in rel:
            hits += 1
            total += hits / (i + 1)
    return total / hits if hits else 0.0

print("\nPart B: contextual precision (top 5) for two orderings of the same chunks")
rel = {"c7", "c8"}
for name, order in [("relevant first", ["c7", "c8", "c1", "c2", "c3"]),
                    ("relevant last ", ["c1", "c2", "c3", "c7", "c8"])]:
    print(f"  {name}: precision@5 {metrics(order, rel, 5)[1]:.2f}, "
          f"contextual precision {contextual_precision(order, rel):.2f}")
