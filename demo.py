import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier

from knn import KNNClassifier

X, y = make_classification(n_samples=900, n_features=8, n_informative=5,
                           n_redundant=0, n_classes=3, class_sep=1.2,
                           flip_y=0.03, random_state=7)
Xtr, ytr, Xte, yte = X[:600], y[:600], X[600:], y[600:]
print(f"data: {len(ytr)} train / {len(yte)} test rows, 8 features, 3 classes")

print("\naccuracy by k (euclidean)")
print(f"  {'k':>3} {'uniform':>9} {'distance':>9}")
for k in (1, 3, 5, 9, 15, 25):
    u = KNNClassifier(k=k, weights="uniform").fit(Xtr, ytr).predict(Xte)
    d = KNNClassifier(k=k, weights="distance").fit(Xtr, ytr).predict(Xte)
    print(f"  {k:>3} {(u == yte).mean():>9.3f} {(d == yte).mean():>9.3f}")

print("\nmetric comparison at k=5, distance weighted")
for metric in ("euclidean", "manhattan", "cosine"):
    pred = KNNClassifier(k=5, metric=metric, weights="distance").fit(Xtr, ytr).predict(Xte)
    print(f"  {metric:<10} accuracy {(pred == yte).mean():.3f}")

ours = KNNClassifier(k=5, weights="distance").fit(Xtr, ytr).predict(Xte)
sk = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(Xtr, ytr).predict(Xte)
print(f"\nvs sklearn (k=5, distance): ours {(ours == yte).mean():.3f}, "
      f"sklearn {(sk == yte).mean():.3f}, agreement {(ours == sk).mean():.3f}")

print("\none query, the 5 neighbours it actually used")
q = Xte[:1]
dist, idx = KNNClassifier(k=5, weights="distance").fit(Xtr, ytr).kneighbors(q)
for d, i in zip(dist[0], idx[0]):
    print(f"  train row {i:>3}  distance {d:.4f}  label {ytr[i]}")
print(f"  predicted {ours[0]}, true {yte[0]}")

rng = np.random.default_rng(0)
Xb = rng.normal(size=(4000, 8))
yb = rng.integers(0, 5, size=4000)
Qb = rng.normal(size=(500, 8))
t0 = time.perf_counter()
model = KNNClassifier(k=10).fit(Xb, yb)
fit_s = time.perf_counter() - t0
t0 = time.perf_counter()
model.predict(Qb)
pred_s = time.perf_counter() - t0
print(f"\n4000 train x 500 queries, k=10: fit {fit_s * 1000:.1f} ms "
      f"(it only stores the data), predict {pred_s:.2f} s = {pred_s / 500 * 1000:.2f} ms/query")
