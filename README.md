# knn-from-scratch

k-nearest-neighbour classifier and regressor in NumPy: euclidean, manhattan and cosine distances, uniform or distance-weighted voting, and the neighbour distances exposed so you can see what a prediction was based on.

## What is here

- `knn/classifier.py` - `pairwise_distances` (all three metrics), `KNNClassifier` with `kneighbors` and `predict_proba`, `KNNRegressor`, deterministic tie-breaking.
- `tests/test_knn.py` - known-value distances, cosine degeneracy on a zero vector, parameter and shape validation, 1-NN memorisation, distance weighting changing a vote, agreement with sklearn.
- `demo.py` - accuracy against k, metric comparison, an sklearn cross-check, one query's actual neighbours, and prediction cost.

## Run it

```
pip install numpy scikit-learn pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
data: 600 train / 300 test rows, 8 features, 3 classes

accuracy by k (euclidean)
    k   uniform  distance
    1     0.777     0.777
    3     0.817     0.817
    5     0.833     0.830
    9     0.807     0.810
   15     0.783     0.790
   25     0.767     0.783

metric comparison at k=5, distance weighted
  euclidean  accuracy 0.830
  manhattan  accuracy 0.797
  cosine     accuracy 0.823

vs sklearn (k=5, distance): ours 0.830, sklearn 0.830, agreement 1.000

one query, the 5 neighbours it actually used
  train row 314  distance 1.6214  label 2
  train row 223  distance 1.8934  label 0
  train row 291  distance 2.0021  label 2
  train row 332  distance 2.0520  label 0
  train row 446  distance 2.0716  label 0
  predicted 0, true 2

4000 train x 500 queries, k=10: fit 0.0 ms (it only stores the data), predict 0.17 s = 0.33 ms/query
```

Tests: `12 passed in 0.70s`

## What the numbers say

- Accuracy peaks around k=5 (0.833 uniform, 0.830 distance weighted) and falls to 0.767/0.783 at k=25. With 3 classes and 600 training rows, large k blurs the boundary: that is the bias/variance trade-off showing up in the sweep rather than in a formula.
- Distance weighting barely changes anything here (0.833 vs 0.830). On evenly spaced data the k neighbours are usually all the same class, so reweighting them has nothing to do.
- euclidean 0.830, cosine 0.823, manhattan 0.797 at the same k. The features are on the same scale, so euclidean is the natural fit; manhattan loses a little.
- Against sklearn with identical settings the predictions agree on 300/300 test rows, so the implementation matches the reference.
- The printed query is a miss: neighbours are labelled 2, 0, 2, 0, 0 and the true label is 2. Two of five neighbours share the class and the weighted vote still loses, which is what kNN errors look like.
- Prediction cost is linear in the training set: 0.33 ms per query at 4000 rows and 8 dimensions, because every query scans everything. `fit` is free, `predict` is not.

## Limits

- Brute-force search only. No KD-tree, ball tree or approximate index; for anything beyond tens of thousands of rows use `sklearn.neighbors` or a vector index.
- Dense float arrays, no missing values, no categorical features, no sample weights.
- Cosine distance on a zero vector is undefined; the clipped norm makes it 1.0, and there is a test that pins that behaviour rather than hiding it.
