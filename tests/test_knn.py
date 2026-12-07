import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier

from knn import KNNClassifier, KNNRegressor, pairwise_distances


def test_distance_metrics_agree_on_known_values():
    X = np.array([[1.0, 0.0], [3.0, 4.0]])
    Q = np.array([[1.0, 0.0]])
    assert np.allclose(pairwise_distances(X, Q, "euclidean"), [[0.0, np.sqrt(20.0)]])
    assert np.allclose(pairwise_distances(X, Q, "manhattan"), [[0.0, 6.0]])
    assert np.allclose(pairwise_distances(X, Q, "cosine"), [[0.0, 0.4]])


def test_cosine_with_a_zero_vector_is_degenerate():
    # cosine similarity is undefined against a zero vector; the clipped norm makes it 1.0
    d = pairwise_distances(np.zeros((1, 2)), np.zeros((1, 2)), "cosine")
    assert np.isclose(d[0, 0], 1.0)


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        pairwise_distances(np.zeros((2, 3)), np.zeros((1, 4)))


def test_bad_params_raise():
    with pytest.raises(ValueError):
        KNNClassifier(k=0)
    with pytest.raises(ValueError):
        KNNClassifier(metric="hamming")
    with pytest.raises(ValueError):
        KNNClassifier(weights="softmax")


def test_fit_rejects_mismatched_or_short_data():
    with pytest.raises(ValueError):
        KNNClassifier(k=3).fit([[0.0]], [0, 1])
    with pytest.raises(ValueError):
        KNNClassifier(k=5).fit([[0.0], [1.0]], [0, 1])


def test_one_neighbour_memorises_training_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    y = rng.integers(0, 3, size=50)
    model = KNNClassifier(k=1).fit(X, y)
    assert (model.predict(X) == y).all()


def test_distance_weighting_changes_the_vote():
    X = np.array([[0.0], [1.0], [10.0]])
    y = np.array([0, 1, 1])
    q = np.array([[0.6]])
    uniform = KNNClassifier(k=2, weights="uniform").fit(X, y).predict(q)
    weighted = KNNClassifier(k=2, weights="distance").fit(X, y).predict(q)
    assert uniform[0] == 0          # 1-1 tie, smallest label wins
    assert weighted[0] == 1         # the nearer neighbour outweighs the other


def test_predict_proba_is_a_distribution():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    proba = KNNClassifier(k=3).fit(X, y).predict_proba([[0.4], [2.6]])
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert proba.shape == (2, 2)


def test_regressor_mean_and_weighted():
    X = np.array([[0.0], [1.0], [10.0]])
    y = np.array([0.0, 10.0, 100.0])
    q = np.array([[0.4]])
    plain = KNNRegressor(k=2).fit(X, y).predict(q)
    weighted = KNNRegressor(k=2, weights="distance").fit(X, y).predict(q)
    assert np.isclose(plain[0], 5.0)
    assert np.isclose(weighted[0], 4.0)   # weights 1/0.4 and 1/0.6 pull toward the nearer target (0)


def test_matches_sklearn_on_a_separable_problem():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4,
                               n_redundant=0, n_classes=3, class_sep=2.0,
                               random_state=0)
    ours = KNNClassifier(k=5).fit(X[:200], y[:200])
    theirs = KNeighborsClassifier(n_neighbors=5).fit(X[:200], y[:200])
    a, b = ours.predict(X[200:]), theirs.predict(X[200:])
    assert (a == b).mean() >= 0.97
    assert (a == y[200:]).mean() >= 0.85


def test_k_larger_than_training_set_raises():
    model = KNNClassifier(k=1).fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError):
        model.kneighbors([[0.5]], k=5)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        KNNClassifier().predict([[0.0]])
