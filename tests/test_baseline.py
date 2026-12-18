import numpy as np
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold

from heart_fuzzy.baseline import LogRegModel, TunedLogRegModel
from heart_fuzzy.data import load_dataset
from heart_fuzzy.optimize import training_objective


def test_scores_are_0_to_100_and_match_predictions():
    X, y, _ = load_dataset()
    model = LogRegModel()
    assert model.fit(X, y) is model
    scores = model.score(X)
    assert scores.shape == (len(y),)
    assert scores.min() >= 0 and scores.max() <= 100
    assert scores[y == 1].mean() > scores[y == 0].mean() + 20  # 1 = hasta yönü
    assert np.array_equal(model.predict(X), scores >= 50)


def test_score_does_not_depend_on_other_rows():
    # Ölçekleyici eğitimde donar; skorlanan küme ölçeği değiştirmemeli.
    X, y, _ = load_dataset()
    model = LogRegModel().fit(X[:200], y[:200])
    assert model.score(X[200:201]) == pytest.approx(model.score(X[200:])[:1])


def test_cv_recall_matches_prototype():
    # Prototiple aynı katlar (5x5, random_state=7); PLAN.md'deki LR recall değeri %64,6.
    X, y, _ = load_dataset()
    recalls = []
    for train, test in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7).split(X, y):
        predicted = LogRegModel().fit(X[train], y[train]).predict(X[test])
        recalls.append(predicted[y[test] == 1].mean())
    assert np.mean(recalls) == pytest.approx(0.646, abs=0.001)


@pytest.mark.parametrize("low, high", [(0, 100), (40, 60)])
def test_tuned_threshold_is_best_on_training_data(low, high):
    X, y, _ = load_dataset()
    model = TunedLogRegModel((low, high)).fit(X[:200], y[:200])
    scores = model.score(X[:200])
    assert low <= model.threshold <= high
    best = training_objective(y[:200], scores, model.threshold)
    assert best >= max(training_objective(y[:200], scores, t) for t in np.linspace(low, high, 2000))
    # Yalnızca eşik değişir, skorlar düz lojistik regresyonla aynıdır.
    assert np.array_equal(model.score(X), LogRegModel().fit(X[:200], y[:200]).score(X))
    assert np.array_equal(model.predict(X), model.score(X) >= model.threshold)
