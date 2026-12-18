"""Test hastaları hiçbir modelin eğitimine veya optimizasyonuna girmemelidir."""
import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from heart_fuzzy import optimize
from heart_fuzzy.baseline import TunedLogRegModel
from heart_fuzzy.data import load_dataset
from heart_fuzzy.evaluate import cross_validate, evaluate_holdout
from heart_fuzzy.optimize import OptimizedFIS

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8")
)


@pytest.fixture
def data():
    X, y, _ = load_dataset()
    X[:, 0] += np.arange(len(X)) * 1e-6  # her satır benzersiz: yaştan hasta numarası okunabilir
    return X, y


@pytest.fixture
def spied_model(monkeypatch):
    """Optimizasyona ve skorlamaya giren hastaları kaydeden OptimizedFIS sınıfı."""
    calls = []
    original = optimize.tune_fis

    def spy(X, y, cfg, rules):
        calls.append({"train": set(X[:, 0]), "test": set()})
        return original(X, y, cfg, rules)

    class Spied(OptimizedFIS):
        def score(self, X):
            calls[-1]["test"] |= set(X[:, 0])
            return super().score(X)

    monkeypatch.setattr(optimize, "tune_fis", spy)
    cfg = copy.deepcopy(CONFIG)
    cfg["optimize"].update(maxiter=1, popsize=2)
    return Spied, cfg, calls


def test_cv_never_optimizes_on_test_patients(data, spied_model):
    X, y = data
    cls, cfg, calls = spied_model
    cross_validate({"opt": lambda fold: cls.from_config(cfg)}, X, y,
                   n_splits=5, n_repeats=2, seed=7)
    assert len(calls) == 10  # optimizasyon her katta yeniden çalışır
    for call in calls:
        assert call["train"].isdisjoint(call["test"])
        assert len(call["train"]) + len(call["test"]) == len(X)


def test_holdout_never_optimizes_on_test_patients(data, spied_model):
    X, y = data
    cls, cfg, calls = spied_model
    evaluate_holdout({"opt": cls.from_config(cfg)}, X, y, **cfg["holdout"])
    assert len(calls) == 1
    assert calls[0]["train"].isdisjoint(calls[0]["test"])
    assert len(calls[0]["test"]) == 91


def test_tuned_logreg_threshold_uses_only_training_patients(data):
    X, y = data
    calls = []

    class Spied(TunedLogRegModel):
        def fit(self, X, y):
            calls.append({"train": set(X[:, 0]), "test": set(), "fitting": True})
            super().fit(X, y)
            calls[-1]["fitting"] = False
            return self

        def score(self, X):
            rows = set(X[:, 0])
            if calls[-1]["fitting"]:
                assert rows == calls[-1]["train"]  # eşik seçimi
            else:
                calls[-1]["test"] |= rows
            return super().score(X)

    cross_validate({"lr": lambda fold: Spied()}, X, y, n_splits=5, n_repeats=2, seed=7)
    assert len(calls) == 10
    for call in calls:
        assert call["train"].isdisjoint(call["test"])
        assert len(call["train"]) + len(call["test"]) == len(X)
