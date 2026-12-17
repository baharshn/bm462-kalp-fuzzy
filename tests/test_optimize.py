import copy
from pathlib import Path

import pytest
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from heart_fuzzy.data import FEATURE_NAMES, load_dataset
from heart_fuzzy.fis import MamdaniFIS
from heart_fuzzy.optimize import OptimizedFIS, _auc, _bounds, _decode, _f1, tune_fis

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8")
)


@pytest.fixture
def quick_cfg():
    cfg = copy.deepcopy(CONFIG)
    cfg["optimize"].update(maxiter=3, popsize=3)
    return cfg


@pytest.fixture(scope="module")
def split():
    X, y, _ = load_dataset()
    holdout = CONFIG["holdout"]
    return train_test_split(X, y, test_size=holdout["test_size"], stratify=y,
                            random_state=holdout["seed"])


def test_fast_metrics_match_sklearn():
    X, y, _ = load_dataset()
    fis = MamdaniFIS.from_config(CONFIG)
    scores = fis.score(X)  # eşit skorlar içerir
    assert _auc(y, scores) == pytest.approx(roc_auc_score(y, scores))
    assert _f1(y, scores >= 50) == pytest.approx(f1_score(y, scores >= 50))


def test_search_corners_give_valid_limits():
    bounds = _bounds(CONFIG)
    assert len(bounds) == 16
    for corner in zip(*bounds):  # tüm alt uçlar, tüm üst uçlar
        params, threshold = _decode(corner)  # MFParams sırayı kendisi doğrular
        assert list(params) == FEATURE_NAMES
        assert 40 <= threshold <= 60


def test_same_seed_gives_same_result(quick_cfg, split):
    X_train, _, y_train, _ = split
    assert tune_fis(X_train, y_train, quick_cfg) == tune_fis(X_train, y_train, quick_cfg)


def test_fit_does_not_change_config_or_class_defaults(quick_cfg, split):
    X_train, _, y_train, _ = split
    before = copy.deepcopy(quick_cfg)
    model = OptimizedFIS.from_config(quick_cfg)
    initial = model.params
    assert model.fit(X_train, y_train) is model
    assert model.params != initial
    assert quick_cfg == before


def test_optimization_improves_training_objective(split):
    X_train, _, y_train, _ = split

    def objective(model):
        scores = model.score(X_train)
        return (_f1(y_train, scores >= model.threshold) + _auc(y_train, scores)) / 2

    hand_built = MamdaniFIS.from_config(CONFIG)
    optimized = OptimizedFIS.from_config(CONFIG).fit(X_train, y_train)
    assert objective(optimized) > objective(hand_built) + 0.02
