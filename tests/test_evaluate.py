from pathlib import Path

import numpy as np
import pytest
import yaml

from heart_fuzzy.baseline import LogRegModel
from heart_fuzzy.data import load_dataset
from heart_fuzzy.evaluate import (cross_validate, evaluate_holdout, mean_roc, metrics, recall_at_fpr,
                                  three_zones, threshold_curves, wilcoxon_test, zone_limits)
from heart_fuzzy.fis import MamdaniFIS

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8")
)


def test_metrics_on_hand_computed_example():
    m = metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [90, 60, 20, 70, 10])
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 1, 1, 1)
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["auc"] == pytest.approx(4 / 6)  # 6 hasta-sağlıklı çiftinin 4'ü doğru sırada


def test_metrics_when_nobody_is_predicted_sick():
    m = metrics([1, 0], [0, 0], [40, 10])
    assert (m["recall"], m["precision"], m["f1"]) == (0, 0, 0)


def test_holdout_matches_prototype():
    X, y, _ = load_dataset()
    models = {"logreg": LogRegModel(), "fis": MamdaniFIS.from_config(CONFIG)}
    results = evaluate_holdout(models, X, y, **CONFIG["holdout"])

    logreg, fis = results["logreg"], results["fis"]
    assert logreg["tp"] + logreg["fn"] == fis["tp"] + fis["fn"] == 41
    assert logreg["accuracy"] == pytest.approx(0.736, abs=0.0005)
    assert logreg["recall"] == pytest.approx(0.683, abs=0.0005)
    assert logreg["fn"] == 13
    assert fis["accuracy"] == pytest.approx(0.681, abs=0.0005)
    assert fis["recall"] == pytest.approx(0.707, abs=0.0005)
    assert fis["fn"] == 12


def test_wilcoxon_detects_consistent_difference():
    a = np.linspace(0.6, 0.8, 10)
    result = wilcoxon_test(a + 0.05, a)
    assert result["mean_diff"] == pytest.approx(0.05)
    assert result["p"] == pytest.approx(2 / 2**10)  # 10 farkın hepsi aynı yönde
    assert wilcoxon_test(a, a) == {"mean_diff": 0.0, "p": 1.0}


def test_three_zones_boundaries_and_counts():
    zones = three_zones([0, 1, 0, 1], [[37.4, 37.5, 62.4, 62.5], [10, 90, 20, 80]], 37.5, 62.5)
    assert zones["low"] == {"patients": 1.5, "sick": 0, "share": 3 / 8, "sick_rate": 0}
    assert zones["uncertain"] == {"patients": 1, "sick": 0.5, "share": 2 / 8, "sick_rate": 0.5}
    assert zones["high"] == {"patients": 1.5, "sick": 1.5, "share": 3 / 8, "sick_rate": 1}


def test_cv_matches_prototype_for_fixed_models():
    # Prototipin kendi çıktısı: LR 0,721 / 0,646 / 0,787.
    X, y, _ = load_dataset()
    cv = cross_validate({"logreg": lambda fold: LogRegModel()}, X, y, **CONFIG["cross_validation"])
    values = cv["logreg"]["metrics"]
    assert len(values["recall"]) == 25
    assert np.mean(values["accuracy"]) == pytest.approx(0.721, abs=0.0006)
    assert np.mean(values["recall"]) == pytest.approx(0.646, abs=0.0006)
    assert np.mean(values["auc"]) == pytest.approx(0.787, abs=0.0006)


def test_cv_scores_belong_to_the_right_patients():
    X, y, _ = load_dataset()
    fis = MamdaniFIS.from_config(CONFIG)  # fit() veriden öğrenmez, skor kattan bağımsızdır
    cv = cross_validate({"fis": lambda fold: fis}, X, y, n_splits=5, n_repeats=2, seed=1)
    assert np.array_equal(cv["fis"]["scores"], np.tile(fis.score(X), (2, 1)))


def test_recall_at_fpr_hand_computed():
    y = [0, 0, 0, 0, 0, 1, 1, 1, 1]
    scores = [10, 20, 30, 40, 70, 25, 50, 60, 80]
    # Yanlış alarm 0/5: yalnızca 80; 1/5: 80, 60, 50; 3/5: hepsi
    assert recall_at_fpr(y, scores, 0.0) == [0.25]
    assert recall_at_fpr(y, scores, 0.2) == [0.75]
    assert recall_at_fpr(y, [scores, scores], 0.6) == [1.0, 1.0]
    # Aynı skoru alanlar birlikte alarm alır; arada bir nokta seçilemez.
    assert recall_at_fpr([0, 0, 1, 1], [50, 10, 50, 60], 0.4) == [0.5]


def test_threshold_curves_and_mean_roc():
    y, scores = [0, 0, 1, 1], [[10, 50, 50, 90], [10, 20, 80, 90]]
    curves = threshold_curves(y, scores, [10, 50, 51])
    assert curves == {"recall": [1, 1, 0.75], "false_alarm_rate": [1, 0.25, 0]}
    assert mean_roc(y, [[10, 20, 80, 90]], [0, 0.5, 1]) == [1, 1, 1]


def test_zone_limits_are_where_risk_terms_cross():
    assert zone_limits(CONFIG["risk"]) == (37.5, 62.5)
