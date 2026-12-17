from pathlib import Path

import pytest
import yaml

from heart_fuzzy.baseline import LogRegModel
from heart_fuzzy.data import load_dataset
from heart_fuzzy.evaluate import evaluate_holdout, metrics
from heart_fuzzy.fis import MamdaniFIS
from heart_fuzzy.rules import RULES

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
    fis_20 = MamdaniFIS.from_config(CONFIG)
    # Prototipte olmayan kapsam kuralı (yaş orta + ST orta + kalp hızı yüksek) çıkarılır.
    added = {("age", "orta"), ("oldpeak", "orta"), ("thalach", "yüksek")}
    fis_20.rules = [rule for rule in RULES if set(rule[0]) != added]
    assert len(fis_20.rules) == 20
    models = {"logreg": LogRegModel(), "fis": fis_20}
    results = evaluate_holdout(models, X, y, **CONFIG["holdout"])

    logreg, fis = results["logreg"], results["fis"]
    assert logreg["tp"] + logreg["fn"] == fis["tp"] + fis["fn"] == 41
    assert logreg["accuracy"] == pytest.approx(0.736, abs=0.0005)
    assert logreg["recall"] == pytest.approx(0.683, abs=0.0005)
    assert logreg["fn"] == 13
    assert fis["accuracy"] == pytest.approx(0.681, abs=0.0005)
    assert fis["recall"] == pytest.approx(0.707, abs=0.0005)
    assert fis["fn"] == 12


def test_holdout_with_current_rules():
    X, y, _ = load_dataset()
    fis = evaluate_holdout({"fis": MamdaniFIS.from_config(CONFIG)}, X, y, **CONFIG["holdout"])["fis"]
    assert (fis["tp"], fis["tn"], fis["fp"], fis["fn"]) == (29, 34, 16, 12)
