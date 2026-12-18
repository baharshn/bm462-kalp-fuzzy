import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import yaml

from heart_fuzzy.data import FEATURE_NAMES, load_dataset
from heart_fuzzy.fis import MamdaniFIS
from heart_fuzzy.membership import MFParams
from heart_fuzzy.rules import RULES, TERMS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
EXAMPLE = [62, 150, 260, 120, 2.0]  # PLAN.md, Bölüm 1


@pytest.fixture
def fis():
    return MamdaniFIS.from_config(CONFIG)


@pytest.fixture(scope="module")
def prototype():
    spec = importlib.util.spec_from_file_location("prototype", ROOT / "reference/fuzzy_heart.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rules_use_known_names():
    assert len(RULES) == 20
    for antecedents, risk in RULES:
        assert risk in TERMS
        assert antecedents
        for name, term in antecedents:
            assert name in FEATURE_NAMES and term in TERMS


def test_uncovered_term_combinations(fis):
    uncovered = {
        terms for terms in product(TERMS, repeat=len(FEATURE_NAMES))
        if not any(set(antecedents) <= set(zip(FEATURE_NAMES, terms)) for antecedents, _ in RULES)
    }
    # Yaş orta, tansiyon ve kolesterol yüksek değil, kalp hızı yüksek, ST orta
    assert uncovered == {
        ("orta", bp, chol, "yüksek", "orta")
        for bp in ("düşük", "orta") for chol in ("düşük", "orta")
    }
    # Gerçek verideki hiçbir hasta kuralsız kalmaz.
    X, _, _ = load_dataset()
    assert (fis.rule_strengths(X).max(axis=0) > 0).all()


def test_hand_built_scores_match_prototype(fis, prototype):
    X, _, _ = load_dataset()
    assert fis.score(X) == pytest.approx(prototype.score(X, prototype.INIT))


def test_shifted_limits_match_prototype(prototype):
    # Optimizasyonun üreteceği gibi asimetrik sınırlar.
    X, _, _ = load_dataset()
    P = prototype.INIT + np.array([-3, 2, 5]) * (prototype.INIT[:, 2:] - prototype.INIT[:, :1]) / 20
    params = {name: MFParams(*P[j]) for j, name in enumerate(FEATURE_NAMES)}
    fis = MamdaniFIS(params, MFParams(*CONFIG["risk"]), 50)
    assert fis.score(X) == pytest.approx(prototype.score(X, P))


def test_plan_example_rule_strength(fis):
    strengths = fis.rule_strengths([EXAMPLE])[:, 0]
    rule = ([("age", "yüksek"), ("chol", "yüksek")], "yüksek")
    assert strengths[RULES.index(rule)] == pytest.approx(0.7)


def test_known_patients(fis):
    young_healthy = [35, 110, 180, 185, 0.0]
    scores = fis.score([EXAMPLE, young_healthy])
    assert scores[0] > 70 and scores[1] < 30
    assert fis.predict([EXAMPLE, young_healthy]).tolist() == [1, 0]


@pytest.mark.parametrize("name, healthy, risky", [("oldpeak", 0, 6), ("thalach", 200, 70)])
def test_risky_extreme_never_scores_below_healthy_extreme(fis, name, healthy, risky):
    # Min-max-centroid çıkarımı ara değerlerde tam monoton değildir (prototip de öyle);
    # burada veri kümesindeki hastalarda uç değerler arasındaki yön kontrol edilir.
    X, _, _ = load_dataset()
    X_healthy, X_risky = X.copy(), X.copy()
    X_healthy[:, FEATURE_NAMES.index(name)] = healthy
    X_risky[:, FEATURE_NAMES.index(name)] = risky
    diff = fis.score(X_risky) - fis.score(X_healthy)
    assert diff.min() >= -1e-9
    assert diff.mean() > 5


def test_no_fired_rule_gives_neutral_score(fis):
    fis.rules = [([("oldpeak", "yüksek")], "yüksek")]
    with np.errstate(all="raise"):
        assert fis.score([[40, 110, 180, 180, 0.0]]).tolist() == [50.0]


def test_patients_at_threshold_get_the_same_decision(fis):
    # Yuvarlama olmadan bu 18 hastanın 4'ü 49,99999999999999 alıp sağlıklı sayılıyordu.
    X, y, _ = load_dataset()
    at_threshold = np.abs(fis.score(X) - 50) < 1e-6
    assert at_threshold.sum() == 18
    assert (fis.score(X)[at_threshold] == 50).all()
    predicted = fis.predict(X)
    assert predicted[at_threshold].all()
    assert predicted[y == 1].mean() == pytest.approx(0.768, abs=0.0005)  # prototip: 0,761


def test_explain_lists_fired_rules_by_strength(fis):
    explanation = fis.explain(EXAMPLE)
    strengths = [rule["strength"] for rule in explanation["rules"]]
    assert explanation["score"] == fis.score([EXAMPLE])[0]
    assert strengths == sorted(strengths, reverse=True) and min(strengths) > 0
    assert len(strengths) == (fis.rule_strengths([EXAMPLE]) > 0).sum()
    by_text = {rule["rule"]: rule["strength"] for rule in explanation["rules"]}
    assert by_text["EĞER yaş yüksek VE kolesterol yüksek İSE risk yüksek"] == pytest.approx(0.7)
    assert not explanation["conflict"]


def test_explain_reports_conflict_for_the_18_patients(fis):
    X, _, _ = load_dataset()
    conflict = np.array([fis.explain(x)["conflict"] for x in X])
    assert conflict.sum() == 18
    assert np.array_equal(conflict, fis.score(X) == 50)


def test_explain_without_fired_rules_is_not_a_conflict(fis):
    # Kapsanmayan birleşim: yaş orta, ST orta, kalp hızı yüksek
    assert fis.explain([55, 120, 200, 175, 1.5]) == {"score": 50.0, "rules": [], "conflict": False}
