"""fis.py'nin bağımsız doğrulaması: aynı sistem scikit-fuzzy ile kurulur."""
from functools import reduce
from operator import and_
from pathlib import Path

import numpy as np
import pytest
import skfuzzy as fuzz
import yaml
from skfuzzy import control as ctrl

from heart_fuzzy.data import FEATURE_NAMES, VALID_RANGES
from heart_fuzzy.fis import MamdaniFIS
from heart_fuzzy.rules import RULES

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8")
)
TOLERANCE = 0.5  # puan; çıkış evrenlerinin çözünürlüğü farklı


def add_terms(variable, limits):
    u = variable.universe
    low, mid, high = limits
    variable["düşük"] = fuzz.trapmf(u, [u[0], u[0], low, mid])
    variable["orta"] = fuzz.trimf(u, [low, mid, high])
    variable["yüksek"] = fuzz.trapmf(u, [mid, high, u[-1], u[-1]])
    return variable


def skfuzzy_results(X):
    """(skorlar (n,), kural güçleri (kural sayısı, n)) döndürür."""
    inputs = {}
    for name in FEATURE_NAMES:
        limits = CONFIG["membership"][name]
        # Köşe noktaları evrende olmalı, yoksa ara değerleme dereceleri bozar.
        universe = np.union1d(np.linspace(*VALID_RANGES[name], 201), limits)
        inputs[name] = add_terms(ctrl.Antecedent(universe, name), limits)
    risk = add_terms(
        ctrl.Consequent(np.linspace(0, 100, 1001), "risk", defuzzify_method="centroid"),
        CONFIG["risk"])
    risk.accumulation_method = np.fmax

    rules = [
        ctrl.Rule(reduce(and_, [inputs[name][term] for name, term in antecedents]),
                  risk[risk_term], and_func=np.fmin)
        for antecedents, risk_term in RULES
    ]
    system = ctrl.ControlSystem(rules)

    scores, strengths = [], []
    for patient in X:
        sim = ctrl.ControlSystemSimulation(system)
        for name, value in zip(FEATURE_NAMES, patient):
            sim.input[name] = value
        sim.compute()
        scores.append(sim.output["risk"])
        strengths.append([rule.aggregate_firing[sim] for rule in rules])
    return np.array(scores), np.array(strengths).T


def random_patients(n, seed):
    """Terimlerin örtüştüğü bölge ve çevresinden hastalar (omuzlar da dahil)."""
    limits = np.array([CONFIG["membership"][name] for name in FEATURE_NAMES], dtype=float)
    margin = (limits[:, 2] - limits[:, 0]) / 4
    valid = np.array([VALID_RANGES[name] for name in FEATURE_NAMES])
    low = np.maximum(limits[:, 0] - margin, valid[:, 0])
    high = np.minimum(limits[:, 2] + margin, valid[:, 1])
    return np.random.default_rng(seed).uniform(low, high, size=(n, len(FEATURE_NAMES)))


def test_fis_matches_skfuzzy():
    X = random_patients(20, seed=0)
    fis = MamdaniFIS.from_config(CONFIG)
    expected_scores, expected_strengths = skfuzzy_results(X)

    # Önce kurallar: bir sapma varsa hangi kuraldan geldiği görülsün.
    strengths = fis.rule_strengths(X)
    for i, rule in enumerate(RULES):
        assert strengths[i] == pytest.approx(expected_strengths[i], abs=1e-6), f"Kural {i + 1}: {rule}"

    assert fis.score(X) == pytest.approx(expected_scores, abs=TOLERANCE)
