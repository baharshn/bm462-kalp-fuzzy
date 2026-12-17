from pathlib import Path

import numpy as np
import pytest
import yaml

from heart_fuzzy.data import FEATURE_NAMES, VALID_RANGES
from heart_fuzzy.membership import MFParams, memberships

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8")
)
PARAMS = {name: MFParams(*limits) for name, limits in CONFIG["membership"].items()}


def test_config_covers_all_features():
    assert list(PARAMS) == FEATURE_NAMES


def test_plan_example_age_62():
    assert memberships([62], PARAMS["age"])[:, 0] == pytest.approx([0, 0.3, 0.7])


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_degrees_are_in_unit_interval_and_sum_to_one(name):
    M = memberships(np.linspace(*VALID_RANGES[name], 500), PARAMS[name])
    assert M.shape == (3, 500)
    assert M.min() >= 0 and M.max() <= 1
    assert M.sum(axis=0) == pytest.approx(np.ones(500))


def test_corner_points_with_unequal_sides():
    # Optimizasyon sonrası sınırlar simetrik olmayabilir.
    M = memberships([0, 10, 15, 20, 40, 60, 99], MFParams(10, 20, 60))
    expected = [
        [1, 1, 0.5, 0, 0, 0, 0],
        [0, 0, 0.5, 1, 0.5, 0, 0],
        [0, 0, 0, 0, 0.5, 1, 1],
    ]
    assert M == pytest.approx(np.array(expected))


@pytest.mark.parametrize("limits", [(2, 1, 3), (1, 1, 2), (1, 2, 2), (1, np.nan, 2)])
def test_unordered_limits_are_rejected(limits):
    with pytest.raises(ValueError, match="low < mid < high"):
        MFParams(*limits)
