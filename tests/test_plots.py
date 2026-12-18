import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from heart_fuzzy import plots

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["optimize"].update(maxiter=1, popsize=2)
    cfg["cross_validation"]["n_repeats"] = 1
    return cfg


@pytest.fixture(scope="module")
def results(cfg):
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts/run_experiment.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return json.loads(json.dumps(script.run(cfg, n_jobs=1)))  # dosyadan okunmuş gibi


def test_all_figures_are_written(results, cfg, tmp_path):
    paths = plots.save_all(results, cfg, tmp_path)
    assert {p.name for p in paths} == {"uyelik_fonksiyonlari.png", "roc.png", "esik.png", "kural_yuzeyi.png"}
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_figures_draw_the_stored_numbers(results, cfg):
    roc = plots.roc_figure(results, cfg).axes[0]
    drawn = [list(line.get_ydata()) for line in roc.lines]
    for name in plots.MODELS:
        assert results["curves"]["models"][name]["roc"] in drawn
        assert [results["cv"][name]["recall"]["mean"]] in drawn  # seçilen eşik noktası

    for ax, name in zip(plots.threshold_figure(results, cfg).axes, plots.MODELS):
        drawn = [list(line.get_ydata()) for line in ax.lines]
        assert results["curves"]["models"][name]["recall"] in drawn
        assert results["curves"]["models"][name]["false_alarm_rate"] in drawn
