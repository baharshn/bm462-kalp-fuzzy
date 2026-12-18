import copy
import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_same_seed_gives_identical_results():
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts/run_experiment.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["optimize"].update(maxiter=2, popsize=2)
    cfg["cross_validation"]["n_repeats"] = 1
    before = copy.deepcopy(cfg)

    first, second = (json.dumps(script.run(cfg, n_jobs=1)) for _ in range(2))
    assert first == second
    assert cfg == before
