from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from heart_fuzzy.data import load_dataset

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run(**values):
    """Elle kurulmuş sistemle çalıştırır; results.json olup olmamasına bağlı değildir."""
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio(key="model").set_value("Elle kurulmuş")
    for name, value in values.items():
        app.slider(key=name).set_value(value)
    app.run()
    assert not app.exception
    return app


def card(app, index):
    """0: skor kartı, 1: kural kartı."""
    return [m.value for m in app.markdown if 'class="kart"' in m.value][index]


def test_example_patient_is_high_risk():
    app = run()
    assert len(app.slider) == 5
    assert "74,1" in card(app, 0)
    assert '<div class="bolge" style="color:#e66a67">Yüksek risk</div>' in card(app, 0)
    assert "EĞER yaş yüksek VE kolesterol yüksek İSE" in card(app, 1)
    assert "çelişiyor" not in card(app, 1)


@pytest.mark.parametrize("patient, zone, rule_note", [
    (dict(age=35, trestbps=110, chol=180, thalach=185, oldpeak=0.0), "Skor düşük risk bölgesinde", "EĞER"),
    (dict(age=39, trestbps=140, chol=321, thalach=182, oldpeak=0.0), "Ek test önerilir", "Kanıtlar çelişiyor"),
    (dict(age=55, trestbps=120, chol=200, thalach=175, oldpeak=1.5), "Ek test önerilir",
     "Hiçbir kural ateşlenmedi"),
])
def test_zones_and_warnings(patient, zone, rule_note):
    app = run(**patient)
    assert zone in card(app, 0)
    assert rule_note in card(app, 1)


def test_sliders_span_the_dataset_and_age_note_is_shown():
    app = run()
    X, _, names = load_dataset()
    for name, low, high in zip(names, X.min(axis=0), X.max(axis=0)):
        slider = app.slider(key=name)
        assert (slider.min, slider.max) == (low, high)
    assert any("yaş 45–65 arasında yaşa duyarlıdır" in c.value for c in app.caption)
