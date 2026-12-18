from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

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


def messages(app):
    return " ".join(item.value for item in [*app.success, *app.warning, *app.error, *app.info])


def test_example_patient_is_high_risk():
    app = run()
    assert len(app.slider) == 5
    assert app.metric[0].value == "74,1"
    assert "Yüksek risk" in messages(app)
    assert "EĞER" in app.dataframe[0].value["Kural"].iloc[0]


@pytest.mark.parametrize("patient, expected", [
    (dict(age=35, trestbps=110, chol=180, thalach=185, oldpeak=0.0), ["Düşük risk"]),
    (dict(age=39, trestbps=140, chol=321, thalach=182, oldpeak=0.0),
     ["ek test önerilir", "Kanıtlar çelişiyor"]),
    (dict(age=55, trestbps=120, chol=200, thalach=175, oldpeak=1.5),
     ["ek test önerilir", "hiçbir kural ateşlenmedi"]),
])
def test_zones_and_warnings(patient, expected):
    text = messages(run(**patient))
    assert all(part in text for part in expected)
