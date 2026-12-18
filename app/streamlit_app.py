"""Demo: tek hasta için risk skoru, bölge ve ateşlenen kurallar.

Kullanım: streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart_fuzzy.data import FEATURE_LABELS, VALID_RANGES  # noqa: E402
from heart_fuzzy.evaluate import zone_limits  # noqa: E402
from heart_fuzzy.fis import MamdaniFIS  # noqa: E402
from heart_fuzzy.optimize import fis_from_tuned  # noqa: E402

EXAMPLE = {"age": 62, "trestbps": 150, "chol": 260, "thalach": 120, "oldpeak": 2.0}
RESULTS = ROOT / "results" / "results.json"

st.set_page_config(page_title="Kalp hastalığı risk skoru", layout="centered")
st.title("Bulanık mantıkla kalp hastalığı risk skoru")
st.caption("BM462 dersi projesi. Tıbbi teşhis aracı değildir.")

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else None
models = {"Elle kurulmuş": ("fis", MamdaniFIS.from_config(cfg))}
if results:
    models = {"Optimize": ("fis_opt", fis_from_tuned(cfg, results["holdout_tuned"])), **models}

with st.sidebar:
    st.header("Hasta")
    patient = []
    for name, (low, high) in VALID_RANGES.items():
        label, unit = FEATURE_LABELS[name]
        kind = type(EXAMPLE[name])
        patient.append(st.slider(f"{label[0].upper() + label[1:]} ({unit})", kind(low), kind(high),
                                 EXAMPLE[name], step=0.1 if kind is float else 1, key=name))
    choice = st.radio("Sistem", list(models), key="model")
    if not results:
        st.info("Optimize sistem için önce `python scripts/run_experiment.py` çalıştırın.")

key, fis = models[choice]
explanation = fis.explain(patient)
score = explanation["score"]
lower, upper = zone_limits(cfg["risk"])

st.metric("Risk skoru (0-100)", f"{score:.1f}".replace(".", ","))
st.progress(score / 100)
if score < lower:
    zone = "low"
    st.success("Düşük risk bölgesi")
elif score < upper:
    zone = "uncertain"
    st.warning("Belirsiz bölge – ek test önerilir")
else:
    zone = "high"
    st.error("Yüksek risk bölgesi")
if results:
    rate = results["three_zones"]["models"][key][zone]["sick_rate"]
    if rate is not None:
        st.caption(f"Çapraz doğrulamada bu bölgeye düşenlerin %{100 * rate:.0f} kadarı hastaydı.")

st.subheader("Ateşlenen kurallar")
if explanation["conflict"]:
    st.warning("Kanıtlar çelişiyor: düşük ve yüksek risk kuralları eşit güçte.")
if explanation["rules"]:
    st.dataframe(
        [{"Kural": r["rule"], "Güç": r["strength"]} for r in explanation["rules"]],
        hide_index=True, width="stretch",
        column_config={"Güç": st.column_config.ProgressColumn(
            min_value=0, max_value=1, format="%.2f", width="small")})
else:
    st.info("Bu hasta için hiçbir kural ateşlenmedi; skor varsayılan 50'dir.")
