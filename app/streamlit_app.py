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

from heart_fuzzy.data import FEATURE_LABELS, load_dataset  # noqa: E402
from heart_fuzzy.evaluate import zone_limits  # noqa: E402
from heart_fuzzy.fis import MamdaniFIS  # noqa: E402
from heart_fuzzy.optimize import fis_from_tuned  # noqa: E402

EXAMPLE = {"age": 62, "trestbps": 150, "chol": 260, "thalach": 120, "oldpeak": 2.0}
RESULTS = ROOT / "results" / "results.json"

# Bölge -> (başlık, açıklama, renk)
ZONES = {
    "low": ("Düşük risk", "Skor düşük risk bölgesinde.", "#43b39d"),
    "uncertain": ("Belirsiz", "Ek test önerilir.", "#dca94b"),
    "high": ("Yüksek risk", "Skor yüksek risk bölgesinde.", "#e66a67"),
}
RISK_COLORS = {"düşük": ZONES["low"][2], "orta": ZONES["uncertain"][2], "yüksek": ZONES["high"][2]}

STYLE = """<style>
.block-container { max-width: 860px; padding-top: 3rem; }
.baslik { font-size: 1.6rem; font-weight: 600; line-height: 1.3; }
.soluk { color: #98a5b5; font-size: .9rem; }
.kart { background: #161d27; border: 1px solid #253040; border-radius: 12px;
        padding: 1.5rem 1.75rem; margin-top: 1.25rem; }
.kart h3 { font-size: 1.05rem; font-weight: 600; padding: 0; margin: 0 0 .5rem; }
.ust { display: flex; flex-wrap: wrap; gap: .5rem 2rem; align-items: center; }
.skor { font-size: 3.75rem; font-weight: 600; line-height: 1; }
.skor small { font-size: 1.1rem; font-weight: 400; color: #98a5b5; }
.bolge { font-size: 1.25rem; font-weight: 600; }
.olcek { position: relative; display: flex; gap: 3px; margin: 1.75rem 0 .4rem; }
.olcek i { height: 10px; border-radius: 3px; }
.isaret { position: absolute; top: -6px; width: 4px; height: 22px; margin-left: -2px;
          border-radius: 2px; background: #fff; box-shadow: 0 0 0 3px #161d27; }
.adlar { display: flex; gap: 3px; font-size: .8rem; color: #98a5b5; }
.uyari { border-left: 3px solid #dca94b; padding: .5rem .9rem; margin: .75rem 0; background: #1f2732; }
.kural { display: grid; grid-template-columns: 1fr 110px 2.6rem; gap: 1rem; align-items: center;
         padding: .6rem 0; border-top: 1px solid #253040; font-size: .95rem; }
.kural b { font-weight: 600; }
.cubuk { height: 6px; border-radius: 3px; background: #253040; }
.cubuk i { display: block; height: 100%; border-radius: 3px; }
.guc { text-align: right; font-variant-numeric: tabular-nums; }
</style>"""


def number(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def score_card(score, zone, limits, sick_rate):
    """Skor, bölge adı ve üç bölgeli ölçek üzerinde hastanın yeri."""
    title, note, color = ZONES[zone]
    lower, upper = limits
    widths = {"low": lower, "uncertain": upper - lower, "high": 100 - upper}
    bars = "".join(f'<i style="width:{w}%;background:{ZONES[z][2]};opacity:{1 if z == zone else .3}"></i>'
                   for z, w in widths.items())
    names = "".join(f'<span style="width:{w}%">{ZONES[z][0]}</span>' for z, w in widths.items())
    if sick_rate is not None:
        note += f" Çapraz doğrulamada bu bölgeye düşenlerin yaklaşık %{100 * sick_rate:.0f} kadarı hastaydı."
    return (f'<div class="kart"><div class="soluk">Risk skoru</div><div class="ust">'
            f'<div class="skor">{number(score, 1)} <small>/ 100</small></div>'
            f'<div class="bolge" style="color:{color}">{title}</div></div>'
            f'<div class="olcek">{bars}<span class="isaret" style="left:{score}%"></span></div>'
            f'<div class="adlar">{names}</div>'
            f'<div class="soluk" style="margin-top:1rem">{note}</div></div>')


def rules_card(explanation):
    """Ateşlenen kurallar, güçlüden zayıfa; renk kuralın risk sonucunu gösterir."""
    html = '<div class="kart"><h3>Bu skor nereden geliyor?</h3>'
    if explanation["conflict"]:
        html += ('<div class="uyari"><b>Kanıtlar çelişiyor:</b> '
                 'düşük ve yüksek risk kuralları eşit güçte.</div>')
    if not explanation["rules"]:
        return html + '<div class="uyari">Hiçbir kural ateşlenmedi; skor varsayılan 50.</div></div>'
    html += '<div class="soluk" style="margin-bottom:.75rem">Ateşlenen kurallar ve güçleri (0-1)</div>'
    for rule in explanation["rules"]:
        color = RISK_COLORS[rule["risk"]]
        conditions, result = rule["rule"].split(" İSE ")
        html += (f'<div class="kural"><span>{conditions} İSE <b style="color:{color}">{result}</b></span>'
                 f'<div class="cubuk"><i style="width:{100 * rule["strength"]}%;background:{color}"></i></div>'
                 f'<span class="guc">{number(rule["strength"], 2)}</span></div>')
    return html + "</div>"


st.set_page_config(page_title="Kalp hastalığı risk skoru", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown('<div class="baslik">Kalp hastalığı risk skoru</div>'
            '<div class="soluk">Bulanık mantık tabanlı karar desteği. BM462 dersi projesi, '
            'tıbbi teşhis aracı değildir.</div>', unsafe_allow_html=True)

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else None
models = {"Elle kurulmuş": ("fis", MamdaniFIS.from_config(cfg))}
if results:
    models = {"Optimize": ("fis_opt", fis_from_tuned(cfg, results["holdout_tuned"])), **models}

with st.sidebar:
    st.subheader("Hasta bilgileri")
    X, _, names = load_dataset()
    patient = []
    for name, low, high in zip(names, X.min(axis=0), X.max(axis=0)):
        label, unit = FEATURE_LABELS[name]
        kind = type(EXAMPLE[name])
        patient.append(st.slider(f"{label[0].upper() + label[1:]} ({unit})", kind(low), kind(high),
                                 EXAMPLE[name], step=0.1 if kind is float else 1, key=name))
    age_note = st.empty()  # metin, aşağıda seçilen sisteme bağlıdır
    choice = st.radio("Sistem", list(models), key="model")
    if not results:
        st.info("Optimize sistem için önce `python scripts/run_experiment.py` çalıştırın.")

key, fis = models[choice]
age = fis.params["age"]
age_note.caption(f"Skor yaş {age.low:.0f}–{age.high:.0f} arasında yaşa duyarlıdır; bu aralığın "
                 "dışında üyelik derecesi sabittir.")
explanation = fis.explain(patient)
score = explanation["score"]
limits = zone_limits(cfg["risk"])
zone = "low" if score < limits[0] else "uncertain" if score < limits[1] else "high"
sick_rate = results["three_zones"]["models"][key][zone]["sick_rate"] if results else None

st.markdown(score_card(score, zone, limits, sick_rate), unsafe_allow_html=True)
st.markdown(rules_card(explanation), unsafe_allow_html=True)
