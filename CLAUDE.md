# BM462 – Bulanık mantık ile kalp hastalığı risk tahmini

Plan ve mimari: `PLAN.md`.

## Veri
`data/heart_c.tsv.gz`. Hedef ters kodlu (ham dosyada 1 = sağlıklı): `y = 1 - target`, yani 1 = hasta.

## Prototip
`reference/fuzzy_heart.py`. Yeni kod aynı sonuçları vermeli
(CV'de LR recall ~%65, optimize FIS recall ~%80).

Not: `fis.py` skoru 9 ondalığa yuvarlar; bu yüzden sonuçlar prototipten çok az farklıdır
(örn. tüm veride recall %76,1 → %76,8).
Kural tabanı prototipteki 20 kuraldır; CV sonuçlarına bakarak kural ekleme veya seçme (seçim yanlılığı).

Rapor için notlar `docs/rapor_notlari.md` dosyasında birikir.

## Kurallar
- Modül modül ilerle; her modül testiyle biter.
- Testler geçince commit at.

## Komutlar
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt  # ilk kurulum
pytest
python scripts/run_experiment.py
```

## İlerleme
Modül bitince burayı güncelle.

- [x] `data.py`
- [x] `membership.py`
- [x] `rules.py`
- [x] `fis.py` (`explain()` 3. günde; düşük ve yüksek risk kuralları eşit güçteyse "kanıtlar çelişiyor" göstersin)
- [x] `baseline.py` (düz LR ve ayarlı eşikli LR)
- [x] `evaluate.py`: `metrics()`, 70/30 ayrımı
- [x] `evaluate.py`: `cross_validate()`, Wilcoxon, üç bölgeli analiz
- [x] `optimize.py`
- [x] `scripts/run_experiment.py` (`results/results.json`)
- [x] `plots.py` (`run_experiment.py` çağırır, `results/*.png`)
- [ ] `app/streamlit_app.py`
- [ ] README
