# Rapor notları

Sayılar, aksi yazılmadıkça elle kurulmuş FIS (20 kural) ve tüm veri (303 hasta) içindir.

- **Monotonluk:** Veri kümesindeki hastalarda uçlarda yön korunur (ihlal yok). Ara değerlerde
  centroid yöntemi tam monotonluğu garanti etmez: ST depresyonunda 139 hastada (en fazla 9,0 puan),
  kalp hızında 171 hastada (en fazla 16,0 puan) ters sapma var.
- **Yuvarlama:** Skor 9 ondalığa yuvarlanır; böylece tam 50 alan hastalar aynı kararı alır.
- **Çelişki:** 18 hasta tam 50 alıyor. Hepsinde düşük ve yüksek risk kuralları eşit güçte; hiçbiri
  "kural ateşlenmedi" durumu değil. Sistem bunu belirsiz ("kanıtlar çelişiyor") olarak raporlar
  (`explain()` ile, henüz yazılmadı).
- **Kapsam:** 243 terim birleşiminin 4'ü kural dışı (yaş orta, ST orta, kalp hızı yüksek, tansiyon ve
  kolesterol yüksek değil). Gerçek verideki hiçbir hasta kuralsız kalmıyor; üyelikler örtüştüğü için
  her hastada en az bir kural 0,4 veya daha güçlü ateşleniyor. Yalnızca baskın terimlere bakılırsa
  3 hasta bu birleşimlere denk geliyor. 21. kural denendi; sürümler arası fark CV değişkenliği içinde
  kaldığı ve seçim yanlılığından kaçınmak için eklenmedi.
- **Doğrulama:** `fis.py` scikit-fuzzy ile karşılaştırıldı; kural güçleri aynı, en büyük skor farkı
  0,15 puan (303 gerçek ve 520 rastgele hasta).
- **Kural ağırlıkları:** Denendi (`experiments/kural_agirliklari.py`; 20 kurala 0,3–1,0 arası ağırlık,
  toplam 36 parametre, 5x2 CV). Kullanılmadı: recall'u artırdığına dair kanıt yok ve 20 ek parametre
  getiriyor.

  | 5x2 CV ortalaması | Doğruluk | Recall | F1 | AUC |
  | --- | --- | --- | --- | --- |
  | Elle kurulmuş | %68,6 | %76,8 | 0,690 | 0,777 |
  | Optimize (16 parametre) | %68,2 | %77,5 | 0,687 | 0,774 |
  | Optimize + ağırlık (36) | %69,6 | %75,2 | 0,691 | 0,777 |
  | Fark (36 − 16), ± katlar arası std | +1,4 ± 2,3 puan | −2,3 ± 7,1 puan | +0,004 | +0,003 |

  Farklar katlar arası değişkenlikten küçük. CV bölmesi değişince recall farkının işareti de değişiyor
  (iki ek 5x2 bölmede −0,1 ve +1,9 puan); önceki denemedeki "yaklaşık 4 puan düşüş" doğrulanmadı.
- **Çapraz doğrulama:** 5x5 CV (25 test katı); optimizasyon her katta yalnızca o katın eğitim verisiyle
  yapılır (`tests/test_no_leakage.py`). Kaynak: `python scripts/run_experiment.py` → `results/results.json`.

  | Model | Doğruluk | Recall | Precision | F1 | AUC |
  | --- | --- | --- | --- | --- | --- |
  | Lojistik regresyon | %72,1 | %64,6 | %71,7 | 0,677 | 0,787 |
  | LR (ayarlı eşik) | %70,8 | %66,6 | %68,9 | 0,673 | 0,787 |
  | Elle kurulmuş FIS | %68,7 | %76,8 | %62,9 | 0,691 | 0,777 |
  | Optimize FIS | %67,9 | %79,4 | %61,7 | 0,692 | 0,767 |

- **Wilcoxon (eşleştirilmiş katlar):** Optimize FIS − LR: recall +14,8 puan (p < 0,001), doğruluk −4,2 puan
  (p = 0,001), AUC −0,019 (p = 0,025), F1 farkı anlamlı değil (p = 0,11). Optimize − elle kurulmuş:
  recall +2,6 puan (p = 0,017), AUC −0,010 (p = 0,048), doğruluk ve F1 farkı anlamlı değil.
  - Sınırlılık: tekrarlı CV katları bağımsız değildir ve çok sayıda test yapıldı; p değerleri olduğundan
    küçük çıkabilir. 0,05'e yakın sonuçlar kesin kanıt sayılmamalı.
- **Ayarlı eşikli LR:** Eşik her katta yalnızca eğitim verisiyle, optimize FIS ile aynı ölçütle
  ((F1 + AUC) / 2) ve aynı aralıkta (40–60) seçilir. AUC eşiğe bağlı olmadığından bu, eğitim F1'ini
  en iyilemekle aynıdır. Ana tablo ve Wilcoxon bu sürümü kullanır. Sınırsız arama (0–100) ek analizdir:

  | | Ana: eşik 40–60 | Ek analiz: eşik sınırsız |
  | --- | --- | --- |
  | Seçilen eşik, ortalama (en düşük–en yüksek) | 46,7 (40,8–53,4) | 40,5 (21,9–53,4) |
  | LR doğruluk / recall / F1 | %70,8 / %66,6 / 0,673 | %67,4 / %71,2 / 0,664 |
  | Optimize FIS − LR: recall | +12,8 puan (p < 0,001) | +8,2 puan (p = 0,002) |
  | Optimize FIS − LR: doğruluk | −2,8 puan (p = 0,009) | +0,5 puan (p = 0,60) |
  | Optimize FIS − LR: F1 | +0,019 (p = 0,052) | +0,028 (p = 0,006) |
  | Optimize FIS − LR: AUC | −0,019 (p = 0,025) | −0,019 (p = 0,025) |

  - Aralık kararı: önce sınırsız sürüm çalıştırıldı, sonra iki modele eşit arama aralığı vermek için
    40–60'a geçildi. Geçiş recall farkını FIS lehine büyüttü; bu yüzden iki sürüm birlikte raporlanmalı.
  - Aynı sayısal aralık aynı anlama gelmez: LR skoru olasılık, FIS skoru ağırlık merkezidir.
- **Açıklayıcı tarama (model eşiği değildir):** LR eşiği CV test katları üzerinde 20–70 arasında tarandı.
  En yüksek doğruluk 56'da, en yüksek recall − yanlış alarm oranı 49'da, en yüksek F1 32'de. Eğriler düz:
  F1, 20–49 arasındaki eşiklerin çoğunda en iyi değerin 0,01 yakınında. Bu değerler test katlarına bakarak
  bulunduğu için hiçbir modelde eşik olarak kullanılmaz.
- **Aynı yanlış alarm oranında recall:** Eşik etkisi çıkarılınca FIS'in genel bir üstünlüğü yok.
  Kat dışı skorlar, 5 tekrarın ortalaması ± std:

  | Yanlış alarm oranı | Lojistik regresyon | Optimize FIS |
  | --- | --- | --- |
  | %20 | %63,5 ± 1,8 | %60,3 ± 2,3 |
  | %30 | %70,3 ± 1,6 | %68,3 ± 2,0 |
  | %40 | %77,0 ± 1,4 | %79,1 ± 0,8 |

  Sınırlılık: farklar 2–3 puan ve bunlar için anlamlılık testi yapılmadı; std yalnızca CV tekrarları
  arasındaki oynamayı gösterir, hasta örneklemi belirsizliğini içermez.
- **Savunulacak iddia:** "FIS daha iyi ayırt ediyor" denemez (AUC LR'den düşük). Denebilecek olan:
  seçtiği çalışma noktası daha duyarlı; bunun bedeli eşit aralıkta 2,8 puan doğruluk (sınırsız aramada
  doğruluk farkı yok). Kararları okunabilir kurallarla açıklanabiliyor.
- **Üç bölgeli analiz:** Skor < 37,5 düşük, 37,5–62,5 belirsiz, ≥ 62,5 yüksek. Sınırlar risk terimlerinin
  kesişim noktalarıdır, veriye bakılarak seçilmedi. CV test skorları, 5 tekrarın ortalaması:

  | Model | Düşük: hasta payı / hastalık oranı | Belirsiz | Yüksek | Düşük bölgede kalan hasta (138'den) |
  | --- | --- | --- | --- | --- |
  | Lojistik regresyon | %46,3 / %25,5 | %24,0 / %41,2 | %29,7 / %80,2 | 35,8 |
  | Elle kurulmuş FIS | %29,0 / %19,3 | %31,7 / %37,5 | %39,3 / %71,4 | 17,0 |
  | Optimize FIS | %33,6 / %20,4 | %29,2 / %41,0 | %37,2 / %71,8 | 20,8 |

  Düşük bölge güvenli bir "elenebilir" bölgesi değil: FIS'te bile yaklaşık her beş kişiden biri hasta.
