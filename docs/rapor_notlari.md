# Rapor notları

Sayılar, aksi yazılmadıkça elle kurulmuş FIS (21 kural) ve tüm veri (303 hasta) içindir.

- **Monotonluk:** Veri kümesindeki hastalarda uçlarda yön korunur (ihlal yok). Ara değerlerde
  centroid yöntemi tam monotonluğu garanti etmez: ST depresyonunda 150 hastada (en fazla 9,0 puan),
  kalp hızında 153 hastada (en fazla 12,0 puan) ters sapma var. 20 kuralla bu sayılar 139 ve 171'di.
- **Yuvarlama:** Skor 9 ondalığa yuvarlanır; böylece tam 50 alan hastalar aynı kararı alır.
- **Çelişki:** 19 hasta tam 50 alıyor (20 kuralla 18'di). Hepsinde düşük ve yüksek risk kuralları eşit
  güçte; hiçbiri "kural ateşlenmedi" durumu değil. Sistem bunu belirsiz ("kanıtlar çelişiyor") olarak
  raporlar (`explain()` ile, henüz yazılmadı).
- **Kapsam:** 243 terim birleşiminin 4'ü kuralsızdı, tek kuralla kapatıldı:
  yaş orta + ST orta + kalp hızı yüksek → risk düşük.
  - Etki: 19 hastanın skoru, 2 hastanın kararı değişti (ikisi de sağlıklı, yanlış alarm olmaktan çıktı).
  - Tüm veri: doğruluk %68,6 → %69,3, recall %76,8 → %76,8.
  - 70/30: doğruluk %68,1 → %69,2, recall %70,7 → %70,7.
  - Sonucu "orta" olan sürüm de denendi; kalp hızında uç yönü 1 hastada bozduğu için seçilmedi.
  - Sınırlılık: bu seçim tüm veriye (test hastaları dahil) bakılarak yapıldı. Doğruluktaki küçük artış
    bağımsız bir iyileşme kanıtı olarak sunulmamalı.
- **Doğrulama:** `fis.py` scikit-fuzzy ile karşılaştırıldı; kural güçleri aynı, en büyük skor farkı 0,14 puan.
- **Kural ağırlıkları:** Denendi (36 parametre): doğruluk ve AUC'de küçük artış, recall'da yaklaşık
  4 puan düşüş. Ana hedef recall olduğu için kullanılmadı. (Bu denemenin kodu ve çıktısı repoda yok.)
