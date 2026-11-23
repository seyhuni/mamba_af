# Faz 3 raporu: temel modeller

Üretim: `src/faz3_run.py`, 2026-11-23 18:13. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) **kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.

Donanım: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.7.1+cu128; bf16 karma hassasiyet. Arama ızgarası: aile başına 12 yapılandırma (planın izin verdiği üst sınır 12). Adım ölçeği: 1.0.

## 1. Kat dışı sonuçlar (seçilen yapılandırma, 5 kat)

| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1.055.489 | 0,15 | 1.800 | 2,0335 | 0,304 | 0,775 | 0,769 | 0,797 | 0,743 | 0,978 | 0,928 |
| CNN + çift yönlü GRU | 1.489.473 | 0,35 | 4.000 | 2,0191 | 0,441 | 0,770 | 0,575 | 0,827 | 0,441 | 0,958 | 0,841 |
| 1B U-Net (Wen ve Kang'dan) | 17.691.889 | 0,50 | 4.000 | 1,9180 | 0,376 | 0,731 | 0,365 | 0,811 | 0,236 | 0,954 | 0,766 |
| Yamalı Transformer | 1.098.433 | 0,45 | 4.000 | 1,8646 | 0,366 | 0,711 | 0,526 | 0,771 | 0,400 | 0,943 | 0,829 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | - | - | - | 1,8618 | 0,362 | 0,710 | 0,477 | 0,848 | 0,332 | 0,948 | 0,762 |
| RR öznitelikleri + XGBoost | - | 0,20 | 1 | 1,6592 | 0,185 | 0,633 | 0,322 | 0,730 | 0,206 | 0,943 | 0,783 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 4.152.353 | 0,45 | 4.000 | 1,6542 | 0,306 | 0,631 | 0,273 | 0,699 | 0,170 | 0,940 | 0,701 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 603.201 | 0,45 | 2.400 | 1,6470 | 0,425 | 0,628 | 0,157 | 0,796 | 0,087 | 0,883 | 0,619 |
| 1B artık CNN, 10 sn pencere | 2.166.577 | 0,30 | 8.000 | 1,6429 | 0,489 | 0,626 | 0,161 | 0,824 | 0,089 | 0,909 | 0,599 |
| RR öznitelikleri + lojistik regresyon | - | 0,25 | 1 | 1,2605 | 0,078 | 0,481 | 0,223 | 0,610 | 0,136 | 0,898 | 0,678 |

Tavan: aynı kayıtlarda kusursuz tahminin resmî skoru (2,6228). Dondurulmuş son işlem kurallarıyla (3 sn boşluk doldurma, 3 sn en kısa atak, 0,1 sn ızgara) referans etiketlerin kendisi 2,4308 alır; hiçbir model bunu geçemez. Atak eşleşmesi: IoU >= 0,5. PÖD: pozitif öngörü değeri.

## 2. Kat bazında resmî skor

| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |
|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1,8976 | 2,4834 | 2,1778 | 1,5653 | 2,0444 |
| CNN + çift yönlü GRU | 1,8667 | 2,8331 | 2,0404 | 1,5008 | 1,8895 |
| 1B U-Net (Wen ve Kang'dan) | 1,7973 | 2,5303 | 2,1107 | 1,4333 | 1,7077 |
| Yamalı Transformer | 1,8997 | 2,5087 | 1,7854 | 1,3754 | 1,7675 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 1,7155 | 2,4823 | 1,9762 | 1,3850 | 1,7617 |
| RR öznitelikleri + XGBoost | 1,6845 | 1,9086 | 1,7577 | 1,3638 | 1,5559 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 1,4967 | 2,1038 | 1,8835 | 1,2330 | 1,5419 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,4916 | 2,3724 | 1,7523 | 1,0674 | 1,5671 |
| 1B artık CNN, 10 sn pencere | 1,3810 | 2,4979 | 1,8087 | 1,0546 | 1,5003 |
| RR öznitelikleri + lojistik regresyon | 1,3092 | 1,1665 | 1,3718 | 1,1791 | 1,2403 |

## 3. Atak süresine göre atak duyarlılığı

| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |
|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,589 (n=418) | 0,939 (n=280) | 0,996 (n=240) |
| CNN + çift yönlü GRU | 0,679 (n=418) | 0,968 (n=280) | 0,921 (n=240) |
| 1B U-Net (Wen ve Kang'dan) | 0,694 (n=418) | 0,968 (n=280) | 0,833 (n=240) |
| Yamalı Transformer | 0,593 (n=418) | 0,957 (n=280) | 0,863 (n=240) |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,689 (n=418) | 0,957 (n=280) | 0,996 (n=240) |
| RR öznitelikleri + XGBoost | 0,459 (n=418) | 0,986 (n=280) | 0,904 (n=240) |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,522 (n=418) | 0,896 (n=280) | 0,779 (n=240) |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,758 (n=418) | 0,929 (n=280) | 0,708 (n=240) |
| 1B artık CNN, 10 sn pencere | 0,809 (n=418) | 0,921 (n=280) | 0,738 (n=240) |
| RR öznitelikleri + lojistik regresyon | 0,244 (n=418) | 0,904 (n=280) | 0,904 (n=240) |

## 4. Arama sonuçları (kat 1 ve 2 doğrulama, kat dışı U)

Arama iki turda yapıldı. Birinci tur: yapılandırma 0-3 (mimari boyutları). İkinci tur: yapılandırma 4-11; birinci turun kat dışı sonuçları görüldükten sonra tasarlandı ve birinci turda seçilen mimariyi sabit tutup örnekleme (AF geçişlerinin payı, hasta dengeli örnekleme), düzenlileştirme (dropout, ağırlık azaltma, etiket yumuşatma, veri artırma) ve eğitim süresini değiştirir. Izgaranın tamamı `configs/faz3.json` dosyasındadır; birinci turun raporu `docs/faz_3_rapor_tur1.md` olarak saklanmıştır. Seçim her iki turda da yalnızca kat 1 ve 2'nin kat dışı resmî skoruna göre yapılır.

- **RR öznitelikleri + XGBoost**: yapılandırma 0: 1,6162; yapılandırma 1: 1,6845; yapılandırma 2: 1,6846; yapılandırma 3: 1,6752; yapılandırma 4: 1,6737; yapılandırma 5: 1,6498; yapılandırma 6: 1,7730; yapılandırma 7: 1,7794; yapılandırma 8: 1,6709; yapılandırma 9: 1,6886; yapılandırma 10: 1,7816; yapılandırma 11: 1,7849 (seçildi)
  - seçilen: `{"max_depth": 6, "n_estimators": 600, "learning_rate": 0.05, "pat_weight": true, "gamma": 1.0, "reg_lambda": 10.0}`
- **RR öznitelikleri + lojistik regresyon**: yapılandırma 0: 1,2060; yapılandırma 1: 1,2329; yapılandırma 2: 1,2345; yapılandırma 3: 1,2347; yapılandırma 4: 1,2357; yapılandırma 5: 1,1789; yapılandırma 6: 1,2446; yapılandırma 7: 1,2373; yapılandırma 8: 1,2395; yapılandırma 9: 1,2313; yapılandırma 10: 1,2453 (seçildi); yapılandırma 11: 1,2256
  - seçilen: `{"C": 10.0, "pat_weight": true, "class_weight": "balanced"}`
- **RR dizisi + çift yönlü LSTM (Wen ve Kang'dan)**: yapılandırma 0: 1,7722; yapılandırma 1: 1,9364; yapılandırma 2: 1,7327; yapılandırma 3: 1,7923; yapılandırma 4: 2,0031; yapılandırma 5: 1,9250; yapılandırma 6: 1,9121; yapılandırma 7: 1,9915; yapılandırma 8: 1,8347; yapılandırma 9: 1,8608; yapılandırma 10: 1,9903; yapılandırma 11: 2,1600 (seçildi)
  - seçilen: `{"batch": 128, "seq_beats": 128, "lr": 0.002, "wd": 0.01, "model": {"hidden": 128, "layers": 3, "drop": 0.3}, "pat_balance": true}`
- **1B artık CNN, 10 sn pencere**: yapılandırma 0: 1,6239; yapılandırma 1: 1,6909; yapılandırma 2: 1,7768; yapılandırma 3: 1,8866; yapılandırma 4: 1,8720; yapılandırma 5: 1,7967; yapılandırma 6: 1,8957; yapılandırma 7: 1,8682; yapılandırma 8: 1,8259; yapılandırma 9: 1,8824; yapılandırma 10: 1,8615; yapılandırma 11: 1,9042 (seçildi)
  - seçilen: `{"batch": 128, "win_s": 5, "hop_s": 0.5, "lr": 0.001, "wd": 0.05, "infer_batch": 512, "model": {"width": 48, "blocks": [1, 1, 1, 1], "drop": 0.3}, "pat_balance": true, "boundary_frac": 0.25, "aug": 2.0, "steps_mult": 2.0}`
- **Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen)**: yapılandırma 0: 1,7259; yapılandırma 1: 1,7032; yapılandırma 2: 1,6782; yapılandırma 3: 1,7245; yapılandırma 4: 1,7169; yapılandırma 5: 1,7057; yapılandırma 6: 1,7485; yapılandırma 7: 1,7039; yapılandırma 8: 1,7313; yapılandırma 9: 1,7904 (seçildi); yapılandırma 10: 1,6129; yapılandırma 11: 1,7701
  - seçilen: `{"batch": 96, "win_s": 12, "hop_s": 0.5, "lr": 0.0005, "wd": 0.01, "infer_batch": 512, "model": {"width": 32, "blocks": [3, 4, 6, 3], "drop": 0.1}, "aug": 2.0, "label_smooth": 0.05}`
- **CNN + çift yönlü GRU**: yapılandırma 0: 2,2279; yapılandırma 1: 2,3091; yapılandırma 2: 2,2575; yapılandırma 3: 2,3191; yapılandırma 4: 2,3335 (seçildi); yapılandırma 5: 2,2007; yapılandırma 6: 2,2966; yapılandırma 7: 2,2585; yapılandırma 8: 2,2788; yapılandırma 9: 2,2535; yapılandırma 10: 2,1983; yapılandırma 11: 2,2062
  - seçilen: `{"batch": 64, "crop_s": 30, "lr": 0.001, "wd": 0.01, "infer_batch": 256, "model": {"width": 128, "n_res": 4, "hidden": 128, "layers": 2, "drop": 0.1}, "boundary_frac": 0.25}`
- **Yamalı Transformer**: yapılandırma 0: 2,0803; yapılandırma 1: 2,1558; yapılandırma 2: 2,1118; yapılandırma 3: 2,1961 (seçildi); yapılandırma 4: 2,0765; yapılandırma 5: 1,9519; yapılandırma 6: 2,1495; yapılandırma 7: 2,0427; yapılandırma 8: 2,1064; yapılandırma 9: 2,1781; yapılandırma 10: 2,0851; yapılandırma 11: 2,0994
  - seçilen: `{"batch": 64, "crop_s": 60, "lr": 0.0005, "wd": 0.05, "infer_batch": 256, "model": {"width": 128, "layers": 4, "heads": 4, "drop": 0.1, "n_res": 1}}`
- **1B U-Net (Wen ve Kang'dan)**: yapılandırma 0: 1,9528; yapılandırma 1: 1,9525; yapılandırma 2: 2,1160; yapılandırma 3: 2,0105; yapılandırma 4: 2,0787; yapılandırma 5: 2,1073; yapılandırma 6: 2,0572; yapılandırma 7: 2,0557; yapılandırma 8: 2,0845; yapılandırma 9: 2,1400 (seçildi); yapılandırma 10: 2,0004; yapılandırma 11: 2,0878
  - seçilen: `{"batch": 48, "crop_s": 30, "lr": 0.001, "wd": 0.01, "boundary_w": 1.0, "infer_batch": 128, "model": {"width": 24, "depth": 5, "drop": 0.0}, "aug": 2.0, "label_smooth": 0.05}`
- **Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan)**: yapılandırma 0: 1,7015; yapılandırma 1: 1,7938; yapılandırma 2: 1,7412; yapılandırma 3: 1,7218; yapılandırma 4: 1,8128; yapılandırma 5: 1,6655; yapılandırma 6: 1,7721; yapılandırma 7: 1,6546; yapılandırma 8: 1,8046; yapılandırma 9: 1,7451; yapılandırma 10: 1,9207 (seçildi); yapılandırma 11: 1,7988
  - seçilen: `{"batch": 256, "win_s": 3, "lr": 0.001, "wd": 0.05, "infer_batch": 512, "model": {"width": 64, "n_res": 8, "layers": 2, "heads": 4, "drop": 0.3}, "pat_balance": true, "aug": 2.0, "label_smooth": 0.05}`

## 5. Hız ve bellek

| Model | Adım/sn | Koşu başına eğitim süresi (sn) | Tepe GPU belleği (MB) |
|---|---|---|---|
| RR öznitelikleri + XGBoost | - | 5 | - |
| RR öznitelikleri + lojistik regresyon | - | 1 | - |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 52,4 | 57 | 1.412 |
| 1B artık CNN, 10 sn pencere | 148,0 | 54 | 1.416 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 63,5 | 63 | 1.416 |
| CNN + çift yönlü GRU | 56,0 | 71 | 2.040 |
| Yamalı Transformer | 19,0 | 210 | 2.029 |
| 1B U-Net (Wen ve Kang'dan) | 23,8 | 168 | 1.656 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 75,2 | 53 | 2.275 |

## 6. Son modeller

88 geliştirme hastasının tamamıyla, üç tohumla eğitildi; ağırlıklar `checkpoints/faz3/` altında (git'e girmez). Eşikler ve adım sayıları `results/faz3/ozet.json` içinde.

## 7. Keşifsel çözümlemeler (kat dışı skorlar)

Bu bölüm analiz planındaki doğrulayıcı testlerden değildir; geliştirme katlarının kat dışı skorları üzerinde betimleyici incelemedir. Kayıt düzeyi skorlar: `results/faz3/oof_U_kayit.csv` (1.156 kayıt, 88 hasta).

### 7.1 Hasta düzeyi bootstrap (10.000 yineleme; p değerleri düzeltilmemiş)

| Model | Kat dışı U | %95 güven aralığı | En iyi modelle fark | Farkın %95 GA | p |
|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,683 - 2,399 | - | - | - |
| CNN + çift yönlü GRU | 2,019 | 1,590 - 2,488 | 0,014 | -0,137 ; 0,160 | 0,809 |
| 1B U-Net (Wen ve Kang'dan) | 1,918 | 1,468 - 2,409 | 0,116 | -0,067 ; 0,293 | 0,203 |
| Yamalı Transformer | 1,865 | 1,514 - 2,230 | 0,169 | 0,024 ; 0,330 | 0,018 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 1,862 | 1,419 - 2,337 | 0,172 | 0,036 ; 0,302 | 0,015 |
| RR öznitelikleri + XGBoost | 1,659 | 1,344 - 1,961 | 0,374 | 0,240 ; 0,527 | < 0,001 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 1,654 | 1,268 - 2,054 | 0,379 | 0,214 ; 0,549 | < 0,001 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,647 | 1,160 - 2,180 | 0,387 | 0,158 ; 0,609 | 0,002 |
| 1B artık CNN, 10 sn pencere | 1,643 | 1,138 - 2,203 | 0,391 | 0,134 ; 0,634 | 0,005 |
| RR öznitelikleri + lojistik regresyon | 1,261 | 0,971 - 1,541 | 0,773 | 0,534 ; 1,071 | < 0,001 |

### 7.2 Kayıt sınıfına göre ortalama U

Tavanlar: AF dışı 1,00; kalıcı 3,00; paroksismal 7,20. Son sütun: tavana uzaklığın sınıflara dağılımı.

| Model | AF dışı | Kalıcı | Paroksismal | Açığın payı: AF dışı / kalıcı / paroksismal |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,853 | 2,981 | 3,979 | %13 / %1 / %86 |
| CNN + çift yönlü GRU | 0,630 | 2,803 | 4,988 | %32 / %11 / %58 |
| 1B U-Net (Wen ve Kang'dan) | 0,413 | 2,768 | 5,131 | %43 / %11 / %46 |
| Yamalı Transformer | 0,657 | 2,637 | 4,259 | %24 / %15 / %61 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,338 | 3,000 | 4,545 | %45 / %0 / %55 |
| RR öznitelikleri + XGBoost | 0,453 | 2,870 | 3,149 | %29 / %4 / %66 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,337 | 2,513 | 4,233 | %36 / %16 / %48 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,059 | 2,544 | 5,038 | %50 / %15 / %35 |
| 1B artık CNN, 10 sn pencere | 0,023 | 2,461 | 5,300 | %52 / %18 / %30 |
| RR öznitelikleri + lojistik regresyon | 0,159 | 2,850 | 1,624 | %32 / %4 / %64 |

### 7.3 En ağırlıklı hastanın etkisi

Kusursuz tahmin puanlarının en büyük payını taşıyan hasta: 25 (pay %12,9; ikinci hasta %5,9; 24 kayıt, paroksismal kayıtlarında 184 atak).

| Model | U (bütün kayıtlar) | U (bu hasta hariç; tavan 2,332) | Bu hastanın kayıtlarında U (tavan 16,33) |
|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,929 | 6,98 |
| CNN + çift yönlü GRU | 2,019 | 1,871 | 9,02 |
| 1B U-Net (Wen ve Kang'dan) | 1,918 | 1,770 | 8,88 |
| Yamalı Transformer | 1,865 | 1,753 | 7,12 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 1,862 | 1,714 | 8,84 |
| RR öznitelikleri + XGBoost | 1,659 | 1,592 | 4,81 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 1,654 | 1,565 | 5,85 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,647 | 1,478 | 9,62 |
| 1B artık CNN, 10 sn pencere | 1,643 | 1,461 | 10,23 |
| RR öznitelikleri + lojistik regresyon | 1,261 | 1,259 | 1,32 |

## 8. Değerlendirme

Faz 3 tamamlandı: dokuz model ailesi ve birleşim kuralı için iki turlu arama (aile başına 12 yapılandırma; plan sınırı), 5 kat çapraz doğrulama ve üç tohumlu son eğitim bitti. İç test seti ve dış veri tabanları açılmadı. Birinci turun (aile başına 4 yapılandırma) raporu ve değerlendirmesi `docs/faz_3_rapor_tur1.md` ve `docs/faz_3_degerlendirme_tur1.md` dosyalarında saklıdır.

### 8.1 Ana sonuç

- En yüksek kat dışı resmî skor **U = 2,0335** (RR dizisi + çift yönlü LSTM): kusursuz tahminin (2,6228) %77,5'i, dondurulmuş son işlem kurallarıyla ulaşılabilecek en yüksek değerin (2,4308) %83,7'si.
- Planın 10. bölümündeki kurala göre (kat dışı resmî skor) **"en iyi temel model" = RR dizisi + çift yönlü LSTM.** Birinci turda bu sıfat CNN + çift yönlü GRU'daydı; ikinci turdan sonra değişti. H1'in ikinci karşılaştırması RR-LSTM'ye karşı yapılacak.
- RR-LSTM atak düzeyi F1'de de önde (0,769; duyarlılık 0,797, pozitif öngörü değeri 0,743). İkinci sıradaki CNN + GRU 0,575, Transformer 0,526.
- **İlk üç model resmî skorda birbirinden ayırt edilemiyor** (bölüm 7.1): RR-LSTM ile CNN + GRU farkı 0,014 (%95 GA -0,137 ; +0,160; p = 0,81), U-Net ile farkı 0,116 (p = 0,20). Transformer ve birleşim kuralıyla fark düzeltilmemiş p değerleriyle 0,02 düzeyinde; çoklu karşılaştırma düzeltmesinden sonra bunlar da kesin sayılmamalı.

### 8.2 İkinci tur ne kazandırdı?

| Model | Birinci tur U | İkinci tur U | Fark | Seçilen yapılandırmada değişen |
|---|---|---|---|---|
| RR dizisi + LSTM | 1,8954 | 2,0335 | +0,138 | 3 katman, dropout 0,3, hasta dengeli örnekleme |
| 1B U-Net | 1,8344 | 1,9180 | +0,084 | güçlü veri artırma, etiket yumuşatma |
| Wen ve Kang birleşimi | 1,7930 | 1,8618 | +0,069 | (bileşenleri değişti) |
| Hu ve ark. tarzı | 1,5819 | 1,6470 | +0,065 | hasta dengeli, dropout 0,3, veri artırma, etiket yumuşatma |
| RR + XGBoost | 1,6267 | 1,6592 | +0,033 | hasta ağırlıkları, daha güçlü düzenlileştirme |
| Derin artık ağ (12 sn) | 1,6215 | 1,6542 | +0,033 | güçlü veri artırma, etiket yumuşatma |
| 1B artık CNN (pencere) | 1,6167 | 1,6429 | +0,026 | birleşik düzenlileştirme, iki kat adım |
| CNN + çift yönlü GRU | 1,9987 | 2,0191 | +0,020 | AF geçişi payı 0,25 |
| RR + lojistik regresyon | 1,2473 | 1,2605 | +0,013 | hasta ağırlıkları, sınıf dengesi |
| Yamalı Transformer | 1,8646 | 1,8646 | 0 | ikinci tur yapılandırmalarının hiçbiri aramada öncekini geçemedi |

- Kazanç RR-LSTM dışında küçük (en çok +0,08). Birinci turdan sonra öne sürdüğüm "AF geçişlerinin fazla örneklenmesi yanlış atakları artırıyor" açıklaması **doğrulanmadı**: geçiş payını düşüren yapılandırmalar çoğu ailede seçilmedi ve AF dışı kayıtlardaki özgüllük yerinde saydı (CNN + GRU 0,765 -> 0,758; Transformer 0,777). Yanlış ataklar yalnızca U-Net'te belirgin azaldı (3.533 -> 2.467; özgüllük 0,477 -> 0,615).
- RR-LSTM'nin kazancının büyük bölümü hasta 25'ten geliyor (o hastanın kayıtlarında U 1,78 -> 6,98; hasta 25 hariç skor 1,898 -> 1,929). Yeni yapılandırma kısa atakları da daha iyi buluyor (30 sn'den kısa ataklarda duyarlılık 0,409 -> 0,589).
- Hu ve ark. tarzı modelde eşik artık ızgaranın alt sınırında değil (0,05 -> 0,45).
- **Sonuç:** on iki yapılandırmalık bütçeyle temel modellerin hata yapısı esasta değişmedi; sıralamada yalnızca ilk iki model yer değiştirdi ve aralarındaki fark istatistiksel olarak ayırt edilemiyor. Kalan açık hiperparametre ayarından çok yapısal nedenlerle ilgili görünüyor (bölüm 8.3). "Temel modeller az ayarlandı" itirazına karşı artık iki turun tamamı raporlanabilir.

### 8.3 Hatalar nerede? (bölüm 7.2 ve 7.3)

- **Paroksismal kayıtlar:** en iyi modelde tavana uzaklığın %86'sı burada (RR-LSTM: 3,98 / 7,20). Dalga biçimi modelleri bu sınıfta daha yüksek (CNN + GRU 4,99; U-Net 5,13; pencere CNN 5,30) ama AF dışı kayıtlarda kaybediyor.
- **AF dışı kayıtlarda yanlış atak:** RR-LSTM 0,853 / 1,00 ile en temiz model; CNN + GRU 0,630; U-Net 0,413; pencere tabanlı ve vuruş tabanlı modeller 0,02-0,34. Atak pozitif öngörü değeri RR-LSTM dışında 0,09-0,44.
- **İki hata türünü birden çözen temel model yok.** Birleşim kuralı da çözmüyor: duyarlılığı artırıyor (0,848) ama yanlış atakları topluyor ve en iyi bileşeninden düşük kalıyor (1,862 < 2,034).
- **Tek hastanın ağırlığı:** hasta 25 (24 kayıt, 184 atak, çoğu AFL) kusursuz tahmin puanlarının %12,9'unu taşıyor. Bu hasta hariç sıralama: RR-LSTM 1,929 > CNN + GRU 1,871 > U-Net 1,770 > Transformer 1,753. RR-LSTM bu hasta olsa da olmasa da önde; ama makalede "hasta 25 hariç" duyarlılık sonucu verilmeli. İç testte de AFL'li bir hasta (79) var.
- **Katlar arası fark büyük:** lojistik regresyon dışındaki bütün modeller en düşük skoru kat 4'te alıyor (1,05-1,57), en yükseği çoğunlukla kat 2'de (hasta 25'in katı).

### 8.4 Sınırlılıklar ve dürüstlük notları

- **Yeniden uygulamalar yayımlanmış performansı yeniden üretmiyor.** Wen ve Kang (gizli test 2,5440), Hu ve ark. (2,6935) ve yarışma birincisi (3,2275) kendi son işlem zincirleri, topluluk modelleri ve iki kanalla raporlandı; gizli test ile bizim katlarımız karşılaştırılamaz. Buradaki sürümler tek kanal ve ortak son işlemle çalışan sadeleştirilmiş uyarlamalardır; makalede "esinlenilmiş temel model" denmeli.
- **Kat dışı skorlar hafif iyimserdir:** yapılandırma, eşik ve durma adımı aynı geliştirme katlarından seçildi; ikinci turun ızgarası da birinci turun beş katlı sonuçları görüldükten sonra tasarlandı. Yansız tahmin iç testten gelecek.
- **Arama katlarının temsil gücü sınırlı:** seçim yalnızca kat 1 ve 2'ye göre yapılıyor (plan) ve kat 2'ye hasta 25 hâkim. Aramadaki skorlar (RR-LSTM 2,16) beş kattaki skordan (2,03) yüksek.
- **Aşırı uyum işareti sürüyor:** RR-LSTM'de seçilen durma noktası denenen en erken nokta (adımların %60'ı).
- **Resmî skor yanlış atakları hafif cezalandırıyor:** U-Net 2.467 yanlış atakla U = 1,92 alıyor (atak F1 0,37). Eşikler resmî skora göre seçildiği için dış setlerdeki atak F1'i (P2) dalga biçimi modellerinde düşük çıkabilir. Bu planın bilinen sonucu; değiştirilmedi.
- **Son işlem kurallarının tavanı 2,4308** (kusursuz tahminin %92,7'si). 23.11.2026 tarihli karar doğrultusunda kurallara dokunulmadı; kural tavanı sınırlılık olarak raporlanacak, alternatif kurallar Faz 5'te "keşifsel" duyarlılık analizi olarak verilecek.
- **İstatistiksel güç:** 88 hastayla en iyi iki model arasındaki farkın %95 güven aralığı yaklaşık ±0,15. İç test 17 hasta içerdiği için H1'in resmî skor (P1) ayağında ancak büyük farklar gösterilebilir. Dış setlerdeki atak F1 (P2) daha çok kayıtla hesaplanacak; daha bilgilendirici olması beklenir, ama bu henüz sınanmadı.
- **Çalıştırma kesintileri:** süreç iki kez beklenmedik biçimde durdu (23.11.2026 01:52 ve 16:17). İkincisinin kaydı var: PyTorch'un ekran kartı kitaplığında "access violation" (U-Net ileri geçişi, `max_pool1d`). Kök neden doğrulanamadı. Yarım kalan koşular kaydedilmez ve aynı tohumla baştan eğitilir; biten koşuların sonuçlarını etkilediğine dair bir işaret görülmedi. `faz3_run.py` artık çökme durumunda kendiliğinden yeniden başlıyor; üçüncü oturum (16:25-18:13) kesintisiz bitti.

### 8.5 Faz 4 için çıkarımlar

1. **Çıta:** geliştirme katlarında resmî skor 2,03 ve atak F1 0,77 (ikisi de RR-LSTM). Yaklaşık 1 milyon parametreli bir RR modeli, dalga biçimi gören bütün temel modellerin önünde ya da onlarla aynı düzeyde. Önerilen Mamba modelinin bunu geçmesi için kısa atakları yakalarken AF dışı kayıtlarda yanlış atak üretmemesi gerekiyor. Uzun bağlamın bunu sağlayacağı bir beklentidir; henüz kanıt yok ve sonuç olumsuz da çıkabilir.
2. **Girdi temsili ablasyonu (ham EKG, RR, ikisi birlikte; plan bölüm 11) önem kazandı:** iki temsilin hataları birbirini tamamlıyor. Plan, önerilen modeli "yerel CNN kodlayıcı + Mamba" diye tanımlıyor (yani ham EKG girdili) ama birincil girdi temsilini ayrı bir cümleyle sabitlemiyor. Faz 4 başlamadan, hiçbir Mamba sonucu görülmeden bu yazılı olarak netleştirilmeli.
3. **Düzenlileştirme ve hasta dengeli örnekleme** önerilen modellerin arama ızgarasına baştan konmalı; ikinci turda seçilen yapılandırmaların çoğunda bunlar var.
4. **Uzun koşular için ara kayıt şart:** Mamba eğitimleri tek koşuda uzun sürebilir; çökme riski nedeniyle koşu içinde ara kayıt ve kaldığı yerden devam baştan yazılacak.
