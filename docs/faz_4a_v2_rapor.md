# Faz 4A raporu: önerilen Mamba modeli ve ablasyonları (ikinci çalıştırma, iki aşamalı eğitim)

Üretim: `src/faz4_run.py`, 2026-12-01 01:58. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) **kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.

Donanım: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.7.1+cu128; bf16 karma hassasiyet (durum-uzay taraması float32). Adım ölçeği: 1.0.

Model: yerel CNN kodlayıcı (10 Hz öznitelik) + seçici durum-uzay (Mamba) blokları + adım başına AF olasılığı. Saf PyTorch uygulaması (`src/af_mamba.py`); tarama yaklaşıksız değil, kesin hesaplanır. Birincil model tek yönlüdür ve çıkarımda durumunu kayıt boyunca taşır. Ablasyonlar, seçilen yapılandırmada tek bir şeyi değiştirir ve ayrıca ayarlanmaz.

**Bu, Faz 4A'nın ikinci çalıştırmasıdır (plan bölüm 14.2, plan dışı değişiklik).** İlk çalıştırmada 30 dakikalık kırpıntıyla eğitilen ham EKG modelleri yakınsamadı (`docs/faz_4a_rapor.md`, bölüm 8). Burada her model adımların ilk yarısında 30 sn'lik kırpıntılarla, ikinci yarısında kendi bağlam uzunluğuyla eğitilir; ızgara, ablasyonlar, adım sayısı ve adım başına sinyal süresi ilk çalıştırmayla aynıdır. İlk çalıştırmanın sonuçları `results/faz4/` altında durmaktadır.

## 1. Kat dışı sonuçlar

| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mamba, çift yönlü | 1.271.233 | 0,10 | 1.200 | 1,9352 | 0,270 | 0,738 | 0,678 | 0,771 | 0,606 | 0,971 | 0,892 |
| Mamba, 2 blok | 608.705 | 0,35 | 1.200 | 1,8372 | 0,420 | 0,700 | 0,566 | 0,797 | 0,439 | 0,945 | 0,790 |
| Mamba, ham EKG, tam bağlam (birincil) | 829.889 | 0,30 | 1.200 | 1,8353 | 0,334 | 0,700 | 0,627 | 0,796 | 0,517 | 0,963 | 0,814 |
| Mamba, EKG + RR girdisi | 846.913 | 0,30 | 1.200 | 1,8315 | 0,207 | 0,698 | 0,599 | 0,738 | 0,505 | 0,962 | 0,860 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 829.889 | 0,35 | 1.200 | 1,8244 | 0,307 | 0,696 | 0,622 | 0,787 | 0,515 | 0,963 | 0,813 |
| Mamba, 6 blok | 1.051.073 | 0,30 | 1.200 | 1,8169 | 0,126 | 0,693 | 0,624 | 0,758 | 0,530 | 0,969 | 0,853 |
| Mamba, RR girdisi | 541.953 | 0,45 | 1.200 | 1,7978 | 0,182 | 0,685 | 0,582 | 0,751 | 0,475 | 0,967 | 0,841 |
| Mamba, 5 dk bağlam | 829.889 | 0,55 | 960 | 1,7335 | 0,195 | 0,661 | 0,518 | 0,731 | 0,401 | 0,955 | 0,797 |
| Mamba, 30 sn bağlam | 829.889 | 0,50 | 720 | 1,6985 | 0,420 | 0,648 | 0,273 | 0,776 | 0,166 | 0,919 | 0,689 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3 temel modeli) | 1.055.489 | 0,15 | 1.800 | 2,0335 | 0,304 | 0,775 | 0,769 | 0,797 | 0,743 | 0,978 | 0,928 |
| CNN + çift yönlü GRU (Faz 3 temel modeli) | 1.489.473 | 0,35 | 4.000 | 2,0191 | 0,441 | 0,770 | 0,575 | 0,827 | 0,441 | 0,958 | 0,841 |
| 1B U-Net (Wen ve Kang'dan) (Faz 3 temel modeli) | 17.691.889 | 0,50 | 4.000 | 1,9180 | 0,376 | 0,731 | 0,365 | 0,811 | 0,236 | 0,954 | 0,766 |
| Yamalı Transformer (Faz 3 temel modeli) | 1.098.433 | 0,45 | 4.000 | 1,8646 | 0,366 | 0,711 | 0,526 | 0,771 | 0,400 | 0,943 | 0,829 |

Tavan: kusursuz tahminin resmî skoru (2,6228); dondurulmuş son işlem kurallarıyla ulaşılabilecek en yüksek değer 2,4308. Atak eşleşmesi: IoU >= 0,5. PÖD: pozitif öngörü değeri. Temel modellerin satırları Faz 3 raporundan alınmıştır.

## 2. Kat bazında resmî skor

| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |
|---|---|---|---|---|---|
| Mamba, çift yönlü | 1,9758 | 2,2312 | 1,9598 | 1,4269 | 2,0678 |
| Mamba, 2 blok | 1,6217 | 2,6082 | 1,8026 | 1,3487 | 1,8646 |
| Mamba, ham EKG, tam bağlam (birincil) | 1,8104 | 2,4384 | 1,7886 | 1,4054 | 1,7533 |
| Mamba, EKG + RR girdisi | 1,8947 | 2,0486 | 1,8308 | 1,4389 | 1,9306 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,8121 | 2,3674 | 1,7655 | 1,4112 | 1,7844 |
| Mamba, 6 blok | 1,8691 | 1,8939 | 1,7875 | 1,5855 | 1,9426 |
| Mamba, RR girdisi | 1,8198 | 1,8926 | 1,9498 | 1,4371 | 1,8507 |
| Mamba, 5 dk bağlam | 1,7280 | 2,0849 | 1,7252 | 1,4943 | 1,6409 |
| Mamba, 30 sn bağlam | 1,4962 | 2,4562 | 1,7806 | 1,1968 | 1,5951 |

## 3. Atak süresine göre atak duyarlılığı

| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |
|---|---|---|---|
| Mamba, çift yönlü | 0,524 (n=418) | 0,946 (n=280) | 0,996 (n=240) |
| Mamba, 2 blok | 0,639 (n=418) | 0,904 (n=280) | 0,950 (n=240) |
| Mamba, ham EKG, tam bağlam (birincil) | 0,596 (n=418) | 0,946 (n=280) | 0,971 (n=240) |
| Mamba, EKG + RR girdisi | 0,478 (n=418) | 0,914 (n=280) | 0,983 (n=240) |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,581 (n=418) | 0,939 (n=280) | 0,967 (n=240) |
| Mamba, 6 blok | 0,505 (n=418) | 0,946 (n=280) | 0,979 (n=240) |
| Mamba, RR girdisi | 0,483 (n=418) | 0,946 (n=280) | 0,988 (n=240) |
| Mamba, 5 dk bağlam | 0,505 (n=418) | 0,950 (n=280) | 0,871 (n=240) |
| Mamba, 30 sn bağlam | 0,701 (n=418) | 0,896 (n=280) | 0,767 (n=240) |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3) | 0,589 (n=418) | 0,939 (n=280) | 0,996 (n=240) |
| CNN + çift yönlü GRU (Faz 3) | 0,679 (n=418) | 0,968 (n=280) | 0,921 (n=240) |
| 1B U-Net (Wen ve Kang'dan) (Faz 3) | 0,694 (n=418) | 0,968 (n=280) | 0,833 (n=240) |
| Yamalı Transformer (Faz 3) | 0,593 (n=418) | 0,957 (n=280) | 0,863 (n=240) |

## 4. Birincil modelin araması (kat 1 ve 2 doğrulama; 12 yapılandırma, plan sınırı 12)

Izgara, hiçbir Mamba sonucu görülmeden önce yazıldı (`configs/faz4.json`). Temel yapılandırma: `{"crop_s": 1800, "signal_s": 7200, "lr": 0.001, "wd": 0.05, "delay_s": 5, "pat_balance": true, "boundary_frac": 0.25, "aug": 2.0, "label_smooth": 0.0, "infer_batch": 8, "model": {"width": 128, "layers": 4, "d_state": 8, "expand": 2, "drop": 0.1, "down": 4, "n_res": 1, "inputs": "ecg", "bidir": false}, "warm_s": 30, "warm_frac": 0.5}`

| No | Temel yapılandırmadan fark | Kat dışı U (kat 1-2) |
|---|---|---|
| 0 | `{}` | 1,9692 |
| 1 | `{"delay_s": 0}` | 1,9475 |
| 2 | `{"delay_s": 2}` | 2,1059 **(seçildi)** |
| 3 | `{"delay_s": 10}` | 1,8868 |
| 4 | `{"model": {"width": 64}}` | 1,7753 |
| 5 | `{"model": {"layers": 2}}` | 1,8297 |
| 6 | `{"model": {"layers": 6}}` | 2,0108 |
| 7 | `{"model": {"down": 2}}` | 1,8981 |
| 8 | `{"wd": 0.1, "model": {"drop": 0.3}}` | 1,9289 |
| 9 | `{"pat_balance": false, "boundary_frac": 0.5, "aug": 1.0}` | 2,0481 |
| 10 | `{"lr": 0.0005, "label_smooth": 0.05}` | 1,9070 |
| 11 | `{"model": {"width": 192, "d_state": 16}}` | 1,8544 |

## 5. Ablasyonlar (seçilen yapılandırmada tek değişiklik)

| Model | Değişen | Resmî skor U | Birincil modelle fark | Atak F1 | Birincil modelle fark |
|---|---|---|---|---|---|
| Mamba, çift yönlü | `{"delay_s": 0, "infer_window_s": 1800, "model": {"bidir": true}}` | 1,9352 | 0,100 | 0,678 | 0,052 |
| Mamba, 2 blok | `{"model": {"layers": 2}}` | 1,8372 | 0,002 | 0,566 | -0,061 |
| Mamba, EKG + RR girdisi | `{"model": {"inputs": "ecg+rr"}}` | 1,8315 | -0,004 | 0,599 | -0,027 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | `{"infer_window_s": 1800}` | 1,8244 | -0,011 | 0,622 | -0,004 |
| Mamba, 6 blok | `{"model": {"layers": 6}}` | 1,8169 | -0,018 | 0,624 | -0,003 |
| Mamba, RR girdisi | `{"model": {"inputs": "rr"}}` | 1,7978 | -0,038 | 0,582 | -0,045 |
| Mamba, 5 dk bağlam | `{"crop_s": 300, "infer_window_s": 300}` | 1,7335 | -0,102 | 0,518 | -0,109 |
| Mamba, 30 sn bağlam | `{"crop_s": 30, "infer_window_s": 30}` | 1,6985 | -0,137 | 0,273 | -0,353 |

Farkların güven aralıkları bölüm 7.1'dedir (orada farklar en iyi modele göre verilir). CPSC2021 kayıtlarının çoğu 30 dakikadan kısa olduğu için "30 dk bağlam" ile "tam bağlam" bu veride neredeyse aynıdır; bağlam ablasyonunun asıl okunacağı yer Faz 5'teki dış veri tabanlarıdır.

## 6. Eğitim sağlığı, hız ve bellek

Eğitim kaybı: son değerlendirme diliminin ortalaması, beş katın en düşük ve en yüksek değeri (şans düzeyi 0,693). Son dilimde eğitim kaybı 0,5'in üzerinde olan koşular "öğrenmedi" sayılır (plan 14.2).

| Model | Yığın / parça | Eğitim kaybı (katlar) | Öğrenmeyen koşu | Adım/sn | Koşu başına eğitim süresi (sn) | Tepe GPU belleği (MB) |
|---|---|---|---|---|---|---|
| Mamba, çift yönlü | 4 / 2 | 0,008 - 0,012 | 0 | 2,9 | 416 | 5.707 |
| Mamba, 2 blok | 4 / 1 | 0,022 - 0,033 | 0 | 10,7 | 112 | 3.873 |
| Mamba, ham EKG, tam bağlam (birincil) | 4 / 1 | 0,015 - 0,026 | 0 | 5,8 | 207 | 6.094 |
| Mamba, EKG + RR girdisi | 4 / 1 | 0,007 - 0,016 | 0 | 5,8 | 208 | 6.119 |
| Mamba, 6 blok | 4 / 2 | 0,012 - 0,021 | 0 | 3,8 | 316 | 4.617 |
| Mamba, RR girdisi | 4 / 1 | 0,009 - 0,020 | 0 | 6,1 | 197 | 5.911 |
| Mamba, 5 dk bağlam | 24 / 1 | 0,015 - 0,023 | 0 | 5,9 | 204 | 6.093 |
| Mamba, 30 sn bağlam | 240 / 1 | 0,030 - 0,038 | 0 | 5,5 | 218 | 6.084 |

## 7. Keşifsel çözümlemeler (kat dışı skorlar)

Bu bölüm analiz planındaki doğrulayıcı testlerden değildir; geliştirme katlarının kat dışı skorları üzerinde betimleyici incelemedir. Kayıt düzeyi skorlar: `results/faz4v2/oof_U_kayit.csv` (1.156 kayıt, 88 hasta).

### 7.1 Hasta düzeyi bootstrap (10.000 yineleme; p değerleri düzeltilmemiş)

| Model | Kat dışı U | %95 güven aralığı | En iyi modelle fark | Farkın %95 GA | p |
|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,683 - 2,399 | - | - | - |
| CNN + çift yönlü GRU | 2,019 | 1,590 - 2,488 | 0,014 | -0,137 ; 0,160 | 0,809 |
| Mamba, çift yönlü | 1,935 | 1,627 - 2,236 | 0,098 | -0,001 ; 0,223 | 0,051 |
| 1B U-Net (Wen ve Kang'dan) | 1,918 | 1,468 - 2,409 | 0,116 | -0,067 ; 0,293 | 0,203 |
| Yamalı Transformer | 1,865 | 1,514 - 2,230 | 0,169 | 0,024 ; 0,330 | 0,018 |
| Mamba, 2 blok | 1,837 | 1,448 - 2,254 | 0,196 | 0,052 ; 0,356 | 0,004 |
| Mamba, ham EKG, tam bağlam (birincil) | 1,835 | 1,479 - 2,196 | 0,198 | 0,086 ; 0,323 | < 0,001 |
| Mamba, EKG + RR girdisi | 1,832 | 1,537 - 2,115 | 0,202 | 0,038 ; 0,415 | 0,006 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,824 | 1,474 - 2,175 | 0,209 | 0,095 ; 0,341 | < 0,001 |
| Mamba, 6 blok | 1,817 | 1,530 - 2,092 | 0,217 | 0,057 ; 0,417 | 0,003 |
| Mamba, RR girdisi | 1,798 | 1,491 - 2,091 | 0,236 | 0,107 ; 0,402 | < 0,001 |
| Mamba, 5 dk bağlam | 1,734 | 1,426 - 2,038 | 0,300 | 0,122 ; 0,496 | < 0,001 |
| Mamba, 30 sn bağlam | 1,699 | 1,266 - 2,164 | 0,335 | 0,141 ; 0,543 | < 0,001 |

### 7.2 Kayıt sınıfına göre ortalama U

Tavanlar: AF dışı 1,00; kalıcı 3,00; paroksismal 7,20. Son sütun: tavana uzaklığın sınıflara dağılımı.

| Model | AF dışı | Kalıcı | Paroksismal | Açığın payı: AF dışı / kalıcı / paroksismal |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,853 | 2,981 | 3,979 | %13 / %1 / %86 |
| CNN + çift yönlü GRU | 0,630 | 2,803 | 4,988 | %32 / %11 / %58 |
| Mamba, çift yönlü | 0,749 | 2,987 | 3,684 | %19 / %1 / %80 |
| 1B U-Net (Wen ve Kang'dan) | 0,413 | 2,768 | 5,131 | %43 / %11 / %46 |
| Yamalı Transformer | 0,657 | 2,637 | 4,259 | %24 / %15 / %61 |
| Mamba, 2 blok | 0,509 | 2,763 | 4,313 | %32 / %10 / %58 |
| Mamba, ham EKG, tam bağlam (birincil) | 0,535 | 2,850 | 4,036 | %31 / %6 / %63 |
| Mamba, EKG + RR girdisi | 0,654 | 2,960 | 3,394 | %23 / %2 / %76 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,537 | 2,838 | 3,985 | %30 / %7 / %63 |
| Mamba, 6 blok | 0,657 | 2,897 | 3,419 | %22 / %4 / %74 |
| Mamba, RR girdisi | 0,597 | 2,952 | 3,385 | %25 / %2 / %73 |
| Mamba, 5 dk bağlam | 0,585 | 2,610 | 3,720 | %24 / %14 / %62 |
| Mamba, 30 sn bağlam | 0,328 | 2,369 | 4,841 | %38 / %22 / %40 |

### 7.3 En ağırlıklı hastanın etkisi

Kusursuz tahmin puanlarının en büyük payını taşıyan hasta: 25 (pay %12,9; ikinci hasta %5,9; 24 kayıt, paroksismal kayıtlarında 184 atak).

| Model | U (bütün kayıtlar) | U (bu hasta hariç; tavan 2,332) | Bu hastanın kayıtlarında U (tavan 16,33) |
|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,929 | 6,98 |
| CNN + çift yönlü GRU | 2,019 | 1,871 | 9,02 |
| Mamba, çift yönlü | 1,935 | 1,875 | 4,79 |
| 1B U-Net (Wen ve Kang'dan) | 1,918 | 1,770 | 8,88 |
| Yamalı Transformer | 1,865 | 1,753 | 7,12 |
| Mamba, 2 blok | 1,837 | 1,703 | 8,16 |
| Mamba, ham EKG, tam bağlam (birincil) | 1,835 | 1,727 | 6,95 |
| Mamba, EKG + RR girdisi | 1,832 | 1,791 | 3,73 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,824 | 1,721 | 6,72 |
| Mamba, 6 blok | 1,817 | 1,781 | 3,51 |
| Mamba, RR girdisi | 1,798 | 1,757 | 3,73 |
| Mamba, 5 dk bağlam | 1,734 | 1,678 | 4,38 |
| Mamba, 30 sn bağlam | 1,699 | 1,557 | 8,37 |

## 8. Değerlendirme

Faz 4A'nın ikinci çalıştırması (plan 14.2) 01.12.2026 01:59'da bitti. İç test seti ve dış veri tabanları açılmadı. Düzeltilmiş eğitim işe yaradı: bütün modeller yakınsadı. Ama birincil Mamba modeli geliştirme katlarında en iyi temel modelin gerisinde kaldı. Aşağıdaki karşılaştırmalar (hasta düzeyi bootstrap, 10.000 yineleme, düzeltilmemiş p) keşifseldir; doğrulayıcı testler Faz 5'te iç test ve dış setlerde yapılacak.

### 8.1 Ana sonuç

- **Eğitim sağlığı:** son değerlendirme diliminde eğitim kaybı bütün koşularda 0,007 - 0,038; "öğrenmedi" ölçütüne (0,5) takılan koşu yok. İlk çalıştırmada birincil modelde ilk 720 adımın ortalaması 0,43 - 0,54 idi.
- **Birincil model** (ham EKG, tek yönlü, tam bağlam; aramada seçilen yapılandırma: karar gecikmesi 2 sn): **kat dışı U = 1,8353** (kusursuz tahminin %70'i), **atak F1 = 0,627**. İlk çalıştırmada 1,2586 ve 0,368 idi.
- **En iyi temel modelle karşılaştırma (H1'in ikinci ayağının geliştirme katlarındaki görünümü):** RR-LSTM'nin 0,198 altında (%95 GA -0,323 ; -0,086; p < 0,001); atak F1'de de geride (0,627'ye karşı 0,769). **Önerilen birincil model geliştirme katlarında en iyi temel modeli geçemedi; fark istatistiksel olarak da belirgin.**
- **Diğer temel modellerle:** CNN + GRU'nun 0,184 altında (GA -0,353 ; -0,047; p = 0,003); U-Net (-0,083; p = 0,43) ve Transformer (-0,029; p = 0,54) ile ayırt edilemiyor. Atak F1'de ise CNN + GRU (0,575), Transformer (0,526) ve U-Net'in (0,365) üstünde; yani dalga biçimi gören modeller içinde en az yanlış atak üreten o (699 yanlış atak; CNN + GRU 983).

### 8.2 Bağlam uzunluğu (H1'in birinci ayağının geliştirme katlarındaki görünümü)

| Bağlam | U | Atak F1 | Yanlış atak | AF var/yok özgüllüğü | < 30 sn ataklarda duyarlılık |
|---|---|---|---|---|---|
| 30 sn | 1,6985 | 0,273 | 3.663 | 0,558 | 0,701 |
| 5 dk | 1,7335 | 0,518 | 1.026 | 0,730 | 0,505 |
| 30 dk (durum sıfırlanır) | 1,8244 | 0,622 | 696 | 0,702 | 0,581 |
| Tam kayıt (birincil) | 1,8353 | 0,627 | 699 | 0,700 | 0,596 |

- Sıralama H1'in öngördüğü yönde ve tutarlı: bağlam uzadıkça skor ve atak F1 artıyor.
- **Resmî skordaki farklar istatistiksel olarak kesin değil:** tam bağlam - 30 sn = +0,137 (GA -0,048 ; +0,319; p = 0,14); tam bağlam - 5 dk = +0,102 (GA -0,030 ; +0,257; p = 0,16).
- Atak F1'deki fark büyük (0,627'ye karşı 0,273) ve yanlış atak sayısından geliyor (699'a karşı 3.663). Atak F1 için güven aralığı bu fazda hesaplanmadı.
- **H1'in "fark kısa ataklarda belirgindir" beklentisi bu veride görülmüyor, tersi görülüyor:** 30 sn'den kısa ataklarda duyarlılık 30 sn bağlamlı modelde daha yüksek (0,701'e karşı 0,596). Uzun bağlamın kazancı kısa atakları daha çok bulmak değil, yanlış atakları azaltmak.
- "30 dk" ile "tam kayıt" beklendiği gibi neredeyse aynı (+0,011; p = 0,25): CPSC2021 kayıtlarının çoğu 30 dakikadan kısa. Bu ablasyonun asıl okunacağı yer dış setlerdir.
- Çekinceler: her varyant tek yapılandırma ve kat başına tek tohumla eğitildi; tek yönlü bir modelde 30 sn'lik pencere ortalamada 15-20 sn geçmiş bağlam demektir; ilk (başarısız) çalıştırmada sıralama tersti, yani sonuç eğitimin düzgün olmasına duyarlı.

### 8.3 Diğer ablasyonlar

| Değişiklik | U | Birincil modelle fark (%95 GA; p) | Atak F1 |
|---|---|---|---|
| Çift yönlü (karar gecikmesi yok) | 1,9352 | +0,100 (-0,031 ; +0,216; 0,12) | 0,678 |
| 2 blok | 1,8372 | +0,002 (-0,123 ; +0,113; 0,93) | 0,566 |
| EKG + RR girdisi | 1,8315 | -0,004 (-0,179 ; +0,143; 0,95) | 0,599 |
| 6 blok | 1,8169 | -0,018 (-0,195 ; +0,111; 0,92) | 0,624 |
| RR girdisi | 1,7978 | -0,038 (-0,219 ; +0,116; 0,72) | 0,582 |

- **Yön:** çift yönlü sürüm en yüksek Mamba skorunu verdi ve RR-LSTM'den ayırt edilemiyor (-0,098; GA -0,223 ; +0,001; p = 0,051); AF dışı kayıtlarda en temiz Mamba da o (özgüllük 0,842; 471 yanlış atak). Tek yönlü modelle farkı kesin değil.
- **Girdi:** RR eklemek kazanç getirmedi; RR'nin tek başına kullanılması da ham EKG'den iyi değil. Faz 3'ten sonra "iki temsil birbirini tamamlıyor" diye yazmıştım; bu ablasyon o beklentiyi desteklemedi.
- **Aynı girdi, farklı model:** RR girdili tek yönlü Mamba, RR girdili çift yönlü LSTM'nin 0,236 altında (GA -0,402 ; -0,107). Yani RR-LSTM'nin üstünlüğü girdiden çok model ve yön farkıyla ilgili görünüyor.
- **Derinlik:** 2, 4 ve 6 blok arasında fark yok.
- **Arama (kat 1-2):** karar gecikmesi 0 / 2 / 5 / 10 sn için 1,948 / 2,106 / 1,969 / 1,887; genişlik 64 / 128 / 192 için 1,775 / 1,969 / 1,854. İki katlık aramadaki bu farklar gürültü düzeyinde olabilir; seçilen yapılandırmanın beş kattaki skoru (1,835) aramadaki skorunun (2,106) belirgin altında.

### 8.4 Hata yapısı

Birincil modelde tavana uzaklığın %63'ü paroksismal kayıtlarda (4,04 / 7,20), %31'i AF dışı kayıtlarda (0,535 / 1,00). RR-LSTM AF dışı kayıtlarda hâlâ belirgin daha temiz (0,853). Hasta 25 (AFL) kayıtlarında birincil Mamba 6,95; RR-LSTM 6,98; CNN + GRU 9,02. Hasta 25 hariç skor: RR-LSTM 1,929; çift yönlü Mamba 1,875; CNN + GRU 1,871; birincil Mamba 1,727.

### 8.5 Çalıştırma notları ve plandan ayrılan noktalar

- **Bellek taşması ve çökmeler.** Çalıştırma sırasında iş istasyonu iki kez kilitlendi (30.11.2026 ~04:42 ve 12:54; ikincisi mavi ekran 0x20001). Neden ekran kartı belleğinin taşmasıydı: Windows taşan kısmı sistem belleğine alıyor, adımlar dakikalarca sürüyor ve sistem kilitleniyor. İki ayrı yer vardı: (a) en geniş yapılandırmanın (genişlik 192, durum 16) eğitimi; (b) çift yönlü modelin doğrulama çıkarımı (6,9 saatlik kayıt tek geçişte işleniyordu). İzleme kaydı (`results/faz4v2/izleme.csv`) taşmayı doğrudan gösteriyor (16,0 / 16,3 GB; 36 W).
- **Bu yüzden yapılan değişiklikler (sonuçlara bakılarak değil, bellek zorunluluğundan):**
  - Yığın bölme (gradyan biriktirme; etkin yığın aynı): en geniş yapılandırma (kat 1'in ilk 106 adımı ve kat 2'nin ilk adımı bölünmeden, kalanı 2 parça), çift yönlü model (2 parça) ve 6 bloklu model (2 parça). Bölünen koşularda yığın normalleştirme istatistikleri yarı yığından hesaplanır.
  - **Çift yönlü ablasyonun çıkarımı 30 dakikalık, yarı yarıya örtüşen pencerelere çevrildi** (ilk çalıştırmada kaydın tamamı tek geçişti). Bu, 14.2'deki "ablasyonlar aynıdır" ifadesinin bir istisnasıdır ve plana 14.3 olarak yazıldı. Değişiklikten önce çift yönlü modelin kat 1 sonucu eski çıkarımla görülmüştü (o katın kendi en iyi eşiğinde 1,943); yeniden eğitilip pencereli çıkarımla değerlendirilen sürümde aynı kat, ortak eşikte 1,976 aldı.
- **Süre:** koşu başına 2-7 dakika (ilk çalıştırmada 72 dakika); hız birincil modelde 5,8 adım/sn. Takılmalar dışındaki toplam eğitim süresi yaklaşık 5 saat.
- **Durma kuralı (14.2, madde 7):** ön deneme sonucuna bakılarak ızgara ya da eğitim ayarı değiştirilmedi; yakınsama sağlandığı için üçüncü bir düzeltme yapılmadı ve yapılmayacak.

### 8.6 Bunun çalışma için anlamı

1. **Geliştirme katlarında "Mamba temel modellerden daha doğru" denemiyor.** Birincil model en iyi temel modelin (RR-LSTM) belirgin gerisinde; Transformer ve U-Net ile aynı düzeyde. Faz 5'teki doğrulayıcı test farklı çıkabilir, ama eldeki kanıt o yönde değil. Sonuç olumsuz çıkarsa aynı ayrıntıyla raporlanacak.
2. **Bağlam uzunluğu için yön doğru, kanıt zayıf.** Uzun bağlam yanlış atakları belirgin azaltıyor; resmî skordaki fark ise 88 hastayla kesinleşmiyor. Asıl sınama, kayıtların saatlerce sürdüğü dış setlerde olacak.
3. **H3 için "en iyi sürekli model" RR-LSTM'dir** (plan bölüm 10: kat dışı resmî skora göre; 2,0335). Spiking ağın eşdeğerlik karşılaştırması ona karşı yapılır. Damıtma öğretmeni ise plan 14.1'e göre birincil Mamba'dır; öğretmenin en iyi model olmaması damıtmanın getirisini sınırlayabilir. Öğretmeni değiştirmek yeni bir plan dışı değişiklik olur; önerim planda kalmak ve bunu sınırlılık olarak yazmak.
4. **Makalenin çerçevesi** büyük olasılıkla "Mamba daha iyi" değil; "kişi düzeyi bölme, resmî skor ve dış doğrulamayla dürüst bir karşılaştırma: basit bir RR modeli güçlü kalıyor; uzun bağlam yanlış alarmları azaltıyor; spiking ağın enerji-doğruluk dengesi" olacak. Bu çerçeveyi Faz 5 sonuçları belirleyecek; şimdiden karar vermek erken.

### 8.7 Sınırlılıklar

- Bütün sayılar geliştirme katlarının kat dışı tahminleridir ve yapılandırma, eşik ve durma adımı aynı katlardan seçildiği için hafif iyimserdir.
- Mamba ailesi için iki arama yapıldı (14.2); temel modeller için de iki tur yapılmıştı (14.1, madde 6).
- Ablasyonlar tek yapılandırma ve kat başına tek tohumla; ablasyon farklarının çoğu güven aralığı içinde.
- Atak F1 için güven aralığı hesaplanmadı; atak F1'e dayanan cümleler betimleyicidir.
- 30 sn bağlamlı varyantta seçilen durma adımı en erken değerlendirme noktasıdır (720); daha erken bir durma noktası denenmedi.
