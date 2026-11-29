# Faz 4A raporu: önerilen Mamba modeli ve ablasyonları

Üretim: `src/faz4_run.py`, 2026-11-28 07:44. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) **kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.

Donanım: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.7.1+cu128; bf16 karma hassasiyet (durum-uzay taraması float32). Adım ölçeği: 1.0.

Model: yerel CNN kodlayıcı (10 Hz öznitelik) + seçici durum-uzay (Mamba) blokları + adım başına AF olasılığı. Saf PyTorch uygulaması (`src/af_mamba.py`); tarama yaklaşıksız değil, kesin hesaplanır. Birincil model tek yönlüdür ve çıkarımda durumunu kayıt boyunca taşır. Ablasyonlar, seçilen yapılandırmada tek bir şeyi değiştirir ve ayrıca ayarlanmaz.

## 1. Kat dışı sonuçlar

| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mamba, 30 sn bağlam | 829.889 | 0,50 | 1.200 | 1,7843 | 0,394 | 0,680 | 0,341 | 0,775 | 0,218 | 0,937 | 0,738 |
| Mamba, RR girdisi | 541.953 | 0,60 | 960 | 1,6798 | 0,239 | 0,640 | 0,517 | 0,699 | 0,410 | 0,966 | 0,836 |
| Mamba, çift yönlü | 1.271.233 | 0,25 | 960 | 1,6788 | 0,325 | 0,640 | 0,468 | 0,732 | 0,343 | 0,926 | 0,776 |
| Mamba, 5 dk bağlam | 829.889 | 0,30 | 960 | 1,6438 | 0,248 | 0,627 | 0,417 | 0,760 | 0,287 | 0,923 | 0,720 |
| Mamba, EKG + RR girdisi | 846.913 | 0,50 | 1.200 | 1,6153 | 0,165 | 0,616 | 0,496 | 0,677 | 0,391 | 0,952 | 0,804 |
| Mamba, 6 blok | 1.051.073 | 0,50 | 1.200 | 1,2928 | 0,424 | 0,493 | 0,363 | 0,642 | 0,253 | 0,906 | 0,715 |
| Mamba, ham EKG, tam bağlam (birincil) | 829.889 | 0,55 | 1.200 | 1,2586 | 0,142 | 0,480 | 0,368 | 0,613 | 0,263 | 0,931 | 0,680 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 829.889 | 0,55 | 1.200 | 1,2503 | 0,145 | 0,477 | 0,356 | 0,611 | 0,251 | 0,928 | 0,676 |
| Mamba, 2 blok | 608.705 | 0,55 | 1.200 | 1,2021 | 0,293 | 0,458 | 0,272 | 0,601 | 0,175 | 0,882 | 0,664 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3 temel modeli) | 1.055.489 | 0,15 | 1.800 | 2,0335 | 0,304 | 0,775 | 0,769 | 0,797 | 0,743 | 0,978 | 0,928 |
| CNN + çift yönlü GRU (Faz 3 temel modeli) | 1.489.473 | 0,35 | 4.000 | 2,0191 | 0,441 | 0,770 | 0,575 | 0,827 | 0,441 | 0,958 | 0,841 |
| 1B U-Net (Wen ve Kang'dan) (Faz 3 temel modeli) | 17.691.889 | 0,50 | 4.000 | 1,9180 | 0,376 | 0,731 | 0,365 | 0,811 | 0,236 | 0,954 | 0,766 |
| Yamalı Transformer (Faz 3 temel modeli) | 1.098.433 | 0,45 | 4.000 | 1,8646 | 0,366 | 0,711 | 0,526 | 0,771 | 0,400 | 0,943 | 0,829 |

Tavan: kusursuz tahminin resmî skoru (2,6228); dondurulmuş son işlem kurallarıyla ulaşılabilecek en yüksek değer 2,4308. Atak eşleşmesi: IoU >= 0,5. PÖD: pozitif öngörü değeri. Temel modellerin satırları Faz 3 raporundan alınmıştır.

## 2. Kat bazında resmî skor

| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |
|---|---|---|---|---|---|
| Mamba, 30 sn bağlam | 1,4744 | 2,4224 | 2,0006 | 1,3097 | 1,7402 |
| Mamba, RR girdisi | 1,6859 | 1,4537 | 1,9820 | 1,3447 | 1,8616 |
| Mamba, çift yönlü | 1,7709 | 2,1633 | 1,7983 | 1,3185 | 1,3014 |
| Mamba, 5 dk bağlam | 1,5919 | 2,0417 | 1,7036 | 1,2658 | 1,6165 |
| Mamba, EKG + RR girdisi | 1,7044 | 1,4205 | 1,6478 | 1,4266 | 1,8468 |
| Mamba, 6 blok | 1,4687 | 1,7393 | 1,4916 | 1,1836 | 0,5061 |
| Mamba, ham EKG, tam bağlam (birincil) | 1,1945 | 1,3835 | 1,4277 | 1,0312 | 1,2337 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,1926 | 1,3756 | 1,4277 | 1,0179 | 1,2126 |
| Mamba, 2 blok | 1,3124 | 1,5558 | 1,3843 | 0,9231 | 0,7751 |

## 3. Atak süresine göre atak duyarlılığı

| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |
|---|---|---|---|
| Mamba, 30 sn bağlam | 0,679 (n=418) | 0,911 (n=280) | 0,783 (n=240) |
| Mamba, RR girdisi | 0,383 (n=418) | 0,932 (n=280) | 0,979 (n=240) |
| Mamba, çift yönlü | 0,526 (n=418) | 0,861 (n=280) | 0,942 (n=240) |
| Mamba, 5 dk bağlam | 0,555 (n=418) | 0,921 (n=280) | 0,929 (n=240) |
| Mamba, EKG + RR girdisi | 0,371 (n=418) | 0,875 (n=280) | 0,979 (n=240) |
| Mamba, 6 blok | 0,388 (n=418) | 0,868 (n=280) | 0,821 (n=240) |
| Mamba, ham EKG, tam bağlam (birincil) | 0,340 (n=418) | 0,818 (n=280) | 0,850 (n=240) |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,340 (n=418) | 0,818 (n=280) | 0,842 (n=240) |
| Mamba, 2 blok | 0,328 (n=418) | 0,846 (n=280) | 0,792 (n=240) |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3) | 0,589 (n=418) | 0,939 (n=280) | 0,996 (n=240) |
| CNN + çift yönlü GRU (Faz 3) | 0,679 (n=418) | 0,968 (n=280) | 0,921 (n=240) |
| 1B U-Net (Wen ve Kang'dan) (Faz 3) | 0,694 (n=418) | 0,968 (n=280) | 0,833 (n=240) |
| Yamalı Transformer (Faz 3) | 0,593 (n=418) | 0,957 (n=280) | 0,863 (n=240) |

## 4. Birincil modelin araması (kat 1 ve 2 doğrulama; 12 yapılandırma, plan sınırı 12)

Izgara, hiçbir Mamba sonucu görülmeden önce yazıldı (`configs/faz4.json`). Temel yapılandırma: `{"crop_s": 1800, "signal_s": 7200, "lr": 0.001, "wd": 0.05, "delay_s": 5, "pat_balance": true, "boundary_frac": 0.25, "aug": 2.0, "label_smooth": 0.0, "infer_batch": 8, "model": {"width": 128, "layers": 4, "d_state": 8, "expand": 2, "drop": 0.1, "down": 4, "n_res": 1, "inputs": "ecg", "bidir": false}}`

| No | Temel yapılandırmadan fark | Kat dışı U (kat 1-2) |
|---|---|---|
| 0 | `{}` | 1,0604 |
| 1 | `{"delay_s": 0}` | 1,1957 |
| 2 | `{"delay_s": 2}` | 0,7926 |
| 3 | `{"delay_s": 10}` | 1,1709 |
| 4 | `{"model": {"width": 64}}` | 1,2146 |
| 5 | `{"model": {"layers": 2}}` | 1,2124 |
| 6 | `{"model": {"layers": 6}}` | 0,8898 |
| 7 | `{"model": {"down": 2}}` | 0,8929 |
| 8 | `{"wd": 0.1, "model": {"drop": 0.3}}` | 0,9441 |
| 9 | `{"pat_balance": false, "boundary_frac": 0.5, "aug": 1.0}` | 1,3066 **(seçildi)** |
| 10 | `{"lr": 0.0005, "label_smooth": 0.05}` | 1,2218 |
| 11 | `{"model": {"width": 192, "d_state": 16}}` | 1,2784 |

## 5. Ablasyonlar (seçilen yapılandırmada tek değişiklik)

| Model | Değişen | Resmî skor U | Birincil modelle fark | Atak F1 | Birincil modelle fark |
|---|---|---|---|---|---|
| Mamba, 30 sn bağlam | `{"crop_s": 30, "infer_window_s": 30}` | 1,7843 | 0,526 | 0,341 | -0,028 |
| Mamba, RR girdisi | `{"model": {"inputs": "rr"}}` | 1,6798 | 0,421 | 0,517 | 0,149 |
| Mamba, çift yönlü | `{"delay_s": 0, "model": {"bidir": true}}` | 1,6788 | 0,420 | 0,468 | 0,099 |
| Mamba, 5 dk bağlam | `{"crop_s": 300, "infer_window_s": 300}` | 1,6438 | 0,385 | 0,417 | 0,049 |
| Mamba, EKG + RR girdisi | `{"model": {"inputs": "ecg+rr"}}` | 1,6153 | 0,357 | 0,496 | 0,127 |
| Mamba, 6 blok | `{"model": {"layers": 6}}` | 1,2928 | 0,034 | 0,363 | -0,005 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | `{"infer_window_s": 1800}` | 1,2503 | -0,008 | 0,356 | -0,012 |
| Mamba, 2 blok | `{"model": {"layers": 2}}` | 1,2021 | -0,056 | 0,272 | -0,097 |

Farkların güven aralıkları bölüm 7.1'dedir (orada farklar en iyi modele göre verilir). CPSC2021 kayıtlarının çoğu 30 dakikadan kısa olduğu için "30 dk bağlam" ile "tam bağlam" bu veride neredeyse aynıdır; bağlam ablasyonunun asıl okunacağı yer Faz 5'teki dış veri tabanlarıdır.

## 6. Hız ve bellek

| Model | Yığın x parça | Adım/sn | Koşu başına eğitim süresi (sn) | Tepe GPU belleği (MB) |
|---|---|---|---|---|
| Mamba, 30 sn bağlam | 240 / 1 | 1,6 | 769 | 6.101 |
| Mamba, RR girdisi | 4 / 1 | 0,3 | 4284 | 5.720 |
| Mamba, çift yönlü | 4 / 1 | 0,1 | 8535 | 9.890 |
| Mamba, 5 dk bağlam | 24 / 1 | 0,6 | 1861 | 5.832 |
| Mamba, EKG + RR girdisi | 4 / 1 | 0,3 | 4286 | 5.867 |
| Mamba, 6 blok | 4 / 1 | 0,2 | 6406 | 7.881 |
| Mamba, ham EKG, tam bağlam (birincil) | 4 / 1 | 0,3 | 4305 | 5.837 |
| Mamba, 2 blok | 4 / 1 | 0,6 | 2149 | 3.796 |

## 7. Keşifsel çözümlemeler (kat dışı skorlar)

Bu bölüm analiz planındaki doğrulayıcı testlerden değildir; geliştirme katlarının kat dışı skorları üzerinde betimleyici incelemedir. Kayıt düzeyi skorlar: `results/faz4/oof_U_kayit.csv` (1.156 kayıt, 88 hasta).

### 7.1 Hasta düzeyi bootstrap (10.000 yineleme; p değerleri düzeltilmemiş)

| Model | Kat dışı U | %95 güven aralığı | En iyi modelle fark | Farkın %95 GA | p |
|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,683 - 2,399 | - | - | - |
| CNN + çift yönlü GRU | 2,019 | 1,590 - 2,488 | 0,014 | -0,137 ; 0,160 | 0,809 |
| 1B U-Net (Wen ve Kang'dan) | 1,918 | 1,468 - 2,409 | 0,116 | -0,067 ; 0,293 | 0,203 |
| Yamalı Transformer | 1,865 | 1,514 - 2,230 | 0,169 | 0,024 ; 0,330 | 0,018 |
| Mamba, 30 sn bağlam | 1,784 | 1,373 - 2,221 | 0,249 | 0,075 ; 0,437 | 0,007 |
| Mamba, RR girdisi | 1,680 | 1,398 - 1,949 | 0,354 | 0,170 ; 0,612 | < 0,001 |
| Mamba, çift yönlü | 1,679 | 1,362 - 1,992 | 0,355 | 0,234 ; 0,495 | < 0,001 |
| Mamba, 5 dk bağlam | 1,644 | 1,299 - 1,988 | 0,390 | 0,243 ; 0,548 | < 0,001 |
| Mamba, EKG + RR girdisi | 1,615 | 1,347 - 1,871 | 0,418 | 0,201 ; 0,705 | < 0,001 |
| Mamba, 6 blok | 1,293 | 1,014 - 1,562 | 0,741 | 0,492 ; 1,020 | < 0,001 |
| Mamba, ham EKG, tam bağlam (birincil) | 1,259 | 1,000 - 1,511 | 0,775 | 0,532 ; 1,055 | < 0,001 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,250 | 0,991 - 1,506 | 0,783 | 0,540 ; 1,061 | < 0,001 |
| Mamba, 2 blok | 1,202 | 0,934 - 1,463 | 0,831 | 0,599 ; 1,101 | < 0,001 |

### 7.2 Kayıt sınıfına göre ortalama U

Tavanlar: AF dışı 1,00; kalıcı 3,00; paroksismal 7,20. Son sütun: tavana uzaklığın sınıflara dağılımı.

| Model | AF dışı | Kalıcı | Paroksismal | Açığın payı: AF dışı / kalıcı / paroksismal |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,853 | 2,981 | 3,979 | %13 / %1 / %86 |
| CNN + çift yönlü GRU | 0,630 | 2,803 | 4,988 | %32 / %11 / %58 |
| 1B U-Net (Wen ve Kang'dan) | 0,413 | 2,768 | 5,131 | %43 / %11 / %46 |
| Yamalı Transformer | 0,657 | 2,637 | 4,259 | %24 / %15 / %61 |
| Mamba, 30 sn bağlam | 0,430 | 2,501 | 4,776 | %35 / %19 / %45 |
| Mamba, RR girdisi | 0,603 | 2,919 | 2,682 | %22 / %3 / %75 |
| Mamba, çift yönlü | 0,465 | 2,783 | 3,412 | %29 / %7 / %63 |
| Mamba, 5 dk bağlam | 0,321 | 2,708 | 3,818 | %36 / %10 / %54 |
| Mamba, EKG + RR girdisi | 0,545 | 2,850 | 2,607 | %23 / %5 / %72 |
| Mamba, 6 blok | 0,409 | 2,347 | 2,039 | %23 / %16 / %61 |
| Mamba, ham EKG, tam bağlam (birincil) | 0,336 | 2,412 | 1,930 | %25 / %14 / %61 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,326 | 2,405 | 1,926 | %25 / %14 / %60 |
| Mamba, 2 blok | 0,284 | 2,381 | 1,806 | %26 / %14 / %60 |

### 7.3 En ağırlıklı hastanın etkisi

Kusursuz tahmin puanlarının en büyük payını taşıyan hasta: 25 (pay %12,9; ikinci hasta %5,9; 24 kayıt, paroksismal kayıtlarında 184 atak).

| Model | U (bütün kayıtlar) | U (bu hasta hariç; tavan 2,332) | Bu hastanın kayıtlarında U (tavan 16,33) |
|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,929 | 6,98 |
| CNN + çift yönlü GRU | 2,019 | 1,871 | 9,02 |
| 1B U-Net (Wen ve Kang'dan) | 1,918 | 1,770 | 8,88 |
| Yamalı Transformer | 1,865 | 1,753 | 7,12 |
| Mamba, 30 sn bağlam | 1,784 | 1,668 | 7,27 |
| Mamba, RR girdisi | 1,680 | 1,680 | 1,69 |
| Mamba, çift yönlü | 1,679 | 1,599 | 5,43 |
| Mamba, 5 dk bağlam | 1,644 | 1,565 | 5,37 |
| Mamba, EKG + RR girdisi | 1,615 | 1,616 | 1,60 |
| Mamba, 6 blok | 1,293 | 1,252 | 3,23 |
| Mamba, ham EKG, tam bağlam (birincil) | 1,259 | 1,239 | 2,17 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,250 | 1,231 | 2,16 |
| Mamba, 2 blok | 1,202 | 1,175 | 2,48 |

## 8. Değerlendirme

Faz 4A çalıştı ve bitti (72 koşu; 24.11.2026 00:07 - 28.11.2026 07:44, yaklaşık 104 saatlik takvim süresi). İç test seti ve dış veri tabanları açılmadı. Sonuç olumsuz ve aşağıda gösterildiği gibi büyük ölçüde benim eğitim tasarımımdaki bir hatadan kaynaklanıyor; bu haliyle hipotezleri sınamıyor.

### 8.1 Ana sonuç

- **Birincil model (ham EKG, tek yönlü Mamba, tam bağlam): kat dışı U = 1,2586** (kusursuz tahminin %48'i), atak F1 0,368. En iyi temel model (RR-LSTM) 2,0335 ve 0,769. Fark 0,775 (%95 GA 0,532 ; 1,055).
- Mamba varyantlarının hepsi dört güçlü temel modelin altında. En iyisi 30 sn bağlamlı sürüm (1,784).
- Bağlam uzadıkça skor **düştü**: 30 sn 1,784; 5 dk 1,644; 30 dk ve tam bağlam 1,25. Bu, H1'in öngördüğünün tersi yönde.

### 8.2 Bu sonuç neden hipotezi sınamıyor: 30 dakikalık kırpıntıyla eğitim yakınsamadı

Ortalama eğitim kaybı (ikili çapraz entropi; şans düzeyi 0,693), birincil yapılandırmanın beş katında ve ablasyonlarda (beş katın en düşük ve en yüksek değeri):

| Model | Eğitim kırpıntısı x yığın | Adım 1-720 ortalaması | Adım 961-1200 ortalaması |
|---|---|---|---|
| Mamba, 30 sn bağlam | 30 sn x 240 | 0,13 - 0,16 | 0,03 - 0,04 |
| Mamba, 5 dk bağlam | 5 dk x 24 | 0,17 - 0,21 | 0,03 - 0,04 |
| Mamba, RR girdisi | 30 dk x 4 | 0,15 - 0,19 | 0,02 - 0,03 |
| Mamba, EKG + RR | 30 dk x 4 | 0,22 - 0,29 | 0,02 - 0,06 |
| Mamba, çift yönlü | 30 dk x 4 | 0,26 - 0,51 | 0,02 - 0,07 |
| **Mamba, birincil (ham EKG)** | 30 dk x 4 | **0,43 - 0,54** | 0,07 - 0,12 |

- Ham EKG girdili, 30 dakikalık kırpıntıyla eğitilen modellerde ilk 720 adımın ortalama kaybı şans düzeyine yakın (seçilen yapılandırmada 0,43 - 0,54; aramadaki diğer yapılandırmalarda çoğunlukla 0,5 - 0,69). Kayıp ancak sonraki dilimlerde düşüyor; o noktada öğrenme oranı takvimi büyük ölçüde tükenmiş oluyor ve son dilimde bile 30 sn'lik modelin iki-üç katı kalıyor. Aramadaki 24 koşunun bazıları hiç öğrenmedi (ör. 6 bloklu yapılandırma, kat 1: kayıp baştan sona 0,68, skor sabit tahmine eşit).
- Aynı koşullarda RR girdili model hızla öğrendi. Yani sorun uzun dizinin kendisinde değil, ham EKG kodlayıcısının adım başına yalnızca 4 kayıt görerek öğrenmek zorunda kalmasında görünüyor. Kök neden ayrıca sınanmadı; bu en olası açıklamadır.
- **Hata bana ait.** "Her bağlam uzunluğunda adım başına eşit sinyal süresi" kuralını (plan 14.1, madde 4) ben koydum; bu kural 30 dakikalık kırpıntıda adım başına bağımsız örnek sayısını 240'tan 4'e indiriyor. Bunun eğitimi bozabileceğini öngörmedim ve gerçek veride kısa bir ön deneme yapmadan 72 koşuyu başlattım.
- **Arama da güvenilir değil:** 12 yapılandırmanın sıralaması (0,79 - 1,31) büyük ölçüde hangi koşunun geç öğrenmeye başladığını yansıtıyor; seçilen yapılandırmaya ve "karar gecikmesi", "blok sayısı" gibi boyutlara ilişkin bir sonuç çıkarılamaz.

### 8.3 Düzgün yakınsayan koşulardan okunabilenler (keşifsel; hasta düzeyi bootstrap, düzeltilmemiş p)

- **Uzun bağlam lehine işaret yok:** 30 sn ile 5 dk bağlam ikisi de düzgün yakınsadı; fark 30 sn lehine +0,141 (%95 GA -0,010 ; +0,323; p = 0,07). Kesin değil, ama H1 yönünde de değil.
- **30 sn bağlamlı tek yönlü Mamba**, benzer bağlamlı çift yönlü temel modellerle karşılaştırıldığında: CNN + GRU'nun 0,235 altında (GA -0,372 ; -0,125), Transformer ile ayırt edilemiyor (-0,080; p = 0,36). AF dışı kayıtlarda yanlış atak sorunu onda da var (özgüllük 0,627; 2.604 yanlış atak).
- **Aynı girdi, farklı model:** RR girdili tek yönlü Mamba (1,680), RR girdili çift yönlü LSTM'nin (2,034) 0,354 altında (GA 0,170 ; 0,612). Hasta 25'te (AFL) 1,69'a karşı 6,98.
- **Çift yönlü Mamba** tek yönlü birincil modelin 0,420 üstünde (GA 0,239 ; 0,620); ama ikisi de eksik yakınsadığı için bu fark yönün etkisi diye yorumlanamaz.
- "30 dk bağlam" ile "tam bağlam" beklendiği gibi neredeyse aynı (1,250 ve 1,259): CPSC2021 kayıtlarının çoğu 30 dakikadan kısa.

### 8.4 Maliyet ve hız

- İki oturum: ilki 24.11.2026 00:07'de başladı ve aramanın 22 koşusunu bitirdi; ikincisi 25.11.2026 08:15'te başladı ve 71,5 saat sürdü. 30 dakikalık kırpıntıda hız 0,28 adım/sn (koşu başına 72 dakika); benim öngördüğümün çok altında.
- Neden: durum-uzay taramasının gradyan yolunda bir verimsizlik (döngü içinde dilim indeksleme, her adımda tam boy bellek ayırıyordu). Düzeltildi; sonuç birebir aynı (fark 0), işlemcide ileri + geri geçiş 9 kat hızlandı (14,8 sn -> 1,6 sn). GPU'daki kazanç henüz ölçülmedi.
- Kesinti: iki oturum arasında süreç bir kez durdu (nedeni kayıtta yok; otomatik yeniden başlatma kaydı da yok); yarım kalan koşu ara kayıttan devam etti. Bellek en çok 9,9 GB (çift yönlü); yığın bölmeye gerek kalmadı.

### 8.5 Öneri: düzeltilmiş yeniden çalıştırma (plan dışı; karar bekliyor)

Bu sonuçla makalenin ana modeli, bağlamla ilgisi olmayan bir eğitim hatası yüzünden başarısız görünüyor. Önerim, eğitimi düzeltip Faz 4A'yı bir kez yeniden çalıştırmak ve bunu planın 14.2 bölümüne **çalıştırmadan önce** "plan dışı değişiklik" olarak yazmak:

1. **İki aşamalı eğitim:** her Mamba varyantı adımların ilk yarısında 30 sn'lik kırpıntılarla (yığın 240), ikinci yarısında kendi bağlam uzunluğuyla eğitilir; öğrenme oranı takvimi tek ve kesintisizdir. 30 sn varyantı için hiçbir şey değişmez. Adım başına sinyal süresi ve toplam adım sayısı aynı kalır.
2. **Aynı ızgara, aynı ablasyonlar:** 12 yapılandırma ve 8 ablasyon ilk çalıştırmadan önce yazıldığı gibi kalır; sonuçlara bakılarak yeniden tasarlanmaz.
3. **Eğitim sağlığı ölçütü önceden yazılır:** son değerlendirme adımında eğitim kaybı 0,5'in üzerinde olan koşular raporda "öğrenmedi" diye işaretlenir.
4. **İlk çalıştırma silinmez:** bu rapor ve `results/faz4/` olduğu gibi kalır ve makalenin ekinde "ilk deneme" olarak raporlanır.

Bunun bedeli: Mamba ailesi için ikinci bir 12 yapılandırmalık arama yapılmış olur (plan sınırının aşılması) ve değişiklik Mamba sonuçları görüldükten sonra tasarlanmıştır. İkisi de makalede açıkça yazılmalı. Gerekçe doğrulama skoruna değil eğitim kaybına dayanıyor; iç test ve dış setler hâlâ kapalı.

Düzeltme işe yarasa bile sonucun olumlu çıkacağının güvencesi yok: 8.3'teki işaretler uzun bağlam lehine değil. Olumsuz sonuç da aynı ayrıntıyla raporlanacak.

### 8.6 Sınırlılıklar

- Bütün sayılar geliştirme katlarının kat dışı tahminleridir; 8.3'teki karşılaştırmalar keşifseldir.
- Yakınsamama nedenine ilişkin açıklama (adım başına 4 kayıt) ayrı bir deneyle doğrulanmadı.
- Ablasyonlar, güvenilmez bir aramadan seçilen yapılandırmadan türetildi; ablasyon farkları da aynı kuşkuyu taşır.
