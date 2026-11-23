# Faz 3 raporu: temel modeller (birinci arama turu, aile başına 4 yapılandırma)

Üretim: `src/faz3_run.py`, 2026-11-23 11:27. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) **kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.

Donanım: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.7.1+cu128; bf16 karma hassasiyet. Arama ızgarası: aile başına 4 yapılandırma (planın izin verdiği üst sınır 12). Adım ölçeği: 1.0.

## 1. Kat dışı sonuçlar (seçilen yapılandırma, 5 kat)

| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN + çift yönlü GRU | 1.489.473 | 0,35 | 4.000 | 1,9987 | 0,445 | 0,762 | 0,556 | 0,817 | 0,422 | 0,954 | 0,838 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 660.225 | 0,25 | 3.000 | 1,8954 | 0,226 | 0,723 | 0,716 | 0,710 | 0,722 | 0,978 | 0,926 |
| Yamalı Transformer | 1.098.433 | 0,45 | 4.000 | 1,8646 | 0,366 | 0,711 | 0,526 | 0,771 | 0,400 | 0,943 | 0,829 |
| 1B U-Net (Wen ve Kang'dan) | 17.691.889 | 0,45 | 2.400 | 1,8344 | 0,408 | 0,699 | 0,299 | 0,839 | 0,182 | 0,935 | 0,695 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | - | - | - | 1,7930 | 0,388 | 0,684 | 0,359 | 0,851 | 0,228 | 0,934 | 0,704 |
| RR öznitelikleri + XGBoost | - | 0,20 | 1 | 1,6267 | 0,140 | 0,620 | 0,313 | 0,709 | 0,201 | 0,942 | 0,778 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 4.152.353 | 0,45 | 4.000 | 1,6215 | 0,291 | 0,618 | 0,285 | 0,708 | 0,178 | 0,934 | 0,704 |
| 1B artık CNN, 10 sn pencere | 2.166.577 | 0,40 | 3.200 | 1,6167 | 0,464 | 0,616 | 0,154 | 0,779 | 0,086 | 0,910 | 0,580 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 603.201 | 0,05 | 4.000 | 1,5819 | 0,368 | 0,603 | 0,168 | 0,867 | 0,093 | 0,874 | 0,574 |
| RR öznitelikleri + lojistik regresyon | - | 0,15 | 1 | 1,2473 | 0,066 | 0,476 | 0,224 | 0,601 | 0,137 | 0,893 | 0,676 |

Tavan: aynı kayıtlarda kusursuz tahminin resmî skoru (2,6228). Dondurulmuş son işlem kurallarıyla (3 sn boşluk doldurma, 3 sn en kısa atak, 0,1 sn ızgara) referans etiketlerin kendisi 2,4308 alır; hiçbir model bunu geçemez. Atak eşleşmesi: IoU >= 0,5. PÖD: pozitif öngörü değeri.

## 2. Kat bazında resmî skor

| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |
|---|---|---|---|---|---|
| CNN + çift yönlü GRU | 1,8968 | 2,7856 | 2,1105 | 1,4698 | 1,7355 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1,8950 | 1,7612 | 2,1795 | 1,5295 | 2,0467 |
| Yamalı Transformer | 1,8997 | 2,5087 | 1,7854 | 1,3754 | 1,7675 |
| 1B U-Net (Wen ve Kang'dan) | 1,7319 | 2,5569 | 1,9099 | 1,3203 | 1,6647 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 1,6640 | 2,4709 | 1,8452 | 1,2724 | 1,7336 |
| RR öznitelikleri + XGBoost | 1,6223 | 1,7615 | 1,7542 | 1,3758 | 1,5932 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 1,4583 | 2,0557 | 1,8406 | 1,2397 | 1,5048 |
| 1B artık CNN, 10 sn pencere | 1,4357 | 2,4313 | 1,7332 | 1,0276 | 1,4759 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,4082 | 2,2689 | 1,6542 | 1,2171 | 1,3894 |
| RR öznitelikleri + lojistik regresyon | 1,3025 | 1,1511 | 1,3201 | 1,1802 | 1,2534 |

## 3. Atak süresine göre atak duyarlılığı

| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |
|---|---|---|---|
| CNN + çift yönlü GRU | 0,677 (n=418) | 0,968 (n=280) | 0,883 (n=240) |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,409 (n=418) | 0,914 (n=280) | 0,996 (n=240) |
| Yamalı Transformer | 0,593 (n=418) | 0,957 (n=280) | 0,863 (n=240) |
| 1B U-Net (Wen ve Kang'dan) | 0,732 (n=418) | 0,979 (n=280) | 0,863 (n=240) |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,696 (n=418) | 0,957 (n=280) | 0,996 (n=240) |
| RR öznitelikleri + XGBoost | 0,423 (n=418) | 0,975 (n=280) | 0,896 (n=240) |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,514 (n=418) | 0,907 (n=280) | 0,812 (n=240) |
| 1B artık CNN, 10 sn pencere | 0,789 (n=418) | 0,850 (n=280) | 0,679 (n=240) |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,775 (n=418) | 0,968 (n=280) | 0,908 (n=240) |
| RR öznitelikleri + lojistik regresyon | 0,227 (n=418) | 0,907 (n=280) | 0,896 (n=240) |

## 4. Arama sonuçları (kat 1 ve 2 doğrulama, kat dışı U)

- **RR öznitelikleri + XGBoost**: yapılandırma 0: 1,6162; yapılandırma 1: 1,6845; yapılandırma 2: 1,6846 (seçildi); yapılandırma 3: 1,6752
  - seçilen: `{"max_depth": 6, "n_estimators": 600, "learning_rate": 0.05}`
- **RR öznitelikleri + lojistik regresyon**: yapılandırma 0: 1,2060; yapılandırma 1: 1,2329; yapılandırma 2: 1,2345; yapılandırma 3: 1,2347 (seçildi)
  - seçilen: `{"C": 10.0}`
- **RR dizisi + çift yönlü LSTM (Wen ve Kang'dan)**: yapılandırma 0: 1,7722; yapılandırma 1: 1,9364 (seçildi); yapılandırma 2: 1,7327; yapılandırma 3: 1,7923
  - seçilen: `{"batch": 128, "seq_beats": 128, "lr": 0.002, "wd": 0.01, "model": {"hidden": 128, "layers": 2, "drop": 0.1}}`
- **1B artık CNN, 10 sn pencere**: yapılandırma 0: 1,6239; yapılandırma 1: 1,6909; yapılandırma 2: 1,7768; yapılandırma 3: 1,8866 (seçildi)
  - seçilen: `{"batch": 128, "win_s": 5, "hop_s": 0.5, "lr": 0.001, "wd": 0.01, "infer_batch": 512, "model": {"width": 48, "blocks": [1, 1, 1, 1], "drop": 0.1}}`
- **Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen)**: yapılandırma 0: 1,7259 (seçildi); yapılandırma 1: 1,7032; yapılandırma 2: 1,6782; yapılandırma 3: 1,7245
  - seçilen: `{"batch": 96, "win_s": 12, "hop_s": 0.5, "lr": 0.0005, "wd": 0.01, "infer_batch": 512, "model": {"width": 32, "blocks": [3, 4, 6, 3], "drop": 0.1}}`
- **CNN + çift yönlü GRU**: yapılandırma 0: 2,2279; yapılandırma 1: 2,3091; yapılandırma 2: 2,2575; yapılandırma 3: 2,3191 (seçildi)
  - seçilen: `{"batch": 64, "crop_s": 30, "lr": 0.001, "wd": 0.01, "infer_batch": 256, "model": {"width": 128, "n_res": 4, "hidden": 128, "layers": 2, "drop": 0.1}}`
- **Yamalı Transformer**: yapılandırma 0: 2,0803; yapılandırma 1: 2,1558; yapılandırma 2: 2,1118; yapılandırma 3: 2,1961 (seçildi)
  - seçilen: `{"batch": 64, "crop_s": 60, "lr": 0.0005, "wd": 0.05, "infer_batch": 256, "model": {"width": 128, "layers": 4, "heads": 4, "drop": 0.1, "n_res": 1}}`
- **1B U-Net (Wen ve Kang'dan)**: yapılandırma 0: 1,9528; yapılandırma 1: 1,9525; yapılandırma 2: 2,1160 (seçildi); yapılandırma 3: 2,0105
  - seçilen: `{"batch": 48, "crop_s": 30, "lr": 0.001, "wd": 0.01, "boundary_w": 1.0, "infer_batch": 128, "model": {"width": 24, "depth": 5, "drop": 0.0}}`
- **Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan)**: yapılandırma 0: 1,7015; yapılandırma 1: 1,7938 (seçildi); yapılandırma 2: 1,7412; yapılandırma 3: 1,7218
  - seçilen: `{"batch": 256, "win_s": 3, "lr": 0.001, "wd": 0.01, "infer_batch": 512, "model": {"width": 64, "n_res": 8, "layers": 2, "heads": 4, "drop": 0.1}}`

## 5. Hız ve bellek

| Model | Adım/sn | Koşu başına eğitim süresi (sn) | Tepe GPU belleği (MB) |
|---|---|---|---|
| RR öznitelikleri + XGBoost | - | 5 | - |
| RR öznitelikleri + lojistik regresyon | - | 2 | - |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 74,7 | 40 | 1.292 |
| 1B artık CNN, 10 sn pencere | 131,9 | 30 | 1.412 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 59,5 | 67 | 1.412 |
| CNN + çift yönlü GRU | 54,1 | 74 | 2.595 |
| Yamalı Transformer | 19,0 | 210 | 2.029 |
| 1B U-Net (Wen ve Kang'dan) | 24,2 | 165 | 2.029 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 72,0 | 56 | 2.029 |

## 6. Son modeller

88 geliştirme hastasının tamamıyla, üç tohumla eğitildi; ağırlıklar `checkpoints/faz3/` altında (git'e girmez). Eşikler ve adım sayıları `results/faz3/ozet.json` içinde.

## 7. Değerlendirme

Faz 3 tamamlandı: dokuz model ailesi ve birleşim kuralı için arama, 5 kat çapraz doğrulama ve üç tohumlu son eğitim bitti. İç test seti ve dış veri tabanları açılmadı. Aşağıdaki ek çözümlemeler (bölüm 7.2-7.4) plandaki doğrulayıcı testler değil, geliştirme katlarında yapılmış **keşifsel** incelemelerdir.

### 7.1 Ana sonuç

- En yüksek kat dışı resmî skor **U = 1,9987** (CNN + çift yönlü GRU): kusursuz tahminin (2,6228) %76'sı, dondurulmuş son işlem kurallarıyla ulaşılabilecek en yüksek değerin (2,4308) %82'si.
- Planın 10. bölümündeki kurala göre (kat dışı resmî skor) **"en iyi temel model" = CNN + çift yönlü GRU**. H1'in ikinci karşılaştırması bu modele karşı yapılacak.
- Atak düzeyi F1'de (dış setlerdeki birincil uç nokta P2'nin metriği) sıralama farklı: RR dizisi + LSTM 0,716; CNN + GRU 0,556; Transformer 0,526; diğerleri 0,36 ve altı.
- Çalıştırma iki oturumda bitti. İlk oturum 23.11.2026 01:52'de, hata kaydı bırakmadan durdu (neden doğrulanamadı); ikinci oturum kaldığı yerden devam etti (1,52 saat). İlk oturumda biten koşular yeniden kullanıldı, yeniden eğitilmedi.

### 7.2 Farklar ne kadar güvenilir? (hasta düzeyi bootstrap, 10.000 yineleme, keşifsel)

| Model | Kat dışı U | %95 güven aralığı | CNN + GRU ile fark | Farkın %95 GA | p |
|---|---|---|---|---|---|
| CNN + çift yönlü GRU | 1,999 | 1,578 - 2,457 | - | - | - |
| RR dizisi + LSTM | 1,895 | 1,618 - 2,174 | +0,103 | -0,161 ; +0,464 | 0,60 |
| Yamalı Transformer | 1,865 | 1,514 - 2,236 | +0,134 | +0,008 ; +0,304 | 0,032 |
| 1B U-Net | 1,834 | 1,355 - 2,359 | +0,164 | +0,061 ; +0,271 | 0,002 |
| RR + XGBoost | 1,627 | 1,325 - 1,914 | +0,372 | +0,142 ; +0,651 | < 0,001 |
| Derin artık ağ (12 sn) | 1,622 | 1,238 - 2,012 | +0,377 | +0,200 ; +0,602 | < 0,001 |
| 1B artık CNN (pencere) | 1,617 | 1,107 - 2,183 | +0,382 | +0,220 ; +0,556 | < 0,001 |
| Hu ve ark. tarzı | 1,582 | 1,084 - 2,124 | +0,417 | +0,264 ; +0,573 | < 0,001 |

p değerleri çoklu karşılaştırma için düzeltilmedi. **CNN + GRU ile RR-LSTM arasındaki fark istatistiksel olarak ayırt edilemiyor.** Güven aralıkları geniş: 88 hastayla resmî skorda ±0,3-0,5 belirsizlik var. Faz 5'te iç test yalnızca 17 hasta içerdiği için aralıklar daha da geniş olacak; bu, H1'in P1 ayağı için ciddi bir güç sınırlamasıdır.

### 7.3 Tek hastanın etkisi (hasta 25)

Hasta 25'in geliştirme kümesinde 24 kaydı var; 22'si paroksismal ve bunlarda 184 atak bulunuyor (çoğu kısa AFL atağı). Bu tek hasta, kusursuz tahmin puanlarının **%12,9**'unu taşıyor (ikinci sıradaki hasta %5,9).

| Model | U (bütün kayıtlar) | U (hasta 25 hariç; tavan 2,332) | Hasta 25'in kayıtlarında U (tavan 16,33) |
|---|---|---|---|
| CNN + çift yönlü GRU | 1,999 | 1,856 | 8,75 |
| RR dizisi + LSTM | 1,895 | **1,898** | 1,78 |
| Yamalı Transformer | 1,865 | 1,753 | 7,12 |
| 1B U-Net | 1,834 | 1,681 | 9,09 |
| RR + XGBoost | 1,627 | 1,579 | 3,88 |
| Derin artık ağ (12 sn) | 1,622 | 1,550 | 4,99 |
| 1B artık CNN (pencere) | 1,617 | 1,436 | 10,13 |
| Hu ve ark. tarzı | 1,582 | 1,411 | 9,66 |

Hasta 25 çıkarıldığında sıralamanın başına RR-LSTM geçiyor. Yani CNN + GRU'nun önde görünmesi büyük ölçüde tek hastadaki AFL ataklarından geliyor: RR tabanlı modeller düzenli ritimli AFL'yi yakalayamıyor, dalga biçimi gören modeller yakalıyor. Bu hasta çıkarılmıyor (plan böyle); ama makalede kat bazında ve "hasta 25 hariç" duyarlılık sonucu birlikte verilmeli. İç testte de AFL'li bir hasta (79) var; benzer bir bağımlılık orada da beklenir.

### 7.4 Hatalar nerede?

Kayıt sınıfına göre ortalama U (tavanlar: AF dışı 1; kalıcı 3; paroksismal 7,20) ve tavana uzaklığın sınıflara dağılımı:

| Model | AF dışı | Kalıcı | Paroksismal | Açığın payı: AF dışı / kalıcı / paroksismal |
|---|---|---|---|---|
| CNN + çift yönlü GRU | 0,638 | 2,743 | 4,954 | %30 / %13 / %57 |
| RR dizisi + LSTM | 0,872 | 2,995 | 3,011 | %9 / %0 / %91 |
| Yamalı Transformer | 0,657 | 2,637 | 4,259 | %24 / %16 / %61 |
| 1B U-Net | 0,204 | 2,788 | 5,250 | %52 / %9 / %39 |
| RR + XGBoost | 0,442 | 2,875 | 2,965 | %29 / %4 / %67 |
| Derin artık ağ (12 sn) | 0,332 | 2,532 | 3,999 | %35 / %15 / %50 |
| 1B artık CNN (pencere) | 0,018 | 2,353 | 5,373 | %51 / %21 / %29 |
| Hu ve ark. tarzı | -0,206 | 2,891 | 4,785 | %60 / %3 / %37 |

- **İki ayrı hata türü var ve hiçbir temel model ikisini birden çözmüyor.** RR-LSTM AF dışı kayıtlarda neredeyse temiz (AF var/yok özgüllüğü 0,918) ama paroksismal kayıtlarda atakların sınırlarını ve kısa atakları kaçırıyor (30 sn'den kısa ataklarda duyarlılık 0,41). Dalga biçimi modelleri kısa atakları daha iyi buluyor (0,51-0,79) ama AF dışı kayıtlarda yanlış atak üretiyor (özgüllük 0,22-0,78; atak pozitif öngörü değeri 0,09-0,42).
- Wen ve Kang birleşim kuralı, bileşenlerinin en iyisinden kötü (1,793 < 1,999): birleşim duyarlılığı artırıyor ama yanlış atakları da topluyor (2.705 yanlış atak).
- **Resmî skor yanlış atakları hafif cezalandırıyor.** U-Net 3.533 yanlış atakla (atak F1 0,30) U = 1,83 alabiliyor. Eşikler resmî skora göre seçildiği için dış setlerde atak F1'i (P2) temel modellerin çoğunda düşük çıkabilir. Bu, planın bilinen bir sonucu; değiştirilmiyor, ama Faz 5 yorumunda akılda tutulmalı.

### 7.5 Temel modellerin gücü üzerine dürüst not

- **Yeniden uygulamalar yayımlanmış performansı yeniden üretmiyor.** Wen ve Kang (gizli test 2,5440), Hu ve ark. (2,6935) ve yarışma birincisi (3,2275) kendi son işlem zincirleri, topluluk modelleri ve iki kanalla raporlandı; gizli test ile bizim katlarımız karşılaştırılamaz. Buradaki sürümler tek kanal, ortak son işlem ve kısa eğitimle (koşu başına 30-210 sn) çalışan sadeleştirilmiş uyarlamalardır. Makalede "yeniden üretim" değil, "esinlenilmiş temel model" denmeli.
- **Arama dar kaldı:** aile başına 4 yapılandırma (plan 12'ye izin veriyor). Hiperparametreler gerçek veride ilk kez bu çalıştırmada denendi.
- **Aşırı uyum ve kalibrasyon sorunu belirgin.** Sinir ağlarında eğitim kaybı 0,01-0,03'e inerken doğrulama skoru adımların %60'ından sonra pek artmıyor. Katlar arasında en iyi eşik 0,05 ile 0,90 arasında değişiyor; Hu ve ark. tarzı modelde seçilen ortak eşik ızgaranın alt sınırında (0,05). Katlar arası skor farkı da büyük (lojistik regresyon dışındaki bütün modeller en düşük skoru kat 4'te alıyor: 1,03-1,53).
- **Olası bir neden (doğrulanmadı):** eğitimde kırpıntıların yarısı AF geçişlerinin çevresinden örnekleniyor; AF dışı kayıtlar eğitimde az temsil edilmiş olabilir ve yanlış atakları bu artırıyor olabilir.
- Kat dışı skor, eşik ve durma adımı aynı kat dışı tahminlerden seçildiği için hafif iyimserdir; yansız tahmin iç testten gelecek.

### 7.6 Son işlem kurallarının tavanı

Dondurulmuş kurallar (3 sn boşluk doldurma, 3 sn'den kısa atağı silme, %95 kalıcı AF kuralı, 0,1 sn ızgara) referans etiketlere uygulandığında skor 2,6228 yerine 2,4308 çıkıyor: tavanın %7,3'ü kurallarla baştan kaybediliyor. Hangi kuralın ne kadar kaybettirdiği bu fazda ayrıştırılmadı. Kural bütün modellere (önerilen modeller dahil) aynı uygulandığı için karşılaştırmalar adil kalır; ama mutlak skorlar, son işlemi modele özel ayarlayan çalışmalara göre düşük görünecektir. Kuralı değiştirmek "plan dışı" bir değişiklik olur.

### 7.7 Faz 4 için çıkarımlar

1. Önerilen modelin geçmesi gereken çıta iki tane: resmî skorda CNN + GRU (1,999), atak F1'de RR-LSTM (0,716). İkisini birden geçmek, kısa atakları yakalarken AF dışı kayıtlarda yanlış atak üretmemeyi gerektiriyor. Uzun bağlamın katkı yapabileceği yer tam burası; ama bu bir beklenti, henüz kanıt yok.
2. Girdi temsili ablasyonu (ham EKG, RR, ikisi birlikte; plan bölüm 11) bu sonuçlarla daha da önem kazandı: iki temsilin hataları birbirini tamamlıyor.
3. Aşırı uyum önerilen modeller için de geçerli olacak (88 hasta); düzenlileştirme ve örnekleme seçenekleri arama ızgarasına baştan konmalı.

### 7.8 Karar bekleyen konular

- **Temel modeller için ikinci arama turu (öneri: yapılsın).** Aile başına 8 yapılandırma daha (toplam 12, plan sınırı içinde): daha güçlü düzenlileştirme, AF dışı kayıtların daha çok örneklenmesi, daha uzun eğitim. Gerekçe: "temel modeller yeterince ayarlanmadı" eleştirisine karşı savunulabilir bir karşılaştırma. Plan değişikliği gerektirmez. Önerilen modeller de aynı 12 yapılandırma bütçesiyle aranır.
- **Son işlem kuralları (öneri: dokunulmasın).** Kural tavanı makalede sınırlılık olarak raporlanır; farklı kurallarla sonuçlar Faz 5'te açıkça "keşifsel" etiketiyle duyarlılık analizi olarak verilebilir.
