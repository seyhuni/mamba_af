# Analiz planı

**Çalışma:** Uzun süreli EKG'de paroksismal AF ataklarının tespiti: seçici durum-uzay modeli (Mamba) ve spiking sinir ağı.

**Durum:** Taslak. `python src\freeze_plan.py` çalıştırıldığında dondurulur; dondurma tarihi ve dosya özetleri `docs/analiz_plani_dondurma.json` dosyasına ve git geçmişine yazılır. Dondurmadan sonra yapılan her değişiklik bölüm 14'e "plan dışı" olarak işlenir.

Bu plan hiçbir model eğitilmeden önce yazılmıştır. Dayandığı bilgiler: Faz 0 keşifsel analizi (`docs/faz_0_rapor.md`) ve Faz 1 literatür taraması (`docs/faz_1_rapor.md`).

## 1. Araştırma sorusu ve hipotezler

Soru: Saatler süren dinamik EKG kayıtlarında AF ataklarının başlangıç ve bitişini tespit etmede (a) uzun bağlamı doğrusal maliyetle işleyen Mamba, kısa pencereli ve dikkat tabanlı modellerden daha doğru ve veri tabanları arasında daha iyi genellenebilir mi; (b) aynı görevi yapan bir spiking ağ, kabul edilebilir bir doğruluk kaybıyla ne kadar enerji tasarrufu sağlar?

| | Hipotez | Sınama |
|---|---|---|
| H1 | Uzun bağlamlı Mamba, kısa bağlamlı modellerden atak düzeyinde daha doğrudur; fark kısa ataklarda belirgindir | Birincil uç noktalarda (bölüm 8) uzun bağlamlı Mamba ile (i) aynı mimarinin 30 sn bağlamlı sürümü ve (ii) çapraz doğrulamada en iyi temel model arasındaki eşleştirilmiş fark; atak süresi katmanlarında atak duyarlılığı |
| H2 | CPSC2021'de eğitilen Mamba, dış veri tabanlarına temel modellerden daha iyi genellenir | Dış setlerde atak düzeyi F1 farkı; iç çapraz doğrulama ile dış sonuç arasındaki düşüş |
| H3 | Spiking ağ, en iyi sürekli modele göre küçük bir doğruluk kaybıyla büyük enerji tasarrufu sağlar | Dış atak düzeyi F1'de eşdeğerlik altı olmama (sınır 0,05 mutlak); tahmini enerji oranı; doğruluk-enerji Pareto eğrisi |

Olumsuz sonuçlar da aynı ayrıntıyla raporlanır.

## 2. Veri ve roller

| Veri tabanı | Rol | Kullanılan kayıt | Not |
|---|---|---|---|
| CPSC2021 | Eğitim, çapraz doğrulama, iç test | 1.425 kayıt, 105 hasta | `RECORDS` dosyasında listelenen 11 kayıt arşivde yok; kullanılamıyor |
| SHDB-AF | Dış doğrulama 1 | Ritim etiketli 98 kayıt | Etiketsiz 30 kayıt değerlendirmeye girmez |
| LTAFDB | Dış doğrulama 2 | 84 kayıt | |
| AFDB | Dış doğrulama 3 | Ham EKG modelleri: 23 kayıt; RR modelleri: 25 kayıt | 00735 ve 03665 kayıtlarının sinyali yok |
| NSRDB | Yanlış alarm testi | 18 kayıt | Tamamı AF dışı kabul edilir |

Dış veri tabanları hiçbir ayar, eşik seçimi, erken durdurma ya da model seçimi kararında kullanılmaz. Bu setlerde ilk çalıştırma Faz 5'te, bütün modeller ve eşikler sabitlendikten sonra yapılır.

## 3. Ön işleme

Uygulama: `src/faz2_preprocess.py`. Sabitler: `src/common.py`.

1. **Kanallar:** Her kaydın ilk iki kanalı saklanır.
2. **Eksik örnekler:** Doğrusal ara değerleme ile doldurulur; ilgili 10 sn'lik pencere kalite işareti alır.
3. **Filtre:** Özgün örnekleme frekansında 4. dereceden Butterworth bant geçiren, 0,5-40 Hz, sıfır fazlı (ileri-geri).
4. **Yeniden örnekleme:** Çok fazlı (polyphase) yöntemle **100 Hz**. Oranlar: 200 Hz için 1/2, 250 Hz için 2/5, 128 Hz için 25/32.
5. **Saklama:** int16, 1 mikrovolt çözünürlük, ±32,767 mV'ta kırpma.
6. **Kalite işareti:** 10 sn'lik pencere ve kanal başına. Düz: standart sapma < 10 µV. Yüksek genlik: tepe-tepe > 10 mV. Eksik: ara değerlenmiş örnek içeriyor. **Sinyal kaybı:** pencere iki kanalda birden düz.
7. **Normalizasyon (model girdisinde):** Kanal, kaydın kendi standart sapmasına bölünür (±5 mV kırpma sonrası hesaplanır, alt sınır 10 µV). Yalnızca kaydın kendi sinyali kullanılır; başka kayıtlardan ya da etiketlerden istatistik alınmaz. Öğrenilen her ölçekleyici (ör. öznitelik ölçekleme) yalnızca ilgili eğitim katında hesaplanır.

Gerekçe: 100 Hz, 0,5-40 Hz bandını taşımak için yeterlidir, eğitim setinin frekansının tam yarısıdır ve hesap ile disk yükünü yarıya indirir. RR aralıkları EKG'den değil veri tabanlarının özgün çözünürlükteki vuruş etiketlerinden alındığı için yeniden örneklemeden etkilenmez.

## 4. Etiket kuralları

Uygulama: `src/labels.py`. Her zaman dilimi üç değerden birini alır: AF (1), AF dışı (0), yok sayılan (-1). Yok sayılan bölgeler ne ödül ne ceza getirir.

**CPSC2021:** Resmî yarışma tanımı değiştirilmeden kullanılır. `(AFIB` ve `(AFL` ile başlayan aralıklar AF, diğer her şey AF dışıdır. Ritim işareti olmayan kayıtlar AF dışıdır.

**NSRDB:** Tamamı AF dışı.

**SHDB-AF, LTAFDB, AFDB (birincil kural):**

- `(AFIB` aralıkları AF.
- `(AFL` aralıkları **yok sayılır**. Gerekçe: eğitim verisinde AFL toplam 0,44 saat ve tek bir hastada yoğunlaşmış; modelin AFL'yi öğrenmesi beklenemez, AFL'yi AF dışı saymak ise klinik olarak yanıltıcı olur.
- İlk ritim işaretinden önceki bölüm yok sayılır (LTAFDB kayıt 64'te bu bölüm yaklaşık 18,9 saat).
- Diğer bütün ritimler (N, SBR, SVTA, AT, J, B, T, VT, IVR, AB, PAT, NOD) AF dışı.
- **Atak tanımının uyumlanması:** CPSC2021'de bir atak en az 5 vuruş içerir. Dış setler aynı tanıma getirilir: (i) iki AF aralığı arasında kalan ve 5 vuruştan az içeren AF dışı boşluk AF sayılır; (ii) 5 vuruştan az içeren AF aralığı yok sayılır. Vuruş sayıları veri tabanının kendi vuruş etiketlerinden alınır.

**Sinyal kaybı (CPSC2021 dışındaki bütün setler):** İki kanalda birden düz olan 10 sn'lik pencereler yok sayılır. Gerekçe: bu bölümlerde EKG yoktur (ör. NSRDB 16265 kaydının son yaklaşık 3,2 saati düz çizgidir ve içinde hiç vuruş etiketi yoktur); değerlendirmeye katılırlarsa saat başına yanlış alarm ve özgüllük olduğundan iyi görünür. Tek kanalda düz ya da gürültülü pencereler birincil analizde değerlendirmede kalır. CPSC2021'de resmî skor tanımı gereği hiçbir bölüm dışlanmaz.

**Duyarlılık analizleri:** (a) AFL = AF; (b) AFL = AF dışı; (c) klinik atak tanımı: 30 sn'den kısa boşluklar birleştirilir ve yalnızca 30 sn ve üzeri ataklar puanlanır.

**Vuruş etiketi kaynakları:** CPSC2021, LTAFDB, NSRDB: `.atr`; SHDB-AF: `.qrs`; AFDB: varsa `.qrsc`, yoksa `.qrs`. SHDB-AF ve AFDB'de vuruşlar otomatik dedektör çıktısıdır; bu bir sınırlılıktır (bölüm 13).

## 5. Bölme

Uygulama: `src/faz2_make_splits.py`. Dosya: `configs/splits/cpsc2021_splits.json`. Tohum: 20261122.

- Birim **hastadır**; bir hastanın bütün kayıtları aynı bölümdedir.
- 105 hasta 6 bölüme ayrılır: bölüm 0 **iç test** (17 hasta), bölüm 1-5 **5 katlı çapraz doğrulama** (88 hasta).
- Katmanlama hasta sınıfına göredir: paroksismal (en az bir paroksismal kaydı olan, 24 hasta), kalıcı (30), AF dışı (51). AFL içeren iki hasta (25 ve 79) ayrı bir tabakadır; böylece aynı bölüme düşemezler.
- Tabaka içinde hastalar sıralanır (paroksismal: atak sayısı; diğerleri: toplam kayıt süresi) ve ardışık altışar hastalık bloklar altı bölüme rastgele dağıtılır.

| Bölüm | Hasta | AF dışı | Kalıcı | Paroksismal | Kayıt | Paroksismal kayıt | Saat | Paroksismal atak |
|---|---|---|---|---|---|---|---|---|
| İç test | 17 | 8 | 5 | 4 | 269 | 47 | 78,5 | 113 |
| Kat 1 | 16 | 8 | 5 | 3 | 260 | 39 | 88,6 | 71 |
| Kat 2 | 19 | 9 | 5 | 5 | 211 | 43 | 85,5 | 257 |
| Kat 3 | 17 | 8 | 5 | 4 | 259 | 39 | 70,9 | 106 |
| Kat 4 | 18 | 9 | 5 | 4 | 212 | 30 | 81,9 | 60 |
| Kat 5 | 18 | 9 | 5 | 4 | 214 | 31 | 74,7 | 70 |

Kat 2'deki 257 atağın 183'ü 25 numaralı hastanın kısa AFL ataklarıdır.

**Model geliştirme akışı:**

1. Hiperparametre araması: model ailesi başına en çok 12 yapılandırma, yalnızca kat 1 ve kat 2 doğrulama katı olarak kullanılarak.
2. Seçilen yapılandırma ile tam 5 katlı çapraz doğrulama; karar eşiği ve eğitim süresi (epok sayısı) kat dışı tahminlerden belirlenir.
3. Son model: 88 geliştirme hastasının tamamıyla, sabit epok sayısıyla, 3 farklı tohumla eğitilir. İç test ve dış setlerde bildirilen ana sonuç, üç tohumun olasılık ortalamasıdır; tohumlar arası yayılım ayrıca verilir.

İç test seti yalnızca Faz 5'te, eşikler sabitlendikten sonra açılır.

## 6. Girdi temsilleri

(i) Ham EKG, tek kanal, 100 Hz. (ii) RR aralığı dizisi. (iii) İkisi birlikte.

Modeller tek kanal girdi alır. Eğitimde her örnek için iki kanaldan biri rastgele seçilir (derivasyondan bağımsızlık için). **Birincil değerlendirme her kaydın birinci kanalıyla yapılır.** İkincil: ikinci kanal ve iki kanalın olasılık ortalaması.

## 7. Modeller ve adil karşılaştırma

**Temel modeller:** (1) RR düzensizliği ve entropi öznitelikleri + XGBoost / lojistik regresyon; (2) 1B artık CNN (pencere tabanlı); (3) CNN + çift yönlü GRU; (4) yamalı Transformer; (5) yeniden uygulamalar: Wen ve Kang 2022 (RR-LSTM + dizi etiketleme + U-Net), Hu ve ark. 2023 (artık bloklar + Transformer kodlayıcı), yarışma birincisinden esinlenen derin artık ağ. Yeniden uygulamalar bu plandaki ön işleme ve bölmelere uyarlanır; özgün çalışmalarla birebir aynı olmadıkları belirtilir.

**Önerilen modeller:** (6) yerel CNN kodlayıcı + çok katmanlı Mamba blokları, zaman adımı başına AF olasılığı, akışlı (durumunu taşıyan) çıkarım. Birincil sürüm tek yönlüdür (nedensel); çift yönlü sürüm ablasyondur. (7) LIF nöronlu, vekil gradyanla eğitilen spiking ağ; isteğe bağlı olarak Mamba'dan bilgi damıtma.

**Bütün modeller için ortak:** aynı bölmeler, aynı ön işleme, aynı ayar bütçesi (12 yapılandırma), aynı son işlem.

**Ortak son işlem (sabit):**

1. Olasılık, modele özgü tek bir eşik ile ikiliye çevrilir. Eşik 0,05-0,95 aralığında 0,05 adımla taranır ve kat dışı tahminlerde resmî skoru en yüksek yapan değer seçilir.
2. İki AF bölgesi arasındaki 3 sn'den kısa AF dışı boşluklar doldurulur.
3. 3 sn'den kısa AF bölgeleri silinir.
4. Yalnızca resmî skor için: tahmin edilen AF süresi kaydın %95'ini aşıyorsa kayıt kalıcı AF sayılır ve tek atak olarak kaydın tamamı bildirilir.

2-4. adımlardaki sabitler (3 sn, 3 sn, %95) hiçbir model için ayarlanmaz.

## 8. Uç noktalar

**Birincil (iki tane):**

- **P1:** CPSC2021 resmî skoru U, iç test setinde.
- **P2:** Dış veri tabanlarında atak düzeyi F1 (bölüm 9.2); SHDB-AF, LTAFDB ve AFDB değerlerinin aritmetik ortalaması.

**İkincil:** kat dışı (çapraz doğrulama) resmî skor; resmî skorun aynı kayıtlardaki kusursuz tahmin skoruna oranı (açık verinin tamamında kusursuz tahmin U = 2,6168 verir); her dış veri tabanı için ayrı ayrı atak düzeyi F1, duyarlılık ve pozitif öngörü değeri; uç nokta F1 (bölüm 9.3); süre düzeyi duyarlılık, özgüllük, F1; AF yükü hatası; NSRDB'de saat başına yanlış alarm; CPSC2021'de üç sınıflı kayıt sınıflandırma; atak süresi katmanlarında (< 30 sn, 30 sn - 5 dk, > 5 dk) atak duyarlılığı; verimlilik ölçüleri (bölüm 12).

## 9. Metrik tanımları

Değerlendirme zaman çizelgesi, etiketi -1 olmayan zamandır. Yok sayılan bölgeler hem referans hem tahmin ataklarını keser.

1. **Resmî skor U:** `src/cpsc2021_score.py`, yarışmanın `score_2021.py` kodundan taşınmıştır; mantık değişmemiştir. Eşdeğerliği `src/faz2_checks.py` ile sınanır. Tahmin uç noktaları 100 Hz'ten özgün 200 Hz örnek indekslerine çevrilerek puanlanır.
2. **Atak düzeyi F1:** Referans ve tahmin atakları, kesişim/birleşim (IoU) oranı en yüksek çiftten başlayarak bire bir eşleştirilir. IoU ≥ 0,5 olan eşleşme doğru pozitiftir; eşleşmeyen referans atakları yanlış negatif, eşleşmeyen tahmin atakları yanlış pozitiftir. Veri tabanı içinde ataklar kayıtlar üzerinden havuzlanır.
3. **Uç nokta F1:** Başlangıç ve bitiş noktaları ayrı olaylar olarak ele alınır. Bir tahmin noktası, aynı türden bir referans noktasına ±5 sn içinde bire bir eşleşirse doğrudur. Duyarlılık analizi: ±2 sn ve ±10 sn.
4. **Süre düzeyi:** Saniye ağırlıklı duyarlılık, özgüllük, pozitif öngörü değeri, F1.
5. **AF yükü:** Kayıt başına AF süresi / değerlendirilen süre. Ortalama mutlak hata (yüzde puanı) ve Bland-Altman yanlılığı ile uyum sınırları.
6. **Yanlış alarm (NSRDB):** Saat başına tahmin edilen atak sayısı ve saat başına yanlış AF dakikası.
7. **Kayıt sınıfı (CPSC2021):** Resmî koddaki kuralla türetilen üç sınıf için doğruluk ve makro F1; AF var/yok için duyarlılık ve özgüllük.

Bütün metrikler %95 güven aralığıyla verilir (bölüm 10).

## 10. İstatistik

- **Güven aralıkları:** Yüzdelik bootstrap, 10.000 yineleme. Yeniden örnekleme birimi CPSC2021'de hasta, dış setlerde kayıttır (veri tabanına göre katmanlı).
- **Model karşılaştırmaları:** Aynı yeniden örneklemelerle eşleştirilmiş fark; iki yönlü p değeri bootstrap dağılımından.
- **Çoklu karşılaştırma:** Holm düzeltmesi, aşağıdaki önceden tanımlı ailelerde.

| Aile | Karşılaştırmalar | Uç nokta |
|---|---|---|
| H1 | Mamba (tam bağlam) - Mamba (30 sn bağlam); Mamba (tam bağlam) - çapraz doğrulamada en iyi temel model | P1 ve P2 (4 test) |
| H2 | Mamba (tam bağlam) - her temel model | P2 (temel model sayısı kadar test) |
| H3 | Spiking ağ - çapraz doğrulamada en iyi sürekli model | P2; tek yönlü, sınır -0,05 |

"En iyi temel model" ve "en iyi sürekli model", kat dışı resmî skora göre, iç test ve dış setler açılmadan önce belirlenir. Bu aileler dışındaki bütün karşılaştırmalar keşifsel olarak işaretlenir.

## 11. Ablasyonlar

1. **Bağlam uzunluğu:** 30 sn, 5 dk, 30 dk, tam kayıt. İlk üçünde model o uzunlukta parçalarla eğitilir ve çıkarımda durum her parçada sıfırlanır (yarı yarıya örtüşen pencereler, olasılık ortalaması). "Tam kayıt"ta model 30 dakikalık parçalarla eğitilir, çıkarımda durum kayıt boyunca taşınır. CPSC2021 kayıtlarının çoğu kısa olduğundan (30 dakikayı geçen 335 kayıt) bu ablasyonun asıl okunacağı yer dış setlerdir.
2. **Girdi temsili:** ham EKG, RR, ikisi birlikte.
3. **Mamba blok sayısı** ve tek yönlü / çift yönlü tarama.
4. **Spiking ağ:** zaman adımı sayısı, eşik değeri, girdi kodlaması (RR, delta kodlanmış EKG), damıtma var / yok.
5. **Kalite:** Birincil analizde yalnızca sinyal kaybı pencereleri (bölüm 4) dışlanır. Duyarlılık analizi: değerlendirilen kanalda kalite işareti taşıyan bütün pencereler değerlendirme dışı.

## 12. Verimlilik ve enerji

Parametre sayısı; saniyelik EKG başına çarpma-toplama (MAC) sayısı; tepe GPU belleği; bu donanımda (RTX 5060 Ti, 16 GB) işlem hızı ve gecikme. Spiking ağ için ateşleme oranı, sinaptik işlem (SOP) sayısı ve 45 nm için işlem başına enerji değerleriyle tahmini enerji. Enerji sabitlerinin birincil kaynağı Faz 4'te doğrulanıp bu belgeye atıf olarak eklenir (plan dışı sayılmaz). Gerçek donanımda ölçüm yapılmadığı her sunumda belirtilir.

## 13. Bilinen sınırlılıklar

- İç test setinde 17 hasta, bunların 4'ü paroksismal; P1 için güven aralığı geniş olacaktır.
- CPSC2021 gizli test seti yayımlanmadı; P1, yarışma sıralamasındaki değerlerle doğrudan karşılaştırılamaz. Açık veride kusursuz tahminin skoru 2,6168 iken yarışma birincisinin gizli test ortalaması 3,2275'tir; yani iki veri kümesinin kayıt bileşimi farklıdır.
- Sıfır fazlı filtre nedensel değildir; gerçek zamanlı kullanım iddiası ayrıca nedensel filtreyle sınanmadıkça yapılmaz.
- SHDB-AF ve AFDB'de vuruş etiketleri otomatik dedektör çıktısıdır.
- SHDB-AF'te 128 kayıt 122 kişiye aittir; dış setlerde yeniden örnekleme kayıt düzeyindedir.
- SHDB-AF dosyalarında 794 `(AFIB` işareti var; kaynak sayfası 809 bildiriyor (nedeni doğrulanamadı).
- Dış setlerde AFL birincil analizde yok sayılır; sonuçlar "AF" içindir, "AF/AFL" için değil.

## 14. Plan dışı değişiklikler

Dondurmadan sonra yapılan her değişiklik buraya tarih, gerekçe ve etkilenen sonuçlarla yazılır.

### 14.1 Faz 4 öncesi netleştirmeler ve eklemeler (23.11.2026)

Bu kayıtlar Faz 4 başlamadan, hiçbir Mamba ya da spiking ağ sonucu görülmeden yazıldı. Faz 3'ün kat dışı temel model sonuçları (`docs/faz_3_rapor.md`) bu tarihte görülmüştü. Planın 1-13. bölümleri değişmedi.

1. **Netleştirme: birincil girdi temsili.** Önerilen Mamba modelinin birincil sürümü ham EKG (tek kanal) ile çalışır; bölüm 7'deki "yerel CNN kodlayıcı + Mamba" tanımının okunuşu budur. RR girdili ve EKG + RR girdili sürümler bölüm 11'deki girdi temsili ablasyonudur ve H1, H2 testlerinde birincil modelin yerine geçemez. Karar: çalışma sahibi, 23.11.2026. Etkilenen sonuçlar: yok (yorum netleşti).
2. **Netleştirme: uygulama.** Mamba blokları saf PyTorch ile yazıldı (`src/af_mamba.py`); `mamba_ssm` kullanılmadı. Durum-uzay taraması yaklaşıksız değil kesin hesaplanır (iki düzeyli parçalı tarama; adım adım döngüyle eşitliği öz sınamayla doğrulanır). Uzun menzilli yol 10 Hz'in altında bir ızgarada çalışır (varsayılan 2,5 Hz) ve çıktısı 10 Hz'lik yerel özniteliklerle toplanır; çıktı yine 0,1 sn adımlıdır. CNN kodlayıcı yaklaşık 1 sn ileriye bakar; Mamba blokları yalnızca geçmişe bakar.
3. **Ekleme (model tasarımı): karar gecikmesi.** Tek yönlü model t anına ait kararını en çok `delay_s` saniye sonra verir (eğitim hedefi kaydırılır; çıkarımda iz geri kaydırılır). Gecikme, birincil modelin 12 yapılandırmalık arama ızgarasının bir boyutudur (0, 2, 5, 10 sn) ve diğer hiperparametreler gibi yalnızca kat 1-2'nin kat dışı resmî skoruna göre seçilir. Gerekçe: temel modellerin çoğu çift yönlüdür ve kaydın tamamını görür; yalnızca geçmişe bakan bir model bir atağın başladığını ancak birkaç vuruş sonra bilebilir, resmî skor ise başlangıç ve bitişi 1-2 vuruş içinde ister. Seçilen gecikme her sonuçla birlikte raporlanır; gerçek zamanlı kullanım iddiası yapılmaz (bölüm 13). Etkilenen sonuçlar: Mamba ailesinin bütün sonuçları. Uç noktalar, metrikler ve istatistiksel testler değişmedi.
4. **Netleştirme: bağlam ablasyonu.** Farklı bağlam uzunluklarında adım başına görülen sinyal süresi eşit tutulur (yığın x kırpıntı = 2 saat) ve adım sayısı aynıdır. "30 dk" ile "tam kayıt" aynı ağırlıkları kullanır (bölüm 11); yalnızca çıkarım farklıdır.
5. **Netleştirme: ablasyon modelleri.** Her ablasyon, birincil model için seçilen yapılandırmada tek bir şeyi değiştirir ve ayrıca ayarlanmaz; 5 kat çapraz doğrulama ve tek tohumlu bir son modelle çalışılır. Üç tohum yalnızca bölüm 7'deki ana modeller (temel modeller, birincil Mamba, spiking ağ) içindir. Ablasyon karşılaştırmaları keşifseldir (bölüm 10).
6. **Kayıt: temel modellerin araması iki turda yapıldı.** Faz 3'te aile başına önce 4, sonra 8 yapılandırma denendi (toplam 12; plan sınırı içinde). İkinci turun ızgarası birinci turun kat dışı sonuçları görüldükten sonra tasarlandı; seçim iki turda da yalnızca kat 1-2'ye göre yapıldı. Bölüm 10'daki kurala göre "en iyi temel model" RR dizisi + çift yönlü LSTM'dir (kat dışı U = 2,0335). Birinci turun raporu: `docs/faz_3_rapor_tur1.md`.
7. **Kayıt: Faz 4 iki parçada yürütülür.** 4A: Mamba ve ablasyonları; 4B: spiking ağ, damıtma ve enerji tahmini. Spiking ağın damıtma öğretmeni 4A'da seçilen birincil Mamba modelidir.

### 14.2 Faz 4A'nın düzeltilmiş eğitimle yeniden çalıştırılması (29.11.2026; plan dışı değişiklik)

Bu kayıt, Faz 4A'nın ilk çalıştırmasının (24-28.11.2026) geliştirme katlarındaki kat dışı sonuçları görüldükten sonra, ikinci çalıştırma başlamadan önce yazıldı. İç test seti ve dış veri tabanları açılmamıştır. Karar: çalışma sahibi, 29.11.2026.

1. **Gerekçe.** İlk çalıştırmada ham EKG girdili modeller 30 dakikalık kırpıntılarla (adım başına 4 kayıt) yakınsamadı: ilk 720 adımın ortalama eğitim kaybı seçilen yapılandırmada 0,43-0,54, diğer yapılandırmaların çoğunda 0,5-0,69 idi (şans düzeyi 0,693); bazı koşular hiç öğrenmedi. 30 sn'lik ve 5 dakikalık kırpıntılarla eğitilen modellerde aynı değer 0,13-0,21 idi. Birincil modelin skoru (kat dışı U = 1,2586) bu nedenle bağlam uzunluğu hakkında bilgi vermez. Ayrıntı: `docs/faz_4a_rapor.md`, bölüm 8. Değişikliğin gerekçesi doğrulama skoru değil, eğitim kaybıdır; yine de değişiklik Mamba sonuçları görüldükten sonra tasarlanmıştır.
2. **Değişiklik: iki aşamalı eğitim.** Her Mamba modeli adımların ilk yarısında 30 sn'lik kırpıntılarla (yığın 240), ikinci yarısında kendi bağlam uzunluğundaki kırpıntılarla eğitilir; öğrenme oranı takvimi tek ve kesintisizdir. 30 sn bağlamlı varyant için hiçbir şey değişmez. Adım sayısı (1.200) ve adım başına sinyal süresi (2 saat; 14.1, madde 4) aynıdır. Bölüm 11'deki "model o uzunlukta parçalarla eğitilir" ifadesi bundan sonra eğitimin ikinci yarısı için geçerlidir.
3. **Değişmeyenler.** 12 yapılandırmalık ızgara ve 8 ablasyon ilk çalıştırmadan önce yazıldığı gibidir (`configs/faz4_v2.json`, `configs/faz4.json` ile aynı ızgara); seçim kuralı, son işlem, uç noktalar, metrikler ve istatistiksel testler değişmedi.
4. **Bütçe.** Mamba ailesi için ikinci bir 12 yapılandırmalık arama yapılmış olur; bölüm 7'deki "aynı ayar bütçesi (12 yapılandırma)" koşulu bu aile için aşılmıştır. Bu, makalede açıkça belirtilir.
5. **Eğitim sağlığı ölçütü.** Son değerlendirme diliminde ortalama eğitim kaybı 0,5'in üzerinde olan koşular raporda "öğrenmedi" diye işaretlenir. Seçim kuralı değişmez.
6. **Uygulama düzeltmesi.** Durum-uzay taramasının gradyan hesabındaki bir verimsizlik giderildi (`src/af_mamba.py`); hesaplanan değerler birebir aynıdır.
7. **Ön deneme ve durma kuralı.** Tam çalıştırmadan önce tek bir koşu (yapılandırma 0, doğrulama katı 1) çalıştırılır; eğitim kaybı ve süre görülür. Bu koşu aramanın parçasıdır; sonucuna bakılarak ızgara ya da eğitim ayarı değiştirilmez. İkinci çalıştırmada da yakınsama sağlanamazsa üçüncü bir düzeltme yapılmadan önce durulur ve karar çalışma sahibine bırakılır.
8. **Raporlama.** İlk çalıştırma silinmez (`docs/faz_4a_rapor.md`, `results/faz4/`) ve makalenin ekinde "ilk deneme" olarak, nedenleriyle birlikte raporlanır. H1-H3 testlerinde ikinci çalıştırmanın birincil modeli kullanılır. Etkilenen sonuçlar: Mamba ailesinin bütün sonuçları ve onlara dayanan H1, H2 ile H3 (damıtma öğretmeni).

### 14.3 Faz 4A ikinci çalıştırması sırasında bellek nedeniyle yapılan değişiklikler (01.12.2026; plan dışı)

Bu kayıt ikinci çalıştırma bittikten sonra yazıldı; değişikliklerin kendisi çalıştırma sırasında, aşağıda belirtilen anlarda yapıldı. İç test seti ve dış veri tabanları açılmamıştır.

1. **Neden.** İş istasyonu ikinci çalıştırma sırasında iki kez kilitlendi (30.11.2026). Neden ekran kartı belleğinin taşmasıydı: (a) en geniş yapılandırmanın (genişlik 192, durum boyutu 16) eğitimi; (b) çift yönlü ablasyonun doğrulama çıkarımı (en uzun kayıt, 6,9 saat, tek geçişte işleniyordu). Kanıt: `results/tani/sistem_tani.txt`, `results/faz4v2/izleme.csv`.
2. **Yığın bölme.** Belleğe sığmayan koşularda yığın parçalara bölünür ve gradyanlar biriktirilir; etkin yığın, adım sayısı ve öğrenme oranı takvimi aynıdır, yığın normalleştirme istatistikleri parça üzerinden hesaplanır. Etkilenen koşular: en geniş yapılandırma (arama, 2 parça; kat 1'in ilk 106 adımı ve kat 2'nin ilk adımı bölünmeden), çift yönlü ablasyon (2 parça), 6 bloklu ablasyon (2 parça). Bölme kuralı sonuçlara değil bellek öngörüsüne bağlıdır (`src/faz4_train.py`).
3. **Çift yönlü ablasyonun çıkarımı.** Kaydın tamamını tek geçişte işlemek yerine, eğitim uzunluğundaki (30 dakika) yarı yarıya örtüşen pencereler kullanılır ve olasılıkların ortalaması alınır. Bu, 14.2 madde 3'teki "ablasyonlar ilk çalıştırmayla aynıdır" ifadesinin istisnasıdır. Değişiklik yapıldığında bu ablasyonun yalnızca birinci katının sonucu (eski çıkarımla) görülmüştü; beş katın hepsi yeni çıkarımla yeniden eğitilip değerlendirildi. Faz 5'te dış setlerde de aynı çıkarım kullanılır.
4. **Etkilenen sonuçlar.** Çift yönlü ablasyonun bütün sonuçları; en geniş yapılandırmanın arama skoru; 6 bloklu ablasyon. Birincil model ve diğer ablasyonlar etkilenmedi.

### 14.4 Faz 4B ön kaydı: spiking ağın tasarımı, araması, ablasyonları ve enerji hesabı (01.12.2026)

Bu kayıt Faz 4B başlamadan, hiçbir spiking ağ sonucu görülmeden yazıldı. Bu tarihte Faz 3'ün ve Faz 4A'nın (ikinci çalıştırma) geliştirme katlarındaki kat dışı sonuçları görülmüştü. İç test seti ve dış veri tabanları açılmamıştır. Planın 1-13. bölümleri değişmedi. Çalışma sahibi 01.12.2026'da Faz 4B'ye, karşılaştırma modeli ve damıtma öğretmeni planda kaldığı gibi kalmak üzere geçilmesini onayladı (madde 1 ve 6).

1. **Netleştirme: karşılaştırılan sürekli model.** Bölüm 10'daki kurala göre H3'ün karşılaştırma modeli, çapraz doğrulamada en iyi sürekli modeldir: RR dizisi + çift yönlü LSTM (kat dışı U = 2,0335). Faz 4A'nın birincil Mamba modeli bunu geçmedi (1,8353).
2. **Ekleme (model tasarımı): birincil spiking ağ.** Girdi RR aralıklarıdır: Faz 3'teki RR-LSTM ile aynı üç vuruş özniteliği, sabit bir ölçekle. Her vuruş bir zaman adımıdır. Öznitelikler ilk katmana akım olarak verilir (doğrudan kodlama); sonraki katmanlar ve okuma katmanı yalnızca ateşlemelerle sürülür. Nöron: sızıntılı tümleştir-ve-ateşle (v ← βv + I; v ≥ eşik ise ateşleme; yumuşak sıfırlama). Eğitim: vekil gradyan (hızlı sigmoid, eğim 10). Katmanlar yinelemelidir. Ağ çift yönlüdür (çevrimdışı çözümleme; RR-LSTM gibi kaydın tamamını görür). Çıktı vuruş başına AF olasılığıdır ve 10 Hz ızgaraya Faz 3'teki kuralla aktarılır; son işlem, eşik seçimi ve skor aynıdır. Uygulama: `src/af_snn.py`. Gerekçe: (a) Faz 3'te en iyi model RR girdiliydi; (b) vuruşlar seyrek olaylardır, ağ saniyede bir iki kez güncellenir; (c) aynı girdiyle RR-LSTM ile karşılaştırma yalnızca nöron modelini değiştirir. Sınırlılık: birincil spiking ağ bir vuruş saptayıcıya dayanır ve dalga biçimini görmez.
3. **Arama.** Birincil spiking ağ için 12 yapılandırma (`configs/faz4b.json`; plan sınırı içinde), kat 1-2'nin kat dışı resmî skoruna göre seçim. Izgara boyutları: gizli birim sayısı (128, 256), katman sayısı (1, 2, 3), sızıntı katsayısı β (0,8; 0,9; 0,95), yinelemeli bağlantı var / yok, öğrenme oranı, seyreltme oranı, dizi uzunluğu (128, 256 vuruş), hasta dengeli örnekleme. Eğitim bütçesi RR-LSTM ile aynıdır (3.000 adım, yığın 128). Zaman adımı sayısı (vuruş başına 1), eşik (1,0) ve ateşleme cezası (0,1) ızgarada sabittir.
4. **Ekleme: ateşleme oranı cezası.** Kayba λ x (ortalama ateşleme oranı) eklenir; λ = 0,1. Amaç seyrekliği teşvik etmektir. λ gerçek veride ayarlanmadı; değeri, yapay sınama verisinde cezasız ağın ateşleme oranının 0,5'i aştığı görülerek seçildi. Raporlanan eğitim kaybı cezayı içermez.
5. **Ablasyonlar.** Bölüm 11.4'tekiler: zaman adımı sayısı (vuruş başına 2 ve 4), eşik (0,5 ve 2,0), girdi kodlaması (delta kodlu EKG), damıtma (var). Bu kayıtla eklenenler: tek yönlü ağ; ateşleme cezası 0 ve 0,5 (doğruluk-enerji eğrisi için). Hepsi seçilen yapılandırmada tek değişikliktir, ayrıca ayarlanmaz (14.1, madde 5) ve keşifseldir. Delta kodlu EKG: 100 Hz sinyalde ardışık iki örnek arasındaki fark, 0,25 birimlik (kayıt standart sapması) her adım için bir ARTI ya da EKSİ olayı üretir; olaylar 20 örneklik, 10 örnek adımlı bir sinaptik süzgeçten geçer; nöronlar 10 Hz'te güncellenir; eğitim 60 sn'lik kırpıntılarla (yığın 64), çıkarım 60 sn'lik yarı yarıya örtüşen pencerelerle yapılır. Bu sürüm vuruş saptayıcı gerektirmez.
6. **Damıtma.** Öğretmen, 14.1 madde 7'de belirlendiği gibi Faz 4A'nın (ikinci çalıştırma) birincil Mamba modelidir. Her doğrulama katı için o kat olmadan eğitilmiş Mamba modeli, son model için birinci tohumlu son Mamba modeli kullanılır. Kayıp: (1 - α) x BCE(etiket) + α x BCE(öğretmenin vuruş anındaki olasılığı), α = 0,5. Öğretmen en iyi sürekli modelden zayıftır (1,8353 < 2,0335); öğretmen sonuçlar görüldükten sonra değiştirilmedi ve bu bir sınırlılık olarak raporlanır.
7. **Enerji hesabı (bölüm 12'nin tamamlanması; plan dışı sayılmaz).** Sabitler: 32 bit kayan nokta çarpma 3,7 pJ, toplama 0,9 pJ (45 nm, 0,9 V); çarp-topla (MAC) 4,6 pJ, toplama (AC) 0,9 pJ. Kaynak: Horowitz M. "Computing's energy problem (and what we can do about it)". IEEE ISSCC 2014, s. 10-14, Şekil 1.1.9. doi:10.1109/ISSCC.2014.6757323. Doğrulama durumu: yayın bilgisi ve DOI OpenAlex kaydından, şeklin başlığı ("45nm 0.9V") yayının metninden doğrulandı; sayıların kendisi şekilden doğrudan okunamadı, şekli aktaran iki ikincil kaynaktan alındı; şeklin gözle doğrulanması Faz 6'ya bırakıldı. Formül: E = MAC x 4,6 pJ + AC x 0,9 pJ. Analog girdi alan ilk katman her adımda sinaps başına bir MAC; her ateşleme ya da girdi olayı, gittiği sinaps başına (sonraki katman ya da okuma, artı yinelemeli bağlantılar) bir AC sayılır. Duyarlılık: her nöron güncellemesine bir çarpma (sızıntı) eklenmiş değer de verilir. Sürekli modelin MAC sayısı ağırlık boyutlarından hesaplanır; kapı çarpımları ve etkinleştirme işlevleri sayılmaz (sürekli modelin lehine). Bellek erişimi, vuruş saptama ve ön işleme hiçbir modelde sayılmaz. Sayım, seçilen adımda doğrulama kayıtları üzerinde yapılır ve Faz 5'te test verisinde yinelenir. Sonuç her sunumda "işlem sayısına dayalı tahmin" olarak adlandırılır.
8. **Eğitim sağlığı ve durma kuralı.** 14.2'deki ölçüt geçerlidir (son değerlendirme diliminde eğitim kaybı 0,5'in üzerindeyse "öğrenmedi"). Aramanın ilk koşusu (yapılandırma 0, kat 1) öğrenmezse çalıştırma durur ve karar çalışma sahibine bırakılır; ızgara ya da eğitim ayarı sonuçlara bakılarak değiştirilmez.
9. **Uygulama: birlikte eğitim.** Aynı yapılandırmanın katları (ya da son modelin tohumları) tek geçişte, ağırlıkları yan yana dizilmiş bağımsız ağlar olarak eğitilir; ağlar birbirini etkilemez (çıktı ve gradyanların ayrı eğitimle eşitliği sınandı; gradyan kırpma her ağa ayrı uygulanır; her ağın başlangıç ağırlıkları ve örnekleme sırası kendi tohumuna bağlıdır). Bu yalnızca süreyi kısaltır. Birlikte eğitilen ağ sayısı bellek öngörüsüyle sınırlanır.
10. **Etkilenen sonuçlar.** Spiking ağın bütün sonuçları ve H3. H3'ün doğrulayıcı sınaması (bölüm 10) değişmedi; Faz 5'te yapılır.

### 14.5 Faz 5 ön kaydı: değerlendirmenin ayrıntıları ve keşifsel eklemeler (02.12.2026)

Bu kayıt iç test seti ve dış veri tabanları açılmadan, onlar üzerinde hiçbir tahmin üretilmeden önce yazıldı. Bu tarihte Faz 3, 4A ve 4B'nin geliştirme katlarındaki kat dışı sonuçları görülmüştü. Planın 1-13. bölümleri değişmedi. Çıkarım betiği (`src/faz5_run.py`) etiket okumaz; puanlama ve istatistik betiği (`src/faz5_analiz.py`) sonuçlar görülmeden klasöre yazıldı.

1. **Netleştirme: değerlendirilen modeller ve tohumlar.** Ana modeller (dokuz temel model ailesi, birincil Mamba, birincil spiking ağ) üç tohumla değerlendirilir; ana sonuç üç tohumun olasılık ortalamasıdır ve modelin kat dışı skorlardan dondurulmuş eşiği uygulanır (bölüm 5). Ablasyon modelleri tek tohumludur (14.1, madde 5); "30 dk bağlam" ablasyonu birincil Mamba'nın üç tohumunu kullanır. Wen ve Kang birleşimi, üç üyesinin dondurulmuş ikili çıktılarının birleşimidir.
2. **Netleştirme: test aileleri.** H1: Mamba (tam bağlam) - Mamba (30 sn bağlam) ve Mamba (tam bağlam) - RR-LSTM; P1 ve P2 (4 test, Holm). H2: Mamba (tam bağlam) - on temel modelin her biri (dokuz aile ve birleşim); P2 (Holm). H3: spiking ağ - RR-LSTM; P2; farkın tek yönlü %95 alt sınırı (bootstrap dağılımının 5. yüzdeliği) -0,05'in üzerindeyse eşdeğerlik altı olmama gösterilmiş sayılır. "En iyi temel model" ve "en iyi sürekli model" RR-LSTM'dir (14.1 madde 6; 14.4 madde 1) ve bu fazın sonuçlarına göre değişmez.
3. **Netleştirme: bootstrap.** CPSC2021'de hastalar, dış veri tabanlarında kayıtlar yeniden örneklenir; her veri tabanı ayrı ayrı örneklenir. Atak sayıları (doğru, kaçan, yanlış) yeniden örneklenen kayıtlar üzerinden toplanır, F1 toplamdan hesaplanır; P2 üç veri tabanının F1 değerlerinin ortalamasıdır. Model farkları aynı yeniden örneklemelerle hesaplanır; p değeri iki yönlüdür.
4. **Netleştirme: AFDB'nin sinyalsiz iki kaydı.** Bölüm 2'deki gibi yalnızca RR girdili modellerde puanlanır. Duyarlılık analizi: bütün modellerin okuyabildiği 23 kayıtla P2.
5. **Netleştirme: metrik ayrıntıları.** Uç nokta F1'de başlangıçlar ve bitişler ayrı ayrı, en yakın çiftten başlanarak bire bir eşleştirilir ve sayıları toplanır. Yok sayılan bölgeler referans ve tahmin ataklarını keser; kesimden doğan uçlar da uç nokta sayılır. Klinik atak tanımı (bölüm 4, duyarlılık c) referansa ve tahmine aynı biçimde uygulanır. AF yükü, değerlendirilen süreye orandır; Bland-Altman kayıt düzeyindedir.
6. **Ekleme (keşifsel): aynı enerji aralığında küçük sürekli modeller.** Faz 4B'de spiking ağların tahmini enerjisi, 1,06 milyon parametreli RR-LSTM ile karşılaştırıldı; farkın ne kadarının model boyutundan geldiği bilinmiyor. Bu nedenle 8, 16 ve 32 birimli, tek katmanlı, çift yönlü üç RR-LSTM eklenir (çözümsel sayım: vuruş başına 1.064, 4.176 ve 16.544 MAC; yaklaşık 4,9, 19,2 ve 76,1 nJ). Eğitim ayarı seçilmiş RR-LSTM'in ayarıdır ve değiştirilmez; eşik ve durma adımı 5 kat çapraz doğrulamadan gelir; tek tohumlu son model kullanılır. Bu modeller H1-H3'e girmez; karşılaştırmaları keşifseldir. Öneri 02.12.2026'da çalışma sahibine sunuldu ve devam kararı verildi; bu kaydın işlenmesi onayı kesinleştirir.
7. **Ekleme (keşifsel): son işlem sabitleri.** 23.11.2026'daki karar gereği dondurulmuş kural (3 sn / 3 sn) değişmez; RR-LSTM, CNN-GRU, birincil Mamba ve birincil spiking ağ için 1 / 1, 5 / 5 ve 10 / 10 sn sabitleriyle P1 ve P2 duyarlılık olarak verilir.
8. **Uygulama: uzun kayıtlarda spiking ağ çıkarımı.** Girdi akımları parça parça hesaplanır ve nöron durumu parçalar arasında taşınır; sonuç tek geçişle aynıdır (eşitlik sınandı). Spiking ağların işlem sayımı bu fazın test verisi üzerinde yinelenir (14.4, madde 7).
9. **Kayıt: bu çalıştırmada yapılmayanlar.** Birincil değerlendirme birinci kanalladır. Bölüm 6'daki ikincil analiz (ikinci kanal ve iki kanalın olasılık ortalaması), bölüm 11.5'teki kalite duyarlılık analizi, saniyelik EKG başına MAC sayımı, gecikme ölçümü ve doğruluk-enerji grafiği bu çalıştırmanın parçası değildir; ayrı çalıştırmalarla yapılır ve yapılıp yapılmadıkları Faz 5 raporunda açıkça yazılır. Bunların hiçbiri H1-H3 testlerini etkilemez.
10. **Etkilenen sonuçlar.** Faz 5'in bütün sonuçları; H1-H3'ün tanımı değişmedi.

