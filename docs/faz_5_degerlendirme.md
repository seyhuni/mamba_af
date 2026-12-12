Bu bölüm sonuçlar görüldükten sonra yazılmıştır (02.12.2026). Sayılar bu raporun tablolarından ve `results/faz5/ozet.json` dosyasından alınmıştır. Bölüm 2'deki testler önceden tanımlıdır; diğer bütün karşılaştırmalar keşifseldir.

### 10.1 Çalıştırma

- Plan kaydı 14.5 02.12.2026 02:21'de işlendi. Tam çalıştırma 02:56-07:46 arasında tek oturumda bitti (çıkarım 4,71 saat; hata ve yeniden başlatma yok; tepe GPU belleği 8,1 GB).
- Duman testinde bir hata çıktı ve tam çalıştırmadan önce giderildi: RR-LSTM, SHDB-AF'in yaklaşık bir günlük kayıtlarında tek geçişte çalıştırılamadı (cuDNN hatası). Uzun kayıtlarda LSTM artık parça parça, durumu taşıyarak hesaplanıyor; sonuç tek geçişle aynıdır (CPU'da fark sıfır). Ayrıca kayıt grupları büyütüldü (yalnızca hız). İkisi de tahminleri değiştirmez; hiçbir sonuç görülmeden yapıldı.

### 10.2 Birincil uç noktalar

- **P1 (iç test, resmî skor; tavan 2,5911):** çift yönlü Mamba 1,938; CNN-GRU 1,902; RR-LSTM 1,878; birincil Mamba 1,846; birincil spiking ağ 1,688. Güven aralıkları çok geniştir (17 hasta; örneğin RR-LSTM 1,208 - 2,471). İlk dört model bu veriyle birbirinden ayırt edilemez.
- **P2 (dış veri, atak F1):** RR-LSTM 0,437 (0,355 - 0,502); birincil Mamba 0,387 (0,305 - 0,464); CNN-GRU 0,335; birincil spiking ağ 0,297.
- **Mutlak düzey düşüktür.** Hiçbir model dış veride 0,45'i geçmedi. Nedeni 10.4'tedir.

### 10.3 Önceden tanımlı testler

- **H1, bağlam (Mamba tam bağlam - 30 sn bağlam):** P2'de +0,249 (0,184 ; 0,306), Holm p < 0,001. P1'de +0,247 (0,022 ; 0,607), p = 0,017, Holm p = 0,051. Uzun bağlamın yararı dış veride açıkça görülüyor; iç testte yön aynı ama düzeltmeden sonra sınırda.
- **H1, en iyi temel modele karşı (Mamba - RR-LSTM):** P1'de -0,032 (-0,348 ; +0,282); P2'de -0,050 (-0,141 ; +0,046). Mamba RR-LSTM'den iyi değildir; ikisi ayırt edilemiyor. Hipotezin bu kısmı desteklenmedi.
- **H2 (Mamba - her temel model, P2):** on temel modelin dokuzunda Mamba daha iyidir (Holm p <= 0,032; farklar +0,052 ile +0,315 arası). Tek istisna RR-LSTM'dir. Dalga biçimiyle çalışan modeller içinde dış veriye en iyi genellenen Mamba'dır.
- **H3 (spiking ağ - RR-LSTM, P2):** fark -0,140 (-0,190 ; -0,086); tek yönlü alt sınır -0,182; sınır -0,05. Eşdeğerlik altı olmama gösterilemedi; güven aralığı sıfırı da dışarıda bıraktığı için spiking ağ RR-LSTM'den daha kötüdür. Sonuç bütün duyarlılık koşullarında aynıdır (klinik tanımda fark -0,091, alt sınır -0,129).

### 10.4 Dış veride atak F1 neden düşük

- **Modeller AF süresini buluyor, atak sınırlarını bulamıyor.** Süre düzeyi F1 yüksektir: SHDB-AF'te 0,88-0,91; LTAFDB'de 0,95-0,98; AFDB'de RR girdili modellerde 0,97-0,98. Ana modellerde AF yükü hatası 1-5 yüzde puanıdır.
- **Tahminler parçalıdır.** SHDB-AF'te 739 referans atağa karşı RR-LSTM 2.638, birincil Mamba 3.530, 30 sn bağlamlı Mamba 18.295 atak bildirdi. Uzun bir atak birkaç parçaya bölündüğünde hiçbir parça IoU >= 0,5 koşulunu sağlamaz; beş dakikadan uzun ataklarda bile ana modellerin duyarlılığı SHDB-AF'te 0,50-0,74, LTAFDB'de 0,33-0,40'tır.
- **Dondurulmuş son işlem uzun kayıtlar için zayıf kalıyor (keşifsel).** 3 sn'lik kural kısa CPSC2021 kayıtlarında belirlenmişti. 10 sn'lik sabitlerle P2: RR-LSTM 0,449; Mamba 0,450; spiking ağ 0,357. Klinik tanımla (30 sn) P2: RR-LSTM 0,593; Mamba 0,548; spiking ağ 0,502. Bunlar sonuç görüldükten sonraki okumalardır; birincil sonuç değişmez. Dikkat çeken nokta, sabit büyüdükçe Mamba ile RR-LSTM arasındaki farkın kapanmasıdır.

### 10.5 Veri tabanına göre sıralama değişiyor

| Veri tabanı | RR-LSTM | Birincil Mamba | CNN-GRU | Birincil spiking ağ |
|---|---|---|---|---|
| SHDB-AF | 0,216 | 0,252 | 0,194 | 0,160 |
| LTAFDB | 0,375 | 0,502 | 0,428 | 0,215 |
| AFDB | 0,721 | 0,409 | 0,383 | 0,516 |

- **AFDB'de RR girdili modeller açık farkla öndedir.** Dalga biçimi modelleri orada yanlış AF üretiyor (süre özgüllüğü çoğunda 0,91-0,94; RR modellerinde 0,99). Olası neden kayıt donanımı ve derivasyon farkıdır; bu doğrulanmadı.
- **LTAFDB ve SHDB-AF'te Mamba öndedir.** RR-LSTM LTAFDB'de atakların çoğunu kaçırıyor (duyarlılık 0,29).
- P2 üç veri tabanının ortalaması olduğu için bu ayrışmayı gizler; makalede veri tabanı bazında tablo verilmelidir.

### 10.6 Yanlış alarm ve iç test ayrıntıları

- **NSRDB (18 kayıt, 384,7 değerlendirilebilir saat):** saat başına yanlış AF dakikası CNN-GRU 0,09; Transformer 0,14; Mamba 0,28 (0,08 - 0,61); spiking ağ 1,10; RR-LSTM 1,50 (0,02 - 4,33). RR girdili modeller sinüs ritminde daha çok yanlış AF süresi üretiyor; aralıklar geniştir (birkaç kayıt belirleyici).
- **İç testte kısa ataklar (< 30 sn):** Mamba 0,78; CNN-GRU 0,73; RR-LSTM 0,47; spiking ağ 0,25.
- **İç testte AF dışı kayıtlar:** RR-LSTM özgüllüğü 0,89, spiking ağ 0,88; Mamba 0,64, CNN-GRU 0,72. Dalga biçimi modelleri kısa atakları buluyor ama AF olmayan kayıtlarda yanlış atak üretiyor; RR modelleri tersini yapıyor. Bu, Faz 3'ten beri değişmeyen örüntüdür.

### 10.7 Bağlam ablasyonu: yarar 30 dakikada doyuyor

- P2: 30 sn 0,139; 5 dk 0,296; 30 dk 0,387; tam kayıt 0,387. 5 dk - tam fark -0,091 (-0,128 ; -0,052); 30 dk - tam fark 0,000 (-0,018 ; +0,024).
- Durumu saatler boyunca taşımak, 30 dakikalık pencerelere göre ek kazanç getirmedi. Savunulabilir iddia "dakikalar düzeyinde bağlam, saniyeler düzeyine göre belirgin biçimde iyidir" olur; "saatler düzeyinde bağlam gerekir" iddiasını bu veri desteklemez.
- NSRDB'de de aynı yön: 30 sn bağlamlı model saatte 4,2 atak bildirirken tam bağlamlı model 0,56 bildirdi.

### 10.8 Spiking ağ ve enerji

- Test verisinde birincil spiking ağın ateşleme oranı 0,159, tahmini enerjisi 8,9 nJ / vuruştur (RR-LSTM çözümsel 4.826 nJ).
- **Aynı enerji aralığındaki küçük RR-LSTM'lerle fark yok.** P2: 8 birim 0,277 (4,9 nJ); 16 birim 0,288 (19,2 nJ); 32 birim 0,278 (76,1 nJ); spiking ağ 0,297. Farklar -0,020, -0,008 ve -0,018; hiçbiri ayırt edilemiyor. P1'de de 16 ve 32 birimli modeller spiking ağdan ayırt edilemiyor.
- Bu karşılaştırma spiking ağın lehinedir: spiking ağ üç tohumun ortalamasıdır, küçük LSTM'ler tek tohumludur. Spiking ağın tek tohumlu P2 değerleri 0,204-0,253'tür, yani küçük LSTM'lerin altındadır.
- **Sonuç:** Faz 4B'de görülen büyük enerji oranı model boyutundan gelmektedir. Bu çalışmanın verisi, spiking nöronların aynı tahmini enerjide sürekli nöronlardan daha iyi olduğunu göstermez.
- Ablasyonlar (P2, birincile göre): tek yön -0,073; ceza 0,5 için -0,072; damıtma -0,036 (daha kötü); 4 adım -0,029; cezasız +0,020 (ayırt edilemiyor); delta kodlu EKG başarısız (0,028).

### 10.9 Tasarımdan gelen bir yanlılık: tek tohuma karşı üç tohum

- Ana modeller üç tohumun olasılık ortalamasıdır; ablasyonlar tek tohumludur (plan 14.1 ve 14.5). Ortalama almak tek başına kazanç getiriyor: birincil Mamba'nın tek tohumlu P2 değerleri 0,338-0,362, ortalaması 0,387; spiking ağda 0,204-0,253'e karşı 0,297.
- Bu yüzden "birincil model - ablasyon" farkları birincil modelin lehine yanlıdır. Örnek: 6 bloklu Mamba (tek tohum) 0,403 ile üç tohumlu birincil modelin üzerindedir.
- H1'in bağlam testi de bu yapıdadır (üç tohum - tek tohum). Fark (0,249) ortalamanın kazancından (yaklaşık 0,03-0,05) çok büyük olduğu için P2 sonucu etkilenmez; tek tohumlu Mamba değerleri de 30 sn bağlamlı modelin en az 0,20 üzerindedir. P1'deki sınırda sonuç ise bu yanlılıktan etkilenebilir (tek tohumlu fark +0,10 ile +0,20 arası; aralığı hesaplanmadı).
- H1'in RR-LSTM karşılaştırması, H2 ve H3 üç tohuma karşı üç tohumdur; bu yanlılık onlarda yoktur.

### 10.10 Bu fazda yapılmayanlar

- İkinci kanal ve iki kanalın ortalaması (plan bölüm 6), kalite duyarlılık analizi (plan 11.5), saniyelik EKG başına MAC sayımı, gecikme ölçümü ve doğruluk-enerji grafiği yapılmadı (plan 14.5, madde 9).
- Literatürle karşılaştırma yapılmadı. CPSC2021'in gizli test seti yayımlanmadığı için yarışma sıralamasıyla doğrudan karşılaştırma mümkün değildir; protokolü karşılaştırılabilir çalışmalarla karşılaştırma Faz 6'da yazılacaktır.

### 10.11 Sınırlılıklar

- İç testte 17 hasta vardır; P1 farklarının çoğu ayırt edilemez.
- Atak F1 (IoU >= 0,5) uzun kayıtlarda parçalanmaya çok duyarlıdır; dondurulmuş son işlem kısa kayıtlarda belirlenmiştir.
- SHDB-AF ve AFDB'de vuruş etiketleri otomatik dedektör çıktısıdır; RR girdili modellerin sonuçları buna bağlıdır.
- Dış veride AFL yok sayılmıştır; yalnızca birinci kanal değerlendirilmiştir.
- Enerji işlem sayısına dayalı tahmindir; sabitlerin sayıları ikincil kaynaklardan alınmıştır.
- Ablasyon karşılaştırmaları tek tohumludur ve 10.9'daki yanlılığı taşır.

### 10.12 Hipotezlerin özeti ve karar bekleyenler

| Hipotez | Sonuç |
|---|---|
| H1: uzun bağlam kısa bağlamdan iyidir | Dış veride desteklendi (yarar 30 dakikada doyuyor); iç testte sınırda |
| H1: Mamba en iyi temel modelden iyidir | Desteklenmedi (RR-LSTM ile ayırt edilemiyor) |
| H2: Mamba temel modellerden dış veride iyidir | On modelin dokuzunda desteklendi; RR-LSTM istisna |
| H3: spiking ağ küçük doğruluk kaybıyla büyük enerji tasarrufu sağlar | Desteklenmedi; aynı enerjide küçük LSTM'lerden farkı yok |

1. Faz 6'ya (makale ve tekrarlanabilirlik paketi) geçiş onayı.
2. Yapılmayan analizlerden hangilerinin Faz 6'dan önce çalıştırılacağı. Öneri: MAC sayımı ve gecikme ölçümü (dakikalar) ile ikinci kanal analizi (3-5 saat GPU).
3. Makalenin çerçevesi. Verinin desteklediği çerçeve: "CPSC2021'de eğitilen modellerin üç dış veri tabanında atak düzeyi genellenebilirliği düşüktür; basit bir RR modeli en güçlü rakip olarak kalır; uzun bağlamlı durum-uzay modeli dalga biçimi modelleri içinde en iyi genellenir ve bağlamın yararı 30 dakikada doyar; spiking ağın enerji avantajı model boyutuyla açıklanır."
