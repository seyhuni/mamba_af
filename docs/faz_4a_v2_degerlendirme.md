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
