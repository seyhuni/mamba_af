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
