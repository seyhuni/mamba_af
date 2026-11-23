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
