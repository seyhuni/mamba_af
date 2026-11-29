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
