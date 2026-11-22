Faz 2'nin teknik bölümü tamamlandı; plan, onayınızla dondurulmayı bekliyor.

### Sonuçlar

- **Ön işleme:** 1.680 kaydın tamamı hatasız işlendi (1,7 dakika, 8,27 GB). Eksik dosya ve uzunluk uyuşmazlığı yok. Kırpılan örnek oranı en çok %0,05 (CPSC2021 `data_12_7`, 2. kanal; Faz 0'da görülen ölçek anormalliği).
- **Resmî skor:** Taşınan kod, yarışmanın özgün koduyla 400 kayıtta 1.901 tahmin üzerinde birebir aynı sonucu verdi (en büyük fark 0). Karşılaştırmaya 229 paroksismal kaydın tamamı girdi.
- **Bölme:** Kayıtlı bölme iş istasyonunda aynen yeniden üretildi.

### Dikkat çeken bulgular

1. **Açık veride kusursuz tahmin 2,6168 puan alıyor** (AF dışı kayıtlar 1, kalıcı AF 3, paroksismal ortalama 6,91). Yarışma birincisinin gizli test ortalaması 3,2275 olduğuna göre gizli testte kayıt başına daha çok atak var. Bu, iç test skorumuzun yarışma sıralamasıyla karşılaştırılamayacağını sayısal olarak da gösteriyor. Planın ikincil uç noktalarına "kusursuz tahmin skoruna oran" eklendi.
2. **NSRDB ve LTAFDB kayıtlarında sinyalsiz bölümler var.** NSRDB'de kalite işaretli pencere oranı kayıt başına medyan %12,2 (en çok %20,4) ve iki kanalda neredeyse aynı. İncelenen örnekte (16265) kaydın son yaklaşık 3,2 saati iki kanalda da düz çizgi ve içinde hiç vuruş etiketi yok. LTAFDB'de 1. kanalda 14 kayıtta bu oran %5'i geçiyor (en çok %33, kayıt 117). Setlerin tamamı için sinyal kaybı saatleri yukarıdaki tabloda (bölüm 3) verilmiştir. Bu bölümler değerlendirmede kalırsa saat başına yanlış alarm olduğundan düşük çıkar. **Bu yüzden plana bir kural eklendi:** iki kanalda birden düz pencereler CPSC2021 dışındaki setlerde yok sayılır. Kural hiçbir model eğitilmeden, yalnızca sinyale bakılarak konuldu.
3. **Atak tanımının uyumlanması LTAFDB'yi belirgin biçimde değiştiriyor:** 7.358 ham AFIB aralığı 3.286 atağa iniyor (medyan 27 sn). SHDB-AF'te 794 aralık 739 atağa, AFDB'de 299 aralık 295 atağa iniyor.
4. **CPSC2021'de 58 numaralı hastanın 1. kanalı çok düşük genlikli** (ör. `data_58_7`: standart sapma 10 µV, pencerelerin %80,5'i "düz" işaretli) ama kayıtta vuruş etiketleri var; yani sinyal var, yalnızca küçük. Bu hasta kalıcı AF sınıfında ve çapraz doğrulama katlarında. Birincil değerlendirme 1. kanalla yapıldığı için bu kayıtlar zor örnekler olacak; dışlanmıyorlar.
5. **Kat 2 diğerlerinden farklı:** 257 paroksismal atağın 183'ü tek hastanın (25) kısa AFL atakları. Kat dışı skorlar katlar arasında bu yüzden oynayabilir; kat bazında sonuçlar ayrıca raporlanacak.

### Plan taslağına sonradan eklenenler (dondurmadan önce)

- Sinyal kaybı kuralı (bölüm 3, 4 ve 11).
- İkincil uç nokta: resmî skorun kusursuz tahmin skoruna oranı (bölüm 8).
- AFL içeren iki hastanın ayrı tabaka olması (bölüm 5); ilk bölme denemesinde ikisi de iç teste düşmüştü.

### Sonraki adım

Plan dondurulduktan sonra Faz 3: temel modellerin GPU'da eğitimi.
