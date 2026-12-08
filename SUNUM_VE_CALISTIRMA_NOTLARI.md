# Sunum ve Çalıştırma Notları (ekip içi — teslim edilmez)

Bu dosya, `BIL458_notebook_teslim.ipynb` içinden çıkarılan ekibe yönelik talimat ve tavsiyeleri toplar. Notebook'taki kod ve kayıtlı çıktılar bu düzenlemeden etkilenmemiştir.

## 1. Teslimden önce doldurulacaklar

- [ ] Notebook başlığındaki **Ekip** satırı: `[Ad Soyad (No)]` yer tutucuları.
- [ ] Bölüm 1 veri seti tablosundaki **Lisans** satırı (`[...]`): African Wildlife veri setinin yayım sayfasından doğrulanıp yazılmalı.
- [ ] Rapordaki aynı yer tutucular (`rapor/BIL458_rapor.md`: ders adı, ekip, teslim tarihi, lisans, Tablo 2'deki sayılar → 1504 görüntü; 1052 / 226 / 226 ayrım).
- [ ] Rapordaki **Ek C (Notebook yapısı)** eski bölüm numaralarını gösteriyor; notebook artık şablon sırasında (0–10 + Ek).

## 2. Sunum sırasında çalıştırma

**Önerilen yol: `demo_sunum.ipynb`.** Ana notebook'tan bağımsızdır, teslim dosyasına dokunmaz.

1. Dosyayı Colab'a yükleyin (Dosya → Notebook yükle); Çalışma zamanı → GPU (L4 tercih edilir).
2. Çalışma zamanı → **Tümünü çalıştır**; Drive'ı eğitimi yapan hesapla bağlayın. Hazırlık ~2–3 dk.
3. Drive'dan yalnızca okur (`cv_bench/split_manifest.json`, `cv_bench/runs/.../best.pt`, `_metrics/*.json`); hiçbir şey yazmaz.
4. Bölüm 4: temiz / sis / hareket bulanıklığı; Bölüm 5: tüm koşullar ızgarası; Bölüm 6: her çalıştırmada rastgele bir test görüntüsü.
5. Başka bir görüntü için: `demo(TEST_NAMES[10], "rain")` — koşullar: `clean, fog, low_light, motion_blur, gaussian_noise, rain`.

Video kaydı için: Win + Alt + R (Xbox Game Bar) veya OBS.

**Alternatif (ana notebook ile):**

- **Sunumda notebook'u baştan çalıştırmayın** (*Restart & Run All*). Kayıtlı çıktılar zaten notebook'ta. Baştan çalıştırma, Colab farklı bir GPU verirse (ör. T4) FPS hücresinin FPS'i yeniden ölçmesine yol açar.
- Canlı gösterim için **yalnızca Bölüm 10 (Demo)** hücresini çalıştırın. Demo yalnızca çıkarım yapar, hiçbir dosyaya yazmaz; mevcut sonuçlar değişmez. Başlıkta görünen gecikme (ms) tek bir ölçüm olduğundan her çalıştırmada biraz farklıdır.
- Demo, önceki hücrelerin değişkenlerine ihtiyaç duyar (`results`, `model_keys`, `sample`, `TEST_DIRS`). Yeni bir Colab oturumunda önce önceki hücreleri çalıştırın; tamamlanan eğitimler Drive'dan okunur ve atlanır.
- `demo(...)` çağrısına başka bir görüntü yolu verilebilir, ör. `demo(TEST_DIRS["motion_blur"] / "images" / sample.name)`.
- Şablonun gerektirdiği *"Teslimden önce: Kernel → Restart & Run All"* notu notebook'ta bırakıldı. Baştan çalıştırma gerekiyorsa **L4 GPU** seçin; Ultralytics sürümü `8.4.215` olarak sabitlendi. torch/CUDA sürümlerini Colab kendisi kurar ve bunlar sabitlenmemiştir (kayıtlı ortam: torch 2.14.1+cu130, CUDA 13.0, Python 3.13.16).

## 3. Notebook'u çalıştırma ipuçları

- Colab oturumu koparsa notebook'u yeniden çalıştırın; biten çalıştırmalar Drive'daki JSON'lardan okunur ve atlanır.
- Veri ayrımını yeniden yapmak için `data/clean` klasörünü ve `split_manifest.json`'u silin (bu, test kümesini değiştirir — rapor sonuçlarıyla karşılaştırılamaz hâle gelir).
- FPS'i aynı oturumda, aynı GPU'da, arka planda başka iş yokken ölçün.
- Birim testleri (Bölüm 9) yalnızca Bölüm 0–2 fonksiyonlarına bağlıdır; eğitimden önce hattı doğrulamak isterseniz Bölüm 2'den hemen sonra da çalıştırılabilir.

## 4. Sonuçları okuma sırası (sunum hazırlığı için)

1. *Sızıntı denetimi* tablosu geçti mi? (Geçmediyse hiçbir sonuç geçerli değildir.)
2. *Ana tablo*: temiz mAP ve FPS → hangi model Pareto sınırında?
3. *mPC / rPC*: zorlu koşullarda hangi mimari **göreli olarak** daha az kayıp yaşıyor? (Transformer'ların küresel dikkat mekanizmasının yerel doku bozulmalarına — gürültü, yağmur — daha dayanıklı olduğu hipotezi burada sınanır.)
4. *Ablasyon Δ'ları*: bozulma artırması görülen (`fog`, `low_light`, `gaussian_noise`) ve görülmeyen (`motion_blur` †, `rain` †) bozulmalarda aynı ölçüde mi yardımcı oluyor?
5. Eğitim eğrileri: aşırı öğrenme (val kaybı yükselirken eğitim kaybı düşüyor) veya erken doygunluk var mı? RT-DETR genelde daha yavaş yakınsar — epoch bütçesi bir modeli kayırıyor olabilir.
6. İstatistik tablosunda etki büyüklüğünü (Δ ort. ± std) p-değerinden önce okuyun; n = 3 ile *anlamlı değil* ≠ *fark yok*.

## 5. İleride yapılabilecek iyileştirmeler (soru gelirse)

- Tohum sayısını 3'ten **5'e** çıkarmak (std tahmini ve t-testinin gücü artar).
- Ayrım varyansını ölçmek için farklı `split_seed`'lerle tekrarlamak (iç içe tasarım).
- Sentetik bozulmalar yerine gerçek zorlu koşul kümeleriyle doğrulamak: ExDark (düşük ışık), DAWN / RTTS (sis, yağmur). Notebook'ta `CFG["source_dir"]` ile kendi YOLO formatlı küme verilebilir.
- FPS'i TensorRT / FP16 ile de ölçmek (dağıtımda sıralama değişebilir).
- Başarısızlık galerisi şu an en kötü **4** örneği gösteriyor (en zor 2 koşul × 2); şablon "en kötü 5" diyor. 5'e çıkarmak kodu ve çıktıyı değiştireceği için dokunulmadı.
- **Uyarı:** Test sonuçlarına bakarak senaryo/hiperparametre değiştirilirse test kümesi *görülmüş* sayılır; yeni bir ayrım gerekir.
