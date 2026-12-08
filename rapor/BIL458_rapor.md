# Zorlu Görüntüleme Koşullarında YOLOv8 ve RT-DETR'nin Hız–Doğruluk Ödünleşimi

**İstanbul Medeniyet Üniversitesi — Mühendislik ve Doğa Bilimleri Fakültesi, Bilgisayar Mühendisliği Bölümü**  
**BİL458 Bilgisayarlı Görme — Dönem Projesi Raporu** · 2026–2027 Akademik Yılı Güz Dönemi

| Ekip üyesi | Öğrenci no | Katkı (görev dağılımı) |
|---|---|---|
| [Ad SOYAD] | […] | [ör. veri hazırlama, model eğitimi, rapor %50] |
| [Ad SOYAD] | […] | [ör. değerlendirme, ablasyon, sunum %50] |

**Dersi veren:** Doç. Dr. Murat GEZER  
**Teslim tarihi:** [GG.AA.2026]  
**Notebook / kod:** `BIL458_notebook_teslim.ipynb` (sunum demosu: `demo_sunum.ipynb`)

# Özet

Bu çalışmada, yaban hayatı izleme ve otonom sürüş gibi gerçek zamanlı uygulamalarda sıkça karşılaşılan düşük ışık, sis, yağmur ve hareket bulanıklığı gibi zorlu görüntüleme koşullarında nesne dedektörlerinin hız–doğruluk ödünleşimi problemi ele alınmıştır. Bu koşullar tespit doğruluğunu belirgin biçimde düşürmekte, gerçek zamanlı sistemlerde ise doğruluk kadar gecikme de belirleyici olmaktadır. Evrişimsel tek aşamalı YOLOv8m temel çizgi, uçtan uca transformer tabanlı RT-DETR-L ise önerilen yaklaşım olarak kullanılarak, dört hayvan sınıfı içeren 1504 görüntülük African Wildlife veri seti üzerinde iki model aynı eğitim ve değerlendirme hattında karşılaştırılmıştır. Veri sızıntısını önlemek için birebir ve yakın kopyalar MD5 ve dHash ile tespit edilip ayrım grup düzeyinde yapılmış; temiz test kümesinden beş sentetik bozulma türetilmiş, modeller üç senaryoda üçer tohumla 30 epoch eğitilmiş ve sonuçlar eşleştirilmiş t-testleri ve Holm düzeltmesiyle değerlendirilmiştir. Deneyler, önerilen yaklaşımın temel çizgiye göre temiz test kümesindeki mAP@[.5:.95] değerini 0,774 ± 0,007'den 0,819 ± 0,007'ye, bozulmalar altındaki mPC değerini ise 0,679 ± 0,001'den 0,726 ± 0,007'ye yükselttiğini göstermektedir. Buna karşılık temel çizgi, NVIDIA L4 üzerinde 74,3 ± 0,4 FPS ile yaklaşık iki kat daha hızlıdır ve iki mimarinin göreli dayanıklılığı benzerdir. Hareket bulanıklığı her iki model için en zor koşul olmuş, bozulma artırmasının sağladığı yaklaşık iki puanlık kazanç ise istatistiksel olarak anlamlı bulunmamıştır. Sonuç olarak doğruluğun öncelikli olduğu uygulamalarda RT-DETR-L, sıkı gecikme bütçeli uygulamalarda ise YOLOv8m daha uygun bir seçimdir.

**Anahtar kelimeler:** nesne tespiti, YOLO, RT-DETR, dayanıklılık, veri sızıntısı

---

# 1. Giriş

Nesne tespiti, bir görüntüdeki nesnelerin sınıfını ve konumunu birlikte belirleme görevidir ve pek çok otonom sistemin algı katmanını oluşturur. Bu çalışmanın motive edici uygulaması **yaban hayatı izlemedir**. Koruma alanlarındaki kamera tuzakları çok sayıda görüntü üretir; bu görüntülerin elle etiketlenmesi ekolojik araştırmaların temel darboğazıdır ve derin öğrenme tabanlı otomatik tanımanın bu yükü büyük ölçüde azaltabildiği gösterilmiştir [1]. Kaçak avcılıkla mücadelede kullanılan insansız hava araçlarında ise tespitin **cihaz üzerinde ve gerçek zamanlı** yapılması gerekir; bu sistemlerde gecikme bütçesi doğruluk kadar belirleyicidir.

Bu uygulamalar kontrollü veri setlerinden çok farklı koşullarda çalışır. Kamera tuzakları sıklıkla gece ya da düşük ışıkta görüntü alır; sis, yağmur ve hareket bulanıklığı olağandır. Kamera tuzağı görüntüleriyle eğitilen modellerin yeni konum ve koşullara genellemede ciddi biçimde başarısız olduğu gösterilmiştir [2]. Otonom sürüş için yapılan dayanıklılık değerlendirmelerinde de yaygın dedektörlerin performansının sentetik bozulmalar altında temiz koşuldaki değerinin yaklaşık yarısına kadar düşebildiği raporlanmıştır [3].

**Literatürde nasıl çözüldüğü.** Gerçek zamanlı tespitte uzun süre baskın paradigma, YOLO ailesinin temsil ettiği tek aşamalı evrişimsel dedektörler olmuştur [4]. Bu modeller yoğun bir aday kutu ızgarası tahmin eder ve yinelenen tespitleri Maksimum Olmayanı Bastırma (NMS) ile eler; YOLOv8, çapasız başlık ve görev hizalı etiket atamasıyla güncel bir referans noktasıdır [5]. DETR [6] ise tespiti bir **küme tahmini** problemi olarak ele alır ve Macar eşlemesiyle NMS'siz, uçtan uca eğitilir; ancak yavaş yakınsaması gerçek zamanlı kullanımını sınırlamıştır. RT-DETR [7], verimli bir hibrit kodlayıcıyla bu sınırlamayı aşmayı hedeflemiş ve gerçek zamanlı ölçekte YOLO modellerini geçtiğini raporlamıştır. Bozulmalara karşı dayanıklılığın ölçümü için sınıflandırmada ImageNet-C [8], tespitte Michaelis ve arkadaşlarının protokolü [3] önerilmiştir; düşük ışık için ExDark gibi gerçek veri setleri de mevcuttur [9]. Bu karşılaştırmalarda iki metodolojik sorun sıkça göz ardı edilir: sonuçlar genellikle tek bir eğitim çalıştırmasından raporlanır ve **veri sızıntısı**, yani değerlendirmede kullanılmaması gereken bilginin eğitime karışması [10], raporlanan başarımı sistematik olarak şişirir. Sızıntının makine öğrenmesine dayalı bilimde yaygın bir tekrarlanabilirlik sorunu olduğu [11] ve yaygın kıyaslama veri setlerinde bile test görüntülerinin eğitim kümesinde yakın kopyalarının bulunabildiği [12] gösterilmiştir. Modellerin çoğunun COCO [13] üzerinde ön-eğitilmesi, ön-eğitim verisiyle test verisinin örtüşmesi riskini de beraberinde getirir.

**Mevcut yöntemlerin güçlü ve zayıf yönleri.** Tek aşamalı evrişimsel dedektörler hızlı ve gömülü donanıma kolay taşınır; ancak elle ayarlanan bir NMS adımına ihtiyaç duyar ve yerel alıcı alanları nedeniyle dokuya bağımlıdır. DETR ailesi NMS'siz ve uçtan uca eğitilir, küresel bağlamı kullanır; ancak hesap maliyeti daha yüksektir [6], [7]. Sentetik bozulma kıyaslamaları [3], [8] sistematik ölçüm sağlar, fakat gerçek koşullara genellenebilirlikleri sınırlıdır.

**Yöntemin seçilme gerekçesi.** İki mimari, tümevarımsal yanlılık bakımından iki uç temsil eder: YOLO'nun evrişimleri yerel dokuya, RT-DETR'nin öz-dikkati küresel bağlama dayanır. Orijinal DETR'nin yüzlerce epoch'luk yakınsaması ders kapsamında uygulanabilir olmadığı için RT-DETR seçilmiştir. Modellerin kapasitesi yakındır (≈ 26M ve 33M parametre).

**Araştırma sorusu ve hipotezler.** *Aynı veri, aynı ayrım ve aynı protokol altında, YOLOv8m ve RT-DETR-L'nin zorlu koşullardaki hız–doğruluk ödünleşimi nasıldır?*

- **H1:** YOLOv8m daha yüksek FPS, RT-DETR-L daha yüksek mAP sağlar; iki model de Pareto sınırında yer alır.
- **H2:** Küresel bağlam kullanan RT-DETR-L, bozulmalar altında temiz performansının daha büyük bir kısmını korur (daha yüksek rPC).
- **H3:** Sentetik bozulma artırmasıyla eğitim, mPC'yi artırır; ancak eğitimde görülmeyen bozulmalara sınırlı genellenir.

**Katkılar:**

- İki modelin aynı sızıntısız ayrım ve protokolle, üç tohum ve Holm düzeltmeli istatistikle karşılaştırılması.
- MD5, dHash ve grup düzeyinde bölmeye dayalı, otomatik denetimli ve birim testli bir veri hattı.
- Beş bozulma modeliyle mutlak (mPC) ve göreli (rPC) dayanıklılık ölçümü; iki ablasyon.
- İki mimarinin bozulmalar altındaki farklı başarısızlık biçimlerinin hata türü düzeyinde ortaya konması.

# 2. Yöntem

## 2.1 Problem tanımı

Girdi görüntü $I\in\mathbb{R}^{H\times W\times 3}$ olsun. Nesne tespitinde amaç, $\theta$ parametreli bir $f_\theta$ ağıyla görüntüdeki nesnelerin kümesini $\hat Y=f_\theta(I)=\{(\hat c_i,\hat b_i,\hat p_i)\}_{i=1}^{\hat G}$ biçiminde kestirmektir; burada $\hat c_i\in\{1,\dots,C\}$ sınıf, $\hat b_i\in\mathbb{R}^4$ kutu, $\hat p_i\in[0,1]$ güven skoru ve $\hat G$ tahmin sayısıdır. Bu çalışmada aynı problem iki farklı $f_\theta$ (YOLOv8m ve RT-DETR-L) için hem temiz görüntülerde hem de bozulma operatörleri $T_{k,\ell}$ (Denklem 2) uygulanmış görüntülerde çözülür; amaç doğruluk (mAP) ile gecikme ($t$) arasındaki ödünleşimi ölçmektir.

Notasyon olarak $\mathcal{D}=\{(x_n,Y_n)\}$, $Y_n=\{(c_j,b_j)\}_{j=1}^{G_n}$ görüntü başına $G_n$ nesnenin sınıfı ve kutusu, $C=4$ sınıf sayısıdır. Ayrık bölmeler için sızıntısızlık koşulu, $g(\cdot)$ kopya grubu ve $h(\cdot)$ dHash olmak üzere:

$$
g(\mathcal{D}_a)\cap g(\mathcal{D}_b)=\varnothing,\qquad \min_{x\in\mathcal{D}_a,\,x'\in\mathcal{D}_b} d_H\big(h(x),h(x')\big)>\tau=5,\quad a\neq b \tag{1}
$$

Her bozulma, temiz görüntü $I$, şiddet $\ell\in\{1,\dots,5\}$ ve görüntüye özgü rastgelelik $\omega=\mathrm{MD5}(\text{tohum}\,\|\,\text{dosya}\,\|\,k)$ ile tanımlı bir $T_{k,\ell}(I;\omega)$ operatörüdür. Operatörler geometriyi değiştirmediğinden etiketler korunur. Sis, Koschmieder atmosferik saçılma modeliyle; düşük ışık, gama sıkıştırması ve Poisson–Gauss sensör gürültüsüyle; hareket bulanıklığı, doğrusal nokta yayılım fonksiyonuyla evrişim olarak modellenir:

$$
T_{fog}(I)=I\odot t+A(1-t),\qquad T_{ll}(I)=255\,\mathrm{clip}\big(u+\epsilon_1\sqrt{u}+\epsilon_2\big),\; u=g_\ell(I/255)^{\gamma_\ell},\qquad T_{mb}(I)=I*k_{L_\ell,\phi} \tag{2}
$$

Burada $A=225$ atmosferik ışık, $t$ düşük frekanslı gürültüyle modüle edilen iletim haritası, $\epsilon_{1,2}$ Gauss gürültüleri, $L_\ell\in\{5,\dots,23\}$ bulanıklık uzunluğu ve $\phi\sim\mathcal{U}(0^\circ,180^\circ)$ yöndür. Gauss gürültüsü $I+\mathcal{N}(0,\sigma_\ell^2)$, yağmur ise $0{,}85\,I+180\,(G*R_\ell)$ biçiminde eğik çizgi maskesiyle toplamsal olarak uygulanır.

## 2.2 Kayıp fonksiyonu

İki model de kutu regresyonunu IoU tabanlı ölçülerle yapar (Denklem 3); etiket atama ve sınıflandırma kayıpları ise farklıdır (Denklem 4–6).

$$
\mathrm{IoU}=\frac{\lvert B\cap B^{gt}\rvert}{\lvert B\cup B^{gt}\rvert},\qquad
\mathrm{GIoU}=\mathrm{IoU}-\frac{\lvert C\setminus(B\cup B^{gt})\rvert}{\lvert C\rvert},\qquad
\mathrm{CIoU}=\mathrm{IoU}-\frac{\rho^2(\mathbf b,\mathbf b^{gt})}{c^2}-\alpha v \tag{3}
$$

GIoU [14], örtüşmeyen kutularda da gradyan üretmek için kapsayan kutu $C$'yi; CIoU [15] ise merkez uzaklığı $\rho$ ve en-boy uyumu $v=\tfrac{4}{\pi^2}(\arctan\tfrac{w^{gt}}{h^{gt}}-\arctan\tfrac{w}{h})^2$, $\alpha=v/((1-\mathrm{IoU})+v)$ terimlerini ekler.

### YOLOv8 kaybı

YOLOv8, adımları $s\in\{8,16,32\}$ olan üç öznitelik haritasında $N_a=21HW/1024$ noktada (640 px için 8400) tahmin üretir. Pozitif örnekler görev hizalı atamayla (TAL) seçilir: $t_{ij}=\hat p_{i,c_j}^{0,5}\cdot\mathrm{IoU}_{ij}^{6}$ ölçütüne göre her nesneye en iyi 10 nokta atanır. Kutu kenar uzaklıkları dağılım odak kaybı (DFL) [16] ile öğrenilir. $S$ hedef skorların toplamı, $w_i$ pozitif noktanın ağırlığı, $\mathcal P$ pozitif küme ve $B$ yığın boyutu olmak üzere:

$$
\mathcal L_{\mathrm{YOLO}}=B\Big[\,7{,}5\cdot\tfrac{1}{S}\textstyle\sum_{i\in\mathcal P}w_i(1-\mathrm{CIoU}_i)\;+\;0{,}5\cdot\tfrac{1}{S}\sum_{i,c}\mathrm{BCE}(z_{ic},\hat t_{ic})\;+\;1{,}5\cdot\mathcal L_{\mathrm{DFL}}\Big] \tag{4}
$$

### RT-DETR eşlemesi ve kaybı

RT-DETR, $Q=300$ sorgunun ürettiği tahmin kümesi ile gerçek küme arasındaki birebir eşlemeyi Macar algoritmasıyla bulur [6]:

$$
\hat\sigma=\operatorname*{arg\,min}_{\sigma}\sum_{j}\Big[\mathcal C_{cls}(j,\sigma(j))+5\lVert b_j-\hat b_{\sigma(j)}\rVert_1+2\big(-\mathrm{GIoU}(b_j,\hat b_{\sigma(j)})\big)\Big] \tag{5}
$$

Sınıflandırma için, eşleşen sorgunun hedefi kutunun IoU'su $q$ olan Varifocal kayıp (VFL) [17] kullanılır; kayıp her kod çözücü katmanına ve gürültü giderme (denoising) sorgularına ayrıca uygulanır [7]:

$$
\mathrm{VFL}(p,q)=\begin{cases}-q\,[\,q\log p+(1-q)\log(1-p)\,], & q>0\\ -0{,}75\,p^{2}\log(1-p), & q=0\end{cases},\qquad
\mathcal L_{\mathrm{RT\text{-}DETR}}=\sum_{d=0}^{D}\big[\mathcal L_{\mathrm{VFL}}+5\,\mathcal L_{L1}+2\,\mathcal L_{\mathrm{GIoU}}\big]^{(d)} \tag{6}
$$

Birebir eşleme her nesne için tek tahmini ödüllendirdiğinden NMS gerekmez. Denklem (4) ve (6) farklı ölçeklerde olduğundan modeller mAP üzerinden karşılaştırılır.

## 2.3 Mimari ve algoritma

**YOLOv8m.** C2f bloklarından oluşan evrişimsel bir omurga ve SPPF modülü, üç ölçekli öznitelikleri birleştiren PAN-FPN boyun ve sınıflandırma ile kutu regresyonunu ayıran çapasız (anchor-free) ayrık bir başlıktan oluşur [5]. Yoğun tahminler çıkarımda güven eşiği ve NMS ile süzülür.

**RT-DETR-L.** HGNetv2 omurgası, öz-dikkati yalnızca en kaba ölçekte uygulayıp ölçekler arası birleştirmeyi evrişimle yapan hibrit bir kodlayıcı, IoU farkındalıklı sorgu seçimi ve $Q=300$ sorgulu, $D=6$ katmanlı bir kod çözücüden oluşur [7]. Çıktı doğrudan $Q$ elemanlı tahmin kümesidir; NMS kullanılmaz.

### Optimizasyon

Tohum $r$ için parametreler, tohuma bağlı veri artırma $\mathcal A_r$ altında ampirik riskin minimizasyonuyla bulunur. Kullanılan uygulama, toplam iterasyon $I=\lceil\lvert\mathcal D_{tr}\rvert/64\rceil E\le10^4$ olduğunda AdamW [18] seçer ($\eta_0=0{,}002\cdot5/(4+C)=1{,}25\times10^{-3}$):

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad
\theta_{t+1}=\theta_t-\eta_t\Big(\tfrac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\theta_t\Big) \tag{7}
$$

Öğrenme oranı doğrusal ısınmadan sonra $\eta(e)=\eta_0[(1-e/E)(1-0{,}01)+0{,}01]$ ile azalır; en iyi epoch yalnızca doğrulama kümesinde seçilir (Algoritma 1).

> **Algoritma 1: Model, senaryo ve tohum başına deney protokolü**  
> **Girdi:** dondurulmuş ayrım $(\mathcal D_{tr},\mathcal D_{val},\mathcal D_{te})$, model $m$, senaryo $s$, tohum $r$, epoch sayısı $E$, test bozulmaları $\mathcal K$  
> 1: `set_seed(r)`; $\theta\leftarrow$ COCO ön-eğitimli ağırlıklar; $F_{best}\leftarrow 0$  
> 2: $s$ bozulma artırmalı ise $\mathcal D_{tr}$'nin %50'sini $T_{k,\ell}$ ile boz ($k\in\{$sis, düşük ışık, gürültü$\}$, $\ell\in\{1,2,3\}$)  
> 3: **for** $e = 1 \dots E$ **do**  
> 4: &nbsp;&nbsp;&nbsp;&nbsp;her mini-yığın $(I,Y)\subset\mathcal D_{tr}$ için: $\theta\leftarrow\mathrm{AdamW}(\theta,\nabla_\theta\mathcal L)$ (Denklem 4 veya 6; 7)  
> 5: &nbsp;&nbsp;&nbsp;&nbsp;$F = 0{,}1\,\mathrm{mAP}_{50} + 0{,}9\,\mathrm{mAP}_{50:95}$ değerini $\mathcal D_{val}$'de hesapla; $F > F_{best}$ ise $\theta_{best}\leftarrow\theta$, $F_{best}\leftarrow F$  
> 6: **for** $k \in \{\text{temiz}\}\cup\mathcal K$ **do** $\mathrm{mAP}^{(k)}\leftarrow$ değerlendir$(\theta_{best},\,T_{k,3}(\mathcal D_{te}))$ — test kümesine ilk ve tek erişim  
> 7: mPC ve rPC'yi hesapla (Denklem 8); FPS $\leftarrow 1000/\mathrm{medyan}(t_1,\dots,t_{200})$ (10 ısınma, yığın 1)  
> 8: **return** $\theta_{best}$, $\{\mathrm{mAP}^{(k)}\}$, mPC, rPC, FPS  
> **Çıktı:** eğitilmiş model $f_{\theta_{best}}$ ve test ölçümleri

Algoritma 1, 2 model × 3 senaryo × 3 tohum = 18 kez çalıştırılır; tamamlanan çalıştırmalar diske yazılır. Şekil 1 veri hazırlığından istatistiğe kadar tüm akışı özetler.

```mermaid
flowchart LR
    A["Ham veri havuzu"] --> B["Kopya tespiti<br/>MD5 + dHash"]
    B --> C["Union-Find<br/>gruplama"]
    C --> D["Grup düzeyinde bölme<br/>%70/15/15"]
    D --> E{"Sızıntı<br/>denetimi"}
    E --> F["Train"] & G["Val"] & H["Test<br/>(dondurulmuş)"]
    H --> I["5 bozulma<br/>şiddet 3"]
    F --> K["Eğitim<br/>model × senaryo × tohum"]
    G --> K
    K --> L["best.pt<br/>(yalnızca val)"]
    L --> M["Test: mAP, mPC, rPC"]
    I --> M
    L --> N["Gecikme / FPS"]
    M --> O["Ort. ± std, t-testi, Holm"]
    N --> O
```

*Şekil 1. Deneysel akış. Test kümesine yalnızca model seçimi tamamlandıktan sonra erişilir.*

## 2.4 Karmaşıklık analizi

| Bileşen | YOLOv8 | RT-DETR |
|---|---|---|
| Omurga ve boyun (çıkarım) | $\Theta(HW)$ | $\Theta(HW)$ |
| Öz-dikkat | — | $O(L_5^2d)$, $L_5=HW/32^2$ (640 px: 400 belirteç) |
| Kod çözücü | — | $D\cdot O(Q^2d+Q\,M_hN_\ell K_p\,d)$ |
| Son işleme | NMS: $O(N'\log N')$, en kötü $O(N'^2)$ | top-$k$: $O(QC)$, sabit |
| Etiket atama (eğitim) | TAL: $O(G\,N_a)$ | Macar: $O(Q\,G^2)$, $D+1$ kez |
| Parametre / GFLOPs (640 px) | 25,9 M / 78,9 | 32,8 M / 110 |

*Tablo 1. Görüntü başına zaman karmaşıklığı. $N'$: güven eşiğini geçen aday, $G$: nesne sayısı, $M_h,N_\ell,K_p$: dikkat başı, ölçek ve örnekleme noktası sayısı.*

İki model de piksel sayısında doğrusal ölçeklenir; YOLO'nun son işleme süresi aday sayısına, yani **içeriğe bağlıdır**, RT-DETR'ninki sabittir. Sızıntı önlemedeki çiftler arası Hamming karşılaştırması $O(N^2)$'dir ($N\approx1500$ için saniyeler), ancak yalnızca bir kez çalışır. Ölçülen medyan gecikme NVIDIA L4 üzerinde (FP32, yığın 1) YOLOv8m için 13,5 ± 0,1 ms, RT-DETR-L için 27,1 ± 0,2 ms'dir. RT-DETR-L'nin FLOP'u ~1,4 kat, gecikmesi 2 kat fazladır; dikkat işlemleri GPU'da evrişimlerden daha az verimli çalışır.

## 2.5 Değerlendirme ölçütleri ve istatistik

$\mathrm{mAP}_{50:95}$, 10 IoU eşiği ve $C$ sınıf üzerinden 101 noktalı enterpolasyonla hesaplanan AP'nin ortalamasıdır. Dayanıklılık [3]:

$$
\mathrm{mPC}=\frac{1}{\lvert\mathcal K\rvert}\sum_{k\in\mathcal K}\mathrm{mAP}^{(k)}_{50:95},\qquad \mathrm{rPC}=\frac{\mathrm{mPC}}{\mathrm{mAP}^{clean}_{50:95}},\qquad
\mathrm{FPS}=\frac{1000}{\mathrm{medyan}(t_1,\dots,t_M)\,[\mathrm{ms}]} \tag{8}
$$

FPS, ön işleme, çıkarım ve son işlemeyi (YOLO için NMS dahil) kapsayan uçtan uca gecikmeden, yığın boyutu 1 ile ölçülür. Her yapılandırma $R=3$ tohumla çalıştırılır ve $\bar m\pm s$ ($s$: örneklem std) olarak raporlanır. Karşılaştırmalar tohum bazında eşleştirilmiş t-testiyle yapılır; çoklu karşılaştırma için Holm–Bonferroni düzeltmesi uygulanır.

## 2.6 Araç tercihlerinin gerekçesi

İki model de **Ultralytics** [5] ile eğitilmiştir. Bu seçim veri yükleme, artırma, değerlendirme ve mAP hesabını iki model için birebir aynı kılar ve çatı farkından kaynaklı yanlılığı ortadan kaldırır. İstatistik için SciPy (eşleştirilmiş t-testi), görselleştirme için Matplotlib kullanılmıştır. Deneyler, erişilebilir ve tekrarlanabilir bir ortam olduğu için Google Colab'da NVIDIA L4 GPU üzerinde yürütülmüştür. Farklı oturumlarda farklı GPU'lar atanabildiğinden tüm modellerin FPS'i en son tek bir GPU'da yeniden ölçülmüştür.

# 3. Uygulama

## 3.1 Veri seti, ön işleme ve veri ayrımı

| Özellik | Değer |
|---|---|
| Veri seti | African Wildlife; Ultralytics tarafından dağıtılan açık veri seti; lisans: **[doğrulanıp yazılmalı]** |
| Sınıflar | bufalo, fil, gergedan, zebra ($C=4$); YOLO formatında kutu etiketleri |
| Görüntü sayısı (eğitim / doğr. / test) | 1052 / 226 / 226 (toplam 1504; %70 / %15 / %15) |
| Nesne sayısı (eğitim / doğr. / test) | 1882 / 406 / 397 |
| Girdi çözünürlüğü | Değişken çözünürlüklü web görüntüleri; modele 640×640 (ablasyonda 480×480) letterbox ile verilir |
| Optimizasyon | AdamW, $\eta_0=1{,}25\times10^{-3}$, yığın 8 (nominal 64), 30 epoch |
| Veri artırma | Mozaik, HSV, ölçekleme, öteleme, yatay çevirme; ablasyonda sentetik bozulma artırması |
| Donanım / yazılım | NVIDIA L4 24 GB (Google Colab); Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), Ultralytics 8.4.215 |
| Rastgele tohumlar | 0, 1, 2 (veri ayrımı tohumu ayrı: 2024) |

*Tablo 2. Deney düzeneği.*

| Sınıf | Eğitim | Doğrulama | Test |
|---|---|---|---|
| bufalo | 361 | 99 | 94 |
| fil | 538 | 116 | 94 |
| gergedan | 379 | 87 | 93 |
| zebra | 604 | 104 | 116 |
| **Toplam nesne** | 1882 | 406 | 397 |
| **Görüntü** | 1052 | 226 | 226 |

*Tablo 3. Bölmelere göre sınıf dağılımı (nesne kutusu sayısı). 1504 görüntüde 73 yakın/birebir kopya çifti bulunmuş ve görüntüler 1435 gruba birleştirilmiştir; sızıntı denetiminde bölmeler arası en küçük dHash mesafesi 7–9 bittir (eşik 5).*

**Veri seti.** African Wildlife, Ultralytics tarafından YOLO formatında dağıtılan, dört Afrika memelisi sınıfı içeren açık bir nesne tespiti veri setidir. Görüntüler web kaynaklıdır, çözünürlükleri değişkendir ve çoğunda bir ya da birkaç büyük nesne bulunur (görüntü başına ortalama ~1,8 nesne). Sınıflar görece dengelidir; en az örnekli sınıf bufalo, en çok örnekli sınıf zebradır (Tablo 3). Veri seti zorlu koşul görüntüsü içermediğinden zorlu koşullar sentetik bozulmalarla (Denklem 2) üretilmiştir.

**Eğitim / doğrulama / test ayrımı.** Veri setinin özgün ayrımı kullanılmamış, tüm görüntüler tek havuzda toplanmıştır; çünkü aynı fotoğrafın yeniden boyutlandırılmış ya da yeniden sıkıştırılmış kopyaları farklı bölmelere düşebilmektedir. Ayrım dört adımda yapılır: (i) her görüntü için MD5 özeti ve 64 bitlik dHash hesaplanır; (ii) aynı özete sahip ya da Hamming mesafesi ≤ 5 bit olan görüntüler Union-Find ile aynı gruba birleştirilir; (iii) gruplar `split_seed = 2024` ile karıştırılıp büyükten küçüğe, hedef oranına en uzak bölmeye atanır; (iv) ayrım bir manifest dosyasında dondurulur ve her çalıştırmada sızıntı denetimiyle (Denklem 1) doğrulanır. Test kümesine yalnızca model seçimi tamamlandıktan sonra erişilir.

**Ön işleme ve bozuk test kümeleri.** Görüntüler en-boy oranı korunarak 640 px'e (ablasyonda 480 px) letterbox ile boyutlandırılır ve Ultralytics'in varsayılan artırmaları (mozaik, HSV, ölçekleme, öteleme, yatay çevirme) uygulanır. Beş bozuk test kümesi (sis, düşük ışık, hareket bulanıklığı, Gauss gürültüsü, yağmur; şiddet 3) temiz test kümesinden, görüntüye özgü tohumla bir kez ve deterministik olarak üretilir; böylece tüm modeller birebir aynı bozuk görüntülerde değerlendirilir. Bozulma artırmalı eğitimde eğitim görüntülerinin %50'si sis, düşük ışık ya da Gauss gürültüsüyle (şiddet 1–3) bozulur; hareket bulanıklığı ve yağmur eğitimde hiç kullanılmaz ve "görülmeyen" bozulma olarak genellemeyi sınar.

## 3.2 Senaryolar ve hiperparametreler

| Hiperparametre / senaryo | Değer |
|---|---|
| `baseline` | Temiz eğitim, 640 px, varsayılan artırmalar |
| `abl_adv_aug` | Eğitim görüntülerinin %50'si bozulmuş (küme boyutu sabit) |
| `abl_imgsz480` | Girdi çözünürlüğü 640 → 480 px |
| Yığın / nominal yığın (biriktirme) | 8 / 64 |
| Ağırlık bozunumu, ısınma, $r_f$ | $5\times10^{-4}$, 3 epoch, 0,01 |
| Mozaiğin kapatıldığı son epoch sayısı | 10 |
| Ön-eğitimli ağırlıklar | yolov8m.pt, rtdetr-l.pt (COCO) |
| Test bozulmaları; FPS ölçümü | 5 tür, şiddet 3; 10 ısınma / 200 tekrar, yığın 1, FP32 |

*Tablo 4. Senaryolar ve hiperparametreler. Her ablasyon baseline'dan tek bir faktörü değiştirir. Değerler iki modelde aynıdır, aksi belirtilmedikçe Ultralytics varsayılanlarıdır ve test kümesine bakılarak ayarlanmamıştır.*

Hiperparametreler bilinçli olarak modele özgü ayarlanmamıştır: amaç, iki mimariyi en iyi ayarlarıyla değil, aynı koşullar altında karşılaştırmaktır. Yığın boyutu 8'dir; gradyan biriktirmeyle nominal yığın 64'e tamamlanır, böylece öğrenme oranı ve ağırlık bozunumu iki model için aynı ölçekte kalır. Toplam 18 çalıştırma, her biri 30 epoch olacak şekilde planlanmıştır; modellerin bu bütçedeki yakınsama durumu Bölüm 4.2'de tartışılmıştır.

## 3.3 Varsayımlar

1. Etiketler doğrudur; etiket gürültüsü iki model için aynı etkiye sahiptir.
2. dHash ile bulunan kopyalar dışında görüntüler bağımsızdır. Veri seti kamera ya da konum bilgisi içermediği için sahne düzeyinde gruplama yapılamamıştır.
3. Sentetik bozulmalar gerçek zorlu koşulların makul bir yaklaşığıdır.
4. Aynı varsayılan hiperparametreler iki mimari için adil bir karşılaştırma sağlar.

## 3.4 Kodun yapısı

Tüm hat, dersin notebook şablonunun bölüm yapısını izleyen tek bir Jupyter Notebook'tadır (`BIL458_notebook_teslim.ipynb`): ortam ve tekrar üretilebilirlik; veri seti ve sızıntısız ayrım; ön işleme ve bozulmalar; temel çizgi; önerilen yöntem; eğitim; değerlendirme; ablasyon; başarısızlık analizi; birim testleri; demo. Çalıştırma profili tek bir değişkenle (`PROFILE`) seçilir. Sonuçlar Google Drive'a yazılır; oturum koparsa tamamlanmış çalıştırmalar atlanır. Her çalıştırmanın ölçümleri JSON, özetler CSV olarak saklanır. Kritik fonksiyonların kodu Ek A'dadır. Sunum için, eğitilmiş modellerle yalnızca çıkarım yapan ayrı bir demo notebook'u (`demo_sunum.ipynb`) hazırlanmıştır.

# 4. Deneysel Sonuçlar

Tüm sonuçlar aynı dondurulmuş test kümesinde, 2 model × 3 senaryo × 3 tohum = 18 çalıştırmayla (30 epoch, eğitim verisinin tamamı) elde edilmiştir. FPS'lerin tamamı aynı GPU'da (NVIDIA L4) ölçülmüştür. Eşleştirilmiş t-testleri 21 karşılaştırma üzerinden Holm düzeltmesiyle raporlanmıştır. Temel çizgi YOLOv8m `baseline`, önerilen yaklaşım RT-DETR-L'dir.

## 4.1 Baseline karşılaştırması

| Model | Senaryo | mAP@[.5:.95] temiz | mAP@.5 temiz | mPC | rPC | FPS | Gecikme p95 (ms) |
|---|---|---|---|---|---|---|---|
| YOLOv8m (temel çizgi) | baseline | 0,774 ± 0,007 | 0,938 ± 0,001 | 0,679 ± 0,001 | 0,878 ± 0,008 | 74,3 ± 0,4 | **14,6 ± 0,1** |
| YOLOv8m | bozulma art. | 0,778 ± 0,011 | 0,941 ± 0,010 | 0,701 ± 0,012 | 0,901 ± 0,003 | 73,3 ± 0,6 | 15,2 ± 0,2 |
| YOLOv8m | 480 px | 0,788 ± 0,005 | 0,943 ± 0,003 | 0,697 ± 0,002 | 0,885 ± 0,003 | **74,4 ± 0,9** | **14,6 ± 0,3** |
| RT-DETR-L (önerilen) | baseline | 0,819 ± 0,007 | 0,952 ± 0,006 | 0,726 ± 0,007 | 0,886 ± 0,002 | 36,9 ± 0,3 | 28,9 ± 0,5 |
| RT-DETR-L | bozulma art. | 0,817 ± 0,005 | 0,952 ± 0,004 | **0,745 ± 0,006** | **0,911 ± 0,013** | 36,9 ± 0,4 | 29,0 ± 0,4 |
| RT-DETR-L | 480 px | **0,827 ± 0,005** | **0,957 ± 0,003** | 0,741 ± 0,015 | 0,895 ± 0,020 | 37,3 ± 0,5 | 28,7 ± 0,4 |

*Tablo 5. Ana sonuçlar (ortalama ± std, n = 3 tohum). mPC: beş bozulma üzerinden ortalama mAP@[.5:.95] (şiddet 3); rPC = mPC / temiz mAP. FPS: uçtan uca, yığın boyutu 1, FP32, NVIDIA L4. Her sütundaki en iyi değer kalındır.*

![Şekil 2](figures/2_map_fps_tradeoff.png)

*Şekil 2. Temiz test (sol) ve zorlu koşullar (sağ, mPC) için mAP–FPS ödünleşimi; hata çubukları ±1 std, kesikli çizgi Pareto sınırı. Daire: YOLOv8m, kare: RT-DETR-L.*

YOLOv8m, RT-DETR-L'den **2,0 kat hızlıdır** (74,3'e karşı 36,9 FPS). RT-DETR-L ise temiz testte **4,5 puan** (0,819'a karşı 0,774), zorlu koşullarda **4,6 puan** (mPC 0,726'ya karşı 0,679) daha doğrudur. Temiz mAP ve FPS farkları Holm düzeltmesinden sonra anlamlıdır ($p_{Holm}=0{,}012$ ve $p_{Holm}<0{,}001$). mPC farkının etki büyüklüğü çok büyüktür ($d_z=-7{,}2$), ancak $n=3$ ve 21 testlik düzeltme nedeniyle anlamlılık sınırında kalmıştır ($p=0{,}006$, $p_{Holm}=0{,}10$). Hiçbir varyant diğer mimarinin bir varyantına iki eksende birden üstün değildir; Pareto sınırını iki mimarinin 480 px varyantları oluşturur. Tohumlar arasındaki FPS farkı 1 FPS'in altındadır, yani ölçüm gürültüsü mimari farkının yanında ihmal edilebilir.

## 4.2 Öğrenme eğrileri

![Şekil 3](figures/1_training_curves.png)

*Şekil 3. Eğitim kaybı, doğrulama kaybı ve doğrulama mAP@[.5:.95] (çizgi: tohum ortalaması, gölge: ±1 std, n = 3). Kayıp fonksiyonları farklı olduğundan (Denklem 4 ve 6) kayıp ölçekleri karşılaştırılamaz.*

Doğrulama mAP'i iki modelde de 30. epoch'ta hâlâ yavaş yükselmektedir; modeller doygunluğa yaklaşmış ancak tam yakınsamamıştır. Eğitim kaybındaki 20. epoch sonrası düşüş, son 10 epoch'ta mozaik artırmasının kapatılmasından kaynaklanır. RT-DETR-L ilk epoch'ta ~0,65–0,70 doğrulama mAP'ine ulaşırken YOLOv8m ~0,35–0,42'den başlar; bu **örnek verimliliği farkı** Bölüm 5.1'de tartışılmıştır.

## 4.3 Ablasyon çalışması

| Model | Değişiklik | Δ mAP temiz | Δ mPC | Δ FPS | $p_{Holm}$ (mAP / mPC) |
|---|---|---|---|---|---|
| YOLOv8m | + bozulma artırması | +0,004 ± 0,015 | +0,022 ± 0,012 | −1,1 ± 0,4 | 1,00 / 0,83 |
| YOLOv8m | girdi 640 → 480 px | +0,013 ± 0,009 | +0,017 ± 0,003 | +0,1 ± 0,5 | 1,00 / 0,11 |
| RT-DETR-L | + bozulma artırması | −0,002 ± 0,002 | +0,019 ± 0,012 | +0,0 ± 0,7 | 1,00 / 1,00 |
| RT-DETR-L | girdi 640 → 480 px | +0,008 ± 0,011 | +0,015 ± 0,013 | +0,4 ± 0,3 | 1,00 / 1,00 |

*Tablo 6. Ablasyon: tohum bazında eşleştirilmiş farklar (varyant − baseline, ortalama ± std, n = 3).*

Hiçbir ablasyon etkisi Holm düzeltmesinden sonra anlamlı değildir, ancak yönler tutarlıdır. **Bozulma artırması** iki mimaride de mPC'yi artırmış (+2,2 ve +1,9 puan), temiz doğruluğu değiştirmemiştir. **480 px** ise beklenenin aksine **hız kazancı sağlamamıştır** (|Δ FPS| ≤ 0,4): yığın boyutu 1'de gecikmeye sabit maliyetler (görüntü okuma, Python yükü, çekirdek başlatma) hâkim olduğundan Tablo 1'deki $\Theta(HW)$ ölçeklenmesi görünmez. Doğruluk hafifçe artmış, en büyük kazanç hareket bulanıklığında olmuştur (+5,1 ve +5,8 puan); küçültülen görüntüde bulanıklık çekirdeği de aynı oranda kısalır.

## 4.4 Koşul başına sonuçlar

| Model | Senaryo | Temiz | Sis | Düşük ışık | Hareket bul. † | Gauss gür. | Yağmur † |
|---|---|---|---|---|---|---|---|
| YOLOv8m | baseline | 0,774 ± 0,007 | 0,760 ± 0,009 | 0,671 ± 0,013 | 0,542 ± 0,009 | 0,707 ± 0,009 | 0,717 ± 0,008 |
| YOLOv8m | bozulma art. | 0,778 ± 0,011 | 0,772 ± 0,012 | 0,734 ± 0,009 | 0,553 ± 0,013 | 0,735 ± 0,011 | 0,713 ± 0,026 |
| YOLOv8m | 480 px | 0,788 ± 0,005 | 0,768 ± 0,010 | 0,686 ± 0,008 | 0,593 ± 0,009 | 0,728 ± 0,010 | 0,708 ± 0,019 |
| RT-DETR-L | baseline | 0,819 ± 0,007 | 0,813 ± 0,007 | 0,752 ± 0,013 | 0,526 ± 0,011 | 0,754 ± 0,026 | 0,784 ± 0,007 |
| RT-DETR-L | bozulma art. | 0,817 ± 0,005 | 0,817 ± 0,009 | 0,786 ± 0,003 | 0,550 ± 0,027 | 0,796 ± 0,008 | 0,774 ± 0,017 |
| RT-DETR-L | 480 px | 0,827 ± 0,005 | 0,818 ± 0,006 | 0,755 ± 0,010 | 0,584 ± 0,067 | 0,767 ± 0,011 | 0,779 ± 0,011 |

*Tablo 7. Koşul başına test mAP@[.5:.95] (ortalama ± std, n = 3 tohum, şiddet 3). † eğitimde hiç görülmeyen bozulma. RT-DETR-L 480 px'in hareket bulanıklığındaki yüksek std'si tek bir tohumdan kaynaklanır (0,609 / 0,635 / 0,507).*

Sis iki model için de neredeyse zararsızdır (temiz performansın ≥ %98'i korunur). **Hareket bulanıklığı** tüm varyantlar için en zor koşuldur (temiz performansın %64–75'i) ve RT-DETR-L'nin mutlak üstünlüğünün kaybolduğu tek koşuldur (0,526'ya karşı 0,542; $p=0{,}24$). RT-DETR-L düşük ışıkta (%92'ye karşı %87) ve yağmurda (%96'ya karşı %93) göreli olarak daha dayanıklıdır. Bozulma artırmasının kazancı eğitimde **görülen** bozulmalarda yoğunlaşır (düşük ışıkta +6,3 / +3,4, Gauss gürültüsünde +2,9 / +4,2 puan; YOLOv8m / RT-DETR-L); **görülmeyen** hareket bulanıklığında +1,1 / +2,4, yağmurda −0,5 / −0,9 puandır. Sınıf düzeyinde en kırılgan sınıf zebradır: hareket bulanıklığında zebra AP'si RT-DETR-L'de 0,76'dan 0,44'e düşer.

# 5. Tartışma

## 5.1 Sonuçların anlamı

**H1 desteklenmiştir.** YOLOv8m 2,0 kat daha hızlı, RT-DETR-L 4,5 puan daha doğrudur ve iki mimari de Pareto sınırındadır; seçim gecikme bütçesine bağlıdır. İki model de optimize edilmemiş PyTorch ortamında 30 FPS eşiğini geçer, ancak RT-DETR-L'nin payı dardır (p95 gecikme 28,9 ms); 60 FPS gerektiren bir sistemde yalnızca YOLOv8m uygundur.

**H2 desteklenmemiştir.** RT-DETR-L zorlu koşullarda mutlak olarak daha doğrudur, ancak göreli dayanıklılığı YOLOv8m ile aynıdır (rPC 0,886'ya karşı 0,878; $p=0{,}26$). Yani transformer'ın üstünlüğü **göreli değil, mutlaktır**: temiz koşuldaki fark bozulmalar altına taşınır. "Öz-dikkat bozulmalara karşı genel olarak daha dayanıklıdır" beklentisi bu veride doğrulanmamıştır.

**H3 kısmen desteklenmiştir.** Bozulma artırması mPC'yi artırmış ve kazanç görülen bozulmalarda yoğunlaşmıştır; ancak etki $n=3$ ile istatistiksel olarak doğrulanamamıştır.

**Eğitim bütçesinin etkisi.** 3 epoch ve verinin %25'iyle yapılan ön deneyde mimariler arasındaki temiz mAP farkı ~40 puandı; 30 epoch'ta bu fark 4,5 puana inmiştir. Kısa bütçeli karşılaştırmalar büyük ölçüde mimari farkı değil **örnek verimliliği farkını** ölçer; bu, yöntemsel bir uyarıdır.

## 5.2 Başarısızlık analizi

Başarısızlıklar güven ≥ 0,25 işletim noktasında incelenmiştir. Tahminler mAP'teki gibi eşlendikten (IoU ≥ 0,5) sonra kalanlar TIDE [19] esinli türlere ayrılır: sınıf karışıklığı, konum hatası (0,1 ≤ IoU < 0,5), çift tespit, arka plan (IoU < 0,1) ve kaçırılan nesne. Şekil 4, temizde iki modelin de tüm nesneleri bulduğu ama en zor iki bozulmada en çok kaçırdığı görüntüleri gösterir.

![Şekil 4](figures/6_failure_gallery.png)

*Şekil 4. Başarısızlık örnekleri (tohum 0, güven ≥ 0,25). Sol: gerçek etiket, orta: YOLOv8m, sağ: RT-DETR-L. Satırlar: hareket bulanıklığı (1–2), düşük ışık (3–4).*

**(a) Hareket bulanıklığında iki farklı başarısızlık biçimi.** YOLOv8m bulanıklıkta **susar**: 100 nesnenin 25,6'sını kaçırır, ancak yalnızca 2,9 arka plan hatası yapar. RT-DETR-L ise **sahneyi kaplayan kutular üretir**: daha az nesne kaçırır (19,6), ama 20,3 arka plan, 16,7 sınıf karışıklığı ve 16,7 konum hatası yapar. Bulanıklık kenarları siler; YOLO'nun yerel skorları eşiğin altına düşerken RT-DETR'nin sorguları kaba bağlamdan nesne çıkarımını sürdürür, ancak sınırı belirleyemez.

**(b) Çizgiler silinince zebra fil olur; düşük ışıkta gergedan bufalo olur.** Şekil 4'ün 2. satırında iki model de iki zebrayı tek bir "fil" kutusuyla kapsar: ayırt edici çizgili desen bulanıklığın yok ettiği ince dokudur. 4. satırdaki gergedana ise düşük ışıkta iki model de %90 ve %94 güvenle "bufalo" der; gama sıkıştırması iki sınıfı ayıran parlaklık ipucunu siler. Sınıf karışıklığı düşük ışıkta 100 nesne başına 2,2'den 6,2'ye (YOLOv8m) ve 2,3'ten 7,8'e (RT-DETR-L) çıkar. Güven yüksek olduğu için bu hata bir eşikle elenemez; modeller bozulma altında **aşırı güvenlidir**. Tüm koşullarda en sık karışıklık ise bufalo → fil'dir (YOLOv8m 148, RT-DETR-L 118 tahmin).

**(c) NMS'siz tasarımın bedeli.** RT-DETR-L temiz görüntüde 100 nesnede 7,3 çift tespit yaparken YOLOv8m'de bu sayı 0,5'tir. Bu, mAP'i az etkiler ama hayvan sayımı gibi uygulamalarda sayıyı şişirir; bu kullanımda RT-DETR çıktısına da hafif bir NMS uygulanmalıdır.

## 5.3 Güçlü ve zayıf yönler

**Güçlü yönler:** sızıntıyı yapısal olarak önleyen ve denetleyen veri hattı; iki model için birebir aynı eğitim–değerlendirme protokolü; üç tohumlu raporlama ve çoklu karşılaştırma düzeltmesi; ortalama metriğin ötesine geçen hata türü düzeyinde başarısızlık analizi; anlamsız sonuçlar dahil tüm sonuçların seçilmeden raporlanması. **Zayıf yönler:** modellerin 30 epoch'ta tam yakınsamamış olması; yalnızca sentetik bozulmaların ve tek şiddet düzeyinin kullanılması; $n=3$'ün düşük istatistiksel gücü; FPS'in optimize edilmemiş bir ortamda ölçülmesi.

## 5.4 Alternatif yöntemlerle beklenen fark

Orijinal DETR'den aynı bütçede çok daha düşük doğruluk [6], iki aşamalı dedektörlerden daha iyi lokalizasyon ama daha yüksek gecikme beklenir. TensorRT FP16 ile dağıtımda iki modelin de hızlanması, 480 px'in hız kazancının görünür olması ve mimariler arası hız farkının daralması beklenir. Hareket bulanıklığını eğitime eklemek en büyük dayanıklılık kazancını verecektir. Mimariler arası **sıralama** RT-DETR'nin COCO sonuçlarıyla [7] tutarlıdır; farkın **büyüklüğü** ise eğitim bütçesine bağlıdır ve bulgular gerçek kamera tuzağı [2] ve düşük ışık [9] verilerinde doğrulanmalıdır.

# 6. Test Süreçleri ve Etik

**Birim testleri.** Hattın yapı taşları, sentetik verilerle 8 birim testiyle doğrulanmıştır: etiket yolu eşlemesi; dHash'in yeniden boyutlandırılmış + JPEG kopyayı yakalaması; Union-Find geçişkenliği; grup bölmesinin grupları bölmemesi, oranları ±%3 içinde tutması ve deterministik olması; sızıntı denetiminin ortak MD5'i yakalaması ve yanlış alarm vermemesi; bozulmaların boyut korumalı, deterministik ve şiddetle monoton olması; etiketlerin korunması. Sekiz test de geçmiştir (notebook bölüm 9, `unit_tests.csv`). Ayrıca bölmeler arası ortak MD5, ortak grup ve eşik altı dHash mesafesi `assert` ile denetlenir; ihlalde deney başlamaz.

**Tekrar üretilebilirlik.** Her çalıştırmada Python, NumPy ve PyTorch tohumları sabitlenir ve deterministik kip açılır; kütüphane sürümleri ve GPU bilgisi bir ortam dosyasına kaydedilir ve Ultralytics sürümü (8.4.215) sabitlenmiştir. Veri ayrımı manifest dosyasında MD5 özetleriyle birlikte dondurulduğundan, ayrım başka bir ortamda yeniden üretildiğinde dosya düzeyinde doğrulanabilir. Tohumlar arası standart sapmaların küçük olması (Tablo 5) sonuçların tek bir çalıştırmaya bağlı olmadığını gösterir.

| Sızıntı türü | Önlem | Durum |
|---|---|---|
| Birebir / yakın kopya | MD5 + dHash, grup düzeyinde bölme | Doğrulandı (0 ortak özet, min $d_H>5$) |
| Ön işleme sızıntısı | Bozulmalar ayrımdan sonra, yalnızca ilgili bölmeden türetilir | Yapısal |
| Test kümesiyle model seçimi | `best.pt` yalnızca val ile seçilir; eğitim yapılandırmasında test yolu yoktur | Yapısal |
| Sahne sızıntısı [2] | Sahne bilgisi olmadığı için uygulanamadı | Kısmen |
| Ön-eğitim (COCO) sızıntısı | COCO'dan türetilmemiş veri seti; görüntü düzeyinde kontrol yapılmadı | Kısmen |

*Tablo 8. Sızıntı türleri ve önlemler [10], [11].*

**Yanlılık ve gizlilik.** Web kaynaklı görüntüler, nesnenin büyük, merkezde ve gündüz çekildiği bir fotoğrafçı yanlılığı taşır; gerçek kamera tuzağı görüntülerinde hayvanlar sıklıkla küçük ya da gece çekilmiştir. Veri seti insan içermez, ancak gergedan gibi kaçak avcılık hedefindeki türlerin fotoğrafları EXIF'te GPS konumu taşıyabileceğinden paylaşımdan önce bu alanlar temizlenmelidir. Aynı hattın gözetim amacıyla kullanımı ayrıca değerlendirilmelidir.

**Lisans.** Ultralytics ve ön-eğitimli ağırlıklar AGPL-3.0 lisanslıdır; COCO etiketleri CC BY 4.0'dır. African Wildlife veri setinin lisansı **[doğrulanıp yazılmalı]**; görüntüler yeniden dağıtılmamalıdır. Veri setinin belgelenmesi için *Datasheets for Datasets* [20] önerilir.

# 7. Sonuç ve Öneriler

**Katkılar.** YOLOv8m ve RT-DETR-L, sızıntısız bir ayrım, beş zorlu koşul, üç senaryo ve üç tohumlu bir protokolle aynı hat üzerinde karşılaştırılmıştır. YOLOv8m 2,0 kat daha hızlı (74,3'e karşı 36,9 FPS), RT-DETR-L temiz testte 4,5 puan (0,819'a karşı 0,774) ve zorlu koşullarda 4,6 puan daha doğrudur; iki mimari de Pareto sınırındadır. RT-DETR-L'nin dayanıklılık üstünlüğü mutlaktır, göreli değildir: iki model de temiz performansının ~%88'ini korur. Hareket bulanıklığında YOLOv8m nesneleri kaçırırken RT-DETR-L sahneyi kaplayan hatalı kutular üretir; düşük ışıkta renk ipucunun kaybı yüksek güvenli sınıf karışıklığına yol açar. Bozulma artırmasının kazancı görülen bozulmalarla sınırlı kalmış, 480 px hız kazandırmamıştır.

**Öneriler.** Doğruluğun ve zorlu koşullardaki mutlak başarımın öncelikli olduğu uygulamalarda (ör. kamera tuzağı görüntülerinin çevrim dışı sınıflandırılması) RT-DETR-L, sıkı gecikme bütçeli gömülü uygulamalarda (ör. insansız hava aracı üzerinde gerçek zamanlı tespit) YOLOv8m önerilir. Hayvan sayımı gibi tahmin sayısının doğrudan kullanıldığı durumlarda RT-DETR-L çıktısına hafif bir NMS eklenmeli; düşük ışıkta yüksek güvenli sınıf karışıklıkları nedeniyle güven skorları tek başına güvenilir kabul edilmemelidir. Mimari karşılaştırmaları ise kısa eğitim bütçesiyle değil, yeterli epoch ve çoklu tohumla yapılmalıdır.

**Sınırlılıklar.** Modeller tam yakınsamamıştır; bozulmalar sentetiktir ve tek şiddette ölçülmüştür; sahne ve ön-eğitim sızıntısı tam dışlanamamıştır; $n=3$ ile istatistiksel güç düşüktür; FPS optimize edilmemiş ortamda ölçülmüştür.

**Gelecek çalışmalar.** (i) Daha uzun eğitim ve en az beş tohum; (ii) şiddet 1–5 boyunca dayanıklılık eğrileri; (iii) hareket bulanıklığını içeren artırma; (iv) bozulma altında güven kalibrasyonunun ölçülmesi; (v) ExDark [9] ve konum bazında ayrılmış kamera tuzağı verileriyle [2] doğrulama; (vi) TensorRT FP16 ile gömülü GPU'da gecikme ölçümü.

# Kaynakça

[1] M. S. Norouzzadeh, A. Nguyen, M. Kosmala, A. Swanson, M. S. Palmer, C. Packer, and J. Clune, "Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning," *Proc. Nat. Acad. Sci. USA*, vol. 115, no. 25, pp. E5716–E5725, Jun. 2018.

[2] S. Beery, G. Van Horn, and P. Perona, "Recognition in terra incognita," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Munich, Germany, 2018, pp. 456–473.

[3] C. Michaelis, B. Mitzkus, R. Geirhos, E. Rusak, O. Bringmann, A. S. Ecker, M. Bethge, and W. Brendel, "Benchmarking robustness in object detection: Autonomous driving when winter is coming," 2019, *arXiv:1907.07484*.

[4] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, 2016, pp. 779–788.

[5] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," version 8.0.0, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics

[6] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020, pp. 213–229.

[7] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, "DETRs beat YOLOs on real-time object detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Seattle, WA, USA, 2024, pp. 16965–16974.

[8] D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, New Orleans, LA, USA, 2019.

[9] Y. P. Loh and C. S. Chan, "Getting to know low-light images with the Exclusively Dark dataset," *Comput. Vis. Image Understand.*, vol. 178, pp. 30–42, Jan. 2019.

[10] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, Dec. 2012, Art. no. 15.

[11] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Sep. 2023, Art. no. 100804.

[12] B. Barz and J. Denzler, "Do we train on test data? Purging CIFAR of near-duplicates," *J. Imaging*, vol. 6, no. 6, Jun. 2020, Art. no. 41.

[13] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, "Microsoft COCO: Common objects in context," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Zurich, Switzerland, 2014, pp. 740–755.

[14] H. Rezatofighi, N. Tsoi, J. Gwak, A. Sadeghian, I. Reid, and S. Savarese, "Generalized intersection over union: A metric and a loss for bounding box regression," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Long Beach, CA, USA, 2019, pp. 658–666.

[15] Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye, and D. Ren, "Distance-IoU loss: Faster and better learning for bounding box regression," in *Proc. AAAI Conf. Artif. Intell.*, vol. 34, no. 7, 2020, pp. 12993–13000.

[16] X. Li, W. Wang, L. Wu, S. Chen, X. Hu, J. Li, J. Tang, and J. Yang, "Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 21002–21012.

[17] H. Zhang, Y. Wang, F. Dayoub, and N. Sünderhauf, "VarifocalNet: An IoU-aware dense object detector," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 8514–8523.

[18] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, New Orleans, LA, USA, 2019.

[19] D. Bolya, S. Foley, J. Hays, and J. Hoffman, "TIDE: A general toolbox for identifying object detection errors," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020, pp. 558–573.

[20] T. Gebru, J. Morgenstern, B. Vecchione, J. W. Vaughan, H. Wallach, H. Daumé III, and K. Crawford, "Datasheets for datasets," *Commun. ACM*, vol. 64, no. 12, pp. 86–92, Dec. 2021.

# Ekler

## Ek A. Kod

Aşağıda deney hattının kritik fonksiyonları notebook'tan değiştirilmeden alınmıştır; tam kod `BIL458_notebook_teslim.ipynb` dosyasındadır.

**A.1 Grup düzeyinde bölme** (Bölüm 3.1; kopya grupları tek bir bölmeye düşer)

```python
def group_split(gid, ratios, seed):
    """Grup düzeyinde bölme: büyük gruplar önce, her grup hedefine en uzak bölmeye gider."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, g in enumerate(gid):
        groups.setdefault(g, []).append(i)
    keys = list(groups)
    keys = [keys[k] for k in rng.permutation(len(keys))]   # eşit boyutlu gruplar arasında rastgelelik
    keys.sort(key=lambda k: -len(groups[k]))                 # kararlı sıralama
    N = len(gid)
    target = {s: r * N for s, r in ratios.items()}
    count = {s: 0 for s in ratios}
    assign = {}
    for k in keys:
        s = max(ratios, key=lambda s: (target[s] - count[s]) / target[s])
        for i in groups[k]:
            assign[i] = s
        count[s] += len(groups[k])
    return assign
```

**A.2 Sızıntı denetimi** (Denklem 1; herhangi bir ihlalde deney başlamaz)

```python
def leakage_audit(manifest, thr):
    by = {s: [it for it in manifest["items"] if it["split"] == s] for s in ("train", "val", "test")}
    rows = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        f = lambda k, s: {it[k] for it in by[s]}
        src_ov = f("src", a) & f("src", b)
        md5_ov = f("md5", a) & f("md5", b)
        grp_ov = f("group", a) & f("group", b)
        Ha = np.stack([np.frombuffer(bytes.fromhex(it["dhash"]), np.uint8) for it in by[a]])
        Hb = np.stack([np.frombuffer(bytes.fromhex(it["dhash"]), np.uint8) for it in by[b]])
        dmin = min_cross_hamming(Ha, Hb)
        rows.append({"çift": f"{a} ↔ {b}", "ortak dosya": len(src_ov), "ortak MD5": len(md5_ov),
                     "ortak grup": len(grp_ov), "min dHash mesafesi": dmin, f"> eşik ({thr})": dmin > thr})
        assert not src_ov and not md5_ov and not grp_ov, f"SIZINTI: {a}↔{b}"
        assert dmin > thr, f"SIZINTI (yakın kopya): {a}↔{b} min mesafe={dmin}"
    return pd.DataFrame(rows)
```

**A.3 Eşleştirilmiş t-testi ve Holm düzeltmesi** (Bölüm 2.5)

```python
def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(m, np.nan)
    running = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def paired(a_df, b_df, metric):
    a = a_df.sort_values("seed")[metric].to_numpy(float)
    b = b_df.sort_values("seed")[metric].to_numpy(float)
    d = a - b
    t, p = stats.ttest_rel(a, b)
    return d.mean(), d.std(ddof=1), t, p
```

