# SkyTime — MedPRAI 2027 (Springer LNCS Formatı)

Bu klasör, `paper/paper.tex` dosyasındaki güncel çalışmanın **MedPRAI 2027** (*8th Mediterranean Conference on Pattern Recognition and Artificial Intelligence*) için **Springer LNCS** (`llncs.cls` v2.25, `splncs04.bst`) formatına dönüştürülmüş, depo içi diğer klasörlere bağımlılığı olmayan bağımsız sürümünü içerir.

Orijinal `paper/`, `figures/` ve `old/` klasörlerindeki hiçbir dosya değiştirilmemiştir.

---

## Klasör İçeriği

```text
medprai-2027/
├── .gitignore                        # Geçici LaTeX derleme ve Python önbellek dosyaları için yoksayma kuralları
├── paper.tex                         # Springer LNCS (llncs v2.25) formatındaki ana LaTeX dosyası
├── references.bib                    # paper/paper.tex içindeki 23 kaynağın BibTeX karşılıkları
├── llncs.cls                         # Resmi Springer LNCS belge sınıfı (v2.25, 2026/09/03)
├── splncs04.bst                      # Resmi Springer LNCS BibTeX stili
├── figures/                          # Fig. 4 (swint_arch.pdf) & Fig. 6 (fold_mae_barchart.pdf) + diğer 7 adet 300 DPI PNG
├── scripts/
│   ├── generate_swint_arch.py        # Figure 4 (swint_arch.pdf) için bağımsız vektörel PDF üretim betiği
│   └── generate_fold_mae.py          # Figure 6 (fold_mae_barchart.pdf) için bağımsız vektörel PDF üretim betiği
├── paper.pdf                         # Yerel olarak derlenmiş Springer LNCS PDF (15 sayfa)
└── README.md                         # Bu dosya (TODO listesi, yazar notları ve derleme rehberi)
```

---

## Resmi Hedef Yayın Kuralları Özeti

- **Yayın Serisi:** Springer *Lecture Notes in Networks and Systems* (LNNS)
- **Zorunlu Makale Şablonu:** Springer LNCS tek sütun formatı (`llncs.cls` + `splncs04.bst`)
- **Sayfa Sınırı:** **12–15 sayfa** (15 sayfayı aşan ek sayfalar ücretlidir)
- **Gönderim Sistemi:** Microsoft CMT (`https://cmt3.research.microsoft.com/MedPRAI2027`)
- **Önemli Tarihler:**
  - Gönderim Son Tarihi: **20 Aralık 2026**
  - Bildirim: **10 Ocak 2027**
  - Kayıt: **20 Ocak 2027**
  - Camera-Ready: **30 Ocak 2027**
  - Konferans: **4–5 Şubat 2027** (İstinye Üniversitesi, İstanbul / Hibrit)
- **AI & Kaynak Politikası:** Camera-ready sürümde yapay zekâ üretimi metin yasaktır; tüm kaynaklar gerçek, eksiksiz ve doğrulanabilir olmalıdır.

---

## Yazarlar İçin TODO Listesi (Gönderim Öncesi Tamamlanacaklar)

Yapay zekâ içerik politikasına uyum ve uydurma bilgi üretmeme ilkesi gereği aşağıdaki bilgiler bilerek boş/yorumlu bırakılmıştır; yazarlar tarafından doldurulmalıdır:

- [ ] **Anonim Değerlendirme (Blind Review) Teyidi:** `medprai.com/author.html` ve `callforpapers.html` sayfalarında *double-blind* veya *single-blind* şartı açıkça belirtilmemiştir. İlk gönderimden önce CMT gönderim ekranından veya `info@medprai.com` adresinden teyit alın; gerekirse `\author` ve `\institute` alanlarını anonimleştirin.
- [ ] **Sorumlu Yazar (Corresponding Author) & E-postalar:** Springer en az 1 sorumlu yazarın açıkça işaretlenmesini (örn. `\usepackage{bbding}` + `\Envelope`) ve e-posta adresinin eklenmesini zorunlu tutar; tüm yazar e-postalarının `\institute` altında `\email{...}` ile verilmesi güçlü şekilde önerilir.
- [ ] **ORCID Bilgileri:** Varsa her yazar için `\author` içine `\orcidID{0000-0000-0000-0000}` ekleyin (Springer tarafından önerilir).
- [ ] **Disclosure of Interests (Zorunlu) & Acknowledgments (Opsiyonel):** `paper.tex` sonundaki yorumlu `\begin{credits} ... \end{credits}` bloğunu açıp `\subsubsection{\discintname}` altına gerçek çıkar çatışması beyanınızı (ve varsa `\subsubsection{\ackname}` altına fon/teşekkür bilgisini) ekleyin.
- [ ] **Şekil Alt-Metinleri (WCAG / EU Accessibility Act — `llncs.cls` v2.25):** Her `figure` ortamındaki `% TODO (Authors): Add \Description{...}` satırını yazarlar tarafından yazılmış kısa erişilebilirlik açıklamalarıyla doldurun (veya proofing aşamasında dizgi ekibiyle tamamlayın).
- [ ] **Sayfa Sınırı (12–15 Sayfa) & Taşma Kontrolü:** PDF derlendikten sonra toplam sayfa sayısının 12–15 aralığında olduğunu ve `tab:mixture_analysis` tablosunun `12.2 cm` LNCS metin genişliğinden taşmadığını kontrol edin.
- [ ] **Görsel Formatı ve Kalan 7 Şekil (Önerilen İyileştirme):** Figure 4 (`figures/swint_arch.pdf`, baskı yazı boyutu `~7.24 pt`) ve Figure 6 (`figures/fold_mae_barchart.pdf`, baskı yazı boyutu `~7.29–8.61 pt`) bağımsız betikleriyle ([scripts/generate_swint_arch.py](scripts/generate_swint_arch.py), [scripts/generate_fold_mae.py](scripts/generate_fold_mae.py)) gerçek vektörel PDF olarak güncellenmiştir. Kalan 7 şekil (`Fig. 1, 2, 3, 5, 7, 8, 9`) şu an 300 DPI PNG formatındadır ve LNCS `12.2 cm` metin genişliğine küçültüldüğünde içerisindeki bazı küçük etiketler Springer'ın minimum `6 pt` sınırının altına düşmektedir (bkz. aşağıdaki eksik veri dosyaları ve denetim notları).
- [ ] **Camera-Ready Ek Dosyaları ve `paper.bbl` Hatırlatması (Kabul Sonrası):** CMT'ye yalnızca son kaynak dosyalarını içeren temiz LaTeX ZIP paketi, derlenmiş `paper.pdf` ve sorumlu yazar tarafından **elle imzalanmış** License-to-Publish / Copyright formu yüklenmelidir (dijital imza kabul edilmez). **Önemli:** Git temizliği için `medprai-2027/.gitignore` içinde `*.bbl` yoksayılmaktadır; ancak Springer kuralları (Bölüm 4 ve 10) gereği `bibtex paper` komutuyla üretilen **`paper.bbl`** dosyası da `paper.tex`, `references.bib`, `llncs.cls`, `splncs04.bst` ve `figures/` (özellikle vektörel `swint_arch.pdf` ve `fold_mae_barchart.pdf`) ile birlikte nihai camera-ready ZIP paketine mutlaka dahil edilmelidir.

---

## Yazarların Değerlendirmesi Gereken Bilimsel/Görsel Notlar (Müdahale Edilmedi)

Bilimsel içeriği koruma ilkesi gereği aşağıdaki noktalara dokunulmamıştır; gönderim öncesi yazarların değerlendirmesine sunulur:

1. **Standart Sapma Tutarsızlığı (Figure 6 vs. Metin):**
   - Makale özeti ve Bölüm 3.1 metni 5 fold MAE değeri (`37.83, 39.64, 29.99, 24.58, 31.16`; ortalama `32.64`) için **örneklem standart sapmasını (`ddof = 1` → `6.13`)** raporlamaktadır.
   - Figure 6 (`fold_mae_barchart.png`) lejantı ise `visualize.py` satır 344'te `np.std(fold_best_maes)` varsayılan **`ddof = 0` (popülasyon standart sapması → `5.48`)** kullandığı için `32.64 ± 5.48 min` göstermektedir. Yazarların grafik veya metni tek bir tanım üzerinde hizalaması önerilir.

2. **Gece Yarısı Sonrası Tek Fotoğraf Saati (Sayfa 3 vs. Sayfa 11):**
   - Gece yarısından sonraki tek fotoğraf `IMG_20251023_002255.jpg` (çekim saati `00:22:55`) olarak görünmektedir.
   - `TimeOfDayDataLoader.py` saniyeyi kesirli dakikaya çevirip (`22.9167` dk) `minutes_to_hhmm()` ile en yakın dakikaya yuvarladığı için Sayfa 11'de **`00:23`**, saniyesiz kesme / dosya adı gösteriminde ise Sayfa 3'te **`00:22`** olarak yer almaktadır. Yazarların iki yerde tek bir gösterimi seçmesi önerilir.

3. **Kalan 7 PNG Şeklin Eksik Veri Dosyaları ve LNCS Baskı Boyutu (`12.2 cm`) Okunabilirlik Denetimi:**
   - Springer *Instructions for Authors* Bölüm 4.5, şekil içi yazıların basılı boyutta **en az 6 pt (~2 mm)** olmasını ve şema/grafikler için mümkünse vektörel grafik kullanılmasını ister.
   - Kalan 7 grafiği model yeniden eğitmeden veya checkpoint gerektirmeden vektörel PDF olarak üretebilmek için eğitim makinesinden aşağıdaki **3 eksik dosyanın** sağlanması gerekir (bu dosyalar `.gitignore` nedeniyle repoda bulunmamaktadır):
     - `checkpoints/train_log_swin_t.jsonl` (güncel 1 Kasım 2026 koşusu) → **Fig. 5, Fig. 7, Fig. 8, Fig. 9**
     - `dataset_512/heuristics_pca_v2.pt` → **Fig. 2, Fig. 3**
     - `dataset_512/heuristics_feature_cache_v2.pt` (veya güncel `2.480` görselli `dataset_512/` EXIF zaman damgaları) → **Fig. 1**
   - *Önemli arşiv uyarısı:* `old/` klasöründe ve Git geçmişinde yer alan eski kayıtlar (`old/sky-time_submission/train_log_swin_t.jsonl`, `old/sky-time_submission/train_log_convnext_tiny.jsonl`, Git geçmişindeki `results/train.log` ve `sky_time_results.csv`) önceki model ve veri seti sürümlerine aittir (`MAE ~52.48–54.61 dk`, `1.662` veya `2.581` görüntü) ve güncel `N = 2.480` / `MAE = 32.64 dk` deneyleriyle uyuşmadığı için kullanılamaz.
   - Mevcut halleriyle bırakılan 7 PNG şeklin LNCS baskı genişliğindeki yazı boyutları:
     - `Fig. 1` (`dataset_temporal.png`, `0.92\textwidth`): en küçük yazı `~4.8 pt` (eksen etiketleri `~5.8 pt`)
     - `Fig. 2` (`pca_scree_variance.png`, `0.90\textwidth`): en küçük yazı `~4.9 pt` (eksen `~5.7 pt`)
     - `Fig. 3` (`pca_feature_loadings.png`, `0.90\textwidth`): en küçük yazı `~4.6 pt` (eksen `~5.4 pt`)
     - `Fig. 5` (`training_convergence.png`, `1.00\textwidth`): lejant `~2.9 pt`, eksen/tick `~3.5–3.8 pt` *(en kritiklerden biri)*
     - `Fig. 7` (`predictions_scatter.png`, `1.00\textwidth`): lejant/kutu `~3.3–3.5 pt`, eksen/tick `~3.9–4.3 pt` *(küçük kutu metinleri zor okunur)*
     - `Fig. 8` (`cyclic_polar_error.png`, `0.68\textwidth`): radyal etiketler `~3.8 pt`, saat etiketleri `~4.2 pt`
     - `Fig. 9` (`error_distribution.png`, `1.00\textwidth`): `%50/%75/%90` etiketleri `~2.8 pt`, lejant `~3.1 pt` *(küçük etiketler)*

---

## Yerel LaTeX (MiKTeX) Kurulum ve Derleme Adımları (Windows)

Bu ortamda kullanıcı bazlı MiKTeX kurulumu yapılmış ve `paper.pdf` yerel olarak derlenmiştir. Farklı bir bilgisayarda yeniden derleme gerekirse aşağıdaki adımlar uygulanabilir:

### 1. MiKTeX Kurulumu (Kullanıcı Kapsamında — Yönetici İzni Gerektirmez)

PowerShell üzerinden kullanıcı dizinine kurulum:

```powershell
winget install --id MiKTeX.MiKTeX --scope user
```

Alternatif olarak resmi `basic-miktex-*-x64.exe` kurucusu yalnızca mevcut kullanıcı için kurulabilir.

### 2. İlk Yapılandırma ve Paket Kurulumu

1. **MiKTeX Console** uygulamasını açın → **Settings** → *Always install missing packages on-the-fly* seçeneğini etkinleştirin (veya **Updates** üzerinden temel paketleri güncelleyin).
2. Yeni PowerShell oturumu açın (veya `PATH`'i yenileyin) ve `pdflatex --version` ile `bibtex --version` komutlarının çalıştığını doğrulayın.
3. Gerekli başlıca LaTeX paketleri: `newtx` (`newtxtext`, `newtxmath`), `amsmath`, `bm`, `graphics`, `booktabs`, `hyperref`, `color`, `fontenc`, `url`, `xkeyval`, `fontaxes`, `etoolbox`.

### 3. Derleme Komutları

`medprai-2027/` klasörü içinde sırasıyla çalıştırın:

```powershell
cd medprai-2027
pdflatex -interaction=nonstopmode paper.tex
bibtex paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

Derleme sonunda `medprai-2027/paper.pdf` oluşacaktır. `paper.log` ve `paper.blg` dosyalarında hata, tanımsız atıf (`?`) veya ciddi `Overfull \hbox` uyarısı olmadığını kontrol edin.
