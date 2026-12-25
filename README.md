# DistilBERT News Classifier & Mini Semantic Search

PyTorch ve Hugging Face Transformers kullanılarak **`distilbert-base-uncased`** (Encoder-Only Transformer) modelinin **AG News** veri seti üzerinde fine-tune edilmesi, sınıf bazlı hata analizi, **Mean Pooling + Cosine Similarity** tabanlı anlamsal arama (Semantic Search) motoru ve **Modal.com Serverless (Scale-to-Zero)** üzerinde çalışan stateless FastAPI + modern web uygulaması.

### Canlı Bağlantılar
- **Canlı Web Uygulaması (Modal Serverless + FastAPI):** https://tunahanbucak--distilbert-semantic-search-web-app.us-east.modal.run
- **Canlı API Dokümantasyonu (Swagger):** https://tunahanbucak--distilbert-semantic-search-web-app.us-east.modal.run/docs
- **Hugging Face Model Hub:** https://huggingface.co/tunahanbucakk/distilbert-agnews-classifier

---

## Eğitim ve Değerlendirme Sonuçları

- **Temel Model:** `distilbert-base-uncased` (WordPiece Subword Tokenizer, `max_length = 128`)
- **Veri Seti:** `fancyzhx/ag_news` (dengeli alt küme: `8,000` train / `2,000` held-out test, `seed = 42`)
- **Eğitim Ayarları:** `AdamW` (`lr = 2e-5`), `batch_size = 32`, `3 epoch`, `clip_grad_norm_(1.0)`, Apple Silicon `MPS`

| Epoch | Train Loss | Test Accuracy |
| :---: | :---: | :---: |
| 1 | `0.4750` | `%90.20` |
| 2 | `0.2280` | `%90.40` |
| **3** | **`0.1485`** | **`%90.85`** |

### Sınıf Bazlı Metrikler (2,000 Test Örneği)

| Kategori | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **World** | `0.9448` | `0.8954` | `0.9194` | 497 |
| **Sports** | `0.9617` | `0.9876` | **`0.9745`** | 483 |
| **Business** | `0.9050` | `0.8391` | `0.8708` | 522 |
| **Sci/Tech** | `0.8324` | `0.9177` | `0.8730` | 498 |
| **Macro Avg** | **`0.9110`** | **`0.9099`** | **`0.9094`** | **2,000** |

![Confusion Matrix](confusion_matrix.png)

### Hata Analizi (Error Analysis)
- **`Sports` (`0.9745` F1)** kelimeleri son derece ayırt edici olduğu için neredeyse hatasız ayrışmıştır.
- En fazla karışan ikili **`Business` ↔ `Sci/Tech` (`0.87` F1)** olmuştur. Yanlış tahmin edilen örnekler incelendiğinde, hataların çoğunun model zayıflığından değil, gerçek hayattaki etiket sınırının örtüşmesinden kaynaklandığı görülmüştür (ör. *"Amazon Snaps Up China's Largest Web Retailer"* ve *"PeopleSoft revises third-quarter profit Oracle target adds \$2.6 million"* haberleri hem teknoloji hem finans kategorisine girmektedir).

---

## Mini Semantic Search & Serverless Mimari

- **Anlamsal İndeksleme (`build_index.py`):** Eğitilen `DistilBERT` gövdesinden `[PAD]` token'ları `attention_mask` ile dışarıda bırakılarak (`mean_pooling`) 2,000 test haberinin `768` boyutlu L2-normalize `float16` vektör indeksi (`3.40 MB`) önceden hesaplanır.
- **Gerçek Zamanlı Arama (`search.py` & `app.py`):** Gelen serbest sorgu tek ileri geçişte hem **4 kategoriye sınıflandırılır** hem de önceden hesaplanmış indeksle matris çarpımı (`Cosine Similarity`) yapılarak en benzer Top-K haberler getirilir.
- **Canlı Dağıtım (`modal_app.py`):** Fine-tune edilmiş ağırlıklar (`tunahanbucakk/distilbert-agnews-classifier`) container build aşamasında önbelleğe indirilir; stateless FastAPI + modern HTML/JS arayüzü (`GET /`, `POST /api/analyze`, `GET /docs`) **2 vCPU / 2 GB RAM, Scale-to-Zero** olarak sunulur ve tek ileri geçişte hem kategori hem embedding üretir.

```text
Sorgu: "Champions League final goal in extra time"
Tahmini Kategori: Sports (Güven: %99.3)
  1. [Benzerlik: 0.8909 | Sports] Everton beats Liverpool 1-0 in Merseyside Derby...
  2. [Benzerlik: 0.8866 | Sports] UEFA Cup Round-up Newcastle eased their way...
  3. [Benzerlik: 0.8846 | Sports] Germany to kick off 2006 World Cup FRANKFURT...

Sorgu: "Central bank raises interest rates amid inflation fears"
Tahmini Kategori: Business (Güven: %98.7)
  1. [Benzerlik: 0.9573 | Business] ECB "consensus" kept rates steady today European Central Bank...
  2. [Benzerlik: 0.9521 | Business] GLOBAL MARKETS-Shares and dollar turn south after US data...
  3. [Benzerlik: 0.9520 | Business] Dollar Drops Further as Central Banks Reassess Reserves...
```

> **Mühendislik Notu:** Bu model sınıflandırma (`CrossEntropyLoss`) için fine-tune edildiğinden aynı kategorideki cümleleri vektör uzayında birbirine çok yaklaştırır (`0.88–0.97`). Üretim seviyesi RAG sistemlerinde daha ince anlamsal ayrım için Contrastive Learning ile eğitilmiş özel embedding modelleri (`BGE`, `E5`, `text-embedding-3`) ve Hybrid Search + Reranking kullanılır.

---

## Proje Yapısı

```text
distilbert-semantic-search/
├── config.py             # Model, hiperparametre ve cihaz ayarları
├── dataset.py            # AG News yükleme, WordPiece Tokenizer, attention_mask, DataLoader
├── train.py              # DistilBERT fine-tuning döngüsü (AdamW, clip_grad_norm_, MPS)
├── evaluate.py           # Precision/Recall/F1 raporu, Confusion Matrix ve hata analizi
├── search.py             # Terminal tabanlı Mean Pooling + Cosine Similarity arama testi
├── build_index.py        # 2,000 test haberinin float16 (3.40 MB) vektör indeksini üretir
├── push_to_hub.py        # Eğitilmiş model ve tokenizer'ı Hugging Face Hub'a yükler
├── app.py                # Stateless FastAPI servisi (GET /, POST /api/analyze, GET /api/health)
├── static/index.html     # Modern koyu-tema Web UI (olasılık çubukları, Top-K kartlar, ms latency)
├── modal_app.py          # Modal.com Serverless (Scale-to-Zero) dağıtım konfigürasyonu
├── confusion_matrix.png  # 2,000 test örneği üzerinde hata matrisi
└── requirements.txt      # Bağımlılıklar
```

---

## Kurulum ve Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Modeli fine-tune et (checkpoints/distilbert_agnews.pt oluşur)
python train.py

# 2. F1 raporu, confusion_matrix.png ve hata analizini üret
python evaluate.py

# 3. Önceden hesaplanmış 2,000 haberlik vektör indeksini (index/news_index.pt) üret
python build_index.py

# 4. Web arayüzünü ve REST API'yi lokalde başlat (http://127.0.0.1:8000)
uvicorn app:app --reload
```
