# 📚 Document Chat — Dokümanlarınla Sohbet Et

[![CI](https://github.com/NisaPaktunc/document-chat-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NisaPaktunc/document-chat-rag/actions/workflows/ci.yml)

> 🎓 **Bu proje, Yapay Zeka ve Teknoloji Akademisi kapsamında geliştirilmiştir.**

PDF, DOCX, DOC ve TXT dokümanlarınızı yükleyin, içerikleri hakkında Türkçe
sorular sorun. Yanıtlar **Google Gemini** (varsayılan: `gemini-3.8-flash`) tarafından,
dokümanlarınızdaki bilgilere dayanarak üretilir.

**RAG (Retrieval-Augmented Generation)** mimarisi ile çalışır:
dokümanlarınız parçalara ayrılır, vektör veritabanında saklanır ve
her soruda en ilgili parçalar bulunarak yapay zekaya bağlam olarak verilir.

---

## 🏗️ Mimari

```
┌─────────────────────────────────────────────────────────────────┐
│                        KULLANICI                                │
│                    (Tarayıcı: 7860)                             │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│              FRONTEND — Gradio (Python)                         │
│                                                                  │
│  📤 Yükleme │ 📂 Doküman Yönetimi │ 💬 Sohbet │ 📝 Özet │ 💡 Öneri│
│                                                                  │
│  HTTP istekleri → http://backend:8000                            │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│              BACKEND — FastAPI (Python)                          │
│                                                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌───────────────────┐  │
│  │ DocumentProc.  │  │  VectorStore   │  │    RAGChain       │  │
│  │ ─────────────  │  │  ────────────  │  │  ──────────────── │  │
│  │ • PDF (PyMuPDF)│  │ • ChromaDB     │  │ • generate_answer │  │
│  │ • DOCX         │  │ • Embedding    │  │ • summarize_doc   │  │
│  │ • TXT / DOC    │  │ • Similarity   │  │ • stream_answer   │  │
│  │   (antiword)   │  │   Search       │  │ • suggest_q.      │  │
│  │ • Chunking     │  │                │  │ • chat_w_history  │  │
│  └────────┬───────┘  └───────┬────────┘  └──────┬────────────┘  │
│           │                  │                   │               │
│           │                  ▼                   ▼               │
│           │          ┌──────────────┐    ┌──────────────┐       │
│           │          │  ChromaDB    │    │ Google Gemini│       │
│           │          │  (Kalıcı)    │    │  Flash       │       │
│           │          │  /chroma_db  │    │  + Embedding │       │
│           │          └──────────────┘    └──────────────┘       │
│           │                                      │               │
│           └──────────────────────────────────────┘               │
└──────────────────────────────────────────────────────────────────┘
```

## 📁 Proje Yapısı

```
document-chat-rag/
├── backend/
│   ├── main.py                # FastAPI endpoint'leri (12 adet)
│   ├── config.py              # Yapılandırma (tamamı ortam değişkenleriyle ayarlanabilir)
│   ├── genai_client.py        # Paylaşılan google-genai istemcisi + retry
│   ├── document_processor.py  # PDF/DOCX/DOC/TXT okuma ve chunking
│   ├── vector_store.py        # ChromaDB & embedding işlemleri
│   ├── rag_chain.py           # RAG zinciri (QA, özet, stream, sohbet, soru önerisi)
│   ├── requirements.txt       # Backend bağımlılıkları
│   ├── requirements-dev.txt   # + test bağımlılıkları
│   ├── tests/                 # pytest testleri (Gemini çağrıları sahte istemciyle)
│   └── Dockerfile             # Backend Docker image'ı
├── frontend/
│   ├── app.py                 # Gradio arayüzü (kenar çubuğu + ana alan, TR/EN)
│   ├── requirements.txt       # Frontend bağımlılıkları
│   └── Dockerfile             # Frontend Docker image'ı
├── scripts/
│   ├── smoke_test.py          # Çalışan sunucuya karşı uçtan uca deneme
│   └── test_doc.txt           # Örnek doküman
├── .env.example               # Ortam değişkenleri şablonu
├── docker-compose.yml         # Docker Compose yapılandırması
└── README.md                  # Bu dosya
```

---

## 🚀 Kurulum

### Ön Gereksinimler

- **Python 3.11+** (manuel kurulum için)
- **Docker & Docker Compose** (Docker kurulumu için)
- **Google API Key** — [Google AI Studio](https://aistudio.google.com/app/apikey) adresinden alın

### 1. Ortam Değişkenlerini Ayarlayın

```bash
# .env.example dosyasını kopyalayın
cp .env.example .env

# .env dosyasını açıp GOOGLE_API_KEY değerini girin
```

> ⚠️ **GOOGLE_API_KEY olmadan uygulama çalışmaz!**
>
> 🔒 Uygulamayı kendi bilgisayarınız dışında (ör. bir sunucuda) çalıştıracaksanız
> `.env` içindeki `API_KEY` değerini de doldurun. Aksi halde API'ye erişen herkes
> dokümanları okuyabilir veya silebilir.

---

### 🐳 Docker ile Kurulum (Önerilen)

En hızlı ve temiz kurulum yöntemi:

```bash
# 1. Projeyi klonlayın
git clone <repo-url>
cd document-chat

# 2. .env dosyasını oluşturun
cp .env.example .env
# → GOOGLE_API_KEY değerini girin

# 3. Docker ile başlatın
docker-compose up --build

# Arka planda çalıştırmak için:
docker-compose up --build -d
```

Uygulama hazır olduğunda:
- 🌐 **Frontend:** http://localhost:7860
- 📡 **API Docs:** http://localhost:8000/docs
- 💚 **Health:** http://localhost:8000/health

```bash
# Durdurma
docker-compose down

# Durdurma + verileri silme (dikkat!)
docker-compose down -v

# Logları takip etme
docker-compose logs -f backend
docker-compose logs -f frontend
```

---

### 🖥️ Manuel Kurulum

```bash
# 1. Sanal ortam oluşturun (önerilen)
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# 2. Backend bağımlılıklarını yükleyin ve başlatın
pip install -r backend/requirements.txt
cd backend
python main.py
# → http://localhost:8000 adresinde çalışır

# 3. Frontend'i AYRI bir sanal ortamda başlatın (yeni terminal)
#    Gradio ve google-genai farklı pydantic sürümleri istediği için
#    ikisi aynı ortama kurulamaz.
python -m venv venv-frontend
source venv-frontend/bin/activate   # Windows: venv-frontend\Scripts\activate
pip install -r frontend/requirements.txt
cd frontend
python app.py
# → http://localhost:7860 adresinde çalışır
```

> 📄 `.doc` (eski Word) dosyaları için sistemde `antiword` kurulu olmalıdır
> (`sudo apt install antiword` / `brew install antiword`). Docker imajında hazır gelir.
> Kurulu değilse `.doc` yüklemeleri anlaşılır bir hata mesajıyla reddedilir.

### 🧪 Testler

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

Testler gerçek Gemini API'sine istek atmaz (sahte istemci kullanılır), API anahtarı
gerektirmez ve geçici bir ChromaDB dizininde çalışır. Gerçek API ile uçtan uca
deneme için sunucu çalışırken `python scripts/smoke_test.py` komutunu kullanın.

---

## 📡 API Endpoint'leri

Tüm endpoint'ler http://localhost:8000 adresinden erişilebilir.
Swagger UI: http://localhost:8000/docs

`API_KEY` tanımlıysa `/health` dışındaki tüm isteklere `X-API-Key: <anahtar>`
başlığı eklenmelidir.

| Metot    | Yol                           | Açıklama                                         | Request Body                               |
|----------|-------------------------------|--------------------------------------------------|--------------------------------------------|
| `POST`   | `/upload`                     | Dosya yükle (aynı adlı doküman varsa değiştirilir) | `multipart/form-data` (files)            |
| `POST`   | `/ask`                        | Soru sor (RAG ile yanıt üret)                    | `{"question": str, "k": 5}`               |
| `POST`   | `/chat`                       | Sohbet geçmişi ile soru sor                      | `{"question": str, "history": [], "k": 5}`|
| `POST`   | `/summarize`                  | Belirli dokümanı veya tüm aktif dokümanları özetle | `{"document_name": str \| null}`        |
| `POST`   | `/stream`                     | Yanıtı parça parça düz metin olarak akıt         | `{"question": str, "k": 5}`               |
| `POST`   | `/suggest_questions`          | Doküman için 3 örnek soru üret                   | `{"document_name": str}`                  |
| `GET`    | `/documents`                  | Doküman listesi (aktiflik ve chunk sayısıyla)    | —                                          |
| `DELETE` | `/documents`                  | Tüm dokümanları sil                              | —                                          |
| `DELETE` | `/documents/{filename}`       | Tek dokümanı sil                                 | —                                          |
| `POST`   | `/toggle_document/{filename}` | Dokümanı aktif/pasif yap (pasifler aramaya girmez) | —                                        |
| `GET`    | `/preview/{filename}`         | Dokümanın ilk 5000 karakteri                     | —                                          |
| `GET`    | `/health`                     | Sağlık kontrolü (kimlik doğrulamasız)            | —                                          |

---

## 💡 Örnek Kullanım

### Doküman Yükleme (cURL)

```bash
# Tek dosya yükle
curl -X POST http://localhost:8000/upload \
  -F "files=@rapor.pdf"

# Birden fazla dosya yükle
curl -X POST http://localhost:8000/upload \
  -F "files=@rapor.pdf" \
  -F "files=@notlar.docx" \
  -F "files=@ozet.txt"
```

**Yanıt:**
```json
{
  "status": "success",
  "files_processed": 3,
  "chunks_added": 47,
  "errors": []
}
```

### Soru Sorma

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Raporun ana konusu nedir?", "k": 5}'
```

**Yanıt:**
```json
{
  "answer": "Raporun ana konusu...",
  "sources": ["rapor.pdf (Sayfa 1)", "rapor.pdf (Sayfa 3)"],
  "chunks_used": 5
}
```

### Sohbet Geçmişi ile Soru

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Bu konuyu biraz daha açıklar mısın?",
    "history": [
      {"role": "user", "content": "Raporun konusu ne?"},
      {"role": "assistant", "content": "Raporun ana konusu..."}
    ],
    "k": 5
  }'
```

### Doküman Özetleme

```bash
# Belirli dokümanı özetle
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"document_name": "rapor.pdf"}'

# Tüm dokümanları özetle
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{}'
```

### Doküman Listesi & Silme

```bash
# Yüklü dokümanları listele
curl http://localhost:8000/documents

# Tek dokümanı sil
curl -X DELETE http://localhost:8000/documents/rapor.pdf

# Tüm dokümanları sil
curl -X DELETE http://localhost:8000/documents

# API_KEY tanımlıysa her isteğe başlık ekleyin
curl -H "X-API-Key: $API_KEY" http://localhost:8000/documents

# Sağlık kontrolü
curl http://localhost:8000/health
```

---

## 🛠️ Teknolojiler

| Katman        | Teknoloji                  | Versiyon  |
|---------------|----------------------------|-----------|
| Backend       | FastAPI + Uvicorn          | 0.115.12  |
| LLM           | Google Gemini 3.8 Flash    | `LLM_MODEL` ile değiştirilebilir |
| Embedding     | gemini-embedding-001       | 3072 boyut |
| Gemini SDK    | google-genai               | 3.9.0     |
| Vektör DB     | ChromaDB                   | 0.6.3     |
| PDF Okuma     | PyMuPDF (fitz)             | 1.25.4    |
| DOCX Okuma    | python-docx                | 1.1.2     |
| Frontend      | Gradio                     | 5.25.2    |
| HTTP İstemci  | httpx                      | 0.28.1    |
| Container     | Docker + Docker Compose    | —         |

## ⚙️ Yapılandırma Parametreleri

| Parametre       | Varsayılan    | Açıklama                                 |
|-----------------|---------------|------------------------------------------|
| `GOOGLE_API_KEY`| — (zorunlu)   | Google AI Studio API anahtarı            |
| `LLM_MODEL`     | `gemini-3.8-flash` | Yanıt üreten Gemini modeli          |
| `EMBEDDING_MODEL`| `gemini-embedding-001` | Embedding modeli (değişirse dokümanları yeniden yükleyin) |
| `API_KEY`       | — (boş)       | Doluysa API `X-API-Key` başlığı ister    |
| `CORS_ORIGINS`  | — (boş)       | Tarayıcıdan erişime izin verilen origin'ler |
| `CHUNK_SIZE`    | `2000`        | Metin parçalama boyutu (karakter)        |
| `CHUNK_OVERLAP` | `400`         | Parçalar arası örtüşme (%20)             |
| `MAX_FILE_SIZE_MB`| `10`        | Maksimum dosya boyutu                    |
| `MIN_SIMILARITY`| `0.6`         | Bu benzerliğin altındaki parçalar bağlama eklenmez (0 = kapalı) |
| `MAX_HISTORY_MESSAGES`| `10`    | Sohbette prompt'a eklenen geçmiş mesaj sayısı |
| `BACKEND_HOST`  | `0.0.0.0`     | Backend sunucu adresi                    |
| `BACKEND_PORT`  | `8000`        | Backend sunucu portu                     |
| `BACKEND_RELOAD`| `false`       | Geliştirmede otomatik yeniden başlatma   |
| `CHROMA_PERSIST_DIR`| `./chroma_db` | ChromaDB kalıcı depolama dizini (Docker'da `/app/chroma_db`) |

---

## 📝 Lisans

MIT
