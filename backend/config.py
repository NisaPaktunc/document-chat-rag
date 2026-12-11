"""
config.py — Uygulama Yapılandırması
====================================
Tüm ortam değişkenlerini (.env dosyasından veya ortamdan) yükler ve
uygulama genelinde kullanılan sabitleri tek bir noktada toplar.

Her ayar ortam değişkeniyle değiştirilebilir; burada yazan değerler
yalnızca varsayılanlardır. Docker Compose, CHROMA_PERSIST_DIR gibi
değerleri kendi ortamından geçirir.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ── .env dosyasını yükle ────────────────────────────────────────────
# Proje kök dizinindeki .env dosyasını arar. Ortamda zaten tanımlı olan
# değişkenler ezilmez (Docker env_file / environment önceliklidir).
_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BACKEND_DIR.parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as e:
        raise ValueError(f"{name} bir tam sayı olmalı, alınan değer: {value!r}") from e


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as e:
        raise ValueError(f"{name} bir sayı olmalı, alınan değer: {value!r}") from e


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on", "evet")


def _env_list(name: str) -> list:
    value = os.getenv(name, "")
    return [item.strip() for item in value.split(",") if item.strip()]


# ── Google API ──────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

# ── Embedding Ayarları ──────────────────────────────────────────────
# gemini-embedding-001 varsayılan olarak 3072 boyutlu vektör üretir.
# Embedding modelini değiştirirseniz mevcut koleksiyonu silip
# dokümanları yeniden yüklemeniz gerekir (vektörler uyumsuz olur).
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

# ── LLM (Gemini) Ayarları ──────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-3.8-flash")
LLM_TEMPERATURE: float = _env_float("LLM_TEMPERATURE", 0.3)
LLM_MAX_OUTPUT_TOKENS: int = _env_int("LLM_MAX_OUTPUT_TOKENS", 2048)

# ── ChromaDB Ayarları ──────────────────────────────────────────────
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "documents")
_persist_dir = os.getenv("CHROMA_PERSIST_DIR", "").strip()
if _persist_dir:
    _persist_path = Path(_persist_dir)
    # Göreli yollar proje köküne göre çözülür (./chroma_db → <kök>/chroma_db)
    if not _persist_path.is_absolute():
        _persist_path = _PROJECT_ROOT / _persist_path
else:
    _persist_path = _PROJECT_ROOT / "chroma_db"
CHROMA_PERSIST_DIR: str = str(_persist_path.resolve())

# ── Doküman İşleme Ayarları ────────────────────────────────────────
CHUNK_SIZE: int = _env_int("CHUNK_SIZE", 2000)          # ~500 token ≈ 2000 karakter
CHUNK_OVERLAP: int = _env_int("CHUNK_OVERLAP", 400)     # %20 overlap
MAX_FILE_SIZE_MB: int = _env_int("MAX_FILE_SIZE_MB", 10)

# ── Arama Ayarları ─────────────────────────────────────────────────
# 0–1 arası benzerlik skoru (1 = birebir). Bu eşiğin altındaki chunk'lar
# bağlama eklenmez; böylece ilgisiz sorularda model alakasız metinle
# beslenmez. 0 yapılırsa filtre kapanır.
MIN_SIMILARITY: float = _env_float("MIN_SIMILARITY", 0.6)
# Sohbet geçmişinden prompt'a eklenecek en fazla mesaj sayısı
MAX_HISTORY_MESSAGES: int = _env_int("MAX_HISTORY_MESSAGES", 10)

# ── Güvenlik ───────────────────────────────────────────────────────
# Tanımlanırsa /health dışındaki tüm endpoint'ler "X-API-Key" başlığında
# bu değeri ister. Boş bırakılırsa API kimlik doğrulamasız çalışır
# (yalnızca yerel geliştirme için önerilir).
API_KEY: str = os.getenv("API_KEY", "")
# Tarayıcıdan doğrudan API'ye erişecek origin'ler (virgülle ayrılmış).
# Gradio frontend istekleri sunucu tarafından attığı için varsayılan boştur.
CORS_ORIGINS: list = _env_list("CORS_ORIGINS")

# ── Sunucu Ayarları ────────────────────────────────────────────────
BACKEND_HOST: str = os.getenv("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT: int = _env_int("BACKEND_PORT", 8000)
BACKEND_RELOAD: bool = _env_bool("BACKEND_RELOAD", False)

# ── Doğrulama ──────────────────────────────────────────────────────
if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY ortam değişkeni tanımlı değil. "
        "Lütfen .env dosyanızı kontrol edin."
    )

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP, CHUNK_SIZE değerinden küçük olmalı.")
