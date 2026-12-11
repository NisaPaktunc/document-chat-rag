"""
main.py — FastAPI Ana Uygulama
================================
REST API endpoint'lerini tanımlar. Doküman yükleme, soru-cevap (RAG),
doküman özetleme, streaming ve sohbet işlevlerini HTTP üzerinden sunar.

Endpoint'ler:
  POST   /upload                      → Birden fazla dosya yükleme (TXT, PDF, DOC, DOCX)
  POST   /ask                         → Soru-cevap (RAG zinciri ile)
  POST   /chat                        → Sohbet geçmişi ile soru-cevap
  POST   /summarize                   → Doküman özetleme (belirli veya tüm aktif dokümanlar)
  POST   /stream                      → Streaming yanıt (düz metin, parça parça)
  POST   /suggest_questions           → Doküman için soru önerileri
  GET    /documents                   → Yüklü doküman listesi (+ aktiflik durumu)
  DELETE /documents                   → Tüm koleksiyonu silme
  DELETE /documents/{filename}        → Tek dokümanı silme
  POST   /toggle_document/{filename}  → Dokümanı aktif/pasif yapma
  GET    /preview/{filename}          → Doküman önizlemesi
  GET    /health                      → Sistem sağlık kontrolü (kimlik doğrulamasız)

Notlar:
  • Endpoint'ler bilinçli olarak `async def` DEĞİL, düz `def` olarak
    tanımlıdır. Gemini ve ChromaDB çağrıları engelleyici (blocking)
    olduğundan FastAPI bunları thread pool'da çalıştırır; böylece uzun
    bir istek diğer istekleri kilitlemez.
  • API_KEY ortam değişkeni tanımlıysa /health dışındaki her istek
    "X-API-Key" başlığını gerektirir.
"""

from __future__ import annotations

import logging
import os
import secrets
import shutil
import tempfile
import time
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import (
    API_KEY,
    BACKEND_HOST,
    BACKEND_PORT,
    BACKEND_RELOAD,
    CORS_ORIGINS,
    MAX_FILE_SIZE_MB,
)
from document_processor import DocumentProcessor, DocumentReadError, SUPPORTED_EXTENSIONS
from rag_chain import RAGChain
from vector_store import VectorStore

# ── Loglama ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ── Sabitler ────────────────────────────────────────────────────────
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS: set = set(SUPPORTED_EXTENSIONS)
NO_DOCUMENTS_MESSAGE = "Henüz hiç doküman yüklenmemiş. Önce /upload ile doküman yükleyin."


# ── Kimlik Doğrulama ────────────────────────────────────────────────

def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """API_KEY tanımlıysa X-API-Key başlığını doğrular."""
    if not API_KEY:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik API anahtarı (X-API-Key).")


# ── FastAPI Uygulaması ──────────────────────────────────────────────

app = FastAPI(
    title="Document Chat — RAG API",
    description=(
        "TXT, PDF, DOC ve DOCX dokümanlarınızı yükleyin ve "
        "içerikleri hakkında Türkçe sorular sorun. "
        "Yanıtlar Google Gemini tarafından, dokümanlarınızdaki "
        "bilgilere dayanarak üretilir."
    ),
    version="3.1.0",
)

# Gradio frontend backend'e sunucu tarafından bağlandığı için CORS
# gerekmez. Tarayıcıdan doğrudan erişim gerekiyorsa CORS_ORIGINS ile
# izin verilen origin'ler açıkça listelenir.
if CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

if not API_KEY:
    logger.warning(
        "API_KEY tanımlı değil — API kimlik doğrulamasız çalışıyor. "
        "Sunucuyu herkese açık bir ağda çalıştırmadan önce API_KEY belirleyin."
    )

# ── Uygulama Durumu (Singleton) ────────────────────────────────────
doc_processor = DocumentProcessor()
vector_store = VectorStore()
rag_chain = RAGChain(vector_store=vector_store)

_start_time = time.time()

auth = [Depends(require_api_key)]


# =====================================================================
# PYDANTIC MODELLERİ
# =====================================================================

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="Sorulacak soru")
    k: int = Field(default=5, ge=1, le=20, description="Getirilecek chunk sayısı")


class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    chunks_used: int


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list)
    k: int = Field(default=5, ge=1, le=20)


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    history: List[dict]


class SummarizeRequest(BaseModel):
    document_name: Optional[str] = Field(
        default=None,
        description="Özetlenecek doküman adı. Boş bırakılırsa tüm aktif dokümanlar özetlenir.",
    )


class SuggestRequest(BaseModel):
    document_name: str = Field(..., min_length=1)


class UploadResponse(BaseModel):
    status: str
    files_processed: int
    chunks_added: int
    errors: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    total_documents: int
    total_chunks: int
    uptime_seconds: float


# =====================================================================
# YARDIMCI FONKSİYONLAR
# =====================================================================

def _safe_filename(filename: Optional[str]) -> str:
    """Dosya adından dizin kısmını atar (ör. '../../x.pdf' → 'x.pdf')."""
    name = os.path.basename((filename or "").replace("\\", "/")).strip()
    return name or "bilinmeyen_dosya"


def _validate_file(file: UploadFile, filename: str) -> str:
    """Uzantı ve boyut doğrulaması yapar; uzantıyı döndürür."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Desteklenmeyen dosya formatı: '{ext}'. "
                f"Kabul edilen formatlar: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )

    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Dosya boyutu çok büyük: {file_size / (1024 * 1024):.1f} MB. "
                f"Maksimum dosya boyutu: {MAX_FILE_SIZE_MB} MB."
            ),
        )
    if file_size == 0:
        raise HTTPException(status_code=400, detail="Dosya boş.")
    return ext


def _save_temp_file(file: UploadFile, ext: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        return tmp.name


def _cleanup_temp_files(paths: List[str]) -> None:
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.unlink(path)
        except OSError as e:
            logger.warning("Geçici dosya silinemedi: %s — %s", path, e)


def _require_documents() -> None:
    if vector_store.count() == 0:
        raise HTTPException(status_code=400, detail=NO_DOCUMENTS_MESSAGE)


def _require_document(filename: str) -> None:
    if filename not in vector_store.get_document_list():
        raise HTTPException(status_code=404, detail=f"'{filename}' adlı doküman bulunamadı.")


def _server_error(action: str, exc: Exception) -> HTTPException:
    """Hatayı ayrıntısıyla loglar; istemciye genel bir mesaj döndürür."""
    logger.error("%s hatası: %s", action, exc, exc_info=True)
    return HTTPException(
        status_code=500,
        detail=f"{action} sırasında bir hata oluştu. Ayrıntılar sunucu loglarında.",
    )


# =====================================================================
# ENDPOINT'LER
# =====================================================================

@app.post("/upload", response_model=UploadResponse, tags=["Doküman"],
          summary="Birden fazla dosya yükle", dependencies=auth)
def upload_documents(files: List[UploadFile] = File(...)):
    """
    Dosyaları doğrular, işler ve vektör veritabanına kaydeder.

    Aynı adla daha önce yüklenmiş bir doküman varsa yenisiyle
    değiştirilir (mükerrer chunk oluşmaz).
    """
    if not files:
        raise HTTPException(status_code=400, detail="En az bir dosya yüklemelisiniz.")

    logger.info("Dosya yükleme başlatıldı: %d dosya", len(files))

    temp_paths: List[str] = []
    total_chunks_added = 0
    files_processed = 0
    errors: List[str] = []

    try:
        for file in files:
            filename = _safe_filename(file.filename)

            try:
                ext = _validate_file(file, filename)
            except HTTPException as e:
                errors.append(f"'{filename}': {e.detail}")
                logger.warning("Dosya reddedildi — %s: %s", filename, e.detail)
                continue

            try:
                tmp_path = _save_temp_file(file, ext)
                temp_paths.append(tmp_path)

                chunks = doc_processor.process_file(tmp_path)
                if not chunks:
                    errors.append(f"'{filename}': Dosyadan metin çıkarılamadı.")
                    continue

                for chunk in chunks:
                    chunk["source"] = filename
                    chunk["active"] = True

                added = vector_store.replace_document(filename, chunks)
                total_chunks_added += added
                files_processed += 1
                logger.info("✅ '%s' işlendi: %d chunk eklendi", filename, added)
            except DocumentReadError as e:
                errors.append(f"'{filename}': {e}")
                logger.warning("Okuma hatası — %s: %s", filename, e)
            except Exception as e:
                errors.append(f"'{filename}': İşlenirken bir hata oluştu.")
                logger.error("İşleme hatası — %s: %s", filename, e, exc_info=True)
    finally:
        _cleanup_temp_files(temp_paths)

    if files_processed == 0 and errors:
        raise HTTPException(
            status_code=400,
            detail=f"Hiçbir dosya işlenemedi. Hatalar: {'; '.join(errors)}",
        )

    return UploadResponse(
        status="success" if not errors else "partial",
        files_processed=files_processed,
        chunks_added=total_chunks_added,
        errors=errors,
    )


@app.post("/ask", response_model=AskResponse, tags=["RAG"],
          summary="Soru sor (RAG)", dependencies=auth)
def ask_question(request: AskRequest):
    """Aktif dokümanlarda semantik arama yapar ve Gemini ile yanıtlar."""
    _require_documents()
    logger.info("Soru alındı: '%s' (k=%d)", request.question[:80], request.k)
    try:
        chunks = vector_store.similarity_search(query=request.question, k=request.k)
        result = rag_chain.generate_answer(request.question, chunks)
    except Exception as e:
        raise _server_error("Yanıt üretimi", e)
    return AskResponse(answer=result["answer"], sources=result["sources"], chunks_used=len(chunks))


@app.post("/chat", response_model=ChatResponse, tags=["RAG"],
          summary="Sohbet geçmişi ile soru sor", dependencies=auth)
def chat_with_history(request: ChatRequest):
    """Sohbet geçmişini dikkate alarak soruyu yanıtlar."""
    _require_documents()
    history = [m.model_dump() for m in request.history]
    try:
        chunks = vector_store.similarity_search(query=request.question, k=request.k)
        result = rag_chain.chat_with_history(request.question, history, chunks)
    except Exception as e:
        raise _server_error("Sohbet yanıtı", e)
    return ChatResponse(**result)


@app.post("/summarize", tags=["RAG"], summary="Doküman özetle", dependencies=auth)
def summarize_document(request: SummarizeRequest):
    """
    `document_name` verilirse o dokümanı (pasif olsa bile), verilmezse
    tüm **aktif** dokümanları özetler.
    """
    _require_documents()
    if request.document_name:
        _require_document(request.document_name)
        chunks = vector_store.get_chunks(source=request.document_name)
    else:
        chunks = vector_store.get_chunks(active_only=True)

    if not chunks:
        raise HTTPException(status_code=404, detail="Özetlenecek aktif doküman bulunamadı.")

    try:
        return {"summary": rag_chain.summarize_document(chunks)}
    except Exception as e:
        raise _server_error("Özetleme", e)


@app.post("/stream", tags=["RAG"], summary="Streaming yanıt", dependencies=auth)
def stream_answer(request: AskRequest):
    """
    Yanıtı parça parça düz metin olarak döndürür (`text/plain`,
    chunked transfer). İstemci yanıtı okudukça görüntüleyebilir.
    """
    _require_documents()
    try:
        chunks = vector_store.similarity_search(query=request.question, k=request.k)
    except Exception as e:
        raise _server_error("Arama", e)
    return StreamingResponse(
        rag_chain.stream_answer(request.question, chunks),
        media_type="text/plain; charset=utf-8",
    )


@app.post("/suggest_questions", tags=["RAG"],
          summary="Doküman için soru önerileri üret", dependencies=auth)
def suggest_questions(request: SuggestRequest):
    """Seçilen dokümanın içeriğinden 3 örnek soru üretir."""
    _require_document(request.document_name)
    chunks = vector_store.get_chunks(source=request.document_name)
    try:
        questions = rag_chain.suggest_questions(chunks)
    except Exception as e:
        raise _server_error("Soru önerisi", e)
    return {"questions": questions, "document_name": request.document_name}


@app.get("/documents", tags=["Doküman"], summary="Yüklü doküman listesi", dependencies=auth)
def list_documents():
    """Doküman adlarını ve her birinin aktiflik/chunk bilgisini döndürür."""
    details = vector_store.get_document_details()
    return {
        "documents": [d["name"] for d in details],
        "details": details,
        "total_documents": len(details),
        "total_chunks": vector_store.count(),
    }


@app.delete("/documents", tags=["Doküman"], summary="Tüm dokümanları sil", dependencies=auth)
def delete_all_documents():
    """Tüm dokümanları ve chunk'ları kalıcı olarak siler. ⚠️ Geri alınamaz!"""
    chunk_count = vector_store.count()
    doc_count = len(vector_store.get_document_list())
    vector_store.delete_collection()
    logger.warning("🗑️ Koleksiyon silindi: %d doküman, %d chunk", doc_count, chunk_count)
    return {
        "status": "success",
        "message": "Tüm dokümanlar başarıyla silindi.",
        "deleted_documents": doc_count,
        "deleted_chunks": chunk_count,
    }


@app.delete("/documents/{filename}", tags=["Doküman"],
            summary="Tek dokümanı sil", dependencies=auth)
def delete_document(filename: str):
    """Bir dokümanın tüm chunk'larını kalıcı olarak siler."""
    _require_document(filename)
    deleted = vector_store.delete_document(filename)
    return {
        "status": "success",
        "filename": filename,
        "deleted_chunks": deleted,
        "message": f"'{filename}' silindi.",
    }


@app.post("/toggle_document/{filename}", tags=["Doküman"],
          summary="Dokümanı aktif/pasif yap", dependencies=auth)
def toggle_document(filename: str):
    """Dokümanın aktiflik durumunu tersine çevirir. Pasif dokümanlar aramaya katılmaz."""
    details = {d["name"]: d for d in vector_store.get_document_details()}
    if filename not in details:
        raise HTTPException(status_code=404, detail=f"'{filename}' adlı doküman bulunamadı.")

    new_active = not details[filename]["active"]
    vector_store.set_document_active(filename, new_active)
    status_text = "aktif" if new_active else "pasif"
    logger.info("Doküman %s yapıldı: %s", status_text, filename)
    return {
        "status": "success",
        "filename": filename,
        "active": new_active,
        "message": f"'{filename}' artık {status_text}.",
    }


@app.get("/preview/{filename}", tags=["Doküman"], summary="Doküman önizlemesi", dependencies=auth)
def preview_document(filename: str):
    """Dokümanın ilk 5000 karakterini döndürür."""
    _require_document(filename)
    chunks = vector_store.get_chunks(source=filename)
    full_text = "\n\n".join(c["text"] for c in chunks if c.get("text"))
    return {
        "filename": filename,
        "preview": full_text[:5000],
        "total_chars": len(full_text),
        "truncated": len(full_text) > 5000,
    }


@app.get("/health", response_model=HealthResponse, tags=["Sistem"], summary="Sağlık kontrolü")
def health_check(response: Response):
    """
    API ve veritabanı bağlantısının durumunu döndürür (kimlik doğrulama
    gerektirmez). Sorun varsa 503 döner; Docker healthcheck bunu algılar.
    """
    try:
        total_chunks = vector_store.count()
        total_documents = len(vector_store.get_document_list())
        status = "healthy"
    except Exception as e:
        logger.error("Sağlık kontrolü başarısız: %s", e)
        status, total_chunks, total_documents = "unhealthy", 0, 0
        response.status_code = 503

    return HealthResponse(
        status=status,
        total_documents=total_documents,
        total_chunks=total_chunks,
        uptime_seconds=round(time.time() - _start_time, 2),
    )


# =====================================================================
# UYGULAMA BAŞLATMA
# =====================================================================

if __name__ == "__main__":
    import uvicorn

    logger.info("🚀 Document Chat API başlatılıyor: http://%s:%d", BACKEND_HOST, BACKEND_PORT)
    uvicorn.run("main:app", host=BACKEND_HOST, port=BACKEND_PORT, reload=BACKEND_RELOAD)
