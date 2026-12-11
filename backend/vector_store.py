"""
vector_store.py — Vektör Veritabanı Yönetimi (ChromaDB + Gemini Embedding)
===========================================================================
Gemini embedding modeli ile metin embedding'leri üretir ve ChromaDB'de
kalıcı olarak saklar / sorgular.

Sorumlulukları:
  • google-genai SDK üzerinden embedding vektörleri oluşturmak
  • Geçici API hatalarında exponential backoff ile yeniden denemek
  • ChromaDB koleksiyonunu başlatmak ve kalıcı dizine yazmak
  • Doküman chunk'larını embedding'leri ve metadata'ları ile kaydetmek
  • Kullanıcı sorgusuna en benzer chunk'ları kosinüs benzerliği ile bulmak
  • Doküman bazında listeleme, aktif/pasif yapma ve silme

Sınıf: VectorStore
  add_documents        → Chunk'ları embed edip kaydetme
  similarity_search    → Semantik arama (sorgu → en benzer k chunk)
  get_chunks           → Bir dokümanın (veya tümünün) chunk'larını sırayla getirme
  get_document_list    → Yüklü benzersiz doküman adları
  get_document_details → Doküman adı + aktiflik + chunk sayısı
  set_document_active  → Dokümanı aktif/pasif yapma
  delete_document      → Tek dokümanı silme
  delete_collection    → Tüm koleksiyonu silme
  count                → Toplam chunk sayısı
"""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings
from google.genai import types

from config import (
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    MIN_SIMILARITY,
)
from genai_client import call_with_retry, get_client

# ── Logger ──────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Sabitler ────────────────────────────────────────────────────────
_EMBEDDING_BATCH_SIZE: int = 100    # Gemini API'ye tek istekte gönderilebilecek en fazla metin


# =====================================================================
# EMBEDDING FONKSİYONLARI
# =====================================================================

def _embed(texts: List[str], task_type: str) -> List[List[float]]:
    """Bir metin grubunu embed eder (geçici hatalarda yeniden dener)."""
    def _call():
        return get_client().models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )

    response = call_with_retry(_call, what="Embedding isteği")
    embeddings = [list(e.values) for e in (response.embeddings or [])]
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Embedding API {len(texts)} metin için {len(embeddings)} vektör döndürdü."
        )
    return embeddings


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Metin listesi için doküman embedding'leri üretir.

    Büyük listeler _EMBEDDING_BATCH_SIZE'lık gruplara bölünür.
    Çıktı sırası girdi sırasıyla birebir eşleşir.
    """
    all_embeddings: List[List[float]] = []
    for i in range(0, len(texts), _EMBEDDING_BATCH_SIZE):
        batch = texts[i : i + _EMBEDDING_BATCH_SIZE]
        logger.debug(
            "Embedding batch %d-%d / %d işleniyor…",
            i + 1, i + len(batch), len(texts),
        )
        all_embeddings.extend(_embed(batch, task_type="RETRIEVAL_DOCUMENT"))
    return all_embeddings


def get_query_embedding(query: str) -> List[float]:
    """Arama sorgusu için embedding üretir (task_type=RETRIEVAL_QUERY)."""
    return _embed([query], task_type="RETRIEVAL_QUERY")[0]


def _to_metadata_value(value):
    """ChromaDB metadata'da yalnızca str, int, float, bool kabul eder."""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# =====================================================================
# VectorStore SINIFI
# =====================================================================

class VectorStore:
    """
    ChromaDB üzerinde doküman ekleme, semantik arama ve koleksiyon
    yönetimi işlemlerini saran sınıf.

    Veriler persist_dir altında kalıcı olarak saklanır; uygulama
    yeniden başlatıldığında mevcut veriler korunur.
    """

    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR) -> None:
        logger.info("ChromaDB başlatılıyor: %s", persist_dir)

        # Anonim telemetri kapalı (gizlilik + chromadb 0.6.x'teki log hatası)
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._open_collection()

        logger.info(
            "ChromaDB hazır. Koleksiyon: '%s', mevcut chunk sayısı: %d",
            CHROMA_COLLECTION_NAME, self.collection.count(),
        )

    def _open_collection(self):
        return self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ================================================================
    # 1) DOKÜMAN EKLEME
    # ================================================================

    def add_documents(self, chunks: List[Dict]) -> int:
        """
        Chunk listesini embed eder ve ChromaDB'ye kaydeder.

        Her chunk dict'inde "text" zorunludur; "chunk_id" dışındaki diğer
        tüm alanlar (source, page, chunk_index, active …) metadata olur.

        Returns:
            Eklenen chunk sayısı.
        """
        texts: List[str] = []
        ids: List[str] = []
        metadatas: List[Dict] = []

        for chunk in chunks or []:
            text = chunk.get("text", "")
            if not text or not text.strip():
                continue

            texts.append(text)
            ids.append(chunk.get("chunk_id") or str(uuid.uuid4()))
            metadatas.append({
                key: _to_metadata_value(value)
                for key, value in chunk.items()
                if key not in ("text", "chunk_id") and value is not None
            })

        if not texts:
            logger.warning("add_documents: Geçerli metin içeren chunk yok.")
            return 0

        logger.info("%d chunk için embedding üretiliyor…", len(texts))
        embeddings = get_embeddings(texts)

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info(
            "%d chunk ChromaDB'ye eklendi. Toplam: %d",
            len(texts), self.collection.count(),
        )
        return len(texts)

    def replace_document(self, source: str, chunks: List[Dict]) -> int:
        """
        Aynı adla yüklenmiş eski chunk'ları yenileriyle değiştirir.

        Önce yeni chunk'lar eklenir, sonra eskiler silinir; böylece
        embedding sırasında hata olursa eski doküman kaybolmaz.
        """
        old_ids = self.collection.get(where={"source": source}, include=[]).get("ids") or []
        added = self.add_documents(chunks)
        if old_ids and added:
            self.collection.delete(ids=old_ids)
            logger.info("'%s' yeniden yüklendi: %d eski chunk silindi", source, len(old_ids))
        return added

    # ================================================================
    # 2) SEMANTİK ARAMA
    # ================================================================

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        where: Optional[Dict] = None,
        active_only: bool = True,
        min_similarity: Optional[float] = None,
    ) -> List[Dict]:
        """
        Sorguyu embed eder ve en benzer k chunk'ı döndürür.

        ChromaDB kosinüs mesafesi döndürür (0 = aynı, 2 = zıt); bu,
        0–1 arası benzerlik skoruna çevrilir: 1 - mesafe/2.
        `min_similarity` (varsayılan: config.MIN_SIMILARITY) altındaki
        sonuçlar atılır; böylece ilgisiz sorularda bağlam boş kalır.

        Returns:
            {"text", "metadata", "similarity_score"} dict'leri
            (benzerliğe göre azalan sırada).
        """
        total = self.collection.count()
        if total == 0:
            return []

        threshold = MIN_SIMILARITY if min_similarity is None else min_similarity

        filters: List[Dict] = []
        if where:
            filters.append(where)
        if active_only:
            filters.append({"active": True})

        search_params: Dict = {
            "query_embeddings": [get_query_embedding(query)],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if len(filters) == 1:
            search_params["where"] = filters[0]
        elif len(filters) > 1:
            search_params["where"] = {"$and": filters}

        results = self.collection.query(**search_params)

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        formatted: List[Dict] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            score = 1.0 - (distance / 2.0)
            if score < threshold:
                continue
            formatted.append({
                "text": text,
                "metadata": metadata or {},
                "similarity_score": round(score, 4),
            })

        logger.info(
            "Arama: '%s' → %d/%d sonuç eşiği (%.2f) geçti",
            query[:50], len(formatted), len(documents), threshold,
        )
        return formatted

    # ================================================================
    # 3) CHUNK GETİRME
    # ================================================================

    def get_chunks(
        self,
        source: Optional[str] = None,
        active_only: bool = False,
    ) -> List[Dict]:
        """
        Bir dokümanın (source verilirse) veya tüm dokümanların chunk'larını
        doküman adı ve chunk_index sırasıyla döndürür.
        """
        filters: List[Dict] = []
        if source is not None:
            filters.append({"source": source})
        if active_only:
            filters.append({"active": True})

        params: Dict = {"include": ["documents", "metadatas"]}
        if len(filters) == 1:
            params["where"] = filters[0]
        elif len(filters) > 1:
            params["where"] = {"$and": filters}

        data = self.collection.get(**params)
        chunks = [
            {"text": doc, "metadata": meta or {}}
            for doc, meta in zip(data.get("documents") or [], data.get("metadatas") or [])
        ]
        chunks.sort(key=lambda c: (
            str(c["metadata"].get("source", "")),
            int(c["metadata"].get("chunk_index", 0) or 0),
        ))
        return chunks

    # ================================================================
    # 4) DOKÜMAN LİSTESİ / DURUMU
    # ================================================================

    def get_document_details(self) -> List[Dict]:
        """
        Her doküman için {"name", "active", "chunks"} bilgisini döndürür
        (ada göre sıralı).
        """
        if self.collection.count() == 0:
            return []

        data = self.collection.get(include=["metadatas"])
        details: Dict[str, Dict] = {}
        for meta in data.get("metadatas") or []:
            if not meta or "source" not in meta:
                continue
            name = meta["source"]
            entry = details.setdefault(name, {"name": name, "active": False, "chunks": 0})
            entry["chunks"] += 1
            if meta.get("active", True):
                entry["active"] = True
        return [details[name] for name in sorted(details)]

    def get_document_list(self) -> List[str]:
        """Yüklü benzersiz doküman adlarını alfabetik sırayla döndürür."""
        return [d["name"] for d in self.get_document_details()]

    def set_document_active(self, source: str, active: bool) -> int:
        """Bir dokümanın tüm chunk'larının `active` alanını günceller."""
        data = self.collection.get(where={"source": source}, include=["metadatas"])
        ids = data.get("ids") or []
        if not ids:
            return 0
        metadatas = []
        for meta in data.get("metadatas") or [{}] * len(ids):
            updated = dict(meta or {})
            updated["active"] = active
            metadatas.append(updated)
        self.collection.update(ids=ids, metadatas=metadatas)
        return len(ids)

    # ================================================================
    # 5) SİLME
    # ================================================================

    def delete_document(self, source: str) -> int:
        """Bir dokümana ait tüm chunk'ları siler; silinen sayıyı döndürür."""
        data = self.collection.get(where={"source": source}, include=[])
        ids = data.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
            logger.info("Doküman silindi: '%s' (%d chunk)", source, len(ids))
        return len(ids)

    def delete_collection(self) -> None:
        """Koleksiyonu tamamen siler ve aynı ayarlarla yeniden oluşturur."""
        logger.warning(
            "Koleksiyon siliniyor: '%s' (%d chunk)",
            CHROMA_COLLECTION_NAME, self.collection.count(),
        )
        self.client.delete_collection(CHROMA_COLLECTION_NAME)
        self.collection = self._open_collection()

    def count(self) -> int:
        """Koleksiyondaki toplam chunk sayısı."""
        return self.collection.count()
