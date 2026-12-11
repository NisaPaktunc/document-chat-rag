"""
genai_client.py — Paylaşılan Google Gen AI istemcisi
=====================================================
Eski `google-generativeai` paketi kullanımdan kaldırıldığı için uygulama
yeni `google-genai` SDK'sını kullanır. Tüm modüller aynı istemciyi
paylaşır; testlerde `set_client()` ile sahte bir istemci verilebilir.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional, TypeVar

from google import genai
from google.genai import errors as genai_errors

from config import GOOGLE_API_KEY

logger = logging.getLogger(__name__)

_client: Optional[genai.Client] = None

T = TypeVar("T")

# ── Retry ayarları ──────────────────────────────────────────────────
MAX_RETRIES: int = 5
BASE_DELAY: float = 1.0
MAX_DELAY: float = 30.0
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def get_client() -> genai.Client:
    """Tekil (singleton) Gen AI istemcisini döndürür."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def set_client(client) -> None:
    """İstemciyi değiştirir (testlerde sahte istemci vermek için)."""
    global _client
    _client = client


def is_retryable(exc: Exception) -> bool:
    """Hatanın geçici olup olmadığını (yeniden denemeye değer mi) belirler."""
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _RETRYABLE_STATUS
    # Ağ kaynaklı hatalar (zaman aşımı, bağlantı kopması)
    name = type(exc).__name__.lower()
    return any(word in name for word in ("timeout", "connect", "network"))


def call_with_retry(
    fn: Callable[[], T],
    what: str,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_DELAY,
) -> T:
    """
    `fn`'i çağırır; geçici hatalarda exponential backoff ile yeniden dener.

    Bekleme süreleri: 1s, 2s, 4s, 8s … (en fazla MAX_DELAY).
    Kalıcı hatalar (ör. geçersiz API anahtarı, bilinmeyen model) hemen
    yukarı fırlatılır.
    """
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if not is_retryable(e) or attempt == max_retries:
                logger.error("%s başarısız (deneme %d/%d): %s", what, attempt, max_retries, e)
                raise
            delay = min(base_delay * (2 ** (attempt - 1)), MAX_DELAY)
            logger.warning(
                "%s geçici hata (deneme %d/%d), %.1fs sonra yeniden denenecek: %s",
                what, attempt, max_retries, delay, e,
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover
