"""
smoke_test.py — Çalışan bir backend'e karşı uçtan uca duman testi.

Gerçek Gemini API'sini kullanır (GOOGLE_API_KEY gerekir). Birim testleri
için backend/tests klasöründeki pytest testlerine bakın.

Kullanım:
    python scripts/smoke_test.py                       # http://localhost:8000
    BACKEND_URL=http://host:8000 API_KEY=... python scripts/smoke_test.py
"""
import os
import sys
from pathlib import Path

import httpx

BASE = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
HEADERS = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}
TIMEOUT = 120.0
DOC = Path(__file__).with_name("test_doc.txt")


def check(r: httpx.Response, step: str) -> dict:
    print(f"{step}: HTTP {r.status_code}")
    if r.status_code != 200:
        print(f"  HATA: {r.text[:500]}")
        sys.exit(1)
    return r.json()


def main():
    with httpx.Client(base_url=BASE, headers=HEADERS, timeout=TIMEOUT) as client:
        print("=== DOSYA YÜKLEME ===")
        with DOC.open("rb") as f:
            data = check(client.post("/upload", files=[("files", (DOC.name, f))]), "upload")
        print(f"  {data}")

        print("\n=== DOKÜMAN LİSTESİ ===")
        print(f"  {check(client.get('/documents'), 'documents')['details']}")

        print("\n=== SORU-CEVAP (RAG) ===")
        data = check(client.post("/ask", json={"question": "Yapay zeka nedir?", "k": 3}), "ask")
        answer = data["answer"]
        print(f"  Cevap: {answer[:500]}\n  Kaynaklar: {data['sources']}")

        print("\n=== DOKÜMAN ÖZETLEME ===")
        data = check(client.post("/summarize", json={"document_name": DOC.name}), "summarize")
        print(f"  {data['summary'][:500]}")

        print("\n=== SOHBET GEÇMİŞİ İLE SORU ===")
        history = [
            {"role": "user", "content": "Yapay zeka nedir?"},
            {"role": "assistant", "content": answer[:200]},
        ]
        data = check(client.post("/chat", json={
            "question": "Derin öğrenme ile farkı nedir?", "history": history, "k": 3,
        }), "chat")
        print(f"  {data['answer'][:500]}")

        print("\n=== SAĞLIK KONTROLÜ ===")
        print(f"  {check(client.get('/health'), 'health')}")

    print("\n✅ TÜM ADIMLAR BAŞARILI!")


if __name__ == "__main__":
    main()
