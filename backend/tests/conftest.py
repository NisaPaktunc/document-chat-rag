"""
Test yapılandırması.

Gerçek Gemini API'sine istek atılmaz: genai_client.set_client() ile sahte
bir istemci verilir. Embedding'ler kelime torbası (bag-of-words) ile
üretilir; böylece ortak kelime içeren metinler gerçekten "benzer" olur.
"""
import hashlib
import math
import os
import re
import sys
import tempfile
from types import SimpleNamespace

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

# config.py import edilmeden önce ortamı hazırla
os.environ["GOOGLE_API_KEY"] = "test-key"
os.environ["CHROMA_PERSIST_DIR"] = tempfile.mkdtemp(prefix="chroma_test_")
os.environ.pop("API_KEY", None)
os.environ.pop("CORS_ORIGINS", None)

DIM = 128


def fake_embedding(text: str):
    vec = [0.0] * DIM
    for word in re.findall(r"\w+", text.lower()):
        idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeModels:
    def __init__(self):
        self.prompts = []
        self.answer = "Sahte yanıt [Kaynak 1]"

    def embed_content(self, model, contents, config=None):
        if isinstance(contents, str):
            contents = [contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=fake_embedding(c)) for c in contents])

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        return SimpleNamespace(text=self.answer)

    def generate_content_stream(self, model, contents, config=None):
        self.prompts.append(contents)
        for part in ("Sahte ", "akış ", "yanıtı"):
            yield SimpleNamespace(text=part)


@pytest.fixture()
def fake_models():
    import genai_client

    models = FakeModels()
    genai_client.set_client(SimpleNamespace(models=models))
    yield models
    genai_client.set_client(None)


@pytest.fixture()
def client(fake_models):
    from fastapi.testclient import TestClient
    import main

    main.vector_store.delete_collection()
    with TestClient(main.app) as c:
        yield c
    main.vector_store.delete_collection()
