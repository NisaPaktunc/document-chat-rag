import main

DOC_AI = (
    "Yapay zeka bilgisayarların insan zekasını taklit etmesidir. "
    "Derin öğrenme yapay zeka alanında makine öğreniminin bir alt dalıdır."
)
DOC_COOK = "Mercimek çorbası için soğan kavrulur, mercimek ve su eklenip kaynatılır."


def upload(client, name, text):
    return client.post("/upload", files=[("files", (name, text.encode("utf-8"), "text/plain"))])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_upload_and_list(client):
    r = upload(client, "ai.txt", DOC_AI)
    assert r.status_code == 200, r.text
    assert r.json()["files_processed"] == 1

    data = client.get("/documents").json()
    assert data["documents"] == ["ai.txt"]
    assert data["details"][0]["active"] is True


def test_reupload_replaces_instead_of_duplicating(client):
    upload(client, "ai.txt", DOC_AI)
    first = client.get("/documents").json()["total_chunks"]
    upload(client, "ai.txt", DOC_AI)
    assert client.get("/documents").json()["total_chunks"] == first


def test_upload_strips_directories_from_filename(client):
    r = upload(client, "../../gizli/ai.txt", DOC_AI)
    assert r.status_code == 200
    assert client.get("/documents").json()["documents"] == ["ai.txt"]


def test_upload_rejects_bad_extension(client):
    r = client.post("/upload", files=[("files", ("x.exe", b"abc", "application/octet-stream"))])
    assert r.status_code == 400


def test_ask_uses_relevant_context(client, fake_models):
    upload(client, "ai.txt", DOC_AI)
    upload(client, "yemek.txt", DOC_COOK)
    r = client.post("/ask", json={"question": "Derin öğrenme nedir yapay zeka", "k": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sources"] == ["ai.txt"]  # ilgisiz doküman eşik altında kalır
    assert "<baglam>" in fake_models.prompts[-1]


def test_ask_irrelevant_question_skips_llm(client, fake_models):
    upload(client, "ai.txt", DOC_AI)
    r = client.post("/ask", json={"question": "futbol maçı skoru", "k": 3})
    assert r.status_code == 200
    assert r.json()["sources"] == []
    assert fake_models.prompts == []


def test_toggle_excludes_document_from_search_and_summary(client, fake_models):
    upload(client, "ai.txt", DOC_AI)
    upload(client, "yemek.txt", DOC_COOK)

    r = client.post("/toggle_document/ai.txt")
    assert r.json()["active"] is False

    r = client.post("/ask", json={"question": "Derin öğrenme yapay zeka", "k": 5})
    assert "ai.txt" not in r.json()["sources"]

    r = client.post("/summarize", json={})
    assert r.status_code == 200
    assert "ai.txt" not in r.json()["summary"]
    assert "Derin öğrenme" not in fake_models.prompts[-1]

    r = client.post("/toggle_document/ai.txt")
    assert r.json()["active"] is True


def test_delete_single_document(client):
    upload(client, "ai.txt", DOC_AI)
    upload(client, "yemek.txt", DOC_COOK)
    r = client.delete("/documents/ai.txt")
    assert r.status_code == 200
    assert client.get("/documents").json()["documents"] == ["yemek.txt"]
    assert client.delete("/documents/ai.txt").status_code == 404


def test_filename_with_spaces_and_unicode(client):
    name = "Rapor Özet 2026.txt"
    upload(client, name, DOC_AI)
    from urllib.parse import quote
    assert client.get(f"/preview/{quote(name)}").status_code == 200
    assert client.delete(f"/documents/{quote(name)}").status_code == 200


def test_chat_returns_history(client):
    upload(client, "ai.txt", DOC_AI)
    r = client.post("/chat", json={
        "question": "Yapay zeka nedir?",
        "history": [{"role": "user", "content": "merhaba"}, {"role": "assistant", "content": "selam"}],
    })
    assert r.status_code == 200, r.text
    assert len(r.json()["history"]) == 4


def test_stream(client):
    upload(client, "ai.txt", DOC_AI)
    r = client.post("/stream", json={"question": "Yapay zeka nedir derin öğrenme"})
    assert r.status_code == 200
    assert r.text.startswith("Sahte akış yanıtı")
    assert "ai.txt" in r.text


def test_suggest_questions(client, fake_models):
    upload(client, "ai.txt", DOC_AI)
    fake_models.answer = "1. Yapay zeka nedir?\n- Derin öğrenme nedir?\n2026'da ne değişti?"
    r = client.post("/suggest_questions", json={"document_name": "ai.txt"})
    assert r.json()["questions"] == ["Yapay zeka nedir?", "Derin öğrenme nedir?", "2026'da ne değişti?"]


def test_preview_in_order(client):
    text = " ".join(f"cümle{i}." for i in range(800))
    upload(client, "uzun.txt", text)
    preview = client.get("/preview/uzun.txt").json()["preview"]
    assert preview.startswith("cümle0.")


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "gizli")
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "yanlis"}).status_code == 401
    assert client.get("/documents", headers={"X-API-Key": "gizli"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_errors_do_not_leak_details(client, fake_models):
    upload(client, "ai.txt", DOC_AI)

    def boom(**kwargs):
        raise RuntimeError("gizli-ic-detay")

    fake_models.generate_content = boom
    r = client.post("/ask", json={"question": "Yapay zeka nedir derin öğrenme"})
    assert r.status_code == 500
    assert "gizli-ic-detay" not in r.text


def test_debug_endpoint_removed(client):
    assert client.get("/debug").status_code == 404
