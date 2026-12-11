from document_processor import DocumentProcessor


def test_clean_text_keeps_paragraph_breaks():
    raw = "  Paragraf   bir.\xa0 \n\n\n\n  Paragraf iki.  \n"
    assert DocumentProcessor.clean_text(raw) == "Paragraf bir.\n\nParagraf iki."


def test_clean_text_empty():
    assert DocumentProcessor.clean_text("   \n\n ") == ""


def test_short_text_single_chunk_with_metadata():
    dp = DocumentProcessor(chunk_size=100, chunk_overlap=20)
    chunks = dp.chunk_text("Kısa bir metin.", {"source": "a.txt"})
    assert len(chunks) == 1
    assert chunks[0]["source"] == "a.txt"
    assert chunks[0]["chunk_index"] == 0


def test_chunks_respect_size_and_do_not_start_mid_word():
    dp = DocumentProcessor(chunk_size=200, chunk_overlap=40)
    text = "Bu bir cümledir. " * 100
    chunks = dp.chunk_text(text.strip(), {"source": "a.txt"})
    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        assert len(chunk["text"]) <= 200
        assert chunk["chunk_index"] == i
        assert chunk["text"].startswith("Bu") or chunk["text"].startswith("bir") \
            or chunk["text"].startswith("cümledir")


def test_chunks_overlap():
    dp = DocumentProcessor(chunk_size=200, chunk_overlap=60)
    words = [f"kelime{i}" for i in range(200)]
    chunks = dp.chunk_text(" ".join(words), {})
    first_words = chunks[0]["text"].split()
    second_words = chunks[1]["text"].split()
    assert second_words[0] in first_words  # bir sonraki chunk öncekinin sonundan başlar


def test_paragraph_boundary_preferred():
    dp = DocumentProcessor(chunk_size=120, chunk_overlap=10)
    text = ("a" * 10 + " ") * 7 + "\n\n" + ("b" * 10 + " ") * 7
    chunks = dp.chunk_text(DocumentProcessor.clean_text(text), {})
    assert chunks[0]["text"].endswith("a")


def test_process_txt_file(tmp_path):
    f = tmp_path / "not.txt"
    f.write_text("Yapay zeka.\n\nDerin öğrenme.", encoding="utf-8")
    chunks = DocumentProcessor().process_file(str(f))
    assert len(chunks) == 1
    assert chunks[0]["source"] == "not.txt"
    assert "Derin öğrenme" in chunks[0]["text"]


def test_doc_without_antiword_gives_clear_error(tmp_path, monkeypatch):
    import shutil
    import pytest
    from document_processor import DocumentReadError

    monkeypatch.setattr(shutil, "which", lambda name: None)
    f = tmp_path / "eski.doc"
    f.write_bytes(b"\xd0\xcf\x11\xe0 sahte")
    with pytest.raises(DocumentReadError, match="antiword"):
        DocumentProcessor().process_file(str(f))


def test_process_pdf_with_page_numbers(tmp_path):
    import fitz

    path = tmp_path / "rapor.pdf"
    doc = fitz.open()
    for i in range(1, 3):
        page = doc.new_page()
        page.insert_text((72, 72), f"Sayfa {i} icerigi.")
    doc.save(str(path))
    doc.close()

    chunks = DocumentProcessor().process_file(str(path))
    assert [c["page"] for c in chunks] == [1, 2]
    assert [c["chunk_index"] for c in chunks] == [0, 1]
    assert "Sayfa 2" in chunks[1]["text"]


def test_process_docx(tmp_path):
    from docx import Document

    path = tmp_path / "not.docx"
    d = Document()
    d.add_paragraph("Birinci paragraf.")
    d.add_paragraph("")
    d.add_paragraph("İkinci paragraf.")
    d.save(str(path))

    chunks = DocumentProcessor().process_file(str(path))
    assert len(chunks) == 1
    assert "İkinci paragraf." in chunks[0]["text"]
