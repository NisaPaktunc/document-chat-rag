import importlib


def test_persist_dir_from_env(monkeypatch, tmp_path):
    import config
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "db"))
    monkeypatch.setenv("CHUNK_SIZE", "1000")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "5")
    try:
        cfg = importlib.reload(config)
        assert cfg.CHROMA_PERSIST_DIR == str((tmp_path / "db").resolve())
        assert cfg.CHUNK_SIZE == 1000
        assert cfg.CHUNK_OVERLAP == 100
        assert cfg.MAX_FILE_SIZE_MB == 5
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_retry_only_on_transient_errors(monkeypatch):
    import pytest
    import genai_client
    from google.genai import errors

    monkeypatch.setattr(genai_client.time, "sleep", lambda s: None)

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise errors.ServerError(503, {"error": {"message": "unavailable"}})
        return "ok"

    assert genai_client.call_with_retry(flaky, "test") == "ok"
    assert calls["n"] == 3

    def permanent():
        calls["n"] += 1
        raise errors.ClientError(400, {"error": {"message": "bad"}})

    calls["n"] = 0
    with pytest.raises(errors.ClientError):
        genai_client.call_with_retry(permanent, "test")
    assert calls["n"] == 1
