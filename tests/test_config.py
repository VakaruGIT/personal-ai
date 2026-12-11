import pytest

from app.config import load_settings


def test_models_from_env(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "llama3.2:3b")
    monkeypatch.setenv("EMBED_MODEL", "mxbai-embed-large")
    monkeypatch.setenv("EMBED_DIM", "1024")
    s = load_settings()
    assert (s.chat_model, s.embed_model, s.embed_dim) == ("llama3.2:3b", "mxbai-embed-large", 1024)


def test_no_default_models(monkeypatch):
    for k in ("CHAT_MODEL", "EMBED_MODEL", "EMBED_DIM"):
        monkeypatch.delenv(k, raising=False)
    s = load_settings()
    assert (s.chat_model, s.embed_model, s.embed_dim) == ("", "", 0)


def test_prefixes_only_for_nomic():
    from app.embed import OllamaEmbedder
    assert OllamaEmbedder("http://x", "nomic-embed-text").query_prefix == "search_query: "
    assert OllamaEmbedder("http://x", "nomic-embed-text:v1.5").doc_prefix == "search_document: "
    assert OllamaEmbedder("http://x", "bge-m3").query_prefix == ""


def test_missing_embed_model_is_reported_not_pulled(monkeypatch):
    import httpx

    from app.embed import EmbedError, OllamaEmbedder

    class R:
        def raise_for_status(self): pass
        def json(self): return {"models": [{"name": "other:latest"}]}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: R())
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("must not pull"))
    with pytest.raises(EmbedError, match="ollama pull bge-m3"):
        OllamaEmbedder("http://x", "bge-m3").ensure_model()


def test_unconfigured_embedding_blocks_prepare(library):
    from dataclasses import replace

    from app.library import LibraryError
    library.s = replace(library.s, embed_model="")
    with pytest.raises(LibraryError, match="EMBED_MODEL"):
        library.prepare()


def test_prefixes_for_namespaced_nomic():
    from app.embed import OllamaEmbedder
    assert OllamaEmbedder("http://x", "hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF").doc_prefix


def test_chat_model_as_embedder_gives_clear_error(monkeypatch):
    import httpx

    from app.embed import EmbedError, OllamaEmbedder

    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(
        501, request=httpx.Request("POST", "http://x/api/embed")))
    with pytest.raises(EmbedError, match="can't create embeddings"):
        OllamaEmbedder("http://x", "qwen2.5-coder:7b").embed_query("hi")
