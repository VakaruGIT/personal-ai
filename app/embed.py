"""Embeddings via the local Ollama container, with the model chosen in EMBED_MODEL."""

import logging

import httpx

log = logging.getLogger(__name__)

# nomic-embed-text is trained with task prefixes; documents and queries differ.
# Other models get no prefix.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class EmbedError(Exception):
    pass


class OllamaEmbedder:
    def __init__(self, url: str, model: str, batch_size: int = 16):
        self.url = url.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        nomic = "nomic-embed-text" in model  # also e.g. hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF
        self.doc_prefix = DOC_PREFIX if nomic else ""
        self.query_prefix = QUERY_PREFIX if nomic else ""

    def embed_documents(self, texts: list[str], progress=None) -> list[list[float]]:
        """Embed in batches; `progress(done)` is called after each batch."""
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.doc_prefix + t for t in texts[i:i + self.batch_size]]
            out.extend(self._embed(batch))
            if progress:
                progress(len(out))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        try:
            r = httpx.post(
                f"{self.url}/api/embed",
                json={"model": self.model, "input": inputs, "truncate": True},
                timeout=300,
            )
            if r.status_code == 501:
                raise EmbedError(f"{self.model} can't create embeddings. Set EMBED_MODEL to an "
                                 "embedding model, e.g. nomic-embed-text")
            r.raise_for_status()
            vectors = r.json()["embeddings"]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            raise EmbedError(f"embedding failed: {e}") from e
        if len(vectors) != len(inputs):
            raise EmbedError(f"expected {len(inputs)} embeddings, got {len(vectors)}")
        return vectors

    def ensure_model(self) -> None:
        """Check the embedding model is installed. Nothing is downloaded automatically."""
        r = httpx.get(f"{self.url}/api/tags", timeout=10)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
        if self.model in names or f"{self.model}:latest" in names:
            return
        raise EmbedError(f"embedding model {self.model} is not installed in Ollama. "
                         f"Pull it: docker compose exec ollama ollama pull {self.model}")
