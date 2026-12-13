import hashlib
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.config import load_settings
from app.db import Database
from app.library import Library
from app.main import create_app
from app.vectors import VectorStore

DIM = 8


class FakeEmbedder:
    """Deterministic vectors from a hash; counts calls."""

    def __init__(self):
        self.calls = 0
        self.fail = False

    def _vec(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in h[:DIM]]

    def embed_documents(self, texts, progress=None, cancelled=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("embedder down")
        if progress:
            progress(len(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def ensure_model(self):
        pass


@pytest.fixture
def settings(tmp_path):
    return replace(load_settings(), data_dir=tmp_path, embed_model="test-embed", embed_dim=DIM,
                   allowed_hosts=frozenset({"testserver", "localhost"}),
                   max_chunk_chars=200, overlap_chars=20, max_upload_bytes=1024 * 1024)


@pytest.fixture
def library(settings):
    db = Database(settings.db_path)
    vectors = VectorStore(QdrantClient(":memory:"), DIM)
    return Library(settings, db, vectors, FakeEmbedder(), run_inline=True)


class FakeLLM:
    def __init__(self):
        self.online = True
        self.calls = []
        self.reply = ["Hello", " there"]
        self.fail_after = None

    def models(self):
        return ["qwen3:4b", "small:4b"] if self.online else None

    def stream(self, model, messages, options, think):
        from app.llm import LLMError
        self.calls.append({"model": model, "messages": messages, "options": options, "think": think})
        if not self.online:
            raise LLMError("model offline: cannot reach Ollama")
        if think:
            yield {"thinking": "hmm"}
        for i, piece in enumerate(self.reply):
            if self.fail_after is not None and i >= self.fail_after:
                raise LLMError("connection dropped")
            yield {"content": piece}
        yield {"done": True, "eval_count": 10, "eval_duration": 1_000_000_000}


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(settings, library, llm):
    with TestClient(create_app(settings, library=library, llm=llm)) as c:
        yield c


def make_pdf(pages: list[str]) -> bytes:
    """Minimal valid PDF with one text line per page (Helvetica)."""
    objs: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + 2 * n
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 700 Td ({safe}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
