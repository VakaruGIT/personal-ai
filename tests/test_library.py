import pytest

from app.library import FileMeta, LibraryError, parse_tags
from tests.conftest import make_pdf

MD = b"# Intro\nSome notes about gradient descent.\n## Step size\nLearning rate matters.\n"


def meta(cid, name="notes", tags=("ml",)):
    return FileMeta(name=name, collection_id=cid, tags=list(tags))


def payloads(library, file_id):
    from qdrant_client import models
    pts, _ = library.vectors.client.scroll(
        "chunks", scroll_filter=models.Filter(must=[models.FieldCondition(
            key="file_id", match=models.MatchValue(value=file_id))]), limit=1000)
    return [p.payload for p in pts]


def test_parse_tags():
    assert parse_tags(" ML, exam ,ml,, Week  3 ") == ["ml", "exam", "week 3"]


def test_collection_crud(library):
    cid = library.create_collection("ML1", "lectures")
    with pytest.raises(LibraryError):
        library.create_collection("ml1")  # case-insensitive unique
    library.update_collection(cid, "ML 1", "x")
    assert library.collection(cid)["name"] == "ML 1"


def test_upload_markdown_indexes(library):
    cid = library.create_collection("ML1")
    fid = library.add_file(meta(cid), "notes.md", MD)
    f = library.file(fid)
    assert f["status"] == "ready"
    assert f["chunk_count"] == 2
    ps = payloads(library, fid)
    assert {p["heading"] for p in ps} == {"Intro", "Intro > Step size"}
    assert all(p["collection_id"] == cid and p["tags"] == ["ml"] for p in ps)


def test_upload_pdf_pages(library):
    cid = library.create_collection("ML1")
    fid = library.add_file(meta(cid), "slides.pdf", make_pdf(["page one words", "page two words"]))
    assert library.file(fid)["status"] == "ready"
    assert sorted(p["page"] for p in payloads(library, fid)) == [1, 2]


def test_pdf_without_text(library):
    cid = library.create_collection("ML1")
    fid = library.add_file(meta(cid), "scan.pdf", make_pdf([""]))
    assert library.file(fid)["status"] == "no_text"


def test_rejects_bad_files(library):
    cid = library.create_collection("ML1")
    with pytest.raises(LibraryError, match="only .md and .pdf"):
        library.add_file(meta(cid), "x.docx", b"data")
    with pytest.raises(LibraryError, match="not a PDF"):
        library.add_file(meta(cid), "x.pdf", b"hello")
    with pytest.raises(LibraryError, match="empty"):
        library.add_file(meta(cid), "x.md", b"")
    with pytest.raises(LibraryError, match="larger"):
        library.add_file(meta(cid), "x.md", b"a" * (library.s.max_upload_bytes + 1))
    with pytest.raises(LibraryError, match="name is required"):
        library.add_file(meta(cid, name=" "), "x.md", b"a")


def test_duplicate_rejected(library):
    cid = library.create_collection("ML1")
    library.add_file(meta(cid), "a.md", MD)
    with pytest.raises(LibraryError, match="duplicate"):
        library.add_file(meta(cid, name="again"), "b.md", MD)


def test_update_meta_moves_payload_without_reembedding(library):
    a = library.create_collection("A")
    b = library.create_collection("B")
    fid = library.add_file(meta(a), "n.md", MD)
    calls = library.embedder.calls
    library.update_meta(fid, FileMeta(name="renamed", collection_id=b, tags=["x", "y"]))
    assert library.embedder.calls == calls
    ps = payloads(library, fid)
    assert all(p["collection_id"] == b and p["tags"] == ["x", "y"] and p["file_name"] == "renamed"
               for p in ps)


def test_replace_and_edit_markdown_reindexes(library):
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    library.save_markdown(fid, "# Only\none section\n")
    assert library.file(fid)["chunk_count"] == 1
    assert library.read_markdown(fid) == "# Only\none section\n"
    library.replace_file(fid, "n.pdf", make_pdf(["now this file is a pdf document"]))
    f = library.file(fid)
    assert f["kind"] == "pdf" and f["status"] == "ready"
    assert not (library.s.files_dir / f"{fid}.md").exists()
    with pytest.raises(LibraryError):
        library.read_markdown(fid)


def test_embed_failure_marks_error_and_keeps_old_chunks(library):
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    library.embedder.fail = True
    library.reindex(fid)
    f = library.file(fid)
    assert f["status"] == "error" and "embedder down" in f["error"]
    assert len(payloads(library, fid)) == 2  # old vectors untouched


def test_index_discards_result_if_file_replaced_meanwhile(library, monkeypatch):
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    real = library.embedder.embed_documents

    def replace_during_embed(texts, progress=None, cancelled=None):
        library.db.run("UPDATE files SET sha256='changed', status='pending' WHERE id=?", fid)
        return real(texts)

    monkeypatch.setattr(library.embedder, "embed_documents", replace_during_embed)
    library.db.run("UPDATE files SET status='pending' WHERE id=?", fid)
    library.index_file(fid)
    assert library.file(fid)["status"] == "pending"  # untouched, newer job owns it


def test_delete_file(library):
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    library.delete_file(fid)
    assert payloads(library, fid) == []
    assert not (library.s.files_dir / f"{fid}.md").exists()


def test_delete_collection_move_or_delete(library):
    a = library.create_collection("A")
    b = library.create_collection("B")
    f1 = library.add_file(meta(a), "1.md", MD)
    with pytest.raises(LibraryError, match="confirm"):
        library.delete_collection(a, "a", None)
    library.delete_collection(a, "A", move_to=b)
    assert library.file(f1)["collection_id"] == b
    assert all(p["collection_id"] == b for p in payloads(library, f1))
    library.delete_collection(b, "B", move_to=None)
    assert payloads(library, f1) == []
    with pytest.raises(LibraryError):
        library.file(f1)


def test_failed_reindex_keeps_previous_chunks_and_count(library):
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    library.embedder.fail = True
    library.reindex(fid)
    assert library.file(fid)["chunk_count"] == 2


def test_partial_upsert_failure_rolls_back_new_generation(library, monkeypatch):
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    old = {p["gen"] for p in payloads(library, fid)}
    real = library.vectors.client.upsert
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        real(*a, **kw)          # first batch lands...
        raise RuntimeError("qdrant timeout")  # ...then the call "fails"

    monkeypatch.setattr(library.vectors.client, "upsert", flaky)
    library.save_markdown(fid, "# New\ncompletely different text\n")
    assert library.file(fid)["status"] == "error"
    assert {p["gen"] for p in payloads(library, fid)} == old  # only the old generation left


def test_update_meta_qdrant_down_changes_nothing(library, monkeypatch):
    a = library.create_collection("A")
    b = library.create_collection("B")
    fid = library.add_file(meta(a), "n.md", MD)

    def down(*a, **kw):
        raise ConnectionError("down")

    monkeypatch.setattr(library.vectors.client, "set_payload", down)
    with pytest.raises(LibraryError, match="vector store unavailable"):
        library.update_meta(fid, FileMeta(name="x", collection_id=b, tags=[]))
    assert library.file(fid)["collection_id"] == a


def test_prepare_reindexes_everything_when_model_changes(library):
    from dataclasses import replace
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    library.embedder.ensure_model = lambda: None
    library.prepare()
    calls = library.embedder.calls
    library.prepare()  # same model: nothing to do
    assert library.embedder.calls == calls
    library.s = replace(library.s, embed_model="other-model")
    library.prepare()
    assert library.embedder.calls == calls + 1
    assert library.file(fid)["status"] == "ready"


def test_dim_change_recreates_collection(library):
    from app.vectors import VectorStore
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    other = VectorStore(library.vectors.client, 4)
    assert other.ensure(recreate_ok=True) is True
    assert library.vectors.client.get_collection("chunks").config.params.vectors["dense"].size == 4
    assert payloads(library, fid) == []


def test_old_layout_without_keywords_is_recreated(library):
    from qdrant_client import models

    from app.vectors import NAME, VectorStore
    client = library.vectors.client
    client.delete_collection(NAME)
    client.create_collection(NAME, vectors_config=models.VectorParams(
        size=library.vectors.dim, distance=models.Distance.COSINE))
    store = VectorStore(client, library.vectors.dim)
    assert store.ensure(recreate_ok=True) is True
    assert "keywords" in client.get_collection(NAME).config.params.sparse_vectors


def test_hybrid_search_finds_exact_term(library):
    """A rare code word is found by keywords even when the dense score is mediocre."""
    cid = library.create_collection("A")
    library.add_file(meta(cid, name="a"), "a.md", b"# Alpha\n\nThe part number is QX-7731 for the pump.\n")
    library.add_file(meta(cid, name="b"), "b.md", b"# Beta\n\nGeneral notes about pumps and valves.\n")
    vec = library.embedder.embed_query("QX-7731")
    hits = library.vectors.search(vec, "which pump is QX-7731", limit=5, cutoff=0.0)
    assert hits and hits[0].payload["file_name"] == "a"
    assert all(-1.0 <= h.score <= 1.0 for h in hits)
    assert all(h.vector is None for h in hits)


def test_progress_tracked_while_embedding(library, monkeypatch):
    cid = library.create_collection("A")
    seen = []
    real = library.embedder.embed_documents

    def watch(texts, progress=None, cancelled=None):
        out = real(texts, progress)
        seen.append(library.progress(fid_box[0]))
        return out

    fid_box = [None]
    monkeypatch.setattr(library.embedder, "embed_documents", watch)
    library.run_inline = False  # add without indexing, then index by hand
    fid_box[0] = library.add_file(meta(cid), "n.md", MD)
    library.index_file(fid_box[0])
    assert seen[0]["done"] == seen[0]["total"] > 0 and seen[0]["elapsed"] >= 0
    after = library.progress(fid_box[0])
    assert set(after) == {"took"} and after["took"] >= 0
    assert library.progress(999) == {}


def test_prepare_reindexes_when_collection_was_recreated_elsewhere(library):
    from app.vectors import NAME
    cid = library.create_collection("A")
    fid = library.add_file(meta(cid), "n.md", MD)
    library.embedder.ensure_model = lambda: None
    library.prepare()
    library.vectors.client.delete_collection(NAME)
    library.vectors._ready = False
    library.vectors.ensure()  # e.g. a search during warm-up recreated it first
    library.prepare()
    assert payloads(library, fid) != []


def test_wrong_embed_dim_is_reported_and_index_kept(library):
    from dataclasses import replace

    from app.library import LibraryError
    library.prepare()
    library.vectors._ready = False
    library.s = replace(library.s, embed_dim=library.s.embed_dim + 1)
    with pytest.raises(LibraryError, match="EMBED_DIM"):
        library.prepare()
    assert library.vectors.client.collection_exists("chunks")


def test_vector_calls_never_drop_collection_with_other_layout(library):
    from app.vectors import VectorStore
    library.prepare()
    other = VectorStore(library.vectors.client, library.vectors.dim + 1)
    with pytest.raises(RuntimeError):
        other.ensure()
    assert library.vectors.client.collection_exists("chunks")
    with pytest.raises(RuntimeError, match="EMBED_DIM"):
        VectorStore(library.vectors.client, 0).ensure()


def test_file_actions_work_without_embed_dim_when_nothing_indexed(settings):
    from dataclasses import replace

    from qdrant_client import QdrantClient

    from app.db import Database
    from app.library import Library
    from app.vectors import VectorStore
    from tests.conftest import FakeEmbedder
    s = replace(settings, embed_dim=0)
    lib = Library(s, Database(s.db_path), VectorStore(QdrantClient(":memory:"), 0), FakeEmbedder())
    cid = lib.create_collection("A", "")
    other = lib.create_collection("B", "")
    fid = lib.add_file(meta(cid), "n.md", MD)  # queued, never indexed
    lib.update_meta(fid, meta(other, name="renamed"))
    lib.delete_file(fid)
    assert lib.db.one("SELECT 1 FROM files WHERE id=?", fid) is None


def test_waiting_embed_cancelled_when_file_deleted(library):
    from app.embed import EmbedCancelled
    cid = library.create_collection("W")

    def wait_then_cancel(texts, progress=None, cancelled=None):
        library.db.run("DELETE FROM files")  # user deletes the file while it waits
        assert cancelled()
        raise EmbedCancelled()

    library.embedder.embed_documents = wait_then_cancel
    library.add_file(FileMeta("w", cid, []), "w.md", b"# W\nbody\n")
    assert library.db.one("SELECT 1 FROM files") is None
