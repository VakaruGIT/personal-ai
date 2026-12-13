"""Library service: collections and files, plus indexing (extract, chunk, embed, store).

Original files live at <data>/files/<file_id>.<kind>. Indexing runs on one
background worker thread so a small machine (e.g. a Pi) only embeds one file at a time.
"""

import hashlib
import json
import logging
import os
import queue
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, ExtractError, chunk_markdown, chunk_pdf, extract_pdf_pages
from .config import Settings
from .embed import EmbedCancelled
from .db import Database
from .vectors import VectorStore

log = logging.getLogger(__name__)

MIN_PDF_TEXT = 20  # fewer extracted characters than this = treat as scanned / no text layer


class LibraryError(Exception):
    """User-facing validation error."""


@dataclass
class FileMeta:
    name: str
    collection_id: int
    tags: list[str]
    description: str = ""
    source_date: str = ""


def parse_tags(raw: str) -> list[str]:
    tags: list[str] = []
    for t in raw.split(","):
        t = re.sub(r"\s+", " ", t.strip().lower())
        if t and t not in tags:
            if len(t) > 40:
                raise LibraryError(f"tag too long (max 40 chars): {t[:40]}…")
            tags.append(t)
    return tags


def detect_kind(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        if not data.startswith(b"%PDF"):
            raise LibraryError("file has .pdf extension but is not a PDF")
        return "pdf"
    if ext in (".md", ".markdown"):
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise LibraryError("markdown file is not valid UTF-8") from None
        return "md"
    raise LibraryError("only .md and .pdf files are supported")


class Library:
    def __init__(self, settings: Settings, db: Database, vectors: VectorStore, embedder,
                 run_inline: bool = False):
        self.s = settings
        self.db = db
        self.vectors = vectors
        self.embedder = embedder
        self.run_inline = run_inline  # tests: index synchronously instead of on the worker
        self._queue: queue.Queue[int] = queue.Queue()
        self._queued: set[int] = set()
        self._queued_lock = threading.Lock()
        self.ready = threading.Event()  # set once Qdrant + embedding model are usable
        self.not_ready = ""  # why indexing is waiting, shown on the library page
        # Guards "metadata/file state -> vector store" commits. Embedding happens
        # outside it, so edits never wait for a long index run.
        self._lock = threading.Lock()
        # In-memory indexing progress for the UI: file_id -> {started, done, total}.
        # Plus how long the last run took, until the next restart.
        self._progress: dict[int, dict] = {}
        self._took: dict[int, float] = {}
        settings.files_dir.mkdir(parents=True, exist_ok=True)

    # ---------- worker ----------

    def start(self) -> None:
        """Background: wait for Qdrant + Ollama, then run the indexer."""
        threading.Thread(target=self._warm_up, name="warm-up", daemon=True).start()
        threading.Thread(target=self._work, name="indexer", daemon=True).start()

    def _warm_up(self) -> None:
        delay = 2
        while True:
            try:
                self.prepare()
                self.not_ready = ""
                log.info("vector store and embedding model ready")
                return
            except Exception as e:
                self.not_ready = str(e)
                log.warning("waiting for qdrant/ollama: %s", e)
                time.sleep(delay)
                delay = min(delay * 2, 30)

    def prepare(self) -> None:
        """Make sure the vector store and model match config; requeue work; open the gate."""
        if not self.s.embed_model or self.s.embed_dim <= 0:
            missing = " and ".join(k for k, v in (("EMBED_MODEL", self.s.embed_model),
                                                   ("EMBED_DIM", self.s.embed_dim > 0)) if not v)
            raise LibraryError(f"embedding model not configured: set {missing} in .env, "
                               "then restart (docker compose up -d)")
        self.embedder.ensure_model()
        real_dim = len(self.embedder.embed_query("dimension check"))
        if real_dim != self.s.embed_dim:
            raise LibraryError(f"EMBED_DIM is {self.s.embed_dim} but {self.s.embed_model} makes "
                               f"vectors of size {real_dim}: set EMBED_DIM={real_dim} in .env, "
                               "then restart (docker compose up -d)")
        recreated = self.vectors.ensure(recreate_ok=True)
        model_changed = self.db.get_meta("embed_model") not in (None, self.s.embed_model)
        # The collection may have been recreated by an earlier call (a search during warm-up,
        # a previous run that crashed): ready files with chunks but no vectors means rebuild.
        lost = not recreated and self.vectors.is_empty() and self.db.one(
            "SELECT 1 FROM files WHERE status='ready' AND chunk_count > 0") is not None
        if recreated or model_changed or lost:
            # Vectors from another model/size are useless: rebuild everything.
            log.info("embedding config changed, reindexing all files")
            ids = [r["id"] for r in self.db.all("SELECT id FROM files")]
        else:
            # Anything left mid-index by a restart.
            ids = [r["id"] for r in self.db.all(
                "SELECT id FROM files WHERE status IN ('pending','indexing')")]
        self.db.set_meta("embed_model", self.s.embed_model)
        for file_id in ids:
            self._schedule(file_id)
        self.ready.set()

    def _work(self) -> None:
        self.ready.wait()
        while True:
            file_id = self._queue.get()
            with self._queued_lock:
                self._queued.discard(file_id)
            try:
                self.index_file(file_id)
            except Exception:
                log.exception("indexing file %s crashed", file_id)

    def _schedule(self, file_id: int) -> None:
        self.db.run("UPDATE files SET status='pending', error='' WHERE id=?", file_id)
        if self.run_inline:
            self.index_file(file_id)
            return
        with self._queued_lock:
            if file_id in self._queued:
                return
            self._queued.add(file_id)
        self._queue.put(file_id)

    # ---------- collections ----------

    def collections(self):
        return self.db.all(
            """SELECT c.*, COUNT(f.id) AS file_count, COALESCE(SUM(f.chunk_count), 0) AS chunk_count
               FROM collections c LEFT JOIN files f ON f.collection_id = c.id
               GROUP BY c.id ORDER BY c.name COLLATE NOCASE"""
        )

    def collection(self, cid: int):
        row = self.db.one("SELECT * FROM collections WHERE id=?", cid)
        if row is None:
            raise LibraryError("collection not found")
        return row

    def create_collection(self, name: str, description: str = "") -> int:
        name = name.strip()
        if not name:
            raise LibraryError("collection name is required")
        try:
            return self.db.run(
                "INSERT INTO collections(name, description) VALUES (?, ?)", name, description.strip()
            )
        except sqlite3.IntegrityError:
            raise LibraryError(f"collection '{name}' already exists") from None

    def update_collection(self, cid: int, name: str, description: str) -> None:
        self.collection(cid)
        name = name.strip()
        if not name:
            raise LibraryError("collection name is required")
        try:
            self.db.run(
                "UPDATE collections SET name=?, description=? WHERE id=?",
                name, description.strip(), cid,
            )
        except sqlite3.IntegrityError:
            raise LibraryError(f"collection '{name}' already exists") from None

    def delete_collection(self, cid: int, confirm_name: str, move_to: int | None) -> None:
        col = self.collection(cid)
        if confirm_name.strip() != col["name"]:
            raise LibraryError("type the collection name exactly to confirm")
        files = self.db.all("SELECT id FROM files WHERE collection_id=?", cid)
        if move_to is not None:
            if move_to == cid:
                raise LibraryError("pick a different collection to move files into")
            self.collection(move_to)
            with self._lock:
                # Vectors first: if Qdrant fails, the DB still says "old collection",
                # nothing is half-moved in the UI, and retrying is idempotent.
                for f in files:
                    self._vector_call(self.vectors.set_file_payload, f["id"], {"collection_id": move_to})
                self.db.run("UPDATE files SET collection_id=? WHERE collection_id=?", move_to, cid)
        else:
            for f in files:
                self.delete_file(f["id"])
        self.db.run("DELETE FROM collections WHERE id=?", cid)

    # ---------- files ----------

    def files(self, cid: int, tag: str = ""):
        rows = self.db.all(
            "SELECT * FROM files WHERE collection_id=? ORDER BY created_at DESC, id DESC", cid
        )
        if tag:
            rows = [r for r in rows if tag in json.loads(r["tags"])]
        return rows

    def file(self, file_id: int):
        row = self.db.one("SELECT * FROM files WHERE id=?", file_id)
        if row is None:
            raise LibraryError("file not found")
        return row

    def file_path(self, row) -> Path:
        return self.s.files_dir / f"{row['id']}.{row['kind']}"

    def _check_size(self, data: bytes) -> None:
        if not data:
            raise LibraryError("file is empty")
        if len(data) > self.s.max_upload_bytes:
            raise LibraryError(f"file is larger than {self.s.max_upload_bytes // (1024 * 1024)} MB")

    def _check_duplicate(self, sha: str, exclude_id: int | None = None) -> None:
        row = self.db.one("SELECT id, name FROM files WHERE sha256=?", sha)
        if row and row["id"] != exclude_id:
            raise LibraryError(f"duplicate of existing file #{row['id']} '{row['name']}'")

    @staticmethod
    def _validate_meta(meta: FileMeta) -> None:
        if not meta.name.strip():
            raise LibraryError("name is required")
        if meta.source_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta.source_date):
            raise LibraryError("source date must be YYYY-MM-DD")

    def _vector_call(self, fn, file_id: int, *args):
        """Run a per-file Qdrant call; any failure leaves everything unchanged."""
        if self.vectors.dim <= 0:
            row = self.db.one("SELECT chunk_count FROM files WHERE id=?", file_id)
            if not row or not row["chunk_count"]:
                return None  # embedding not configured and nothing indexed: no vectors to touch
        try:
            return fn(file_id, *args)
        except Exception as e:
            log.exception("vector store call failed")
            raise LibraryError(f"vector store unavailable, nothing was changed ({type(e).__name__})") from e

    def add_file(self, meta: FileMeta, filename: str, data: bytes) -> int:
        self._validate_meta(meta)
        self.collection(meta.collection_id)
        self._check_size(data)
        kind = detect_kind(filename, data)
        sha = hashlib.sha256(data).hexdigest()
        self._check_duplicate(sha)
        try:
            with self.db.connect() as conn:  # row and file land together or not at all
                file_id = conn.execute(
                    """INSERT INTO files(collection_id, name, tags, description, source_date,
                                         filename, kind, size, sha256)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (meta.collection_id, meta.name.strip(), json.dumps(meta.tags),
                     meta.description.strip(), meta.source_date, Path(filename).name, kind,
                     len(data), sha),
                ).lastrowid
                path = self.s.files_dir / f"{file_id}.{kind}"
                tmp = path.with_suffix(".upload")
                tmp.write_bytes(data)
                os.replace(tmp, path)
        except sqlite3.IntegrityError:
            raise LibraryError("duplicate of a file that was just uploaded") from None
        self._schedule(file_id)
        return file_id

    def update_meta(self, file_id: int, meta: FileMeta) -> None:
        self._validate_meta(meta)
        self.collection(meta.collection_id)
        with self._lock:
            row = self.file(file_id)
            payload = {"collection_id": meta.collection_id, "file_name": meta.name.strip(),
                       "tags": meta.tags, "kind": row["kind"]}
            # Vectors first: if Qdrant fails, nothing changes anywhere. No-op if the file
            # has no chunks yet; the indexer reads fresh metadata when it commits.
            self._vector_call(self.vectors.set_file_payload, file_id, payload)
            self.db.run(
                """UPDATE files SET name=?, collection_id=?, tags=?, description=?, source_date=?,
                                    updated_at=datetime('now') WHERE id=?""",
                meta.name.strip(), meta.collection_id, json.dumps(meta.tags),
                meta.description.strip(), meta.source_date, file_id,
            )

    def replace_file(self, file_id: int, filename: str, data: bytes) -> None:
        old = self.file(file_id)
        self._check_size(data)
        kind = detect_kind(filename, data)
        sha = hashlib.sha256(data).hexdigest()
        self._check_duplicate(sha, exclude_id=file_id)
        new_path = self.s.files_dir / f"{file_id}.{kind}"
        tmp = new_path.with_suffix(".upload")
        tmp.write_bytes(data)
        try:
            # A running index of the old content notices the sha change and discards its result.
            self.db.run(
                """UPDATE files SET filename=?, kind=?, size=?, sha256=?,
                                    updated_at=datetime('now') WHERE id=?""",
                Path(filename).name, kind, len(data), sha, file_id,
            )
        except sqlite3.IntegrityError:
            tmp.unlink(missing_ok=True)
            raise LibraryError("duplicate of a file that was just uploaded") from None
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, new_path)
        if kind != old["kind"]:
            self.file_path(old).unlink(missing_ok=True)
        self._schedule(file_id)

    def read_markdown(self, file_id: int) -> str:
        row = self.file(file_id)
        if row["kind"] != "md":
            raise LibraryError("only markdown files can be edited")
        return self.file_path(row).read_bytes().decode("utf-8-sig")

    def save_markdown(self, file_id: int, text: str) -> None:
        row = self.file(file_id)
        if row["kind"] != "md":
            raise LibraryError("only markdown files can be edited")
        self.replace_file(file_id, f"{Path(row['filename']).stem}.md", text.encode("utf-8"))

    def reindex(self, file_id: int) -> None:
        self.file(file_id)
        self._schedule(file_id)

    def delete_file(self, file_id: int) -> None:
        row = self.file(file_id)
        with self._lock:
            self._vector_call(self.vectors.delete_file, file_id)
            self.db.run("DELETE FROM files WHERE id=?", file_id)
            self.file_path(row).unlink(missing_ok=True)

    # ---------- indexing ----------

    def progress(self, file_id: int) -> dict:
        """{"done", "total", "elapsed", "left"} while indexing (total=0: still reading the
        file, left=None: no estimate yet), {"took"} after a run, or {}."""
        p = self._progress.get(file_id)
        if p is None:
            took = self._took.get(file_id)
            return {"took": round(took, 1)} if took is not None else {}
        elapsed = time.monotonic() - p["started"]
        left = None
        if p["done"] and p["total"]:
            left = round(elapsed / p["done"] * (p["total"] - p["done"]))
        return {"done": p["done"], "total": p["total"], "elapsed": round(elapsed), "left": left}

    @staticmethod
    def _payload_meta(row) -> dict:
        return {
            "collection_id": row["collection_id"],
            "file_name": row["name"],
            "tags": json.loads(row["tags"]),
            "kind": row["kind"],
        }

    def _chunks(self, row) -> list[Chunk]:
        data = self.file_path(row).read_bytes()
        if row["kind"] == "md":
            return chunk_markdown(data.decode("utf-8-sig"), self.s.max_chunk_chars, self.s.overlap_chars)
        pages = extract_pdf_pages(data)
        if sum(len(p.strip()) for p in pages) < MIN_PDF_TEXT:
            return []
        return chunk_pdf(pages, self.s.max_chunk_chars, self.s.overlap_chars)

    def index_file(self, file_id: int) -> None:
        row = self.db.one("SELECT * FROM files WHERE id=?", file_id)
        if row is None:
            return  # deleted while queued
        sha = row["sha256"]
        self.db.run("UPDATE files SET status='indexing', error='' WHERE id=? AND sha256=?", file_id, sha)
        started = time.monotonic()
        state = self._progress[file_id] = {"started": started, "done": 0, "total": 0}
        self._took.pop(file_id, None)
        try:
            chunks = self._chunks(row)
            texts = [_embed_text(row["name"], c) for c in chunks]
            state["total"] = len(texts)
            vectors = self.embedder.embed_documents(
                texts, progress=lambda n: state.update(done=n),
                cancelled=lambda: self.db.one("SELECT 1 FROM files WHERE id=? AND sha256=?",
                                              file_id, sha) is None) if texts else []
            with self._lock:
                # Deleted or replaced while we were embedding: a newer job owns it.
                current = self.db.one("SELECT * FROM files WHERE id=?", file_id)
                if current is None or current["sha256"] != sha:
                    return
                if not chunks:
                    self.vectors.delete_file(file_id)
                    self._finish(file_id, sha, "no_text" if row["kind"] == "pdf" else "ready", 0)
                    return
                base = self._payload_meta(current)
                payloads = [
                    {**base, "file_id": file_id, "chunk_index": i, "text": c.text,
                     "heading": c.heading, "page": c.page}
                    for i, c in enumerate(chunks)
                ]
                self.vectors.replace_file(file_id, sha, vectors, payloads)
                self._finish(file_id, sha, "ready", len(chunks))
        except EmbedCancelled:
            return  # deleted or replaced while waiting: a newer job (if any) owns it
        except ExtractError as e:
            self._finish(file_id, sha, "error", None, str(e))
        except Exception as e:
            log.exception("indexing file %s failed", file_id)
            self._finish(file_id, sha, "error", None, f"{type(e).__name__}: {e}")
        finally:
            if self._progress.get(file_id) is state:  # a newer run may own it by now
                del self._progress[file_id]
                self._took[file_id] = time.monotonic() - started
            log.info("indexed file %s: %d chunks in %.1fs", file_id, state["total"],
                     time.monotonic() - started)

    def _finish(self, file_id: int, sha: str, status: str, count: int | None,
                error: str = "") -> None:
        """count=None keeps the previous chunk_count (a failed reindex keeps old chunks)."""
        self.db.run(
            """UPDATE files SET status=?, chunk_count=COALESCE(?, chunk_count), error=?
               WHERE id=? AND sha256=?""",
            status, count, error, file_id, sha,
        )


def _embed_text(file_name: str, chunk: Chunk) -> str:
    """What gets embedded: chunk text with its document context in front."""
    ctx = file_name
    if chunk.heading:
        ctx += f" > {chunk.heading}"
    if chunk.page:
        ctx += f" (page {chunk.page})"
    return f"{ctx}\n\n{chunk.text}"
