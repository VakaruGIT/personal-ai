"""FastAPI app: library (collections, files), skills and chat."""

import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlencode, urlparse

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import (FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from qdrant_client import QdrantClient

from .chat import PARAMS, ChatError, Chats
from .config import ROOT, Settings, load_settings
from .db import Database
from .embed import TARGETS, OllamaEmbedder, RoutedEmbedder
from .library import FileMeta, Library, LibraryError, parse_tags
from .llm import OllamaChat
from .skills import TEMPLATE, SkillError, Skills, parse
from .vectors import VectorStore

log = logging.getLogger(__name__)
APP_DIR = ROOT / "app"
SKILL_MAX_BYTES = 1024 * 1024
# Same-origin only. img-src blocks remote images in model output (no data leaks via URLs).
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                               "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",  # no-referrer would make old Safari send Origin: null
}


def _redirect(url: str, ok: str = "", err: str = "") -> RedirectResponse:
    params = {k: v for k, v in (("ok", ok), ("err", err)) if v}
    return RedirectResponse(f"{url}?{urlencode(params)}" if params else url, status_code=303)


def _opt_int(value: str) -> int | None:
    return int(value) if value.strip() else None


def _cross_site(request: Request) -> bool:
    """No login (LAN/Tailscale only), so block other sites from POSTing via the user's browser."""
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        return site not in ("same-origin", "none")
    origin = request.headers.get("origin")
    if origin is not None:
        return urlparse(origin).netloc != request.headers.get("host")
    return False  # non-browser clients (curl, tests)


def create_app(settings: Settings | None = None, library: Library | None = None,
               skills: Skills | None = None, llm: OllamaChat | None = None) -> FastAPI:
    settings = settings or load_settings()
    background = library is None  # tests inject their own library and run inline
    if library is None:
        db = Database(settings.db_path)
        local = OllamaEmbedder(settings.embed_url, settings.embed_model, settings.embed_batch)
        # A separate chat machine (often faster than the server) can embed files too.
        remote = None
        if settings.chat_url.rstrip("/") != settings.embed_url.rstrip("/"):
            remote = OllamaEmbedder(settings.chat_url, settings.embed_model, settings.embed_batch,
                                    read_timeout=60)  # a PC asleep mid-request: give up sooner
        embedder = RoutedEmbedder(local, remote, lambda: db.get_meta("embed_target") or "local")
        vectors = VectorStore(QdrantClient(url=settings.qdrant_url), settings.embed_dim)
        library = Library(settings, db, vectors, embedder)
    skills = skills or Skills(library.db)
    llm = llm or OllamaChat(settings.chat_url)
    chats = Chats(library.db, library, skills, llm, library.embedder, settings.chat_model,
                  settings.embed_model)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if background:
            library.start()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=APP_DIR / "templates")
    templates.env.filters["tags"] = lambda raw: json.loads(raw)
    templates.env.globals["progress"] = library.progress
    templates.env.globals["not_ready"] = lambda: library.not_ready
    # Cache-busting: asset URLs change whenever any static file changes (i.e. on deploy).
    templates.env.globals["static_v"] = hashlib.sha256(b"".join(
        f.read_bytes() for f in sorted((APP_DIR / "static").iterdir()) if f.is_file())).hexdigest()[:10]
    templates.env.filters["size"] = lambda n: (
        f"{n} B" if n < 1024 else f"{n / 1024:.1f} KB" if n < 1024 * 1024 else f"{n / 1048576:.1f} MB")

    @app.exception_handler(ChatError)
    async def chat_error(request: Request, exc: ChatError):
        return PlainTextResponse(str(exc), status_code=404)

    @app.middleware("http")
    async def csrf_guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and _cross_site(request):
            return PlainTextResponse("cross-site request blocked", status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def host_guard(request: Request, call_next):
        # No login, so refuse unknown Host headers: blocks DNS-rebinding pages that
        # would otherwise talk to the app from the user's own browser.
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if settings.allowed_hosts and host not in settings.allowed_hosts:
            return PlainTextResponse(
                f"host {host!r} not allowed: add it to ALLOWED_HOSTS in .env", status_code=400)
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    def render(request: Request, name: str, status_code: int = 200, **ctx) -> HTMLResponse:
        return templates.TemplateResponse(request, name, ctx, status_code=status_code)

    async def read_upload(upload: UploadFile, limit: int) -> bytes:
        data = await upload.read(limit + 1)
        if len(data) > limit:
            raise LibraryError(f"file is larger than {limit // (1024 * 1024)} MB")
        return data

    # ---------- misc ----------

    @app.get("/")
    def index():
        return RedirectResponse("/chat", status_code=303)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    # ---------- collections ----------

    @app.get("/library")
    def library_page(request: Request):
        return render(request, "library/index.html", collections=library.collections())

    @app.post("/library/collections")
    def create_collection(name: str = Form(""), description: str = Form("")):
        try:
            cid = library.create_collection(name, description)
        except LibraryError as e:
            return _redirect("/library", err=str(e))
        return _redirect(f"/library/c/{cid}", ok="collection created")

    @app.get("/library/c/{cid}")
    def collection_page(request: Request, cid: int, tag: str = ""):
        try:
            col = library.collection(cid)
        except LibraryError as e:
            return _redirect("/library", err=str(e))
        files = library.files(cid)
        all_tags = sorted({t for f in files for t in json.loads(f["tags"])})
        shown = [f for f in files if tag in json.loads(f["tags"])] if tag else files
        others = [c for c in library.collections() if c["id"] != cid]
        return render(request, "library/collection.html", col=col, files=shown,
                      all_tags=all_tags, tag=tag, others=others,
                      max_mb=settings.max_upload_bytes // (1024 * 1024))

    @app.post("/library/c/{cid}/edit")
    def edit_collection(cid: int, name: str = Form(""), description: str = Form("")):
        try:
            library.update_collection(cid, name, description)
        except LibraryError as e:
            return _redirect(f"/library/c/{cid}", err=str(e))
        return _redirect(f"/library/c/{cid}", ok="collection saved")

    @app.post("/library/c/{cid}/delete")
    def delete_collection(cid: int, confirm: str = Form(""), move_to: str = Form("")):
        try:
            library.delete_collection(cid, confirm, _opt_int(move_to))
        except LibraryError as e:
            return _redirect(f"/library/c/{cid}", err=str(e))
        chats.forget_collection(cid)
        return _redirect("/library", ok="collection deleted")

    @app.post("/library/c/{cid}/reindex")
    def reindex_collection(cid: int):
        for f in library.files(cid):
            library.reindex(f["id"])
        return _redirect(f"/library/c/{cid}", ok="reindex queued")

    @app.post("/library/c/{cid}/upload")
    async def upload(cid: int, file: UploadFile = File(...), name: str = Form(""),
                     tags: str = Form(""), description: str = Form(""),
                     source_date: str = Form("")):
        try:
            data = await read_upload(file, settings.max_upload_bytes)
            meta = FileMeta(name=name, collection_id=cid, tags=parse_tags(tags),
                            description=description, source_date=source_date)
            library.add_file(meta, file.filename or "", data)
        except LibraryError as e:
            return _redirect(f"/library/c/{cid}", err=str(e))
        return _redirect(f"/library/c/{cid}", ok=f"uploaded '{name.strip()}', indexing")

    # ---------- files ----------

    @app.get("/library/f/{fid}")
    def file_page(request: Request, fid: int):
        try:
            f = library.file(fid)
        except LibraryError as e:
            return _redirect("/library", err=str(e))
        return render(request, "library/file.html", f=f, col=library.collection(f["collection_id"]),
                      collections=library.collections(),
                      max_mb=settings.max_upload_bytes // (1024 * 1024))

    @app.get("/library/f/{fid}/row")
    def file_row(request: Request, fid: int):
        try:
            f = library.file(fid)
        except LibraryError:
            return HTMLResponse("")
        return render(request, "library/_file_row.html", f=f)

    @app.post("/library/f/{fid}/meta")
    def file_meta(fid: int, name: str = Form(""), collection_id: int = Form(...),
                  tags: str = Form(""), description: str = Form(""), source_date: str = Form("")):
        try:
            meta = FileMeta(name=name, collection_id=collection_id, tags=parse_tags(tags),
                            description=description, source_date=source_date)
            library.update_meta(fid, meta)
        except LibraryError as e:
            return _redirect(f"/library/f/{fid}", err=str(e))
        return _redirect(f"/library/f/{fid}", ok="saved")

    @app.post("/library/f/{fid}/replace")
    async def file_replace(fid: int, file: UploadFile = File(...)):
        try:
            data = await read_upload(file, settings.max_upload_bytes)
            library.replace_file(fid, file.filename or "", data)
        except LibraryError as e:
            return _redirect(f"/library/f/{fid}", err=str(e))
        return _redirect(f"/library/f/{fid}", ok="file replaced, reindexing")

    @app.get("/library/f/{fid}/edit")
    def md_editor(request: Request, fid: int):
        try:
            f = library.file(fid)
            text = library.read_markdown(fid)
        except LibraryError as e:
            return _redirect(f"/library/f/{fid}", err=str(e))
        return render(request, "library/edit.html", f=f, text=text, error="")

    @app.post("/library/f/{fid}/edit")
    async def md_save(request: Request, fid: int):
        form = await request.form(max_part_size=settings.max_upload_bytes)
        text = str(form.get("text", ""))
        try:
            library.save_markdown(fid, text)
        except LibraryError as e:
            f = library.db.one("SELECT * FROM files WHERE id=?", fid)
            if f is None:
                return _redirect("/library", err=str(e))
            return render(request, "library/edit.html", 400, f=f, text=text, error=str(e))
        return _redirect(f"/library/f/{fid}", ok="saved, reindexing")

    @app.post("/library/f/{fid}/reindex")
    def file_reindex(fid: int):
        try:
            library.reindex(fid)
        except LibraryError as e:
            return _redirect("/library", err=str(e))
        return _redirect(f"/library/f/{fid}", ok="reindex queued")

    @app.post("/library/f/{fid}/delete")
    def file_delete(fid: int):
        try:
            cid = library.file(fid)["collection_id"]
            library.delete_file(fid)
        except LibraryError as e:
            return _redirect("/library", err=str(e))
        return _redirect(f"/library/c/{cid}", ok="file deleted")

    @app.get("/library/f/{fid}/raw")
    def file_raw(fid: int):
        try:
            f = library.file(fid)
        except LibraryError as e:
            return _redirect("/library", err=str(e))
        media = "application/pdf" if f["kind"] == "pdf" else "text/markdown; charset=utf-8"
        return FileResponse(library.file_path(f), media_type=media, filename=f["filename"],
                            content_disposition_type="inline")

    # ---------- skills ----------

    @app.get("/skills")
    def skills_page(request: Request):
        return render(request, "skills/index.html", skills=skills.all())

    @app.get("/skills/new")
    def skill_new(request: Request):
        return render(request, "skills/edit.html", skill_id=None, slug="", content=TEMPLATE,
                      error="", parsed=None)

    def _save_skill(request: Request, skill_id: int | None, slug: str, content: str):
        try:
            sid = skills.save(skill_id, slug, content)
        except SkillError as e:
            return render(request, "skills/edit.html", 400, skill_id=skill_id, slug=slug,
                          content=content, error=str(e), parsed=None)
        return _redirect(f"/skills/{sid}", ok="skill saved")

    @app.post("/skills/new")
    def skill_create(request: Request, slug: str = Form(""), content: str = Form("")):
        return _save_skill(request, None, slug, content)

    @app.post("/skills/upload")
    async def skill_upload(file: UploadFile = File(...)):
        try:
            data = await file.read(SKILL_MAX_BYTES + 1)
            if len(data) > SKILL_MAX_BYTES:
                raise SkillError("skill file is larger than 1 MB")
            sid = skills.upload(file.filename or "", data)
        except SkillError as e:
            return _redirect("/skills", err=str(e))
        return _redirect(f"/skills/{sid}", ok="skill uploaded")

    @app.get("/skills/{sid}")
    def skill_edit(request: Request, sid: int):
        try:
            row = skills.get(sid)
        except SkillError as e:
            return _redirect("/skills", err=str(e))
        try:
            parsed, error = parse(row["content"]), ""
        except SkillError as e:
            parsed, error = None, str(e)
        return render(request, "skills/edit.html", skill_id=sid, slug=row["slug"],
                      content=row["content"], error=error, parsed=parsed)

    @app.post("/skills/{sid}")
    def skill_update(request: Request, sid: int, slug: str = Form(""), content: str = Form("")):
        return _save_skill(request, sid, slug, content)

    @app.post("/skills/{sid}/delete")
    def skill_delete(sid: int):
        try:
            skills.delete(sid)
        except SkillError as e:
            return _redirect("/skills", err=str(e))
        return _redirect("/skills", ok="skill deleted")

    # ---------- chat ----------

    def chat_ctx(chat_id: int) -> dict:
        chat = chats.get(chat_id)
        return {"chat": chat, "collections": library.collections(),
                "skill_list": [r["slug"] for r, s, _ in skills.all() if s],
                "params": PARAMS}

    @app.get("/chat")
    def chat_home():
        rows = chats.recent()
        cid = rows[0]["id"] if rows else chats.create()
        return RedirectResponse(f"/chat/{cid}", status_code=303)

    @app.post("/chat/new")
    def chat_new():
        return _redirect(f"/chat/{chats.create()}")

    @app.get("/chat/search")
    def chat_search(request: Request, q: str = "", current: int = 0):
        return render(request, "chat/_list.html", chats=chats.search(q), current=current)

    @app.get("/chat/{cid}/export")
    def chat_export(cid: int):
        name, text = chats.export_markdown(cid)
        return PlainTextResponse(text, media_type="text/markdown; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/chat/{cid}")
    def chat_page(request: Request, cid: int):
        try:
            ctx = chat_ctx(cid)
        except ChatError as e:
            return _redirect("/chat", err=str(e))
        msgs = []
        for m in chats.messages(cid):
            m = dict(m)
            m["sources"] = json.loads(m["sources"])
            msgs.append(m)
        return render(request, "chat/index.html", chats=chats.recent(), messages=msgs, **ctx)

    @app.get("/chat/{cid}/panel")
    def chat_panel(request: Request, cid: int):
        return render(request, "chat/_panel.html", **chat_ctx(cid))

    @app.get("/chat/{cid}/models")
    def chat_models(request: Request, cid: int):
        chat = chats.get(cid)
        names = llm.models()
        return render(request, "chat/_models.html", current=chat["model"], names=names)

    @app.post("/chat/{cid}/settings")
    def chat_settings(request: Request, cid: int, model: str = Form(""), rag: str = Form(""),
                      think: str = Form(""), collections: list[int] = Form([]),
                      tags: str = Form(""), temperature: str = Form(""), top_p: str = Form(""),
                      num_ctx: str = Form(""), top_k: str = Form(""), cutoff: str = Form("")):
        error = ""
        try:
            chats.update_settings(
                cid, model, bool(rag), bool(think), collections, parse_tags(tags),
                {"temperature": temperature, "top_p": top_p, "num_ctx": num_ctx,
                 "top_k": top_k, "cutoff": cutoff},
            )
        except (ChatError, LibraryError) as e:
            error = str(e)
        return render(request, "chat/_panel.html", error=error, **chat_ctx(cid))

    @app.post("/chat/{cid}/skills/remove")
    def chat_skill_remove(request: Request, cid: int, slug: str = Form(...)):
        if slug == "*":
            chats.clear_skills(cid)
        else:
            chats.remove_skill(cid, slug)
        return render(request, "chat/_panel.html", **chat_ctx(cid))

    @app.post("/chat/{cid}/rename")
    def chat_rename(cid: int, title: str = Form("")):
        try:
            chats.rename(cid, title)
        except ChatError as e:
            return _redirect(f"/chat/{cid}", err=str(e))
        return _redirect(f"/chat/{cid}")

    @app.post("/chat/{cid}/delete")
    def chat_delete(cid: int):
        try:
            chats.delete(cid)
        except ChatError as e:
            return _redirect("/chat", err=str(e))
        return _redirect("/chat", ok="chat deleted")

    @app.post("/chat/{cid}/stop")
    def chat_stop(cid: int, reply: str = Form("")):
        return {"stopped": chats.stop(reply)}

    @app.post("/chat/{cid}/send")
    def chat_send(cid: int, text: str = Form(""), redo: str = Form("")):
        """redo=1 replaces the last question: empty text regenerates it, otherwise it's an edit."""
        chats.get(cid)

        def events():
            reply_id = uuid.uuid4().hex
            stop = chats.begin(reply_id)
            try:
                yield {"type": "started", "reply": reply_id}  # first, so Stop works right away
                yield from turn(stop)
            finally:
                chats.end(reply_id)

        def turn(stop):
            last = library.db.one("SELECT COALESCE(MAX(id), 0) AS m FROM messages WHERE chat_id=?", cid)["m"]
            try:
                previous = chats.last_question(cid) if redo else ""
                rest = chats.apply_commands(cid, text or previous)  # validates before changing
                if redo:
                    chats.rewind(cid)
                    rest = rest or previous  # e.g. "/facts" as an edit: same question, new skill
            except ChatError as e:
                yield {"type": "error", "text": str(e)}
                rest = None
            notes = library.db.all(
                "SELECT content FROM messages WHERE chat_id=? AND id>? AND role='note' ORDER BY id",
                cid, last)
            for n in notes:
                yield {"type": "note", "text": n["content"]}
            if notes:
                yield {"type": "panel"}
            if rest:
                yield {"type": "user", "text": rest}
                yield from chats.reply(cid, rest, stop)

        return StreamingResponse((json.dumps(e) + "\n" for e in events()),
                                 media_type="application/x-ndjson")

    # ---------- global settings ----------

    def embed_ctx() -> dict:
        """Embedding target choice; only offered when there is a separate chat machine."""
        router = library.embedder if isinstance(library.embedder, RoutedEmbedder) else None
        return {"embed_targets": TARGETS if router and router.remote else {},
                "embed_target": router.target() if router else "local"}

    @app.get("/settings")
    def settings_page(request: Request):
        return render(request, "settings.html", cfg=chats.config(), params=PARAMS, error="",
                      models=llm.models(), **embed_ctx())

    @app.post("/settings")
    def settings_save(request: Request, base_prompt: str = Form(""), default_model: str = Form(""),
                      think: str = Form(""), temperature: str = Form(""), top_p: str = Form(""),
                      num_ctx: str = Form(""), top_k: str = Form(""), cutoff: str = Form(""),
                      embed_target: str = Form("")):
        try:
            if embed_target and embed_target not in TARGETS:
                raise ChatError("unknown embedding target")
            chats.save_config(base_prompt, default_model,
                              {"temperature": temperature, "top_p": top_p, "num_ctx": num_ctx,
                               "top_k": top_k, "cutoff": cutoff}, bool(think))
        except ChatError as e:
            return render(request, "settings.html", 400, cfg=chats.config(), params=PARAMS,
                          error=str(e), models=llm.models(), **embed_ctx())
        if embed_target:
            library.db.set_meta("embed_target", embed_target)
        return _redirect("/settings", ok="saved; applies to new chats")

    return app


def build() -> FastAPI:
    """Entry point: `uvicorn app.main:build --factory`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return create_app()
