import json

from tests.conftest import make_pdf

MD = b"# Title\nhello world\n"


def new_collection(client, name="ML1"):
    r = client.post("/library/collections", data={"name": name}, follow_redirects=False)
    assert r.status_code == 303
    return int(r.headers["location"].split("/")[3].split("?")[0])


def test_pages_render(client):
    assert client.get("/library").status_code == 200
    assert client.get("/skills").status_code == 200
    assert client.get("/skills/new").status_code == 200
    assert client.get("/healthz").json() == {"ok": True}


def test_upload_flow(client, library):
    cid = new_collection(client)
    r = client.post(f"/library/c/{cid}/upload",
                    data={"name": "Lecture 1", "tags": "lecture, Exam"},
                    files={"file": ("l1.md", MD, "text/markdown")})
    assert r.status_code == 200 and "uploaded" in r.text
    page = client.get(f"/library/c/{cid}")
    assert "Lecture 1" in page.text and "1 chunks" in page.text
    assert "Lecture 1" in client.get(f"/library/c/{cid}?tag=exam").text
    assert "Lecture 1" not in client.get(f"/library/c/{cid}?tag=nope").text

    fid = library.files(cid)[0]["id"]
    assert client.get(f"/library/f/{fid}").status_code == 200
    assert client.get(f"/library/f/{fid}/row").status_code == 200
    raw = client.get(f"/library/f/{fid}/raw")
    assert raw.content == MD

    r = client.post(f"/library/f/{fid}/edit", data={"text": "# New\nbody\n"})
    assert "saved" in r.text
    assert client.get(f"/library/f/{fid}/edit").text.count("# New") == 1


def test_upload_error_shows_message(client):
    cid = new_collection(client)
    r = client.post(f"/library/c/{cid}/upload", data={"name": "x"},
                    files={"file": ("x.txt", b"hi", "text/plain")})
    assert "only .md and .pdf" in r.text


def test_duplicate_upload_message(client):
    cid = new_collection(client)
    for _ in range(2):
        r = client.post(f"/library/c/{cid}/upload", data={"name": "x"},
                        files={"file": ("x.pdf", make_pdf(["abc def ghi"]), "application/pdf")})
    assert "duplicate" in r.text


def test_skill_editor_keeps_content_on_error(client):
    r = client.post("/skills/new", data={"slug": "Bad Slug", "content": "my instructions"})
    assert r.status_code == 400
    assert "my instructions" in r.text
    r = client.post("/skills/new", data={"slug": "good", "content": "my instructions"})
    assert r.status_code == 200 and "skill saved" in r.text


def test_cross_site_post_blocked(client):
    cid = new_collection(client)
    r = client.post(f"/library/c/{cid}/delete", data={"confirm": "ML1"},
                    headers={"sec-fetch-site": "cross-site"})
    assert r.status_code == 403
    r = client.post(f"/library/c/{cid}/delete", data={"confirm": "ML1"},
                    headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    r = client.post(f"/library/c/{cid}/delete", data={"confirm": "ML1"},
                    headers={"sec-fetch-site": "same-origin"}, follow_redirects=False)
    assert r.status_code == 303


def test_chat_pages_and_stream(client, llm):
    r = client.get("/chat")
    assert r.status_code == 200 and 'id="composer"' in r.text
    cid = int(str(r.url).rstrip("/").split("/")[-1])
    assert "qwen3:4b" in client.get(f"/chat/{cid}/models").text
    llm.online = False
    assert "Model offline" in client.get(f"/chat/{cid}/models").text
    llm.online = True
    r = client.post(f"/chat/{cid}/settings", data={"model": "small:4b", "rag": "1", "temperature": "0.3"})
    assert r.status_code == 200 and 'id="panel"' in r.text
    r = client.post(f"/chat/{cid}/send", data={"text": "hello"})
    lines = [json.loads(line) for line in r.text.splitlines()]
    assert lines[0]["type"] == "started" and lines[1] == {"type": "user", "text": "hello"}
    assert lines[-1]["type"] == "done"
    assert llm.calls[-1]["model"] == "small:4b"
    page = client.get(f"/chat/{cid}").text
    assert "hello" in page and "Hello there" in page
    r = client.post(f"/chat/{cid}/send", data={"text": "/missing"})
    assert json.loads(r.text.splitlines()[1]) == {"type": "user", "text": "/missing"}
    assert client.get("/chat/9999/panel").status_code == 404
    assert client.get("/settings").status_code == 200


def test_settings_page_save(client):
    r = client.post("/settings", data={"base_prompt": "", "default_model": "m"})
    assert r.status_code == 400
    r = client.post("/settings", data={"base_prompt": "Be brief.", "default_model": "m", "temperature": "0.4"})
    assert "saved" in r.text


def test_settings_model_dropdown(client, llm):
    page = client.get("/settings").text
    assert '<select id="default_model"' in page and "small:4b" in page
    llm.online = False
    assert '<input id="default_model"' in client.get("/settings").text


def _events(r):
    """Stream events without the leading "started" (reply id) event."""
    ev = [json.loads(line) for line in r.text.splitlines()]
    assert ev[0]["type"] == "started"
    return ev[1:]


def test_chat_regenerate_edit_search_export(client, library, llm):
    from app.skills import Skills
    cid = int(str(client.get("/chat").url).rstrip("/").split("/")[-1])
    client.post(f"/chat/{cid}/send", data={"text": "about otters"})
    # regenerate: empty text + redo reuses the last question
    ev = _events(client.post(f"/chat/{cid}/send", data={"text": "", "redo": "1"}))
    assert ev[0] == {"type": "user", "text": "about otters"} and ev[-1]["type"] == "done"
    # edit
    ev = _events(client.post(f"/chat/{cid}/send", data={"text": "about beavers", "redo": "1"}))
    assert ev[0] == {"type": "user", "text": "about beavers"}
    page = client.get(f"/chat/{cid}").text
    assert "about otters" not in page and page.count("Hello there") == 1
    # a skill-only edit re-asks the same question with the skill on
    Skills(library.db).save(None, "calm", "---\nparams:\n  temperature: 0.1\n---\nCalm.")
    ev = _events(client.post(f"/chat/{cid}/send", data={"text": "/calm", "redo": "1"}))
    assert {"type": "user", "text": "about beavers"} in ev and llm.calls[-1]["options"]["temperature"] == 0.1
    # a broken command in an edit doesn't lose the question
    Skills(library.db).save(None, "bad", "Bad.")
    library.db.run("UPDATE skills SET content='---\nnope: 1\n---\nx' WHERE slug='bad'")
    ev = _events(client.post(f"/chat/{cid}/send", data={"text": "/bad hi", "redo": "1"}))
    assert ev[0]["type"] == "error"
    assert "about beavers" in client.get(f"/chat/{cid}").text
    # nothing to redo in an empty chat
    empty = int(client.post("/chat/new", follow_redirects=False).headers["location"].split("/")[-1].split("?")[0])
    assert _events(client.post(f"/chat/{empty}/send", data={"redo": "1"}))[0]["type"] == "error"
    # search + export
    r = client.get("/chat/search", params={"q": "beaver", "current": cid})
    assert f'href="/chat/{cid}"' in r.text and "class=\"current\"" in r.text
    assert "no matches" in client.get("/chat/search", params={"q": "zzz"}).text
    r = client.get(f"/chat/{cid}/export")
    assert r.headers["content-type"].startswith("text/markdown")
    assert 'filename="about-beavers.md"' in r.headers["content-disposition"]
    assert "## You\n\nabout beavers" in r.text


def test_unknown_host_refused_and_security_headers(client):
    r = client.get("/library", headers={"host": "attacker.example:8085"})
    assert r.status_code == 400 and "ALLOWED_HOSTS" in r.text
    r = client.get("/library")
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "img-src 'self' data:" in csp
    assert "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "same-origin"  # keeps Origin on same-origin POSTs
    assert "onsubmit=" not in client.get("/library").text


def test_allowed_hosts_from_env(monkeypatch):
    from app.config import load_settings
    monkeypatch.setenv("BIND_IP", "192.168.1.20")
    monkeypatch.setenv("ALLOWED_HOSTS", "myserver, MyServer.example.ts.net")
    hosts = load_settings().allowed_hosts
    assert {"192.168.1.20", "myserver", "myserver.example.ts.net", "localhost", "127.0.0.1"} <= hosts
    monkeypatch.setenv("BIND_IP", "0.0.0.0")
    monkeypatch.delenv("ALLOWED_HOSTS")
    assert load_settings().allowed_hosts == frozenset({"localhost", "127.0.0.1", "::1"})
    monkeypatch.setenv("ALLOWED_HOSTS", "*")
    assert load_settings().allowed_hosts == frozenset()  # explicit opt-out only


def test_settings_embed_target(settings, library, llm):
    from app.embed import RoutedEmbedder
    from app.main import create_app
    from fastapi.testclient import TestClient
    from tests.test_embed import FakeOllama

    client = TestClient(create_app(settings, library=library, llm=llm))
    assert "embed_target" not in client.get("/settings").text  # no router: no choice offered

    library.embedder = RoutedEmbedder(FakeOllama("server"), FakeOllama("pc"),
                                      lambda: library.db.get_meta("embed_target") or "local")
    assert '<select id="embed_target"' in client.get("/settings").text
    base = {"base_prompt": "Be brief.", "default_model": "m"}
    assert client.post("/settings", data={**base, "embed_target": "nope"}).status_code == 400
    assert library.db.get_meta("embed_target") is None
    assert "saved" in client.post("/settings", data={**base, "embed_target": "auto"}).text
    assert library.embedder.target() == "auto"
    assert '<option value="auto" selected>' in client.get("/settings").text
    client.post("/settings", data=base)  # a form without the field keeps the choice
    assert library.embedder.target() == "auto"
