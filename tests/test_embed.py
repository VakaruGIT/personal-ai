import pytest

from app import embed
from app.embed import EmbedError, EmbedUnreachable, OllamaEmbedder, RoutedEmbedder

PROBE = "search_document: embedding consistency check"


class FakeOllama(OllamaEmbedder):
    """Records batches instead of calling Ollama; `down` makes it fail like an offline host."""

    def __init__(self, name, vector=(1.0, 0.0)):
        super().__init__("http://" + name, "nomic-embed-text", batch_size=2)
        self.name = name
        self.vector = list(vector)
        self.batches = []  # real batches, without the consistency probe
        self.probes = 0
        self.down = False
        self.missing_model = False

    def _embed(self, inputs):
        if self.down:
            raise EmbedUnreachable("embedding failed: unreachable (ConnectError)")
        if inputs == [PROBE]:
            self.probes += 1
        else:
            self.batches.append(inputs)
        return [self.vector for _ in inputs]

    def ensure_model(self):
        if self.down:
            raise EmbedUnreachable("unreachable")
        if self.missing_model:
            raise EmbedError("embedding model nomic-embed-text is not installed in Ollama")


@pytest.fixture
def pair():
    return FakeOllama("server"), FakeOllama("pc")


def make(pair, target):
    state = {"target": target}
    router = RoutedEmbedder(pair[0], pair[1], lambda: state["target"])
    router.sleep = lambda s: None
    return router, state


def test_local_is_default_and_queries_stay_local(pair):
    router, _ = make(pair, None)
    router.embed_documents(["a", "b", "c"])
    router.embed_query("q")
    assert len(pair[0].batches) == 3 and not pair[1].batches and not pair[1].probes
    assert pair[0].batches[0][0] == "search_document: a"
    assert pair[0].batches[-1] == ["search_query: q"]


def test_remote_target_checks_once(pair):
    router, _ = make(pair, "remote")
    done = []
    assert len(router.embed_documents(["a", "b", "c"], progress=done.append)) == 3
    assert len(pair[1].batches) == 2 and not pair[0].batches and done == [2, 3]
    assert pair[0].probes == pair[1].probes == 1
    router.embed_documents(["d"])
    assert pair[1].probes == 1
    router.embed_query("q")
    assert pair[0].batches == [["search_query: q"]]


def test_remote_waits_while_pc_is_off(pair):
    router, _ = make(pair, "remote")
    pair[1].down = True
    naps = []

    def nap(s):
        naps.append(s)
        if len(naps) == 3:
            pair[1].down = False

    router.sleep = nap
    router.embed_documents(["a"])
    assert naps == [embed.REMOTE_WAIT] * 3
    assert pair[1].batches == [["search_document: a"]] and not pair[0].batches


def test_remote_mismatch_fails_and_auto_falls_back(pair):
    pair[1].vector = [0.0, 1.0]  # another model under the same name
    router, state = make(pair, "remote")
    with pytest.raises(EmbedError, match="different vectors"):
        router.embed_documents(["a"])
    assert not pair[1].batches
    state["target"] = "auto"
    router.embed_documents(["b"])
    assert pair[0].batches == [["search_document: b"]] and not pair[1].batches


def test_remote_missing_model_fails_and_auto_falls_back(pair):
    pair[1].missing_model = True
    router, state = make(pair, "remote")
    with pytest.raises(EmbedError, match="not installed"):
        router.embed_documents(["a"])
    state["target"] = "auto"
    router.embed_documents(["b"])
    assert pair[0].batches == [["search_document: b"]]


def test_auto_falls_back_then_retries_and_rechecks(pair, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(embed.time, "monotonic", lambda: now[0])
    router, _ = make(pair, "auto")
    router.embed_documents(["x"])
    assert pair[1].probes == 1
    pair[1].down = True
    router.embed_documents(["a", "b", "c", "d"])
    # First batch tried the PC and fell back; the second skipped it entirely.
    assert len(pair[0].batches) == 2
    pair[1].down = False
    router.embed_documents(["e"])
    assert len(pair[0].batches) == 3  # still inside the retry window
    now[0] += embed.RETRY_REMOTE_AFTER
    router.embed_documents(["f"])
    assert pair[1].batches[-1] == ["search_document: f"]
    assert pair[1].probes == 2  # checked again after it was gone


def test_target_change_applies_mid_file(pair):
    router, state = make(pair, "local")

    def progress(n):
        state["target"] = "remote"

    router.embed_documents(["a", "b", "c"], progress=progress)
    assert len(pair[0].batches) == 1 and len(pair[1].batches) == 1


def test_no_remote_means_local(pair):
    router = RoutedEmbedder(pair[0], None, lambda: "remote")
    assert router.target() == "local"
    router.embed_documents(["a"])
    assert pair[0].batches and not pair[1].batches


def test_unknown_target_means_local(pair):
    router, _ = make(pair, "bogus")
    assert router.target() == "local"


def test_unreachable_is_reported(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(embed.httpx, "post", boom)
    monkeypatch.setattr(embed.httpx, "get", boom)
    e = OllamaEmbedder("http://pc", "nomic-embed-text")
    with pytest.raises(EmbedUnreachable):
        e._embed(["a"])
    with pytest.raises(EmbedUnreachable):
        e.ensure_model()


def test_local_down_during_check_is_not_blamed_on_pc(pair):
    from app.embed import LocalEmbedError
    router, state = make(pair, "remote")
    real = pair[0]._embed

    def local_down(inputs):
        raise EmbedUnreachable("embedding failed: server unreachable")

    pair[0]._embed = local_down
    naps = []
    router.sleep = naps.append
    with pytest.raises(LocalEmbedError, match="this server"):
        router.embed_documents(["a"])
    assert len(naps) == embed.MAX_BUSY_RETRIES  # brief retries, then a clear error
    assert not pair[1].batches

    def local_config_error(inputs):
        raise EmbedError("embedding failed: 404 model not found")

    pair[0]._embed = local_config_error
    naps.clear()
    with pytest.raises(LocalEmbedError):
        router.embed_documents(["a"])
    assert not naps  # config errors fail at once
    state["target"] = "auto"
    pair[0]._embed = real
    router.embed_documents(["b"])
    assert pair[1].batches == [["search_document: b"]]  # PC not marked down


def test_remote_wait_stops_when_file_is_gone(pair):
    from app.embed import EmbedCancelled
    router, _ = make(pair, "remote")
    pair[1].down = True
    with pytest.raises(EmbedCancelled):
        router.embed_documents(["a"], cancelled=lambda: True)


def _respond(monkeypatch, status, text=""):
    import httpx
    req = httpx.Request("POST", "http://pc/api/embed")
    monkeypatch.setattr(embed.httpx, "post", lambda *a, **k: httpx.Response(status, text=text, request=req))


def test_server_error_is_temporary(monkeypatch):
    _respond(monkeypatch, 500, "model requires more system memory")
    with pytest.raises(EmbedUnreachable, match="500"):
        OllamaEmbedder("http://pc", "nomic-embed-text")._embed(["a"])


def test_missing_model_is_not_temporary(monkeypatch):
    _respond(monkeypatch, 404, '{"error":"model not found"}')
    with pytest.raises(EmbedError) as e:
        OllamaEmbedder("http://pc", "nomic-embed-text")._embed(["a"])
    assert not isinstance(e.value, EmbedUnreachable)


def test_bad_url_is_not_temporary():
    with pytest.raises(EmbedError) as e:
        OllamaEmbedder("192.168.1.10:11434", "nomic-embed-text")._embed(["a"])
    assert not isinstance(e.value, EmbedUnreachable)


def test_local_restart_during_check_recovers(pair):
    router, _ = make(pair, "remote")
    real, fails = pair[0]._embed, [2]

    def flaky(inputs):
        if fails[0]:
            fails[0] -= 1
            raise EmbedUnreachable("restarting")
        return real(inputs)

    pair[0]._embed = flaky
    router.embed_documents(["a"])
    assert pair[1].batches == [["search_document: a"]]


def test_remote_busy_pc_gives_up(pair):
    router, _ = make(pair, "remote")
    router._remote_checked = True

    def busy(inputs):
        raise EmbedUnreachable("answered 500: out of memory", answered=True)

    pair[1]._embed = busy
    naps = []
    router.sleep = naps.append
    with pytest.raises(EmbedError, match="kept failing") as e:
        router.embed_documents(["a"])
    assert not isinstance(e.value, EmbedUnreachable)
    assert len(naps) == embed.MAX_BUSY_RETRIES


def test_remote_off_pc_waits_without_limit(pair):
    router, _ = make(pair, "remote")
    pair[1].down = True
    naps = []

    def nap(s):
        naps.append(s)
        if len(naps) == embed.MAX_BUSY_RETRIES + 5:
            pair[1].down = False

    router.sleep = nap
    router.embed_documents(["a"])
    assert pair[1].batches == [["search_document: a"]]


class Flaky(FakeOllama):
    """Fails the first `failures` calls with `error`, then works."""

    def __init__(self, failures, error=None):
        super().__init__("server")
        self.failures = failures
        self.error = error or EmbedUnreachable("embedding failed: unreachable (ConnectError)")
        self.tries = 0

    def _embed(self, inputs):
        self.tries += 1
        if self.tries <= self.failures:
            raise self.error
        return super()._embed(inputs)


def test_local_connection_error_is_retried():
    local = Flaky(2)
    router, _ = make((local, None), "local")
    waits = []
    router.sleep = waits.append
    assert router.embed_documents(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert local.tries == 3 and waits == list(embed.LOCAL_RETRY_WAITS[:2])


def test_local_gives_up_after_retries():
    local = Flaky(99)
    router, _ = make((local, None), "local")
    with pytest.raises(EmbedUnreachable):
        router.embed_documents(["a"])
    assert local.tries == len(embed.LOCAL_RETRY_WAITS) + 1


def test_local_permanent_error_is_not_retried():
    local = Flaky(99, EmbedError("nomic-embed-text can't create embeddings"))
    router, _ = make((local, None), "local")
    with pytest.raises(EmbedError):
        router.embed_documents(["a"])
    assert local.tries == 1


def test_local_retry_stops_when_file_is_gone():
    local = Flaky(99)
    router, _ = make((local, None), "local")
    with pytest.raises(embed.EmbedCancelled):
        router.embed_documents(["a"], cancelled=lambda: True)
    assert local.tries == 1


def test_auto_fallback_to_local_is_retried(pair):
    local = Flaky(1)
    pc = pair[1]
    pc.down = True
    router, _ = make((local, pc), "auto")
    router.embed_documents(["a"])
    assert local.batches == [["search_document: a"]]


def _timed_out():
    import httpx
    try:
        raise httpx.ReadTimeout("timed out")
    except httpx.ReadTimeout as cause:
        try:
            raise EmbedUnreachable("embedding failed: unreachable (ReadTimeout)") from cause
        except EmbedUnreachable as e:
            return e


def test_local_read_timeout_is_retried_once():
    local = Flaky(99, _timed_out())
    router, _ = make((local, None), "local")
    with pytest.raises(EmbedUnreachable):
        router.embed_documents(["a"])
    assert local.tries == 2


def test_local_read_timeout_then_success():
    local = Flaky(1, _timed_out())
    router, _ = make((local, None), "local")
    assert router.embed_documents(["a"]) == [[1.0, 0.0]]
    assert local.tries == 2


def test_local_down_fails_next_files_fast(monkeypatch):
    local = Flaky(99)
    router, _ = make((local, None), "local")
    waits = []
    router.sleep = waits.append
    with pytest.raises(EmbedUnreachable):
        router.embed_documents(["a"])
    assert len(waits) == len(embed.LOCAL_RETRY_WAITS)
    waits.clear()
    with pytest.raises(EmbedUnreachable):
        router.embed_documents(["b"])  # next file: no waiting while the server is down
    assert waits == []
    local.failures = 0  # server back, and the quiet period is over
    monkeypatch.setattr(embed.time, "monotonic", lambda: 10**9)
    assert router.embed_documents(["c"]) == [[1.0, 0.0]]
