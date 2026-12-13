import pytest

from app import embed
from app.embed import EmbedError, OllamaEmbedder, RoutedEmbedder


class FakeOllama(OllamaEmbedder):
    """Records batches instead of calling Ollama; `down` makes it fail like an offline host."""

    def __init__(self, name):
        super().__init__("http://" + name, "nomic-embed-text", batch_size=2)
        self.name = name
        self.batches = []
        self.down = False

    def _embed(self, inputs):
        if self.down:
            raise EmbedError("embedding failed: connection refused")
        self.batches.append(inputs)
        return [[1.0] for _ in inputs]


@pytest.fixture
def pair():
    return FakeOllama("server"), FakeOllama("pc")


def make(pair, target):
    state = {"target": target}
    return RoutedEmbedder(pair[0], pair[1], lambda: state["target"]), state


def test_local_is_default_and_queries_stay_local(pair):
    router, _ = make(pair, None)
    router.embed_documents(["a", "b", "c"])
    router.embed_query("q")
    assert len(pair[0].batches) == 3 and not pair[1].batches
    assert pair[0].batches[0][0] == "search_document: a"
    assert pair[0].batches[-1] == ["search_query: q"]


def test_remote_target(pair):
    router, _ = make(pair, "remote")
    done = []
    assert len(router.embed_documents(["a", "b", "c"], progress=done.append)) == 3
    assert len(pair[1].batches) == 2 and not pair[0].batches and done == [2, 3]
    router.embed_query("q")
    assert pair[0].batches == [["search_query: q"]]


def test_remote_target_does_not_fall_back(pair):
    router, _ = make(pair, "remote")
    pair[1].down = True
    with pytest.raises(EmbedError):
        router.embed_documents(["a"])
    assert not pair[0].batches


def test_auto_falls_back_then_retries(pair, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(embed.time, "monotonic", lambda: now[0])
    router, _ = make(pair, "auto")
    pair[1].down = True
    router.embed_documents(["a", "b", "c", "d"])
    # First batch tried the PC and fell back; the second skipped it entirely.
    assert len(pair[0].batches) == 2 and not pair[1].batches
    pair[1].down = False
    router.embed_documents(["e"])
    assert len(pair[0].batches) == 3  # still inside the retry window
    now[0] += embed.RETRY_REMOTE_AFTER
    router.embed_documents(["f"])
    assert pair[1].batches == [["search_document: f"]]


def test_target_change_applies_mid_file(pair):
    router, state = make(pair, "local")
    seen = []

    def progress(n):
        seen.append(n)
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
