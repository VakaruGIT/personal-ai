"""Embeddings via Ollama, with the model chosen in EMBED_MODEL."""

import logging
import time

import httpx

log = logging.getLogger(__name__)

# nomic-embed-text is trained with task prefixes; documents and queries differ.
# Other models get no prefix.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class EmbedError(Exception):
    pass


class EmbedUnreachable(EmbedError):
    """Ollama is off, asleep or busy for now (network error, timeout, 5xx): worth retrying.

    `answered` is True for a 5xx reply: the host is up, so retries are limited.
    """

    def __init__(self, message: str, answered: bool = False):
        super().__init__(message)
        self.answered = answered


class EmbedCancelled(Exception):
    """The file is no longer wanted (deleted or replaced) while waiting to embed it."""


class LocalEmbedError(EmbedError):
    """This server's own Ollama failed during the chat machine check."""


# Errors that mean "not reachable right now". Others (bad URL, proxy, protocol) are config errors.
TEMPORARY = (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError)


class OllamaEmbedder:
    def __init__(self, url: str, model: str, batch_size: int = 16, read_timeout: float = 300):
        self.url = url.rstrip("/")
        self.read_timeout = read_timeout
        self.model = model
        self.batch_size = batch_size
        nomic = "nomic-embed-text" in model  # also e.g. hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF
        self.doc_prefix = DOC_PREFIX if nomic else ""
        self.query_prefix = QUERY_PREFIX if nomic else ""

    def embed_documents(self, texts: list[str], progress=None, cancelled=None) -> list[list[float]]:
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
                timeout=httpx.Timeout(self.read_timeout, connect=5),  # offline PC fails fast
            )
            if r.status_code == 501:
                raise EmbedError(f"{self.model} can't create embeddings. Set EMBED_MODEL to an "
                                 "embedding model, e.g. nomic-embed-text")
            if r.status_code >= 500:  # e.g. out of memory while a chat model holds the GPU
                raise EmbedUnreachable(f"embedding failed: {self.url} answered {r.status_code}: "
                                       f"{r.text[:200]}", answered=True)
            r.raise_for_status()
            vectors = r.json()["embeddings"]
        except TEMPORARY as e:
            raise EmbedUnreachable(f"embedding failed: {self.url} unreachable ({type(e).__name__})") from e
        except (httpx.HTTPError, httpx.InvalidURL, KeyError, ValueError) as e:
            raise EmbedError(f"embedding failed: {e}") from e
        if len(vectors) != len(inputs):
            raise EmbedError(f"expected {len(inputs)} embeddings, got {len(vectors)}")
        return vectors

    def ensure_model(self) -> None:
        """Check the embedding model is installed. Nothing is downloaded automatically."""
        try:
            r = httpx.get(f"{self.url}/api/tags", timeout=10)
            r.raise_for_status()
            names = {m["name"] for m in r.json().get("models", [])}
        except TEMPORARY as e:
            raise EmbedUnreachable(f"{self.url} unreachable ({type(e).__name__})") from e
        except (httpx.HTTPError, httpx.InvalidURL, KeyError, ValueError) as e:
            raise EmbedError(f"can't list models on {self.url}: {e}") from e
        if self.model in names or f"{self.model}:latest" in names:
            return
        raise EmbedError(f"embedding model {self.model} is not installed in Ollama. "
                         f"Pull it: docker compose exec ollama ollama pull {self.model}")


TARGETS = {
    "local": "This server",
    "remote": "Chat machine (CHAT_OLLAMA_URL)",
    "auto": "Chat machine when reachable, else this server",
}
RETRY_REMOTE_AFTER = 60  # seconds to skip the chat machine after it failed (auto mode)
REMOTE_WAIT = 30  # seconds between tries while waiting for the chat machine (remote mode)
MAX_BUSY_RETRIES = 10  # tries for errors from hosts that are up (5xx, this server restarting)
LOCAL_RETRY_WAITS = (5, 15, 30)  # seconds before each retry of a batch on this server
LOCAL_NO_RETRY_FOR = 60  # after retries ran out, fail fast for this long (other queued files)
SAME_VECTORS = 0.99  # min cosine similarity of a probe embedded on both machines


class RoutedEmbedder:
    """Embeds files on this server's Ollama or on the chat machine's, chosen in Settings.

    Both run the same EMBED_MODEL, so their vectors are interchangeable. Search queries
    always use this server: they are tiny and the library must work while the PC is off.
    """

    def __init__(self, local: OllamaEmbedder, remote: OllamaEmbedder | None, get_target):
        self.local = local
        self.remote = remote
        self.get_target = get_target  # () -> "local" | "remote" | "auto"
        self.doc_prefix = local.doc_prefix
        self.batch_size = local.batch_size
        self._remote_down_until = 0.0
        self._local_no_retry_until = 0.0
        self._remote_checked = False
        self.sleep = time.sleep  # tests replace it

    def target(self) -> str:
        t = self.get_target()
        return t if self.remote is not None and t in TARGETS else "local"

    def embed_documents(self, texts: list[str], progress=None, cancelled=None) -> list[list[float]]:
        """`cancelled()` is asked while waiting for the chat machine; True raises EmbedCancelled."""
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.doc_prefix + t for t in texts[i:i + self.batch_size]]
            out.extend(self._embed_batch(batch, cancelled))
            if progress:
                progress(len(out))
        return out

    def _wait(self, cancelled) -> None:
        self.sleep(REMOTE_WAIT)
        if cancelled and cancelled():
            raise EmbedCancelled()

    def _embed_batch(self, batch: list[str], cancelled=None) -> list[list[float]]:
        busy = 0  # retries spent on hosts that are up but failing
        while True:
            target = self.target()  # read per batch: a change in Settings applies mid-file
            if target == "local":
                return self._local_embed(batch, cancelled)
            if target == "auto" and time.monotonic() < self._remote_down_until:
                return self._local_embed(batch, cancelled)
            try:
                return self._remote_embed(batch)
            except LocalEmbedError as e:
                # This server failed the model check: retry briefly if it's only restarting.
                if not isinstance(e.__cause__, EmbedUnreachable) or busy >= MAX_BUSY_RETRIES:
                    raise
                busy += 1
                log.warning("this server can't embed yet, retrying: %s", e)
                self._wait(cancelled)
                continue
            except EmbedUnreachable as e:
                if target == "remote":
                    # Files wait for the chat machine while it is off; a host that is up but
                    # keeps failing (5xx) gets limited retries, so the queue can't stall forever.
                    if e.answered:
                        if busy >= MAX_BUSY_RETRIES:
                            raise EmbedError(f"the chat machine kept failing: {e}") from e
                        busy += 1
                    log.warning("waiting for the chat machine to embed: %s", e)
                    self._wait(cancelled)
                    continue
                log.warning("chat machine unreachable, using this server for %ds: %s",
                            RETRY_REMOTE_AFTER, e)
            except EmbedError as e:
                if target == "remote":
                    raise
                log.warning("chat machine can't embed, using this server for %ds: %s",
                            RETRY_REMOTE_AFTER, e)
            self._remote_down_until = time.monotonic() + RETRY_REMOTE_AFTER

    def _local_embed(self, batch: list[str], cancelled=None) -> list[list[float]]:
        """Embed on this server. Dropped connections and 5xx are retried a few times, so
        one hiccup doesn't fail a whole file. A batch that ran into the read timeout is
        retried only once: each try can take read_timeout seconds and adds load. When
        retries run out, later batches skip them for LOCAL_NO_RETRY_FOR seconds."""
        waits = LOCAL_RETRY_WAITS if time.monotonic() >= self._local_no_retry_until else ()
        timeouts = 0
        try:
            for wait in waits:
                try:
                    return self.local._embed(batch)
                except EmbedUnreachable as e:
                    if _read_timeout(e):
                        timeouts += 1
                        if timeouts > 1:
                            raise
                    log.warning("embedding on this server failed, retrying in %ds: %s", wait, e)
                    self.sleep(wait)
                    if cancelled and cancelled():
                        raise EmbedCancelled() from e
            vectors = self.local._embed(batch)
        except EmbedUnreachable:
            # Still failing after the retries: the next files fail at once instead of
            # each waiting through the same retries while this server is down.
            self._local_no_retry_until = time.monotonic() + LOCAL_NO_RETRY_FOR
            raise
        self._local_no_retry_until = 0.0
        return vectors

    def _remote_embed(self, batch: list[str]) -> list[list[float]]:
        try:
            self._check_remote()
            return self.remote._embed(batch)
        except LocalEmbedError:
            raise
        except EmbedError:
            self._remote_checked = False  # the PC may come back with other models: check again
            raise

    def _check_remote(self) -> None:
        """Vectors from both machines share one index, so they must come from the same model."""
        if self._remote_checked:
            return
        self.remote.ensure_model()
        probe = ["search_document: embedding consistency check"]
        theirs = self.remote._embed(probe)[0]
        try:
            ours = self.local._embed(probe)[0]
        except EmbedError as e:
            # Not the chat machine's fault: a plain error, never "wait for the chat machine".
            raise LocalEmbedError(f"this server can't embed the check text: {e}") from e
        if len(theirs) != len(ours) or _cosine(theirs, ours) < SAME_VECTORS:
            raise EmbedError(f"the chat machine's {self.remote.model} makes different vectors than "
                             "this server's: pull the same model version on both")
        self._remote_checked = True

    def embed_query(self, text: str) -> list[float]:
        return self.local.embed_query(text)

    def ensure_model(self) -> None:
        self.local.ensure_model()


def _read_timeout(e: Exception) -> bool:
    """Ollama got the request but did not answer in time (not a connect timeout)."""
    cause = e.__cause__
    return isinstance(cause, httpx.TimeoutException) and not isinstance(cause, httpx.ConnectTimeout)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0
