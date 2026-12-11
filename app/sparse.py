"""Keyword (BM25-style) sparse vectors for hybrid search, computed locally.

Terms are hashed to stable ids (crc32). Documents store a saturated term frequency;
Qdrant applies IDF server-side (sparse vector modifier=IDF), so together they score
like BM25 without the length normalisation (chunks are similar sizes anyway).
"""

import re
import zlib
from collections import Counter

K1 = 1.2
_TOKEN = re.compile(r"\w+", re.UNICODE)
STOPWORDS = set("""
a an and are as at be but by can do does for from has have how i if in into is it its
me my no not of on or our so that the their them then there these they this to was we
were what when where which who why will with you your
""".split())


def terms(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def _ids(words) -> Counter:
    return Counter(zlib.crc32(w.encode("utf-8")) for w in words)


def document(text: str) -> tuple[list[int], list[float]]:
    counts = _ids(terms(text))
    return list(counts), [tf * (K1 + 1) / (tf + K1) for tf in counts.values()]


def query(text: str) -> tuple[list[int], list[float]]:
    ids = list(_ids(set(terms(text))))
    return ids, [1.0] * len(ids)
