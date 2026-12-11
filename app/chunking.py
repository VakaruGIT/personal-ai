"""Split documents into chunks: markdown by headings, PDFs by page.

Sizes are in characters (config turns tokens into chars). Sections or pages
longer than max_chars are split on paragraph boundaries, then on words, with
`overlap` characters carried from one chunk into the next.
"""

import re
from dataclasses import dataclass
from io import BytesIO

import yaml
from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    heading: str = ""        # "H1 > H2" path for markdown
    page: int | None = None  # 1-based page for PDFs


class ExtractError(Exception):
    pass


_FRONTMATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def strip_frontmatter(text: str) -> str:
    """Drop a leading YAML block. A leading `---` horizontal rule is kept as content."""
    m = _FRONTMATTER.match(text)
    if not m:
        return text
    try:
        if isinstance(yaml.safe_load(m.group(1)), dict):
            return text[m.end():]
    except yaml.YAMLError:
        pass
    return text


def chunk_markdown(text: str, max_chars: int, overlap: int) -> list[Chunk]:
    text = strip_frontmatter(text.replace("\r\n", "\n"))
    sections: list[tuple[str, list[str]]] = [("", [])]
    stack: list[tuple[int, str]] = []
    fence: str | None = None
    for line in text.split("\n"):
        m = _FENCE.match(line)
        if m:
            marker = m.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        elif fence is None:
            h = _HEADING.match(line)
            if h:
                level = len(h.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, h.group(2)))
                sections.append((" > ".join(t for _, t in stack), []))
                continue
        sections[-1][1].append(line)

    chunks = []
    for heading, lines in sections:
        for part in split_text("\n".join(lines), max_chars, overlap):
            chunks.append(Chunk(text=part, heading=heading))
    return chunks


def extract_pdf_pages(data: bytes) -> list[str]:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractError("PDF is password protected")
        return [(page.extract_text() or "") for page in reader.pages]
    except ExtractError:
        raise
    except Exception as e:  # pypdf raises many different types on broken files
        raise ExtractError(f"could not read PDF: {e}") from e


def chunk_pdf(pages: list[str], max_chars: int, overlap: int) -> list[Chunk]:
    chunks = []
    for i, text in enumerate(pages, start=1):
        for part in split_text(text, max_chars, overlap):
            chunks.append(Chunk(text=part, page=i))
    return chunks


def split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    for para in re.split(r"\n[ \t]*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            pieces.extend(_split_words(para, max_chars - overlap))

    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if not cur:
            cur = p
        elif len(cur) + 2 + len(p) <= max_chars:
            cur = f"{cur}\n\n{p}"
        else:
            chunks.append(cur)
            tail = _tail(cur, overlap)
            cur = f"{tail} {p}" if tail and len(tail) + 1 + len(p) <= max_chars else p
    if cur:
        chunks.append(cur)
    return chunks


def _split_words(text: str, size: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for word in text.split():
        while len(word) > size:  # pathological: one "word" longer than a chunk
            if cur:
                out.append(cur)
                cur = ""
            out.append(word[:size])
            word = word[size:]
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= size:
            cur = f"{cur} {word}"
        else:
            out.append(cur)
            cur = word
    if cur:
        out.append(cur)
    return out


def _tail(text: str, n: int) -> str:
    if n <= 0:
        return ""
    tail = text[-n:]
    if len(text) > n and not text[-n - 1].isspace():
        cut = tail.find(" ")
        tail = tail[cut + 1:] if cut != -1 else ""
    return tail.strip()
