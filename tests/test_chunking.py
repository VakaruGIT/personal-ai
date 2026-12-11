from app.chunking import chunk_markdown, chunk_pdf, extract_pdf_pages, split_text
from tests.conftest import make_pdf


def test_split_short_text_is_one_chunk():
    assert split_text("  hello world  ", 100, 10) == ["hello world"]


def test_split_empty():
    assert split_text(" \n\n ", 100, 10) == []


def test_split_respects_max_and_overlaps():
    words = " ".join(f"word{i}" for i in range(200))
    chunks = split_text(words, 100, 20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # consecutive chunks share text at the boundary
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.split()[-1] in b.split()[:5]
    # nothing lost
    joined = " ".join(chunks).split()
    assert set(joined) == set(words.split())


def test_split_packs_paragraphs():
    text = "para one.\n\npara two.\n\npara three."
    assert split_text(text, 1000, 0) == [text]


def test_split_giant_word():
    chunks = split_text("x" * 250, 100, 10)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(c.replace(" ", "") for c in chunks).count("x") >= 250


def test_markdown_heading_paths():
    md = "intro text\n\n# A\nalpha\n## B\nbeta\n# C\ngamma\n"
    chunks = chunk_markdown(md, 500, 50)
    assert [(c.heading, c.text) for c in chunks] == [
        ("", "intro text"), ("A", "alpha"), ("A > B", "beta"), ("C", "gamma"),
    ]


def test_markdown_ignores_headings_in_code_fences_and_frontmatter():
    md = "---\ntitle: x\n---\n# Real\n```bash\n# not a heading\necho hi\n```\n"
    chunks = chunk_markdown(md, 500, 50)
    assert len(chunks) == 1
    assert chunks[0].heading == "Real"
    assert "# not a heading" in chunks[0].text
    assert "title: x" not in chunks[0].text


def test_markdown_skips_empty_sections():
    chunks = chunk_markdown("# A\n# B\ntext\n", 500, 50)
    assert [c.heading for c in chunks] == ["B"]


def test_pdf_pages():
    pages = extract_pdf_pages(make_pdf(["first page text", "second page text"]))
    assert "first page" in pages[0] and "second page" in pages[1]
    chunks = chunk_pdf(pages, 500, 50)
    assert [c.page for c in chunks] == [1, 2]


def test_leading_horizontal_rule_is_not_frontmatter():
    chunks = chunk_markdown("---\n\nintro para\n\n---\n\n# A\nbody", 500, 50)
    assert any("intro para" in c.text for c in chunks)
