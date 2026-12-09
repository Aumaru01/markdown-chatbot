"""Markdown -> heading-aware chunks."""
import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def parse_markdown(md: str) -> tuple[str, list[str], list[tuple[str, str]]]:
    """Return (title, headings, sections). Each section is (heading_path, body).

    Lines starting with '#' inside code fences are not treated as headings.
    """
    sections: list[tuple[str, str]] = []
    headings: list[str] = []
    path: list[str] = []
    buf: list[str] = []
    in_fence = False
    title = ""

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(path), body))
        buf.clear()

    for line in md.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            path = path[: level - 1] + [text]
            headings.append(text)
            if level == 1 and not title:
                title = text
            continue
        buf.append(line)
    flush()
    return title, headings, sections


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text by paragraphs into pieces <= max_chars, with character overlap."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = re.split(r"\n\s*\n", text)
    pieces: list[str] = []
    cur = ""
    for para in paragraphs:
        # a single huge paragraph: hard split
        while len(para) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(para[:max_chars])
            para = para[max_chars - overlap:]
        candidate = f"{cur}\n\n{para}" if cur else para
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            pieces.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = f"{tail}\n\n{para}" if tail else para
    if cur:
        pieces.append(cur)
    return [p.strip() for p in pieces if p.strip()]


def chunk_markdown(md: str, max_chars: int = 1200, overlap: int = 150) -> dict:
    title, headings, sections = parse_markdown(md)
    chunks = []
    for heading, body in sections:
        for piece in _split_long(body, max_chars, overlap):
            chunks.append({"heading": heading, "text": piece})
    if not chunks and md.strip():  # e.g. document with only headings
        chunks.append({"heading": title, "text": md.strip()[:max_chars]})
    return {"title": title, "headings": headings, "chunks": chunks}
