"""Markdown -> heading-aware chunks."""
import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def clean_heading(text: str) -> str:
    """Remove markdown decoration often produced by Google Docs / Word exports,
    e.g. '***\\# PROFILE***' -> 'PROFILE', '**รูปแบบที่ 1**' -> 'รูปแบบที่ 1'."""
    t = re.sub(r"\\(.)", r"\1", text)          # \# -> #, \- -> -
    t = re.sub(r"[*`]+", "", t)                  # bold / italic / code markers
    t = re.sub(r"^_+|_+$", "", t.strip())         # _italic_ wrappers (keep inner snake_case)
    t = t.strip().lstrip("#").strip()             # leftover '# ' from escaped headings
    return re.sub(r"\s+", " ", t)


def parse_markdown(md: str) -> tuple[str, list[str], list[tuple[str, str]]]:
    """Return (title, headings, sections). Each section is (heading_path, body).

    - lines starting with '#' inside code fences are not treated as headings
    - heading text is cleaned (clean_heading); empty headings are ignored
    - title = the H1 only if the document has exactly one H1 (a file with many H1s is a
      collection of tasks, its first H1 is not the document title) -> else ""
    """
    sections: list[tuple[str, str]] = []
    headings: list[str] = []
    path: list[str] = []
    buf: list[str] = []
    in_fence = False
    h1s: list[str] = []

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
        if m and clean_heading(m.group(2)):
            flush()
            level, text = len(m.group(1)), clean_heading(m.group(2))
            path = path[: level - 1] + [text]
            headings.append(text)
            if level == 1:
                h1s.append(text)
            continue
        if m:  # empty heading such as "# " -> just skip the line
            continue
        buf.append(line)
    flush()
    title = h1s[0] if len(h1s) == 1 else ""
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
    # per-section summary for the file router: leaf heading + first line of its body
    seen, summaries = set(), []
    for heading, body in sections:
        leaf = heading.split(" > ")[-1] if heading else title
        if leaf and leaf not in seen:
            seen.add(leaf)
            first = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
            summaries.append({"heading": leaf, "snippet": clean_heading(first)})
    return {"title": title, "headings": headings, "chunks": chunks, "sections": summaries}
