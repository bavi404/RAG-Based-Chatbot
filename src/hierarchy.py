"""Paper, section, subsection, and chunk links.

Retrieval indexes the small chunk. Generation reads the subsection around
that chunk, capped so a long section is not pasted in whole. Benchmark
passages have no subsection headings, so neighboring sentences form the
subsection. PDF text uses numbered headings such as "3.1 Model".
"""

from __future__ import annotations

import re

CONTEXT_LIMIT = 1500
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40
# Benchmark passages have no headings. Two sentences is the subsection.
SENTENCE_GROUP = 2

_SUBSECTION_LINE = re.compile(
    r"^(?P<num>(?:\d+\.)+\d+|[A-Z]\.\d+(?:\.\d+)*)\s+(?P<title>\S.{0,80})$"
)
_SENTENCE = re.compile(r"(?<=[.])\s+")
_PAGE = re.compile(r"\[PAGE\s+(\d+)\]", re.IGNORECASE)


def clean_page_markers(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Drop `[PAGE n]` markers and record where each page starts in the cleaned text."""
    parts: list[str] = []
    marks: list[tuple[int, int]] = []
    cursor = 0
    last = 0
    for match in _PAGE.finditer(text or ""):
        parts.append(text[last:match.start()])
        cursor += match.start() - last
        marks.append((cursor, int(match.group(1))))
        last = match.end()
    parts.append((text or "")[last:])
    return "".join(parts), marks


def page_at(marks: list[tuple[int, int]], offset: int) -> int | None:
    page = None
    for start, number in marks:
        if start <= offset:
            page = number
        else:
            break
    return page


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.split(text.strip()) if part.strip()]


def split_subsections(section_name: str, content: str) -> list[dict]:
    """Split a section on numbered subsection headings.

    Body text before the first heading stays under the section name. A section
    with no numbered heading is one subsection of that same name.
    """
    subsections = []
    current_name = section_name
    current_lines: list[str] = []
    found = False
    for line in content.splitlines():
        match = _SUBSECTION_LINE.match(line.strip())
        if match and len(line.strip()) <= 100:
            found = True
            text = "\n".join(current_lines).strip()
            if text:
                subsections.append({"name": current_name, "text": text})
            current_name = f"{match.group('num')} {match.group('title').strip()}"
            current_lines = []
        else:
            current_lines.append(line)
    tail = "\n".join(current_lines).strip()
    if tail:
        subsections.append({"name": current_name, "text": tail})
    if not found:
        text = content.strip()
        if not text:
            return []
        return [{"name": section_name, "text": text}]
    return subsections


def surrounding_context(subsection_text: str, chunk_text: str, limit: int = CONTEXT_LIMIT) -> str:
    """The subsection text, or a window of it centered on the matched chunk."""
    text = " ".join(subsection_text.split())
    if len(text) <= limit:
        return text
    chunk = " ".join(chunk_text.split())
    probe = chunk[:80]
    start = text.find(probe) if probe else -1
    if start < 0:
        return text[:limit]
    center = start + min(len(chunk), 80) // 2
    begin = max(0, center - limit // 2)
    end = min(len(text), begin + limit)
    begin = max(0, end - limit)
    return text[begin:end]


def build_hierarchy(sections: list[dict], paper: dict | None = None, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Turn detected sections into small chunks that point at their parents."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    paper = paper or {}
    chunks = []
    for section in sections:
        cleaned, marks = clean_page_markers(section.get("content", ""))
        for subsection in split_subsections(section.get("name", "Header"), cleaned):
            subsection_at = cleaned.find(subsection["text"][:80]) if subsection["text"] else -1
            pieces = [piece for piece in splitter.split_text(subsection["text"]) if piece.strip()]
            for piece in pieces:
                local = subsection["text"].find(piece[:80])
                offset = (subsection_at if subsection_at >= 0 else 0) + (local if local >= 0 else 0)
                chunks.append({
                    "text": piece,
                    "context": surrounding_context(subsection["text"], piece),
                    "section": section.get("name", "Header"),
                    "subsection": subsection["name"],
                    "section_start": section.get("start_line", 0),
                    "page": page_at(marks, offset),
                    "paper_id": paper.get("paper_id"),
                    "title": paper.get("title"),
                })
    return chunks


def chunks_from_passages(passages: list[dict], group: int = SENTENCE_GROUP) -> list[dict]:
    """Index each sentence, and keep the neighboring sentences as its subsection."""
    chunks = []
    for passage in passages:
        sentences = split_sentences(passage["text"])
        if not sentences:
            continue
        groups = [sentences[index:index + group] for index in range(0, len(sentences), group)]
        for group_index, sentences_in_group in enumerate(groups):
            subsection = (
                passage["section"]
                if len(groups) == 1
                else f"{passage['section']} {group_index + 1}"
            )
            subsection_text = " ".join(sentences_in_group)
            for sentence in sentences_in_group:
                chunks.append({
                    "text": sentence,
                    "context": surrounding_context(subsection_text, sentence),
                    "section": passage["section"],
                    "subsection": subsection,
                    "section_start": 0,
                    "passage_id": passage["passage_id"],
                    "paper_id": passage["paper_id"],
                    "title": passage["title"],
                })
    return chunks


def collapse_parents(ranked: list[tuple]) -> list[tuple]:
    """One row per parent passage, in the order of its best child chunk.

    The text becomes the subsection context, so the reader sees the match and
    the sentences around it. The passage id stays the parent, which is what
    the gold labels refer to.
    """
    collapsed = []
    seen = set()
    for chunk, score in ranked:
        parent_id = chunk.get("passage_id") or id(chunk)
        if parent_id in seen:
            continue
        seen.add(parent_id)
        parent = dict(chunk)
        parent["text"] = chunk.get("context") or chunk["text"]
        collapsed.append((parent, score))
    return collapsed


def format_chunk_context(chunk: dict) -> str:
    """Label the paper, section, subsection, the match, and its surroundings."""
    lines = []
    if chunk.get("title"):
        lines.append(f"Paper: {chunk['title']}")
    lines.append(f"Section: {chunk.get('section', '')}")
    subsection = chunk.get("subsection")
    if subsection and subsection != chunk.get("section"):
        lines.append(f"Subsection: {subsection}")
    if chunk.get("page"):
        lines.append(f"Page: {chunk['page']}")
    lines.append(f"Matched excerpt: {chunk.get('text', '')}")
    context = chunk.get("context") or ""
    if context.strip() and context.strip() != (chunk.get("text") or "").strip():
        lines.append(f"Surrounding context: {context}")
    return "\n".join(lines)
