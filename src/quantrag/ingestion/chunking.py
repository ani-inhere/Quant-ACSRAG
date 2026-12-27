from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from quantrag.text import count_tokens

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_EQUATION_TAG = re.compile(r"\\tag\{([^}]+)\}")
_DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_PARAMETER_NUMBER = re.compile(r"(?<![\w.])(?!(?:0|1)(?![\d.]))\d+(?:\.\d+)?")
_ID_NAMESPACE = uuid.UUID("6f1d2c1e-7a54-4b3e-9a55-0c5d7f1e2a11")


@dataclass
class Block:
    text: str
    atomic: bool


@dataclass
class Parent:
    id: str
    doc_id: str
    title: str
    section: str
    position: int
    text: str


@dataclass
class Child:
    id: str
    parent_id: str
    doc_id: str
    title: str
    section: str
    text: str
    equations: list[str] = field(default_factory=list)
    states_parameters: bool = False


@dataclass
class ChunkedDocument:
    doc_id: str
    title: str
    parents: list[Parent]
    children: list[Child]


def equation_tags(text: str) -> list[str]:
    return [tag for math in _DISPLAY_MATH.findall(text) for tag in _EQUATION_TAG.findall(math)]


def states_parameters(text: str) -> bool:
    prose = _DISPLAY_MATH.sub(" ", _EQUATION_TAG.sub(" ", text))
    return bool(_PARAMETER_NUMBER.search(prose)) or "$$" in text


def split_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    lines: list[str] = []
    mode = "text"

    def flush(atomic: bool = False) -> None:
        joined = "\n".join(lines).strip()
        if joined:
            is_table = all(line.lstrip().startswith("|") for line in lines if line.strip())
            blocks.append(Block(joined, atomic or is_table))
        lines.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if mode == "code":
            lines.append(line)
            if stripped.startswith("```"):
                flush(atomic=True)
                mode = "text"
        elif mode == "math":
            lines.append(line)
            if stripped.endswith("$$"):
                flush(atomic=True)
                mode = "text"
        elif stripped.startswith("```"):
            flush()
            lines.append(line)
            mode = "code"
        elif stripped.startswith("$$"):
            flush()
            lines.append(line)
            if len(stripped) > 4 and stripped.endswith("$$"):
                flush(atomic=True)
            else:
                mode = "math"
        elif not stripped:
            flush()
        else:
            lines.append(line)
    flush(atomic=mode != "text")
    return blocks


def _math_is_closed(text: str) -> bool:
    return text.count("$$") % 2 == 0 and text.replace("$$", "").count("$") % 2 == 0


def split_long_paragraph(text: str, limit: int) -> list[str]:
    sentences: list[str] = []
    for part in _SENTENCE_END.split(text):
        if sentences and not _math_is_closed(sentences[-1]):
            sentences[-1] += " " + part
        else:
            sentences.append(part)

    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and count_tokens(current) + count_tokens(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def pack(blocks: list[Block], limit: int) -> list[list[Block]]:
    groups: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for block in blocks:
        tokens = count_tokens(block.text)
        if current and size + tokens > limit:
            groups.append(current)
            current, size = [], 0
        current.append(block)
        size += tokens
    if current:
        groups.append(current)
    return groups


def split_sections(markdown: str, fallback_title: str) -> tuple[str, list[tuple[str, str]]]:
    title = ""
    sections: list[tuple[str, str]] = []
    headings: list[tuple[int, str]] = []
    body: list[str] = []
    in_code = False

    def close_section() -> None:
        text = "\n".join(body).strip()
        if text:
            path = " > ".join(name for _, name in headings) or "Preamble"
            sections.append((path, text))
        body.clear()

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match is None:
            body.append(line)
            continue
        close_section()
        level, name = len(match.group(1)), match.group(2).strip()
        if level == 1 and not title:
            title = name
            headings = []
            continue
        while headings and headings[-1][0] >= level:
            headings.pop()
        headings.append((level, name))
    close_section()
    return title or fallback_title, sections


def chunk_markdown(markdown: str, doc_id: str, parent_tokens: int = 1024, child_tokens: int = 256) -> ChunkedDocument:
    title, sections = split_sections(markdown, fallback_title=doc_id)
    parents: list[Parent] = []
    children: list[Child] = []

    for section, body in sections:
        blocks: list[Block] = []
        for block in split_blocks(body):
            if not block.atomic and count_tokens(block.text) > child_tokens:
                blocks += [Block(piece, False) for piece in split_long_paragraph(block.text, child_tokens)]
            else:
                blocks.append(block)

        for part, parent_blocks in enumerate(pack(blocks, parent_tokens)):
            parent_id = str(uuid.uuid5(_ID_NAMESPACE, f"{doc_id}|{section}|p{part}"))
            parent_body = "\n\n".join(block.text for block in parent_blocks)
            parents.append(Parent(parent_id, doc_id, title, section, len(parents), f"## {section}\n\n{parent_body}"))

            for index, child_blocks in enumerate(pack(parent_blocks, child_tokens)):
                child_body = "\n\n".join(block.text for block in child_blocks)
                children.append(
                    Child(
                        id=str(uuid.uuid5(_ID_NAMESPACE, f"{parent_id}|c{index}")),
                        parent_id=parent_id,
                        doc_id=doc_id,
                        title=title,
                        section=section,
                        text=f"{title} > {section}\n\n{child_body}",
                        equations=equation_tags(child_body),
                        states_parameters=states_parameters(child_body),
                    )
                )
    return ChunkedDocument(doc_id, title, parents, children)
