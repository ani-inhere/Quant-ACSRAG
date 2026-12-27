from __future__ import annotations

import pytest
from conftest import PAPERS

from quantrag.ingestion.chunking import chunk_markdown, split_blocks
from quantrag.text import count_tokens

PAPER_FILES = sorted(PAPERS.glob("*.md"))


@pytest.mark.parametrize("path", PAPER_FILES, ids=lambda p: p.stem)
def test_equations_are_never_split_and_never_lost(path):
    markdown = path.read_text(encoding="utf-8")
    chunked = chunk_markdown(markdown, path.stem)
    for chunk in chunked.parents + chunked.children:
        assert chunk.text.count("$$") % 2 == 0, chunk.section
    tags = [tag for child in chunked.children for tag in child.equations]
    assert len(tags) == markdown.count("\\tag{") == len(set(tags))


@pytest.mark.parametrize("path", PAPER_FILES, ids=lambda p: p.stem)
def test_every_child_sits_inside_its_parent(path):
    chunked = chunk_markdown(path.read_text(encoding="utf-8"), path.stem)
    parents = {p.id: p for p in chunked.parents}
    for child in chunked.children:
        parent = parents[child.parent_id]
        assert child.text.split("\n\n", 1)[1] in parent.text
        assert child.section == parent.section


def test_long_sections_split_into_small_children_but_equations_stay_whole():
    paragraph = "The spread is stationary. " * 60
    equation = "$$\n" + " + ".join(f"x_{{{i}}}" for i in range(120)) + " \\tag{9}\n$$"
    chunked = chunk_markdown(f"# T\n\n## 1. Long\n\n{paragraph}\n\n{equation}\n\n{paragraph}", "t", 1024, 64)
    with_math = [c for c in chunked.children if "$$" in c.text]
    assert len(chunked.children) > 3
    assert len(with_math) == 1 and with_math[0].equations == ["9"] and equation in with_math[0].text
    assert all(count_tokens(c.text) <= 64 + 16 for c in chunked.children if "$$" not in c.text)


def test_code_fences_and_tables_are_atomic():
    blocks = split_blocks("Intro.\n\n```python\nx = 1\n\ny = 2\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert [b.atomic for b in blocks] == [False, True, True]
    assert "y = 2" in blocks[1].text


def test_children_flag_sections_that_state_parameters():
    chunked = chunk_markdown((PAPERS / "04_ml_direction_logistic.md").read_text(encoding="utf-8"), "logit")
    flagged = {c.section for c in chunked.children if c.states_parameters}
    assert "3. Training Schedule" in flagged and "Abstract" not in flagged
