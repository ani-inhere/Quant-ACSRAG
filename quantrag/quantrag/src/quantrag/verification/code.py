from __future__ import annotations

import re

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CLASS = re.compile(r"^\s*class\s", re.MULTILINE)


def code_blocks(answer: str) -> list[str]:
    return [block.strip() for block in _CODE_BLOCK.findall(answer)]


def strategy_code(answer: str) -> str | None:
    blocks = code_blocks(answer)
    with_class = [block for block in blocks if _CLASS.search(block)]
    if with_class:
        return max(with_class, key=len)
    return "\n\n".join(blocks) if blocks else None
