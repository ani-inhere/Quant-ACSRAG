from __future__ import annotations

import hashlib
import re
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


def document_id(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "_", Path(path).stem.lower()).strip("_")


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_documents(target: Path) -> list[Path]:
    target = Path(target)
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)


def read_document(path: Path, cache_dir: Path | None = None) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.name}")
    if suffix != ".pdf":
        return path.read_text(encoding="utf-8")

    cached = cache_dir / f"{document_id(path)}.{file_hash(path)[:16]}.md" if cache_dir else None
    if cached is not None and cached.exists():
        return cached.read_text(encoding="utf-8")

    markdown = convert_pdf(path)
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(markdown, encoding="utf-8")
    return markdown


def convert_pdf(path: Path) -> str:
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PDF ingestion needs marker-pdf: pip install 'quantrag[pdf]'") from exc

    rendered = PdfConverter(artifact_dict=create_model_dict())(str(path))
    text, _, _ = text_from_rendered(rendered)
    return text
