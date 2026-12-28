"""Safe loading of uploaded code (ZIP archives and pasted snippets).

Security notes:
- ZIP entries are validated before anything is written: no absolute paths,
  no ``..`` traversal, no symlinks, no encrypted entries, and only supported
  source extensions are extracted at all.
- Zip-bomb guards: entry count, per-file size, total uncompressed size and
  compression ratio are all capped, and bytes are counted again while
  streaming to disk (headers can lie).
- ``extract_zip`` never deletes an existing directory tree. Callers pass a
  fresh per-session temporary directory, so concurrent users on Streamlit
  Community Cloud cannot overwrite or read each other's uploads.
"""

import os
import stat
import zipfile
from pathlib import Path, PurePosixPath

from langchain_core.documents import Document

from config import (
    MAX_EXTRACTED_BYTES,
    MAX_FILE_BYTES,
    MAX_INDEX_FILES,
    MAX_SNIPPET_CHARS,
    MAX_TOTAL_INDEX_CHARS,
    MAX_ZIP_ENTRIES,
    MAX_ZIP_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
)

_SUPPORTED = {ext.lower() for ext in SUPPORTED_EXTENSIONS}
_SKIP_DIRS = {".git", "__macosx", "node_modules", ".venv", "venv", "__pycache__"}
_MAX_COMPRESSION_RATIO = 100


def _safe_entry_name(name: str):
    """Return a safe relative PurePosixPath for a ZIP entry, or None to skip."""
    # ZIP names use forward slashes; also neutralise backslashes from
    # archives created on Windows.
    normalised = name.replace("\\", "/")
    path = PurePosixPath(normalised)
    if path.is_absolute() or not path.parts:
        return None
    if any(part in ("..", "") for part in path.parts):
        return None
    if any(part.lower() in _SKIP_DIRS for part in path.parts[:-1]):
        return None
    if path.name.startswith("."):
        return None
    if path.suffix.lower() not in _SUPPORTED:
        return None
    return path


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(mode)


def extract_zip(zip_file, extract_to: str) -> str:
    """Safely extract supported source files from a ZIP into ``extract_to``.

    ``extract_to`` should be a fresh, empty, per-session directory.
    Raises ValueError with a user-safe message on any limit violation.
    """
    if isinstance(zip_file, (str, os.PathLike)) and os.path.exists(zip_file):
        if os.path.getsize(zip_file) > MAX_ZIP_UPLOAD_BYTES:
            raise ValueError(
                f"ZIP is too large (limit {MAX_ZIP_UPLOAD_BYTES // (1024 * 1024)} MB)."
            )

    dest_root = Path(extract_to).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    total_written = 0
    seen = set()
    try:
        archive = zipfile.ZipFile(zip_file, "r")
    except zipfile.BadZipFile:
        raise ValueError("That file is not a valid ZIP archive.") from None

    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ValueError(
                f"ZIP has too many entries (limit {MAX_ZIP_ENTRIES})."
            )
        for info in infos:
            if info.is_dir():
                continue
            rel = _safe_entry_name(info.filename)
            if rel is None:
                continue
            if _is_symlink(info):
                continue
            if info.flag_bits & 0x1:  # encrypted entry
                continue
            if str(rel) in seen:
                continue
            if (
                info.compress_size > 0
                and info.file_size > 1024 * 1024
                and info.file_size / info.compress_size > _MAX_COMPRESSION_RATIO
            ):
                raise ValueError("ZIP compression ratio looks like a zip bomb.")
            if info.file_size > MAX_FILE_BYTES:
                continue  # oversized single file: skip, don't fail the ZIP
            if total_written + info.file_size > MAX_EXTRACTED_BYTES:
                raise ValueError("ZIP expands to more than the allowed size.")

            target = (dest_root / Path(*rel.parts)).resolve()
            if dest_root not in target.parents:
                continue  # traversal attempt that slipped past name checks
            target.parent.mkdir(parents=True, exist_ok=True)

            written = 0
            with archive.open(info, "r") as src, open(target, "wb") as out:
                while True:
                    chunk = src.read(64 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_FILE_BYTES or (
                        total_written + written > MAX_EXTRACTED_BYTES
                    ):
                        out.close()
                        target.unlink(missing_ok=True)
                        raise ValueError(
                            "ZIP expands to more than the allowed size."
                        )
                    out.write(chunk)
            total_written += written
            seen.add(str(rel))

    return str(dest_root)


def load_code_files(directory: str) -> list[Document]:
    """Load supported source files under ``directory`` as Documents.

    Caps file count, per-file size and total text so a hostile or accidental
    huge project cannot exhaust memory or embedding quota.
    """
    documents = []
    base = Path(directory)
    total_chars = 0

    for filepath in sorted(base.rglob("*")):
        if len(documents) >= MAX_INDEX_FILES:
            break
        if filepath.is_symlink() or not filepath.is_file():
            continue
        if filepath.suffix.lower() not in _SUPPORTED:
            continue
        try:
            if filepath.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = filepath.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue  # binary file with a source extension
        content = raw.decode("utf-8", errors="ignore")
        if not content.strip():
            continue
        if total_chars + len(content) > MAX_TOTAL_INDEX_CHARS:
            break
        total_chars += len(content)
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": str(filepath.relative_to(base)),
                    "language": filepath.suffix.lower().lstrip("."),
                    "filename": filepath.name,
                },
            )
        )

    return documents


def load_single_file(file_content: str, filename: str) -> list[Document]:
    """Wrap a single pasted snippet as a Document (size-capped)."""
    if len(file_content) > MAX_SNIPPET_CHARS:
        raise ValueError(
            f"Snippet is too large (limit {MAX_SNIPPET_CHARS:,} characters). "
            "Split it into smaller pieces."
        )
    safe_name = Path(filename.replace("\\", "/")).name or "snippet.py"
    ext = Path(safe_name).suffix.lower()
    return [
        Document(
            page_content=file_content,
            metadata={
                "source": safe_name,
                "language": ext.lstrip("."),
                "filename": safe_name,
            },
        )
    ]
