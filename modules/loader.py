import os
import zipfile
import shutil
from pathlib import Path
from langchain_core.documents import Document
from config import SUPPORTED_EXTENSIONS, UPLOAD_FOLDER


def extract_zip(zip_file, extract_to: str) -> str:
    """Extract a ZIP file to a directory and return the path."""
    os.makedirs(extract_to, exist_ok=True)

    # Clear previous upload
    if os.path.exists(extract_to):
        shutil.rmtree(extract_to)
    os.makedirs(extract_to)

    with zipfile.ZipFile(zip_file, "r") as z:
        z.extractall(extract_to)

    return extract_to


def load_code_files(directory: str) -> list[Document]:
    """
    Walk a directory and load all supported source files as LangChain Documents.
    Each Document carries the file path and language in its metadata.
    """
    documents = []
    base = Path(directory)

    for filepath in base.rglob("*"):
        if filepath.is_file() and filepath.suffix in SUPPORTED_EXTENSIONS:
            try:
                content = filepath.read_text(encoding="utf-8", errors="ignore")
                if not content.strip():
                    continue  # skip empty files

                rel_path = str(filepath.relative_to(base))
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": rel_path,
                        "language": filepath.suffix.lstrip("."),
                        "filename": filepath.name,
                    },
                )
                documents.append(doc)
            except Exception as e:
                print(f"[loader] Skipping {filepath}: {e}")

    return documents


def load_single_file(file_content: str, filename: str) -> list[Document]:
    """Wrap a single pasted/uploaded file as a Document."""
    ext = Path(filename).suffix
    return [
        Document(
            page_content=file_content,
            metadata={
                "source": filename,
                "language": ext.lstrip("."),
                "filename": filename,
            },
        )
    ]
