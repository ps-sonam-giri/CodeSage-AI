import os
from pathlib import Path


PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def load_prompt(filename: str) -> str:
    """
    Load a prompt template from the prompts/ directory.

    Args:
        filename: e.g. 'review_prompt.txt'

    Returns:
        The prompt as a string.

    Raises:
        FileNotFoundError if the file does not exist.
    """
    # Basename only: never let a caller escape the prompts directory.
    path = PROMPTS_DIR / Path(filename).name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def format_source_docs(source_documents: list) -> str:
    """
    Format a list of LangChain source Documents into a readable string
    showing the file path and a short content preview.
    """
    if not source_documents:
        return "_No source references found._"

    lines = []
    seen = set()
    for doc in source_documents:
        # Escape markdown metacharacters: filenames/previews are untrusted.
        src = str(doc.metadata.get("source", "unknown")).replace("`", "'").replace("[", "(").replace("]", ")")
        if src not in seen:
            seen.add(src)
            preview = doc.page_content[:120].replace("`", "'").replace("\n", " ").strip()
            lines.append(f"- **{src}**: `{preview}…`")

    return "\n".join(lines)


def ensure_dirs(*dirs: str) -> None:
    """Create one or more directories if they do not already exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def get_language_label(filename: str) -> str:
    """Return a Markdown code-fence language label from a filename."""
    ext_map = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".java": "java",
        ".cpp": "cpp",
        ".c": "c",
        ".html": "html",
        ".css": "css",
        ".md": "markdown",
    }
    ext = Path(filename).suffix.lower()
    return ext_map.get(ext, "")
