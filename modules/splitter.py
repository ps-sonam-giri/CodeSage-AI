from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language


# Map file extensions to LangChain Language enum values
LANGUAGE_MAP = {
    "py": Language.PYTHON,
    "js": Language.JS,
    "ts": Language.JS,
    "cpp": Language.CPP,
    "c": Language.C,
    "java": Language.JAVA,
    "html": Language.HTML,
}


def split_documents(documents: list[Document]) -> list[Document]:
    """
    Split documents into chunks using language-aware splitters where possible,
    falling back to a generic recursive splitter for unsupported languages.
    """
    chunks = []

    for doc in documents:
        lang_key = doc.metadata.get("language", "")
        lang_enum = LANGUAGE_MAP.get(lang_key)

        if lang_enum:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=lang_enum,
                chunk_size=1000,
                chunk_overlap=150,
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
            )

        split = splitter.split_documents([doc])
        chunks.extend(split)

    return chunks
