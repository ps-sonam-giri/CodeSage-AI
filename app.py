import os
import re
import tempfile
from pathlib import Path

import streamlit as st

from config import UPLOAD_FOLDER
from modules.loader import extract_zip, load_code_files, load_single_file
from modules.splitter import split_documents
from modules.vectordb import build_vectorstore, get_retriever
from modules.reviewer import review_code, review_all_files, fix_code, ask_about_code
from utils.helpers import format_source_docs, ensure_dirs, get_language_label

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CodeSage AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_dirs(UPLOAD_FOLDER)

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
EXT_TO_LANG = {
    ".py": "python", ".java": "java", ".cpp": "cpp",
    ".c": "c", ".js": "javascript", ".ts": "typescript",
    ".html": "html", ".css": "css", ".md": "markdown",
}

LANG_NAMES = {
    "python": "Python", "java": "Java", "cpp": "C++",
    "c": "C", "javascript": "JavaScript", "typescript": "TypeScript",
    "html": "HTML", "css": "CSS", "markdown": "Markdown",
}

SUPPORTED_EXTENSIONS = list(EXT_TO_LANG.keys())


def _detect_lang_from_code(code: str) -> str:
    """Detect language from code content."""
    if re.search(r'\bpublic\s+class\s+\w+|\bSystem\.out\.print|\bimport\s+java\.', code):
        return "java"
    if re.search(r'#include\s*[<"]', code):
        return "cpp" if re.search(r'iostream|vector|namespace\s+std', code) else "c"
    if re.search(r'\bconsole\.log\b|\bconst\s+\w+\s*=|\blet\s+\w+\s*=|\bfunction\s+\w+', code):
        return "javascript"
    if re.search(r':\s*(string|number|boolean|any)\b', code):
        return "typescript"
    if re.search(r'\bdef\s+\w+\s*\(|\bimport\s+\w+|\bprint\s*\(|\bclass\s+\w+:', code):
        return "python"
    return ""


def _validate_snippet(filename: str, code: str):
    """
    Validate that the filename extension matches the pasted code language.
    Returns (is_valid: bool, error_message: str).
    """
    ext = Path(filename).suffix.lower()

    if not ext:
        return False, "Filename must have an extension — e.g. `main.py`, `Sort.java`, `app.js`"

    if ext not in EXT_TO_LANG:
        supported = "  ".join(SUPPORTED_EXTENSIONS)
        return False, f"`{ext}` is not a supported extension. Supported: {supported}"

    detected = _detect_lang_from_code(code)
    expected = EXT_TO_LANG[ext]

    if detected and detected != expected:
        return False, (
            f"Language mismatch: filename `{filename}` expects "
            f"**{LANG_NAMES.get(expected, expected)}** code, "
            f"but the pasted code looks like **{LANG_NAMES.get(detected, detected)}**.\n\n"
            f"Either rename the file to match the language "
            f"(e.g. `Main.java` for Java) or paste the correct language code."
        )

    return True, ""


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "file_count" not in st.session_state:
    st.session_state.file_count = 0
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "snippet_code" not in st.session_state:
    st.session_state.snippet_code = ""
if "snippet_filename" not in st.session_state:
    st.session_state.snippet_filename = "snippet.py"
if "auto_review" not in st.session_state:
    st.session_state.auto_review = False
if "auto_review_result" not in st.session_state:
    st.session_state.auto_review_result = None
if "zip_docs" not in st.session_state:
    st.session_state.zip_docs = []
if "zip_review_results" not in st.session_state:
    st.session_state.zip_review_results = []
if "zip_review_done" not in st.session_state:
    st.session_state.zip_review_done = False
if "run_zip_review" not in st.session_state:
    st.session_state.run_zip_review = False

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/source-code.png", width=64)
    st.title("CodeSage AI 🧠")
    st.caption("Local AI-powered code reviewer — no data leaves your machine.")

    st.divider()
    st.subheader("📂 Load Your Project")

    input_method = st.radio(
        "Input method",
        ["Upload ZIP", "Paste code snippet"],
        horizontal=True,
    )

    if input_method == "Upload ZIP":
        uploaded_zip = st.file_uploader("Upload project ZIP", type=["zip"])

        if uploaded_zip and st.button("🔍 Index & Review All Files", use_container_width=True):
            with st.spinner("Extracting and indexing files…"):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp:
                        tmp.write(uploaded_zip.read())
                        tmp_path = tmp.name

                    extract_path = os.path.join(UPLOAD_FOLDER, "project")
                    extract_zip(tmp_path, extract_path)
                    os.unlink(tmp_path)

                    docs = load_code_files(extract_path)
                    if not docs:
                        st.error("No supported source files found in the ZIP.")
                    else:
                        chunks = split_documents(docs)
                        vs = build_vectorstore(
                            chunks,
                            existing_client=st.session_state.vectorstore,
                        )
                        st.session_state.vectorstore = vs
                        st.session_state.retriever = get_retriever(vs)
                        st.session_state.file_count = len(docs)
                        st.session_state.chat_history = []
                        st.session_state.snippet_code = ""
                        st.session_state.auto_review = False
                        st.session_state.auto_review_result = None
                        st.session_state.zip_docs = docs
                        st.session_state.zip_review_results = []
                        st.session_state.zip_review_done = False
                        st.session_state.run_zip_review = True
                        st.success(
                            f"✅ Indexed **{len(docs)} files** → **{len(chunks)} chunks**"
                        )
                except Exception as e:
                    st.error(f"Error during indexing: {e}")

    else:
        snippet_filename = st.text_input(
            "Filename — must match the language (e.g. main.py, Sort.java, app.js)",
            value="snippet.py",
        )
        snippet_content = st.text_area("Paste your code here", height=200)

        if st.button("🔍 Index & Review", use_container_width=True):
            if not snippet_content.strip():
                st.warning("Please paste some code first.")
            elif not snippet_filename.strip():
                st.warning("Please enter a filename with the correct extension.")
            else:
                valid, msg = _validate_snippet(snippet_filename, snippet_content)
                if not valid:
                    st.error(f"❌ {msg}")
                else:
                    with st.spinner("Indexing snippet…"):
                        try:
                            docs = load_single_file(snippet_content, snippet_filename)
                            chunks = split_documents(docs)
                            vs = build_vectorstore(
                                chunks,
                                existing_client=st.session_state.vectorstore,
                            )
                            st.session_state.vectorstore = vs
                            st.session_state.retriever = get_retriever(vs)
                            st.session_state.file_count = 1
                            st.session_state.chat_history = []
                            st.session_state.snippet_code = snippet_content
                            st.session_state.snippet_filename = snippet_filename
                            st.session_state.auto_review = True
                            st.session_state.auto_review_result = None
                            st.session_state.zip_docs = []
                            st.session_state.zip_review_results = []
                            st.session_state.zip_review_done = False
                            st.session_state.run_zip_review = False
                            st.success(f"✅ Indexed snippet → **{len(chunks)} chunks**")
                        except Exception as e:
                            st.error(f"Error during indexing: {e}")

    st.divider()

    if st.session_state.retriever:
        st.success(
            f"🟢 Project loaded — {st.session_state.file_count} file(s) in index"
        )
        if st.button("🗑️ Clear Index", use_container_width=True):
            if st.session_state.vectorstore is not None:
                try:
                    st.session_state.vectorstore._client.reset()
                except Exception:
                    pass
            st.session_state.vectorstore = None
            st.session_state.retriever = None
            st.session_state.file_count = 0
            st.session_state.chat_history = []
            st.session_state.snippet_code = ""
            st.session_state.auto_review = False
            st.session_state.auto_review_result = None
            st.session_state.zip_docs = []
            st.session_state.zip_review_results = []
            st.session_state.zip_review_done = False
            st.session_state.run_zip_review = False
            st.rerun()
    else:
        st.info("⬆️ Upload a project or paste code to get started.")

    st.divider()
    st.caption("Powered by Ollama · LangChain · ChromaDB")

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("🧠 CodeSage AI — Code Review & Bug Fix Assistant")

if not st.session_state.retriever:
    st.info(
        "👈 Use the sidebar to upload a project ZIP or paste a code snippet, "
        "then click Index to get started."
    )
    st.stop()

tab_review, tab_fix, tab_ask = st.tabs(
    ["🔎 Review Code", "🛠️ Fix Code", "💬 Ask About Code"]
)

# ---------------------------------------------------------------------------
# Tab 1 – Review
# ---------------------------------------------------------------------------
with tab_review:
    st.subheader("🔎 Code Review")

    # ── Auto file-wise review after ZIP upload ──────────────────────────────
    if st.session_state.run_zip_review and st.session_state.zip_docs:
        st.session_state.run_zip_review = False
        docs = st.session_state.zip_docs
        total = len(docs)
        results = []

        progress_bar = st.progress(0, text="Starting file-wise review…")
        status_text = st.empty()

        for i, doc in enumerate(docs):
            filename = doc.metadata.get("source", f"file_{i}")
            status_text.text(f"Reviewing {filename} ({i+1}/{total})…")
            try:
                res = review_code(
                    st.session_state.retriever,
                    doc.page_content,
                    filename=filename,
                )
                results.append({
                    "filename": filename,
                    "result": res["result"],
                    "error": None,
                })
            except Exception as e:
                results.append({
                    "filename": filename,
                    "result": "",
                    "error": str(e),
                })
            progress_bar.progress((i + 1) / total, text=f"Reviewed {i+1}/{total} files")

        status_text.empty()
        progress_bar.empty()
        st.session_state.zip_review_results = results
        st.session_state.zip_review_done = True

    # ── Display file-wise review results ────────────────────────────────────
    if st.session_state.zip_review_done and st.session_state.zip_review_results:
        results = st.session_state.zip_review_results
        total = len(results)
        failed = sum(1 for r in results if r["error"])

        st.markdown(f"### 📁 Project Review — {total} file(s) analysed")
        if failed:
            st.warning(f"{failed} file(s) could not be reviewed.")

        for r in results:
            icon = "❌" if r["error"] else "📄"
            with st.expander(f"{icon} {r['filename']}", expanded=False):
                if r["error"]:
                    st.error(f"Review failed: {r['error']}")
                else:
                    st.markdown(r["result"])

        st.divider()

    # ── Auto snippet review ──────────────────────────────────────────────────
    if st.session_state.auto_review and st.session_state.snippet_code:
        st.session_state.auto_review = False
        with st.spinner("Running code review…"):
            try:
                result = review_code(
                    st.session_state.retriever,
                    st.session_state.snippet_code,
                    filename=st.session_state.snippet_filename,
                )
                st.session_state.auto_review_result = result
            except Exception as e:
                st.session_state.auto_review_result = {"error": str(e)}

    if st.session_state.auto_review_result:
        res = st.session_state.auto_review_result
        if "error" in res:
            st.error(f"Review failed: {res['error']}")
        else:
            st.markdown("### 📋 Review")
            st.markdown(res["result"])
        st.divider()

    # ── Manual review ────────────────────────────────────────────────────────
    st.caption("Review a specific file or snippet manually:")
    review_input = st.text_area(
        "Code to review",
        value=st.session_state.snippet_code,
        height=280,
        placeholder="Paste code here…",
    )

    if st.button("Run Review", type="primary", key="btn_review"):
        if not review_input.strip():
            st.warning("Please enter some code to review.")
        else:
            with st.spinner("Reviewing…"):
                try:
                    result = review_code(
                        st.session_state.retriever,
                        review_input,
                        filename=st.session_state.snippet_filename,
                    )
                    st.markdown("### 📋 Review")
                    st.markdown(result["result"])
                except Exception as e:
                    st.error(f"Review failed: {e}")

# ---------------------------------------------------------------------------
# Tab 2 – Fix
# ---------------------------------------------------------------------------
with tab_fix:
    st.subheader("🛠️ Fix Code")
    st.caption("Paste broken or buggy code and optionally describe the issue.")

    col1, col2 = st.columns([2, 1])
    with col1:
        fix_input = st.text_area(
            "Buggy code",
            value=st.session_state.snippet_code,
            height=280,
            placeholder="Paste code to fix…",
        )
    with col2:
        issue_desc = st.text_area(
            "Describe the issue (optional)",
            height=140,
            placeholder="e.g. 'IndexError on line 12 when list is empty'",
        )

    if st.button("Fix Code", type="primary", key="btn_fix"):
        if not fix_input.strip():
            st.warning("Please enter some code to fix.")
        else:
            with st.spinner("Generating fix…"):
                try:
                    result = fix_code(
                        st.session_state.retriever,
                        fix_input,
                        issue_desc,
                        filename=st.session_state.snippet_filename,
                    )
                    st.markdown("### ✅ Fixed Code")
                    st.markdown(result["result"])
                except Exception as e:
                    st.error(f"Fix failed: {e}")

# ---------------------------------------------------------------------------
# Tab 3 – Chat / Ask
# ---------------------------------------------------------------------------
with tab_ask:
    st.subheader("💬 Ask About Your Code")
    st.caption(
        "Ask any question about your project — architecture, a specific function, "
        "dependencies, etc."
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask something about your codebase…")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = ask_about_code(st.session_state.retriever, user_question)
                    answer = result["result"]
                    st.markdown(answer)

                    sources = format_source_docs(result.get("source_documents", []))
                    if sources != "_No source references found._":
                        with st.expander("📎 Source references"):
                            st.markdown(sources)

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as e:
                    err_msg = f"Error: {e}"
                    st.error(err_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": err_msg}
                    )
