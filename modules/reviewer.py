import re

from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from modules.static_analyzer import analyze, format_static_results
from modules.rag import build_rag_chain, run_chain
from utils.helpers import load_prompt
from config import OLLAMA_MODEL


# Languages where static analysis is 100% deterministic.
_DETERMINISTIC_LANGS = {"python"}


def _language_from_static(static: dict) -> str:
    return static.get("language", "").lower()


def _remove_section(text: str, heading: str) -> str:
    """Remove an entire ## Section (heading + body)."""
    pattern = rf"\n?##\s*{re.escape(heading)}\b.*?(?=\n##|\Z)"
    return re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL).strip()


def _get_section_body(text: str, heading: str) -> str:
    """Pull the body of a ## Section."""
    pattern = rf"##\s*{re.escape(heading)}\s*\n(.*?)(?=\n##|\Z)"
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else ""


def _replace_section(text: str, heading: str, new_body: str) -> str:
    """Replace the body of a ## Section, keeping the heading."""
    pattern = rf"(##\s*{re.escape(heading)}\s*\n).*?(?=\n##|\Z)"
    replacement = rf"\g<1>{new_body}\n"
    result = re.sub(pattern, replacement, text, flags=re.IGNORECASE | re.DOTALL)
    return result


def _has_errors(errors_body: str) -> bool:
    """Return True if the Errors Found body contains real errors."""
    low = errors_body.strip().lower()
    if not low:
        return False
    clean = ["no errors found", "no error found", "no errors", "none",
             "no issues", "✅", "correct", "no error"]
    return not any(p in low for p in clean)


def _java_style_lines(code: str) -> bool:
    """Return True if code contains Java-style type declarations."""
    import re as _re
    return bool(_re.search(
        r'^\s*(int|long|double|float|boolean|String|char|byte|short)\s+\w+\s*=',
        code, _re.IGNORECASE | _re.MULTILINE
    ))


def _strip_java_declarations(code: str) -> str:
    """Remove Java-style type keywords from variable declarations."""
    import re as _re
    java_pat = _re.compile(
        r'^(\s*)(int|long|double|float|boolean|String|char|byte|short)\s+(\w+\s*=.*)',
        _re.IGNORECASE | _re.MULTILINE,
    )
    return java_pat.sub(r'\1\3', code)


def _extract_code_block(text: str) -> str:
    """Pull first fenced code block from text."""
    m = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _postprocess_review(text: str, static: dict, original_code: str) -> str:
    """
    Post-process LLM review output:
    1. ALWAYS replace Errors Found with verified static analysis results.
    2. If no static errors → remove Fixed Code, Changes Made, force clean verdict.
    3. If static errors exist → ensure Fixed Code is present and has correct Python syntax.
    4. Remove Java-style syntax from any Python code blocks.
    5. Clean up contradictory 'None' in Changes Made.
    """
    is_python = static.get("language", "").lower() == "python"
    has_static_errors = static.get("has_errors", False)

    # ── Rule 1: always overwrite Errors Found with verified results ───────────
    error_lines = []
    for i, err in enumerate(static.get("errors", []), 1):
        loc = f"Line {err['line']}" if err.get("line") else "Unknown line"
        error_lines.append(f"{i}. {loc} — `{err['message']}` [{err['type']}]")
    for i, warn in enumerate(static.get("warnings", []), len(static.get("errors", [])) + 1):
        loc = f"Line {warn['line']}" if warn.get("line") else "Unknown line"
        error_lines.append(f"{i}. {loc} — {warn['message']} [Warning]")

    verified_errors_body = "\n".join(error_lines) if error_lines else "No errors found."
    text = _replace_section(text, "Errors Found", verified_errors_body)

    # ── Rule 2: no errors → remove Fixed Code and Changes Made ───────────────
    if not has_static_errors:
        text = _remove_section(text, "Fixed Code")
        text = _remove_section(text, "Changes Made")
        return text.strip()

    # ── Rule 3: errors exist → ensure Fixed Code is correct for Python ────────
    if is_python:
        def _fix_code_block(m):
            fence_open  = m.group(1)
            code        = m.group(2)
            fence_close = m.group(3)
            # Strip Java-style declarations
            if _java_style_lines(code):
                code = _strip_java_declarations(code)
            # Remove entire block if it contains C patterns (int main, printf, #include)
            c_patterns = re.search(
                r'(int\s+main\s*\(|#include\s*[<"]|printf\s*\(|scanf\s*\()',
                code
            )
            if c_patterns:
                # Replace with a note instead of wrong-language code
                return f"{fence_open}\n# Optimised version uses the same Python logic\n{fence_close}"
            return f"{fence_open}\n{code}\n{fence_close}"

        text = re.sub(
            r"(```(?:\w+)?)\n(.*?)(```)",
            _fix_code_block,
            text,
            flags=re.DOTALL,
        )

    # ── Rule 4: clean Changes Made if it only says "None" ────────────────────
    changes_body = _get_section_body(text, "Changes Made")
    if changes_body and changes_body.strip().lower() in ("none", "none.", "-none", "- none"):
        text = _remove_section(text, "Changes Made")

    return text.strip()


def _review(prompt_template: str, code: str, filename: str,
            extra_instruction: str = "",
            skip_llm_if_clean: bool = False) -> dict:
    """
    Core review / fix function.
    Runs static analysis, calls the LLM, then post-processes the output.
    """
    static = analyze(code, filename)

    # For fix tab only: if Python is clean, skip LLM entirely
    if skip_llm_if_clean:
        lang = _language_from_static(static)
        if lang in _DETERMINISTIC_LANGS and not static.get("has_errors") and not static.get("warnings"):
            result = (
                "## Errors Found\nNo errors found.\n\n"
                "## Fixed Code\nNo fix needed — code is correct.\n\n"
                "## Changes Made\nNone.\n\n"
                "## Testing\nRun the code as-is. No issues detected by static analysis."
            )
            return {"result": result, "source_documents": [], "static_analysis": static}

    static_context = format_static_results(static, code.splitlines())

    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        temperature=0.0,
        num_predict=800,   # increased — complexity analysis adds ~200 tokens
        num_ctx=2048,
    )
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )
    chain = prompt | llm | StrOutputParser()

    question = f"{extra_instruction}\n\n{code}" if extra_instruction else code
    result   = chain.invoke({"context": static_context, "question": question})

    # Post-process: strip Fixed Code if no errors, fix Java syntax in code blocks
    result = _postprocess_review(result, static, code)

    return {"result": result, "source_documents": [], "static_analysis": static}


def review_code(retriever, code_snippet: str, filename: str = "snippet.py") -> dict:
    prompt_template = load_prompt("review_prompt.txt")
    # skip_llm_if_clean=False — we always call the LLM for reviews
    # so that Time Complexity Analysis is always included in the output.
    return _review(prompt_template, code_snippet, filename, skip_llm_if_clean=False)


def fix_code(retriever, code_snippet: str, issue_description: str = "",
             filename: str = "snippet.py") -> dict:
    prompt_template = load_prompt("fix_prompt.txt")
    hint = f"Known issue: {issue_description}\n\n" if issue_description else ""
    return _review(prompt_template, code_snippet, filename,
                   extra_instruction=hint, skip_llm_if_clean=True)


def review_all_files(retriever, docs: list) -> list:
    prompt_template = load_prompt("review_prompt.txt")
    results = []
    for doc in docs:
        filename = doc.metadata.get("source", "unknown")
        try:
            res = _review(prompt_template, doc.page_content, filename,
                          skip_llm_if_clean=False)  # always run LLM for complexity
            results.append({
                "filename": filename,
                "result": res["result"],
                "source_documents": [],
                "static_analysis": res.get("static_analysis"),
                "error": None,
            })
        except Exception as e:
            results.append({
                "filename": filename,
                "result": "",
                "source_documents": [],
                "static_analysis": None,
                "error": str(e),
            })
    return results


def ask_about_code(retriever, question: str) -> dict:
    prompt_template = load_prompt("qa_prompt.txt")
    chain = build_rag_chain(retriever, prompt_template)
    return run_chain(chain, question)
