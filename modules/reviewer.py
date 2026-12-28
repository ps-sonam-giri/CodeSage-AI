import re

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from modules.static_analyzer import analyze, format_static_results
from modules.rag import NO_LLM_MESSAGE, build_rag_chain, get_llm, run_chain
from config import MAX_ISSUE_CHARS, MAX_QUESTION_CHARS, MAX_REVIEW_FILES, MAX_SNIPPET_CHARS
from utils.helpers import load_prompt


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
    2. If no static errors → remove Fixed Code and Changes Made.
    3. If static errors exist → replace Fixed Code and Changes Made with
       the OUTPUT OF code_fixer (deterministic, not LLM-generated).
    4. Handle truncated LLM output gracefully.
    """
    from modules.code_fixer import fix_code as deterministic_fix

    is_python      = static.get("language", "").lower() == "python"
    has_static_err = static.get("has_errors", False)

    # ── Build verified errors body ────────────────────────────────────────────
    error_lines = []
    for i, err in enumerate(static.get("errors", []), 1):
        loc = f"Line {err['line']}" if err.get("line") else "Unknown line"
        error_lines.append(f"{i}. {loc} — `{err['message']}` [{err['type']}]")
    for i, warn in enumerate(static.get("warnings", []),
                             len(static.get("errors", [])) + 1):
        loc = f"Line {warn['line']}" if warn.get("line") else "Unknown line"
        error_lines.append(f"{i}. {loc} — {warn['message']} [Warning]")
    verified_errors = "\n".join(error_lines) if error_lines else "No errors found."

    # ── Handle truncated output ───────────────────────────────────────────────
    has_errors_section = bool(re.search(r"##\s*Errors\s*Found", text, re.IGNORECASE))

    if not has_errors_section:
        lang_purpose = _get_section_body(text, "Language & Purpose") or \
                       f"{static.get('language', 'Unknown')} code."
        rebuilt  = f"## Language & Purpose\n{lang_purpose}\n\n"
        rebuilt += f"## Errors Found\n{verified_errors}\n\n"
        if has_static_err:
            fixed_code, changes = deterministic_fix(original_code, "snippet", static)
            lang = static.get("language", "python").lower()
            fence = "python" if lang == "python" else lang
            rebuilt += f"## Fixed Code\n```{fence}\n{fixed_code}\n```\n\n"
            rebuilt += "## Changes Made\n" + ("\n".join(changes) if changes else "- See errors above.") + "\n\n"
        rebuilt += "## Time Complexity Analysis\n- Name: Script\n- Time Complexity: O(1)\n- Space Complexity: O(1)\n- Improvement possible: No\n- How to improve: Not applicable\n\n"
        rebuilt += "## Rating\nFair — static analysis results shown above."
        return rebuilt.strip()

    # ── Replace Errors Found with verified content ────────────────────────────
    text = _replace_section(text, "Errors Found", verified_errors)

    # ── No errors → strip Fixed Code and Changes Made ─────────────────────────
    if not has_static_err:
        text = _remove_section(text, "Fixed Code")
        text = _remove_section(text, "Changes Made")
        return text.strip()

    # ── Errors exist → replace Fixed Code + Changes Made deterministically ────
    fixed_code, changes = deterministic_fix(original_code, "snippet", static)
    lang  = static.get("language", "python").lower()
    fence = "python" if lang == "python" else lang

    text = _replace_section(
        text, "Fixed Code",
        f"```{fence}\n{fixed_code}\n```"
    )
    changes_body = "\n".join(changes) if changes else "- See errors listed above."
    text = _replace_section(text, "Changes Made", changes_body)

    return text.strip()


def _review(prompt_template: str, code: str, filename: str,
            extra_instruction: str = "",
            skip_llm_if_clean: bool = False) -> dict:
    """
    Core review / fix function.
    Runs static analysis, calls the LLM, then post-processes the output.
    """
    if len(code) > MAX_SNIPPET_CHARS:
        raise ValueError(
            f"Code is too large to review at once (limit {MAX_SNIPPET_CHARS:,} "
            "characters). Split it into smaller files/snippets."
        )
    static = analyze(code, filename)

    # For fix tab only: if static analysis is clean, skip LLM entirely
    # (any language — clean code needs no fix, and the Fixer tab should
    # say so instead of showing a review with no Fixed Code section).
    if skip_llm_if_clean:
        if not static.get("has_errors") and not static.get("warnings"):
            result = (
                "## Errors Found\nNo errors found.\n\n"
                "## Fixed Code\nNo fix needed — code is correct.\n\n"
                "## Changes Made\nNone.\n\n"
                "## Testing\nRun the code as-is. No issues detected by static analysis."
            )
            return {"result": result, "source_documents": [], "static_analysis": static}

    static_context = format_static_results(static, code.splitlines())

    llm = get_llm(max_output_tokens=1500)
    if llm is None:
        # Static-analyzer-only mode (e.g. cloud deploy without API key):
        # deterministic errors + fix, honest note about missing LLM parts.
        result = _postprocess_review("", static, code)
        result += f"\n\n> {NO_LLM_MESSAGE}"
        return {"result": result, "source_documents": [], "static_analysis": static}
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )
    chain = prompt | llm | StrOutputParser()

    question = f"{extra_instruction}\n\n{code}" if extra_instruction else code
    result   = chain.invoke({"context": static_context, "question": question})

    # Post-process: inject verified errors + deterministic fixed code
    result = _postprocess_review(result, static, code)

    return {"result": result, "source_documents": [], "static_analysis": static}


def review_code(retriever, code_snippet: str, filename: str = "snippet.py") -> dict:
    prompt_template = load_prompt("review_prompt.txt")
    # skip_llm_if_clean=False — we always call the LLM for reviews
    # so that Time Complexity Analysis is always included in the output.
    return _review(prompt_template, code_snippet, filename, skip_llm_if_clean=False)


def fix_code(retriever, code_snippet: str, issue_description: str = "",
             filename: str = "snippet.py") -> dict:
    if len(issue_description) > MAX_ISSUE_CHARS:
        raise ValueError(f"Issue description is too long (limit {MAX_ISSUE_CHARS:,} characters).")
    prompt_template = load_prompt("fix_prompt.txt")
    hint = f"Known issue: {issue_description}\n\n" if issue_description else ""
    return _review(prompt_template, code_snippet, filename,
                   extra_instruction=hint, skip_llm_if_clean=True)


def review_all_files(retriever, docs: list) -> list:
    prompt_template = load_prompt("review_prompt.txt")
    results = []
    for doc in docs[:MAX_REVIEW_FILES]:  # quota guard: 1 LLM call per file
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
                # Never surface raw provider errors (may contain URLs/keys).
                "error": "Review failed for this file. Please try again.",
            })
    return results


def ask_about_code(retriever, question: str) -> dict:
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question is too long (limit {MAX_QUESTION_CHARS:,} characters).")
    prompt_template = load_prompt("qa_prompt.txt")
    chain = build_rag_chain(retriever, prompt_template)
    return run_chain(chain, question)
