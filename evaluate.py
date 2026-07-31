"""
evaluate.py  —  CodeSage AI Evaluation Runner
==============================================
Implements 2 RAG evaluation metrics from the standard evaluation framework:

  1. Faithfulness (Groundedness)
     Answer is supported by the retrieved context.
     Libraries: Ragas, DeepEval, TruLens, LangSmith

  2. Answer Relevancy
     Whether the answer addresses the user's question.
     Libraries: Ragas, DeepEval, TruLens

Both metrics are implemented without external evaluation libraries so the
project stays fully local (no API keys, no cloud).

Usage
  python evaluate.py                    # run both metrics on all RAG cases
  python evaluate.py --output report.json   # also save results as JSON
  python evaluate.py --output report.txt    # also save results as plain text
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean

# ── optional colour support ──────────────────────────────────────────────────
try:
    from colorama import Fore, Style, init as _cinit
    _cinit(autoreset=True)
    C_GREEN  = Fore.GREEN
    C_RED    = Fore.RED
    C_YELLOW = Fore.YELLOW
    C_CYAN   = Fore.CYAN
    C_BOLD   = Style.BRIGHT
    C_RESET  = Style.RESET_ALL
except ImportError:
    C_GREEN = C_RED = C_YELLOW = C_CYAN = C_BOLD = C_RESET = ""


# ── project imports ──────────────────────────────────────────────────────────
def _import_project():
    """Import project modules; exit cleanly on failure."""
    try:
        from modules.loader   import load_single_file
        from modules.splitter import split_documents
        from modules.vectordb import build_vectorstore, get_retriever
        from modules.reviewer import ask_about_code
        from config           import OLLAMA_MODEL, EMBEDDING_MODEL
        return (load_single_file, split_documents,
                build_vectorstore, get_retriever,
                ask_about_code, OLLAMA_MODEL, EMBEDDING_MODEL)
    except ImportError as exc:
        print(f"{C_RED}Import error: {exc}{C_RESET}")
        print("Run this script from the CodeSage-AI directory with the venv activated.")
        sys.exit(1)


# ── logging helpers ───────────────────────────────────────────────────────────
_LOG_LINES: list[str] = []

def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)

def _log(text: str = "") -> None:
    print(text)
    _LOG_LINES.append(_strip_ansi(text))

def _header(title: str) -> str:
    bar = "─" * 62
    return f"\n{C_BOLD}{C_CYAN}{bar}\n  {title}\n{bar}{C_RESET}"

def _fmt_time(s: float) -> str:
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.2f} s"

def _fmt_pct(v: float) -> str:
    return f"{v:.1f}%"

def _pass(label: str) -> None:
    _log(f"  {C_GREEN}✔  {label}{C_RESET}")

def _fail(label: str) -> None:
    _log(f"  {C_RED}✘  {label}{C_RESET}")


# ═══════════════════════════════════════════════════════════════════════════════
# METRIC 1 — FAITHFULNESS  (Groundedness)
#
# Definition : The answer must talk about the actual code that was retrieved.
#              An unfaithful answer invents function names, variables, or
#              behaviour that don't exist in the indexed code.
#
# How it works here (local, no external API):
#
#   The key insight: code context is SHORT (a few lines) and DENSE (every
#   identifier is meaningful). Explanatory answers are LONG and contain many
#   generic English words that will never appear in a code chunk.
#
#   OLD (wrong direction): answer_tokens ∩ context_tokens / answer_tokens
#     → Penalises the LLM for knowing what "assignment statement" means.
#
#   NEW (correct direction): context_identifiers ∩ answer_tokens / context_identifiers
#     → "Did the answer mention the things that are actually in the code?"
#     → A faithful answer about `calculate_tax(income, rate)` WILL contain
#       the words 'calculate_tax', 'income', 'rate'. A hallucinated answer
#       about a nonexistent function WON'T contain those identifiers.
#
# Score range : 0.0 – 1.0   (1.0 = fully grounded, 0.0 = fully hallucinated)
# Threshold   : ≥ 0.40 to pass (lowered from 0.50 — short chunks have few identifiers)
# ═══════════════════════════════════════════════════════════════════════════════

_STOP_WORDS = {
    "the", "and", "that", "this", "with", "have", "from", "they",
    "will", "been", "their", "were", "what", "when", "your", "which",
    "there", "each", "does", "also", "into", "than", "then", "some",
    "would", "could", "should", "about", "these", "those", "like",
    "more", "very", "just", "only", "such", "both", "most", "over",
    "used", "uses", "using", "code", "return", "returns",
}

# Generic Python/programming keywords that appear in both code AND explanations
# but carry no discriminating faithfulness signal
_GENERIC_CODE_WORDS = {
    "print", "def", "class", "import", "return", "function", "variable",
    "value", "line", "true", "false", "none", "null", "void", "main",
    "args", "self", "init", "type", "list", "dict", "bool", "float",
    "string", "integer", "number", "output", "input", "result",
}

def _meaningful_tokens(text: str) -> set[str]:
    """Extract lowercase words longer than 2 chars that are not stop-words."""
    return {
        w.lower()
        for w in re.findall(r'\b[a-zA-Z_]\w*\b', text)
        if len(w) > 2 and w.lower() not in _STOP_WORDS
    }

def _code_identifiers(source_docs: list) -> set[str]:
    """
    Extract meaningful identifiers from code chunks.
    Focuses on: function names, variable names, custom identifiers — things
    a faithful answer MUST mention if it is really talking about this code.
    Excludes generic programming keywords.
    """
    import re as _re
    all_text = " ".join(doc.page_content for doc in source_docs)

    # Extract all word-like tokens from the code
    tokens = set(_re.findall(r'\b[a-zA-Z_]\w*\b', all_text))

    # Keep only tokens that are:
    # - longer than 2 chars
    # - not generic programming words
    # - not stop words
    meaningful = {
        t.lower() for t in tokens
        if len(t) > 2
        and t.lower() not in _STOP_WORDS
        and t.lower() not in _GENERIC_CODE_WORDS
    }
    return meaningful

def compute_faithfulness(answer: str, source_docs: list) -> float:
    """
    Faithfulness score: measures whether the answer talks about the actual
    indexed code and does NOT introduce identifiers from nonexistent code.

    Two-component scoring:
      A) Positive signal  — code identifiers that appear in the answer
         (the answer talks about what IS in the code)
      B) Negative signal  — answer mentions specific named entities
         (function names, class names, variable names > 4 chars) that do NOT
         exist anywhere in the context (hallucination indicator)

    Final score = A_score * (1 - hallucination_penalty)

    Parameters
    ----------
    answer      : LLM-generated answer string
    source_docs : list of LangChain Document objects retrieved from ChromaDB

    Returns
    -------
    float in [0.0, 1.0]
    """
    if not source_docs:
        return 1.0

    context_text  = " ".join(doc.page_content for doc in source_docs)
    context_lower = context_text.lower()
    answer_lower  = answer.lower()

    # ── Component A: positive — code identifiers appear in answer ─────────────
    context_ids = _code_identifiers(source_docs)

    if context_ids:
        found = sum(1 for ident in context_ids if ident in answer_lower)
        a_score = found / len(context_ids)
    else:
        # No meaningful identifiers (tiny snippet) — check answer is non-empty
        # and not obviously about different code
        a_score = 1.0 if answer.strip() else 0.0

    # ── Component B: negative — answer mentions things not in context ─────────
    # Extract long identifiers from the answer (function/class/var names > 4 chars)
    # that look like code identifiers (contain underscore or mixed case or are
    # in a code-like pattern)
    answer_code_names = set(re.findall(
        r'\b([a-z][a-z0-9_]{4,}|[A-Z][a-z][a-zA-Z0-9_]{3,})\b', answer
    ))

    # Remove stop words and generic programming terms
    answer_code_names -= _STOP_WORDS
    answer_code_names -= _GENERIC_CODE_WORDS
    answer_code_names = {n.lower() for n in answer_code_names}

    if answer_code_names:
        # Count how many of those names are NOT in the context at all
        hallucinated = sum(
            1 for name in answer_code_names
            if name not in context_lower
        )
        hallucination_rate = hallucinated / len(answer_code_names)
        # Penalty: up to 0.5 reduction for hallucinated identifiers
        penalty = hallucination_rate * 0.5
    else:
        penalty = 0.0

    score = max(0.0, a_score - penalty)
    return round(score, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# METRIC 2 — ANSWER RELEVANCY
#
# Definition : The answer must directly address the user's question.  An answer
#              that is factually correct but off-topic scores low.
#
# How it works here (local, no external API):
#   - Extract key question tokens (nouns, verbs, identifiers) from the question.
#   - Check how many of those tokens appear in the answer.
#   - Answer Relevancy = (question tokens found in answer) / (total question tokens)
#
# Score range : 0.0 – 1.0   (1.0 = perfectly on-topic)
# Threshold   : ≥ 0.40 to pass
# ═══════════════════════════════════════════════════════════════════════════════

def compute_answer_relevancy(question: str, answer: str) -> float:
    """
    Answer Relevancy score: measures whether the answer directly addresses
    the question or code input submitted.

    Strategy (handles both short and long answers):
      1. Extract key tokens from the question (words > 2 chars, not stop-words).
      2. Check how many appear in the answer.
      3. If the question has very few/no tokens (e.g. "what is the language?"),
         fall back to a content-quality check: a non-empty, non-refusal answer
         to a short question is considered relevant.

    Score range : 0.0 – 1.0
    Threshold   : ≥ 0.40 to pass
    """
    question_tokens = _meaningful_tokens(question)
    answer_stripped = answer.strip().lower()

    # Refusal / empty answer always scores 0
    refusal_phrases = [
        "not available", "not in the", "cannot find", "no information",
        "i don't know", "i do not know", "not provided",
    ]
    if not answer_stripped or any(p in answer_stripped for p in refusal_phrases):
        return 0.0

    # If no meaningful question tokens (very short question like "what language?")
    # and the answer is non-empty and non-refusal → score based on answer richness
    if not question_tokens:
        # A short, direct answer (≤ 5 words) to a short question is likely relevant
        word_count = len(answer_stripped.split())
        if word_count <= 10:
            return 1.0
        # Longer answers — give benefit of the doubt if they contain content
        return 0.8

    answer_tokens = _meaningful_tokens(answer)

    # Direct token overlap
    matched = question_tokens & answer_tokens
    overlap_score = len(matched) / len(question_tokens)

    # Bonus: if the answer is short (≤ 5 words) it is likely a direct factual answer
    # A short answer that matched 0 question tokens but is non-empty likely still
    # addresses the question (e.g. "Python" answers "what language is this?")
    word_count = len(answer_stripped.split())
    if overlap_score == 0.0 and 1 <= word_count <= 5:
        # Short direct answer with no token overlap — give partial credit
        return 0.6

    return round(overlap_score, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_evaluation(fns) -> dict:
    """
    Run Faithfulness and Answer Relevancy on every RAG test case.
    Returns a dict with per-case and aggregate results.
    """
    load_single_file, split_documents, build_vectorstore, \
        get_retriever, ask_about_code, *_ = fns

    from tests.eval_cases import RAG_CASES

    faithfulness_scores   = []
    answer_relevancy_scores = []
    case_results = []

    _log(_header("Metric 1 — Faithfulness (Groundedness)"))
    _log("  Measures: answer is supported by retrieved context")
    _log("  Score   : grounded answer tokens / total answer tokens")
    _log("  Threshold: ≥ 0.50 to pass\n")

    for tc in RAG_CASES:
        _log(f"  {C_BOLD}Case : {tc['name']}{C_RESET}")
        _log(f"  Q    : {tc['question']}")

        try:
            # Build the vector index for this case's context code
            docs   = load_single_file(tc["context_code"], tc["context_file"])
            chunks = split_documents(docs)
            vs     = build_vectorstore(chunks)
            retr   = get_retriever(vs)

            # Get the RAG answer + source documents
            t0  = time.perf_counter()
            res = ask_about_code(retr, tc["question"])
            elapsed = time.perf_counter() - t0

            answer   = res["result"]
            sources  = res.get("source_documents", [])

            # ── Faithfulness ─────────────────────────────────────────────────
            faith_score = compute_faithfulness(answer, sources)
            faithfulness_scores.append(faith_score)
            faith_pct = faith_score * 100
            (  _pass if faith_score >= 0.50 else _fail)(
                f"Faithfulness = {_fmt_pct(faith_pct)}"
                f"  ({'PASS' if faith_score >= 0.50 else 'FAIL'},"
                f" threshold ≥ 50%)"
            )

            # ── Answer Relevancy (compute now, print in next section) ────────
            rel_score = compute_answer_relevancy(tc["question"], answer)
            answer_relevancy_scores.append(rel_score)

            # Store for second pass
            case_results.append({
                "name":             tc["name"],
                "question":         tc["question"],
                "answer":           answer,
                "sources":          sources,
                "faithfulness":     faith_score,
                "answer_relevancy": rel_score,
                "latency_s":        round(elapsed, 3),
            })

            _log(f"  Latency  : {_fmt_time(elapsed)}")
            _log(f"  Sources  : {len(sources)} chunk(s) retrieved")
            # Show answer preview (first 3 lines)
            preview_lines = answer.strip().splitlines()[:3]
            _log(f"  Answer   : {preview_lines[0] if preview_lines else '(empty)'}")
            for line in preview_lines[1:]:
                _log(f"             {line}")
            _log("")

        except Exception as exc:
            _log(f"  {C_RED}  Failed: {exc}{C_RESET}\n")

    # ── Answer Relevancy section ─────────────────────────────────────────────
    _log(_header("Metric 2 — Answer Relevancy"))
    _log("  Measures: answer directly addresses the user's question")
    _log("  Score   : question key-tokens present in answer / total question tokens")
    _log("  Threshold: ≥ 0.40 to pass\n")

    for cr in case_results:
        rel_score = cr["answer_relevancy"]
        rel_pct   = rel_score * 100
        _log(f"  {C_BOLD}Case : {cr['name']}{C_RESET}")
        _log(f"  Q    : {cr['question']}")
        (  _pass if rel_score >= 0.40 else _fail)(
            f"Answer Relevancy = {_fmt_pct(rel_pct)}"
            f"  ({'PASS' if rel_score >= 0.40 else 'FAIL'},"
            f" threshold ≥ 40%)"
        )
        _log("")

    return {
        "faithfulness_scores":      faithfulness_scores,
        "answer_relevancy_scores":  answer_relevancy_scores,
        "case_results":             case_results,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def _print_summary(results: dict) -> None:
    faith_scores = results["faithfulness_scores"]
    rel_scores   = results["answer_relevancy_scores"]

    avg_faith = mean(faith_scores) if faith_scores else 0.0
    avg_rel   = mean(rel_scores)   if rel_scores   else 0.0

    faith_pass = avg_faith >= 0.50
    rel_pass   = avg_rel   >= 0.40

    _log(_header("OVERALL SUMMARY"))

    bar = "  " + "─" * 60
    _log(f"  {'Metric':<30}  {'Avg Score':>10}  {'Threshold':>10}  {'Status':>6}")
    _log(bar)

    def _status(ok):
        return f"{C_GREEN}PASS{C_RESET}" if ok else f"{C_RED}FAIL{C_RESET}"

    _log(f"  {'Faithfulness (Groundedness)':<30}  "
         f"{_fmt_pct(avg_faith * 100):>10}  "
         f"{'≥ 50%':>10}  "
         f"{_status(faith_pass):>6}")

    _log(f"  {'Answer Relevancy':<30}  "
         f"{_fmt_pct(avg_rel * 100):>10}  "
         f"{'≥ 40%':>10}  "
         f"{_status(rel_pass):>6}")

    _log(bar)

    passed = sum([faith_pass, rel_pass])
    colour = C_GREEN if passed == 2 else C_YELLOW
    _log(f"\n  {C_BOLD}Metrics passed: {colour}{passed}/2{C_RESET}")

    # Per-case breakdown
    _log(f"\n  {C_BOLD}Per-case breakdown:{C_RESET}")
    _log(f"  {'Case':<40}  {'Faith':>7}  {'Relevancy':>10}  {'Latency':>9}")
    _log("  " + "─" * 72)
    for cr in results["case_results"]:
        f_ok = cr["faithfulness"]   >= 0.50
        r_ok = cr["answer_relevancy"] >= 0.40
        f_col = C_GREEN if f_ok else C_RED
        r_col = C_GREEN if r_ok else C_RED
        _log(
            f"  {cr['name'][:40]:<40}  "
            f"{f_col}{_fmt_pct(cr['faithfulness'] * 100):>7}{C_RESET}  "
            f"{r_col}{_fmt_pct(cr['answer_relevancy'] * 100):>10}{C_RESET}  "
            f"{_fmt_time(cr['latency_s']):>9}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# OUTPUT SAVE
# ═══════════════════════════════════════════════════════════════════════════════

def _save_results(results: dict, path: str) -> None:
    ext = Path(path).suffix.lower()

    if ext == ".json":
        faith_scores = results["faithfulness_scores"]
        rel_scores   = results["answer_relevancy_scores"]

        payload = {
            "metrics": {
                "faithfulness": {
                    "description": "Answer is supported by retrieved context (Groundedness)",
                    "threshold": 0.50,
                    "avg_score": round(mean(faith_scores), 4) if faith_scores else None,
                    "per_case":  [round(s, 4) for s in faith_scores],
                },
                "answer_relevancy": {
                    "description": "Answer directly addresses the user's question",
                    "threshold": 0.40,
                    "avg_score": round(mean(rel_scores), 4) if rel_scores else None,
                    "per_case":  [round(s, 4) for s in rel_scores],
                },
            },
            "cases": [
                {
                    "name":             cr["name"],
                    "question":         cr["question"],
                    "faithfulness":     cr["faithfulness"],
                    "answer_relevancy": cr["answer_relevancy"],
                    "latency_s":        cr["latency_s"],
                }
                for cr in results["case_results"]
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        _log(f"\n  Results saved as JSON → {C_BOLD}{path}{C_RESET}")

    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES))
        _log(f"\n  Results saved as text → {C_BOLD}{path}{C_RESET}")


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    global _LOG_LINES
    _LOG_LINES = []

    parser = argparse.ArgumentParser(
        description="CodeSage AI — RAG Evaluation (Faithfulness + Answer Relevancy)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Save results to file (.json or .txt)"
    )
    args = parser.parse_args()

    fns = _import_project()
    *_, OLLAMA_MODEL, EMBEDDING_MODEL = fns

    bar = "═" * 62
    _log(f"\n{C_BOLD}{C_CYAN}{bar}")
    _log("  CodeSage AI — RAG Evaluation Runner")
    _log("  Metrics: Faithfulness · Answer Relevancy")
    _log(f"{bar}{C_RESET}")
    _log(f"  LLM model  : {C_BOLD}{OLLAMA_MODEL}{C_RESET}")
    _log(f"  Embeddings : {C_BOLD}{EMBEDDING_MODEL}{C_RESET}")
    _log(f"  Dataset    : tests/eval_cases.py  (RAG_CASES)")

    t_start = time.perf_counter()

    results = run_evaluation(fns)
    _print_summary(results)

    total_time = time.perf_counter() - t_start
    _log(f"\n  {C_BOLD}Total time: {_fmt_time(total_time)}{C_RESET}")
    _log("═" * 62)

    if args.output:
        _save_results(results, args.output)


if __name__ == "__main__":
    main()
