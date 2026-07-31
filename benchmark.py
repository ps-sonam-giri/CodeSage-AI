"""
CodeSage AI — CLI Benchmark
============================
Measures latency, throughput, and accuracy for each operation:
  - Embedding / Indexing
  - Code Review
  - Code Fix
  - Q&A (Ask)

Usage:
    python benchmark.py                  # runs all tests
    python benchmark.py --runs 3         # repeat each test N times
    python benchmark.py --output report.txt  # also save results to a file
"""

import argparse
import sys
import time
import textwrap
from statistics import mean, stdev

# ── colour helpers ──────────────────────────────────────────────────────────
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    GREEN  = Fore.GREEN
    RED    = Fore.RED
    YELLOW = Fore.YELLOW
    CYAN   = Fore.CYAN
    BOLD   = Style.BRIGHT
    RESET  = Style.RESET_ALL
except ImportError:
    GREEN = RED = YELLOW = CYAN = BOLD = RESET = ""

# ── test cases ──────────────────────────────────────────────────────────────
# Each test case has:
#   code          – the snippet to index/review/fix
#   filename      – used as metadata
#   expected_keywords – words that MUST appear in the review/fix output
#                       (used as a simple accuracy proxy)
#   known_issues  – plain-English description of real bugs in the snippet
#   fix_hint      – optional issue description passed to fix_code()

TEST_CASES = [
    {
        "name": "Division by zero",
        "filename": "div.py",
        "code": textwrap.dedent("""\
            def divide(a, b):
                return a / b

            for n in [10, 0, 5]:
                print(divide(100, n))
        """),
        "known_issues": "ZeroDivisionError when b=0",
        "fix_hint": "ZeroDivisionError when n is 0",
        "expected_review_keywords": ["zero", "division", "error"],
        "expected_fix_keywords":    ["zero", "fix", "if"],
    },
    {
        "name": "Infinite loop",
        "filename": "loop.py",
        "code": textwrap.dedent("""\
            i = 0
            while i < 5:
                print(i)
                # missing i += 1
        """),
        "known_issues": "Infinite loop — i is never incremented",
        "fix_hint": "infinite loop, i is never incremented",
        "expected_review_keywords": ["infinite", "loop", "increment"],
        "expected_fix_keywords":    ["i += 1", "increment"],
    },
    {
        "name": "Index out of range",
        "filename": "index.py",
        "code": textwrap.dedent("""\
            items = [1, 2, 3]
            for i in range(5):
                print(items[i])
        """),
        "known_issues": "IndexError when i >= 3",
        "fix_hint": "IndexError when i exceeds list length",
        "expected_review_keywords": ["index", "range", "error"],
        "expected_fix_keywords":    ["len", "range", "fix"],
    },
    {
        "name": "Correct code (no bugs)",
        "filename": "correct.py",
        "code": textwrap.dedent("""\
            def add(a, b):
                return a + b

            result = add(3, 7)
            print(result)   # prints 10
        """),
        "known_issues": None,   # no bugs — accuracy = model should NOT invent bugs
        "fix_hint": "",
        "expected_review_keywords": ["correct", "no error", "no bug", "works"],
        "expected_fix_keywords":    ["no change", "correct", "no bug"],
    },
]

# ── helpers ──────────────────────────────────────────────────────────────────

_benchmark_log_lines = None

def header(text: str) -> str:
    line = "-" * 60
    return f"\n{BOLD}{CYAN}{line}\n  {text}\n{line}{RESET}"


def score_accuracy(output: str, keywords: list) -> tuple:
    """
    Returns (hits, total, pct) based on how many expected keywords appear
    (case-insensitive) in the output.
    """
    output_lower = output.lower()
    hits = sum(1 for kw in keywords if kw.lower() in output_lower)
    pct  = (hits / len(keywords) * 100) if keywords else 0.0
    return hits, len(keywords), pct


def fmt_time(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"


def print_metric(label: str, value: str, good: bool = True):
    colour = GREEN if good else YELLOW
    msg = f"  {label:<28} {colour}{value}{RESET}"
    print(msg)
    if _benchmark_log_lines is not None:
        _benchmark_log_lines.append(msg)


# ── benchmark runner ─────────────────────────────────────────────────────────

def run_benchmark(runs: int = 1, output_file: str = None):
    global _benchmark_log_lines
    lines = []   # collected output for optional file save
    _benchmark_log_lines = lines

    def log(text: str = ""):
        print(text)
        lines.append(text)

    # Import project modules here so errors are caught gracefully
    try:
        from modules.loader    import load_single_file
        from modules.splitter  import split_documents
        from modules.vectordb  import build_vectorstore, get_retriever
        from modules.reviewer  import review_code, fix_code
        from modules.rag       import build_rag_chain, run_chain
        from utils.helpers     import load_prompt
        from config            import OLLAMA_MODEL, EMBEDDING_MODEL
    except ImportError as e:
        print(f"{RED}Import error: {e}{RESET}")
        print("Make sure you run this script from the CodeSage-AI directory "
              "with the venv activated.")
        sys.exit(1)

    log(header("CodeSage AI - CLI Benchmark"))
    log(f"  Model       : {BOLD}{OLLAMA_MODEL}{RESET}")
    log(f"  Embeddings  : {BOLD}{EMBEDDING_MODEL}{RESET}")
    log(f"  Runs/test   : {BOLD}{runs}{RESET}")
    log(f"  Test cases  : {BOLD}{len(TEST_CASES)}{RESET}")

    grand_latencies_review = []
    grand_latencies_fix    = []
    grand_accuracy_review  = []
    grand_accuracy_fix     = []

    for tc in TEST_CASES:
        log(header(f"Test: {tc['name']}"))
        log(f"  File        : {tc['filename']}")
        log(f"  Known issue : {tc['known_issues'] or 'None (correct code)'}")

        # ── 1. Index ────────────────────────────────────────────────────────
        log(f"\n  {BOLD}[1/3] Indexing{RESET}")
        t0 = time.perf_counter()
        try:
            docs   = load_single_file(tc["code"], tc["filename"])
            chunks = split_documents(docs)
            vs     = build_vectorstore(chunks)
            retr   = get_retriever(vs)
            index_time = time.perf_counter() - t0
            print_metric("Index time", fmt_time(index_time), good=True)
            print_metric("Chunks created", str(len(chunks)), good=True)
        except Exception as e:
            log(f"  {RED}Indexing failed: {e}{RESET}")
            continue

        # ── 2. Review ───────────────────────────────────────────────────────
        log(f"\n  {BOLD}[2/3] Code Review (x {runs}){RESET}")
        review_times = []
        review_accs  = []

        for run_i in range(runs):
            t0 = time.perf_counter()
            try:
                res = review_code(retr, tc["code"])
                elapsed = time.perf_counter() - t0
                output  = res["result"]

                hits, total, pct = score_accuracy(
                    output, tc["expected_review_keywords"]
                )
                review_times.append(elapsed)
                review_accs.append(pct)

                run_label = f"Run {run_i+1}" if runs > 1 else "Result"
                print_metric(f"  {run_label} latency", fmt_time(elapsed))
                print_metric(f"  {run_label} accuracy",
                             f"{pct:.0f}%  ({hits}/{total} keywords found)",
                             good=(pct >= 50))

                if runs == 1:
                    log(f"\n  {CYAN}-- Review output (truncated) --{RESET}")
                    for line in output.splitlines()[:20]:
                        log(f"  {line}")
                    if len(output.splitlines()) > 20:
                        log(f"  ... ({len(output.splitlines())-20} more lines)")

            except Exception as e:
                log(f"  {RED}Review run {run_i+1} failed: {e}{RESET}")

        if review_times:
            grand_latencies_review.extend(review_times)
            grand_accuracy_review.extend(review_accs)
            log("")
            print_metric("  Avg latency",  fmt_time(mean(review_times)))
            print_metric("  Avg accuracy", f"{mean(review_accs):.0f}%",
                         good=(mean(review_accs) >= 50))
            if runs > 1:
                print_metric("  Std dev latency", fmt_time(stdev(review_times)))

        # ── 3. Fix ──────────────────────────────────────────────────────────
        log(f"\n  {BOLD}[3/3] Fix Code (x {runs}){RESET}")
        fix_times = []
        fix_accs  = []

        for run_i in range(runs):
            t0 = time.perf_counter()
            try:
                res = fix_code(retr, tc["code"], tc["fix_hint"])
                elapsed = time.perf_counter() - t0
                output  = res["result"]

                hits, total, pct = score_accuracy(
                    output, tc["expected_fix_keywords"]
                )
                fix_times.append(elapsed)
                fix_accs.append(pct)

                run_label = f"Run {run_i+1}" if runs > 1 else "Result"
                print_metric(f"  {run_label} latency", fmt_time(elapsed))
                print_metric(f"  {run_label} accuracy",
                             f"{pct:.0f}%  ({hits}/{total} keywords found)",
                             good=(pct >= 50))

                if runs == 1:
                    log(f"\n  {CYAN}-- Fix output (truncated) --{RESET}")
                    for line in output.splitlines()[:20]:
                        log(f"  {line}")
                    if len(output.splitlines()) > 20:
                        log(f"  ... ({len(output.splitlines())-20} more lines)")

            except Exception as e:
                log(f"  {RED}Fix run {run_i+1} failed: {e}{RESET}")

        if fix_times:
            grand_latencies_fix.extend(fix_times)
            grand_accuracy_fix.extend(fix_accs)
            log("")
            print_metric("  Avg latency",  fmt_time(mean(fix_times)))
            print_metric("  Avg accuracy", f"{mean(fix_accs):.0f}%",
                         good=(mean(fix_accs) >= 50))
            if runs > 1:
                print_metric("  Std dev latency", fmt_time(stdev(fix_times)))

    # ── Grand summary ────────────────────────────────────────────────────────
    log(header("Overall Summary"))

    if grand_latencies_review:
        log(f"  {BOLD}Code Review{RESET}")
        print_metric("    Avg latency",  fmt_time(mean(grand_latencies_review)))
        print_metric("    Avg accuracy", f"{mean(grand_accuracy_review):.1f}%",
                     good=(mean(grand_accuracy_review) >= 50))
        print_metric("    Total calls",  str(len(grand_latencies_review)))

    if grand_latencies_fix:
        log(f"\n  {BOLD}Code Fix{RESET}")
        print_metric("    Avg latency",  fmt_time(mean(grand_latencies_fix)))
        print_metric("    Avg accuracy", f"{mean(grand_accuracy_fix):.1f}%",
                     good=(mean(grand_accuracy_fix) >= 50))
        print_metric("    Total calls",  str(len(grand_latencies_fix)))

    all_times = grand_latencies_review + grand_latencies_fix
    if all_times:
        log(f"\n  {BOLD}Overall{RESET}")
        print_metric("    Total benchmark time", fmt_time(sum(all_times)))
        print_metric("    Avg response time",    fmt_time(mean(all_times)))
        overall_acc = mean(grand_accuracy_review + grand_accuracy_fix)
        print_metric("    Overall accuracy",
                     f"{overall_acc:.1f}%",
                     good=(overall_acc >= 50))

    log("\n" + "-" * 60)
    log(f"  {GREEN}Benchmark complete.{RESET}")
    log("-" * 60)

    # ── Save to file ──────────────────────────────────────────────────────────
    if output_file:
        # Strip ANSI colour codes for the saved file
        import re
        ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
        clean_lines = [ansi_escape.sub("", l) for l in lines]
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(clean_lines))
        print(f"\n  Report saved to: {BOLD}{output_file}{RESET}")

    _benchmark_log_lines = None


# ── entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CodeSage AI CLI Benchmark - measures latency and accuracy"
    )
    parser.add_argument(
        "--runs", type=int, default=1,
        help="Number of times to run each test (default: 1)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Optional file path to save the report (e.g. report.txt)"
    )
    args = parser.parse_args()
    run_benchmark(runs=args.runs, output_file=args.output)
