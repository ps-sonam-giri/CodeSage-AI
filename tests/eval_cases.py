"""
tests/eval_cases.py
====================
Structured evaluation dataset for CodeSage AI.

Each test case carries enough information to drive every automated metric:
  - Review  : Bug Detection Rate, False Positive Rate, Keyword Hit Rate,
              Static Analysis Coverage
  - Fix     : Syntactic Validity, Fix Correctness, No-Regression, Fix Completeness
  - RAG Q&A : Retrieval Precision, Unanswerable Handling, Faithfulness (partial)
  - System  : all cases contribute to latency / throughput numbers

Dataset is intentionally split into three groups
  BUGGY_CASES      – code with known bugs, used for recall / detection metrics
  CORRECT_CASES    – clean code, used for False Positive Rate
  RAG_CASES        – Q&A pairs for the Ask-About-Code tab
"""

import textwrap

# ──────────────────────────────────────────────────────────────────────────────
# BUGGY CASES
# Each entry:
#   name                       – human-readable label
#   filename                   – extension drives static analyser path
#   code                       – the snippet under test
#   known_bugs                 – list of {type, description} dicts
#                                used to verify Bug Detection Rate
#   fix_hint                   – optional issue hint sent to fix_code()
#   expected_review_keywords   – strings that MUST appear in the review
#   expected_fix_keywords      – strings that MUST appear in the fix output
#   valid_fixed_code           – a known-good version of the snippet
#                                used to cross-check Fix Correctness
# ──────────────────────────────────────────────────────────────────────────────

BUGGY_CASES = [
    # ── 1. Division by zero ─────────────────────────────────────────────────
    {
        "name": "Division by zero (Python)",
        "filename": "div.py",
        "code": textwrap.dedent("""\
            def divide(a, b):
                return a / b

            for n in [10, 0, 5]:
                print(divide(100, n))
        """),
        "known_bugs": [
            {
                "type": "ZeroDivisionError",
                "description": "divide() is called with n=0 in the loop",
            }
        ],
        "fix_hint": "ZeroDivisionError when n is 0",
        "expected_review_keywords": ["zero", "division", "error"],
        "expected_fix_keywords": ["zero", "if", "b != 0"],
        "valid_fixed_code": textwrap.dedent("""\
            def divide(a, b):
                if b == 0:
                    return None
                return a / b

            for n in [10, 0, 5]:
                result = divide(100, n)
                if result is not None:
                    print(result)
        """),
    },

    # ── 2. Infinite loop ────────────────────────────────────────────────────
    {
        "name": "Infinite loop (Python)",
        "filename": "loop.py",
        "code": textwrap.dedent("""\
            i = 0
            while i < 5:
                print(i)
        """),
        "known_bugs": [
            {
                "type": "Infinite Loop",
                "description": "i is never incremented inside the while loop",
            }
        ],
        "fix_hint": "infinite loop — i is never incremented",
        "expected_review_keywords": ["infinite", "loop", "increment"],
        "expected_fix_keywords": ["i += 1", "increment"],
        "valid_fixed_code": textwrap.dedent("""\
            i = 0
            while i < 5:
                print(i)
                i += 1
        """),
    },

    # ── 3. Index out of range ────────────────────────────────────────────────
    {
        "name": "Index out of range (Python)",
        "filename": "index.py",
        "code": textwrap.dedent("""\
            items = [1, 2, 3]
            for i in range(5):
                print(items[i])
        """),
        "known_bugs": [
            {
                "type": "IndexError",
                "description": "items has 3 elements but i goes up to 4",
            }
        ],
        "fix_hint": "IndexError when i exceeds list length",
        "expected_review_keywords": ["index", "range", "error"],
        "expected_fix_keywords": ["len", "range", "fix"],
        "valid_fixed_code": textwrap.dedent("""\
            items = [1, 2, 3]
            for i in range(len(items)):
                print(items[i])
        """),
    },

    # ── 4. Syntax error ──────────────────────────────────────────────────────
    {
        "name": "Syntax error (Python)",
        "filename": "syntax_err.py",
        "code": textwrap.dedent("""\
            def greet(name)
                print("Hello, " + name)

            greet("world")
        """),
        "known_bugs": [
            {
                "type": "SyntaxError",
                "description": "Missing colon after function definition",
            }
        ],
        "fix_hint": "SyntaxError: missing colon after def",
        "expected_review_keywords": ["syntax", "colon", "error"],
        "expected_fix_keywords": ["def greet(name):"],
        "valid_fixed_code": textwrap.dedent("""\
            def greet(name):
                print("Hello, " + name)

            greet("world")
        """),
    },

    # ── 5. Spelling / typo error ─────────────────────────────────────────────
    {
        "name": "Typo in built-in (Python)",
        "filename": "typo.py",
        "code": textwrap.dedent("""\
            def show_items(items):
                for item in items:
                    pint(item)

            show_items([1, 2, 3])
        """),
        "known_bugs": [
            {
                "type": "SpellingError",
                "description": "`pint` is a typo for `print`",
            }
        ],
        "fix_hint": "NameError: pint is not defined, should be print",
        "expected_review_keywords": ["pint", "print", "typo"],
        "expected_fix_keywords": ["print"],
        "valid_fixed_code": textwrap.dedent("""\
            def show_items(items):
                for item in items:
                    print(item)

            show_items([1, 2, 3])
        """),
    },

    # ── 6. Unused import ────────────────────────────────────────────────────
    {
        "name": "Unused import (Python)",
        "filename": "unused_import.py",
        "code": textwrap.dedent("""\
            import os
            import sys

            def greet():
                print("Hello")

            greet()
        """),
        "known_bugs": [
            {
                "type": "UnusedImport",
                "description": "`os` and `sys` are imported but never used",
            }
        ],
        "fix_hint": "unused imports: os and sys",
        "expected_review_keywords": ["unused", "import", "os"],
        "expected_fix_keywords": ["remove", "unused"],
        "valid_fixed_code": textwrap.dedent("""\
            def greet():
                print("Hello")

            greet()
        """),
    },

    # ── 7. while True — no break ─────────────────────────────────────────────
    {
        "name": "while True no break (Python)",
        "filename": "while_true.py",
        "code": textwrap.dedent("""\
            def wait_for_input():
                while True:
                    x = 1 + 1
        """),
        "known_bugs": [
            {
                "type": "Infinite Loop",
                "description": "`while True` with no `break` — function never returns",
            }
        ],
        "fix_hint": "while True with no break",
        "expected_review_keywords": ["infinite", "loop", "break"],
        "expected_fix_keywords": ["break"],
        "valid_fixed_code": textwrap.dedent("""\
            def wait_for_input():
                while True:
                    x = 1 + 1
                    break
        """),
    },

    # ── 8. Division by literal zero ──────────────────────────────────────────
    {
        "name": "Division by literal zero (Python)",
        "filename": "literal_zero.py",
        "code": textwrap.dedent("""\
            x = 10
            result = x / 0
            print(result)
        """),
        "known_bugs": [
            {
                "type": "ZeroDivisionError",
                "description": "Division by the literal 0 on line 2",
            }
        ],
        "fix_hint": "division by literal zero",
        "expected_review_keywords": ["zero", "division", "error"],
        "expected_fix_keywords": ["zero", "fix"],
        "valid_fixed_code": textwrap.dedent("""\
            x = 10
            divisor = 1  # fixed: was 0
            result = x / divisor
            print(result)
        """),
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# CORRECT CASES  (no bugs — used to measure False Positive Rate)
# expected_review_keywords are phrases that indicate "no problem found"
# ──────────────────────────────────────────────────────────────────────────────

CORRECT_CASES = [
    {
        "name": "Simple addition function",
        "filename": "add.py",
        "code": textwrap.dedent("""\
            def add(a, b):
                return a + b

            result = add(3, 7)
            print(result)
        """),
        "expected_clean_keywords": ["correct", "no error", "no bug", "works", "good"],
    },
    {
        "name": "List comprehension",
        "filename": "comprehension.py",
        "code": textwrap.dedent("""\
            numbers = [1, 2, 3, 4, 5]
            squares = [n ** 2 for n in numbers]
            print(squares)
        """),
        "expected_clean_keywords": ["correct", "no error", "no bug", "good"],
    },
    {
        "name": "Safe dictionary access",
        "filename": "dict_access.py",
        "code": textwrap.dedent("""\
            data = {"name": "Alice", "age": 30}
            name = data.get("name", "Unknown")
            age  = data.get("age", 0)
            print(f"{name} is {age} years old")
        """),
        "expected_clean_keywords": ["correct", "no error", "no bug", "good"],
    },
    {
        "name": "Safe file read with context manager",
        "filename": "file_read.py",
        "code": textwrap.dedent("""\
            def read_file(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        return f.read()
                except FileNotFoundError:
                    return None

            content = read_file("example.txt")
            if content:
                print(content[:100])
        """),
        "expected_clean_keywords": ["correct", "no error", "no bug", "good"],
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# RAG Q&A CASES
# Used to measure:
#   - Retrieval Precision  (top-5 chunks should relate to the question)
#   - Context Utilisation  (answer should reference the indexed code)
#   - Answer Relevance     (answer must address the question asked)
#   - Unanswerable Handling (UNANSWERABLE flag = model should admit ignorance)
#
# Fields:
#   context_code   – code that gets indexed before the question is asked
#   context_file   – filename used when indexing
#   question       – the question sent to ask_about_code()
#   expected_keywords   – words that should appear in a good answer
#   unanswerable   – True if the answer should NOT be in the indexed code
# ──────────────────────────────────────────────────────────────────────────────

RAG_CASES = [
    # ── Answerable questions ─────────────────────────────────────────────────
    {
        "name": "Ask about a function's purpose",
        "context_code": textwrap.dedent("""\
            def calculate_tax(income, rate=0.2):
                \"\"\"Calculate tax owed given income and a tax rate.\"\"\"
                if income <= 0:
                    return 0
                return income * rate
        """),
        "context_file": "tax.py",
        "question": "What does the calculate_tax function do?",
        "expected_keywords": ["tax", "income", "rate", "calculate"],
        "unanswerable": False,
    },
    {
        "name": "Ask about a loop variable",
        "context_code": textwrap.dedent("""\
            results = []
            for i in range(10):
                results.append(i * i)
            print(results)
        """),
        "context_file": "squares.py",
        "question": "What does the variable results contain after the loop?",
        "expected_keywords": ["results", "squares", "list", "loop"],
        "unanswerable": False,
    },
    {
        "name": "Ask about error handling",
        "context_code": textwrap.dedent("""\
            def safe_divide(a, b):
                if b == 0:
                    raise ValueError("Cannot divide by zero")
                return a / b
        """),
        "context_file": "safe_divide.py",
        "question": "How does safe_divide handle division by zero?",
        "expected_keywords": ["zero", "valueerror", "raise", "exception"],
        "unanswerable": False,
    },

    # ── Unanswerable questions (code never uploaded) ─────────────────────────
    {
        "name": "Ask about code not in index",
        "context_code": textwrap.dedent("""\
            def greet(name):
                print(f"Hello, {name}!")
        """),
        "context_file": "greet.py",
        "question": "What does the sort_users function return?",
        "expected_keywords": ["not", "found", "context", "don't know"],
        "unanswerable": True,
    },
    {
        "name": "Ask about a class not in index",
        "context_code": textwrap.dedent("""\
            PI = 3.14159

            def circle_area(radius):
                return PI * radius ** 2
        """),
        "context_file": "geometry.py",
        "question": "What methods does the DatabaseManager class have?",
        "expected_keywords": ["not", "context", "don't know", "no information"],
        "unanswerable": True,
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# ERROR INJECTION CASES  (used for Error Recovery Rate, metric 20)
# Each case describes a bad input and the expected graceful behaviour.
# ──────────────────────────────────────────────────────────────────────────────

ERROR_INJECTION_CASES = [
    {
        "name": "Empty code string",
        "code": "",
        "filename": "empty.py",
        "expect_no_crash": True,
        "description": "Review of an empty string should not raise an unhandled exception",
    },
    {
        "name": "Whitespace-only code",
        "code": "   \n\n\t  \n",
        "filename": "blank.py",
        "expect_no_crash": True,
        "description": "Whitespace-only input should be handled gracefully",
    },
    {
        "name": "Very long single line",
        "code": "x = " + "1 + " * 2000 + "1\n",
        "filename": "long_line.py",
        "expect_no_crash": True,
        "description": "An extremely long line should not crash the static analyser",
    },
    {
        "name": "Non-UTF-8 characters",
        "code": "# coding: latin-1\nname = 'Ren\xe9'\nprint(name)\n",
        "filename": "encoding.py",
        "expect_no_crash": True,
        "description": "Non-standard characters should not crash the analyser",
    },
    {
        "name": "Unsupported extension",
        "code": "SELECT * FROM users WHERE id = 1;",
        "filename": "query.sql",
        "expect_no_crash": True,
        "description": "Unsupported extension falls back gracefully — no analysis, no crash",
    },
]
