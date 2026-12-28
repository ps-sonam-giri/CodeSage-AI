# CodeSage AI — 1000 Test Case Report

Date: 2026-12-29 (IST) · Scope: Python, Java, JavaScript, TypeScript, C, C++ +
Review / Fixer / Ask tabs · No deploy/push, no secrets used.

## Every test output (full detail)

- [test_results_1000.csv](sandbox://workspace/projects/CodeSage-AI/test_results_1000.csv)
  — 1,060 rows, one per case
- [test_results_1000.jsonl](sandbox://workspace/projects/CodeSage-AI/test_results_1000.jsonl)
  — same 1,060 cases, structured

Columns/fields per case: `id, language, tab, category, filename, input_code,
expected, actual_errors, fixed_code, changes, fixer_recheck_errors,
pass_fail, failure_reason`.

To see where a test fails: filter `pass_fail = FAIL` (final run: none), or
compare with the initial run below. Regression suite:
[tests/test_1000_multilanguage.py](sandbox://workspace/projects/CodeSage-AI/tests/test_1000_multilanguage.py)
— re-running it as a script regenerates the CSV/JSONL.

## Result summary

| Suite | Cases | Initial | Final |
|---|---:|---:|---:|
| Python | 200 | 112 pass / 88 fail | **200/200** |
| Java | 200 | 150 / 50 | **200/200** |
| JavaScript | 150 | 90 / 60 | **150/150** |
| TypeScript | 150 | 110 / 40 | **150/150** |
| C | 150 | 100 / 50 | **150/150** |
| C++ | 150 | 90 / 60 | **150/150** |
| **Language total** | **1,000** | **652 / 348** | **1,000/1,000** |
| Review tab | 20 | 20/20 | **20/20** |
| Fixer tab | 20 | 19/20 | **20/20** |
| Ask tab | 20 | 20/20 | **20/20** |
| **Grand total** | **1,060** | **711 / 349** | **1,060/1,060** |

Full existing test suite after fixes: **34 passed** (32 before + 2 new),
including the earlier 300-case suite and production-hardening tests.

A language case passes only if (a) the analyzer's error/no-error verdict
matches the expected verdict, and (b) for error cases, the deterministic
fixer's output re-analyzes with zero errors. Clean cases are false-positive
checks (guarded division, try/except, reassignment, destructuring,
JS `10/0` = Infinity, etc.).

## Where tests failed initially (349) and what was fixed

### Python — 88 failures
- `clean-guarded-division` ×10: `10/b if b else 0` false-flagged → guard
  patterns (`if b`, `b != 0`, `b and …`) now recognised.
- `clean-try-except-division` ×10: division inside
  `try/except ZeroDivisionError` false-flagged → suppressed when a handler
  catches ZeroDivisionError/ArithmeticError/Exception.
- `division-literal-zero` ×10: fixer wrote `print(10/ 1  # FIX…`, commenting
  out the closing paren → fixer now replaces `/0`, `//0`, `%0` cleanly.
- `division-zero-variable` ×6: `//` and `%` by zero-variable not guarded →
  guard regex covers all three operators.
- `division-call-site-zero` ×10: fixer added a guard but the analyzer still
  flagged the call → analyzer now recognises in-function guards.
- `use-before-assign` ×10: fixer saw the later assignment and did nothing →
  placeholder is now inserted before the use site.
- `index-out-of-range` ×7: string/tuple/direct-literal indexes missed →
  lengths tracked for str/tuple and literal sequences; fixer clamps.
- `dict-missing-key` ×10: `d['missing']` missed → known-key tracking,
  `KeyError`; fixer rewrites to `d.get('missing')`.
- `return-break-outside` ×10: `ast.parse` allows them → added `compile()`
  check; fixer comments out the stray statement.
- `infinite-loop` ×5: `while True` had no fixer → inserts `break`.

### Java — 50 failures
- `undefined-expression` ×10 (`int y = missing + 1;`), `undefined-method`
  ×10 (`foo();`), `type-mismatch` ×10 (`int x = "hi";`),
  `array-index-out-of-range` ×10 (`int[] x={1,2}; x[5]`) — all were missed
  by the analyzer; checks added, fixer declares/stubs/defaults/clamps.
- `extra-brace` ×10: fixer only appended missing closers → now removes
  unmatched closing delimiters (position-accurate via stripped code).

### JavaScript — 60 failures
- `undefined-expression` ×10, `undefined-call` ×10: only `console.log(name)`
  was checked → expression/call uses now checked, with destructuring,
  arrow-parameter and typo'd-declaration names counted as declared
  (fixes a `cosnt x` cascade that inserted a duplicate declaration).
- `const-reassign` ×10: missed → detected; fixer changes `const` to `let`.
- `extra-brace` ×10, `extra-paren` ×10, `bracket-mismatch` ×10: `[`/`]`
  were not balanced at all and extra closers were never removed → unified
  delimiter stack in analyzer + fixer.

### TypeScript — 40 failures
- `mismatch-array-element` ×10 (`number[] = ['x']`),
  `function-arg-mismatch` ×10 (`add('x', 2)`), `const-reassign` ×10,
  `extra-brace` ×10 → checks + fixes added (JS fixes shared).

### C — 50 failures
- `undefined-expression` ×10, `type-mismatch` ×10,
  `array-index-out-of-range` ×10, `extra-brace` ×10 → checks + fixes added.
- `printf-no-format` ×10: detected, but the fixer regex was anchored to
  line start so inline `printf(a);` was never fixed → inline fix.

### C++ — 60 failures
- Same C set ×50, plus `typo-cout` ×10 (`std::cuot`) and
  `cout-missing-std` ×10 (`cout<<` with no `std::`/`using namespace`) →
  checks added; fixer corrects typo and adds `std::`.

### Tabs — 1 failure
- Fixer tab on clean JavaScript returned a review with no Fixed Code
  section (only clean Python short-circuited). Clean code in any language
  now returns “No fix needed — code is correct.” Review tab (20: no-key
  static, mocked lying LLM overridden by static results, oversize
  rejection) and Ask tab (20: no-retriever, sources fallback, mocked LLM
  with sources, oversize question) passed throughout.

## Categories covered (100 language categories × 10 variants)

Python: clean arith/function/comprehension-lambda/guarded-division/
try-except/reassigned/index-slice, missing colon, undefined, use-before-
assign, literal/zero-var/call-site division, index OOR, unclosed paren,
typo, indent, infinite loop, return/break outside, dict key.
Java: clean basic/for/string-comment/guarded/reassigned/array, missing
semicolon ×3 forms, literal/zero-var/modulo division, undefined
println/expression/method, typo, missing/extra brace, type mismatch,
array OOR.
JS: clean basic/arrow-template/destructure-optional/Infinity/array-object,
undefined console/expression/call, typo, missing/extra brace, missing/extra
paren, const reassign, bracket mismatch.
TS: clean typed/interface/union-any/typed-function/typed-array, 4 mismatch
forms, array-element and function-arg mismatch, undefined, typo,
missing/extra brace, const reassign.
C: clean basic/for, missing semicolon ×2, literal/zero-var division,
undefined printf/expression, header typo, scanf `&`, missing/extra brace,
array OOR, type mismatch, printf format.
C++: clean basic/vector/using-namespace/for, missing semicolon,
literal/zero-var division, undefined cout/expression, cuot typo,
missing/extra brace, array OOR, type mismatch, missing `std::`.

## Caveats (honest)

- The 1,000 cases are systematic templated variants (100 categories × 10
  name/value variants), not 1,000 unique real-world programs. They prove
  the covered error classes behave consistently, not general correctness.
- Analyzer checks for Java/JS/TS/C/C++ are targeted heuristics (regex/text),
  not full parsers/compilers: e.g. undefined-variable detection covers
  expression/call/print positions, not every scope rule; type checks cover
  literal assignments/arguments, not inference. Go/Rust remain unsupported.
- Tab tests use no-key static mode and a mocked LLM; the live Gemini path
  was not exercised (no secrets in this run).
- Fixer output is “re-analyzes clean”, which is not the same as
  semantically correct (e.g. undefined names get placeholder values the
  user must replace; placeholders are marked `FIX:` in the output).
- JS `10/0` is intentionally expected clean (result is `Infinity`).

## Files changed

- `modules/static_analyzer.py` — Python guards/try/compile/index/dict;
  Java undefined/type/array; JS/TS declared/undefined/const/brackets/TS
  array+arg types; C/C++ undefined/type/array/cout checks.
- `modules/code_fixer.py` — Python division/index/KeyError/NameError/loop/
  stray-statement fixes; Java declare/stub/type/clamp/unmatched-closer;
  JS/TS delimiter/const/type fixes; C/C++ printf/type/clamp/std fixes.
- `modules/reviewer.py` — Fixer tab clean-code short-circuit for all
  languages.
- `tests/test_1000_multilanguage.py` — new regression suite + CSV/JSONL
  runner.
- `test_results_1000.csv`, `test_results_1000.jsonl` — full outputs.
