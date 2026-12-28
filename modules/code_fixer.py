"""
modules/code_fixer.py
======================
Deterministic code fixer.

Given the original source code and the verified errors from static_analyzer.py,
this module applies precise, rule-based fixes — no LLM required.

Each fix function:
  - Takes (code: str, errors: list, warnings: list) → (fixed_code: str, changes: list[str])
  - Returns the corrected code and a human-readable list of what was changed
  - Falls back gracefully if a fix cannot be applied automatically

Supported fix types:
  Python  : SyntaxError (Java-style types, missing colons, missing parens),
            ZeroDivisionError, Infinite Loop, IndexError, SpellingError,
            UnusedImport
  C / C++ : ArgumentError (missing &, printf format), FormatError,
            SyntaxError (braces, semicolons, parens),
            SpellingError (studio.h, typos)
  Java    : SyntaxError (missing semicolons), SpellingError
  JS / TS : SyntaxError (braces, parens), SpellingError
"""

import ast
import re
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def fix_code(code: str, filename: str, static: dict) -> tuple[str, list[str]]:
    """
    Apply all deterministic fixes for the errors in `static`.

    Returns
    -------
    fixed_code : str          — corrected source code
    changes    : list[str]    — human-readable bullet list of every change made
    """
    ext    = Path(filename).suffix.lower()
    errors = static.get("errors", [])
    warns  = static.get("warnings", [])
    lang   = static.get("language", "").lower()

    if not errors and not warns:
        return code, []          # nothing to fix

    # Language detected by static analysis wins over a misleading filename
    # extension (e.g. Java pasted into a snippet.py box).
    if lang == "java" or (not lang and ext == ".java"):
        return _fix_java(code, errors, warns)
    elif lang == "c" or (not lang and ext == ".c"):
        return _fix_c(code, errors, warns)
    elif lang == "c++" or (not lang and ext == ".cpp"):
        return _fix_c(code, errors, warns)
    elif lang in ("javascript", "typescript") or (not lang and ext in (".js", ".ts")):
        return _fix_js(code, errors, warns)
    elif lang == "python" or ext == ".py":
        return _fix_python(code, errors, warns)
    else:
        return code, ["⚠️ Automatic fixing not supported for this language yet."]


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _lines(code: str) -> list[str]:
    return code.splitlines()


def _join(lines: list[str]) -> str:
    return "\n".join(lines)


def _fix_line(lines: list[str], lineno: int, fn) -> tuple[list[str], str | None]:
    """Apply fn(line) → new_line to 1-indexed lineno. Returns (lines, change_desc|None)."""
    if lineno is None or lineno < 1 or lineno > len(lines):
        return lines, None
    idx      = lineno - 1
    original = lines[idx]
    fixed    = fn(original)
    if fixed != original:
        lines    = lines[:]
        lines[idx] = fixed
        return lines, f"Line {lineno}: `{original.strip()}` → `{fixed.strip()}`"
    return lines, None


# ─────────────────────────────────────────────────────────────────────────────
# PYTHON FIXER
# ─────────────────────────────────────────────────────────────────────────────

_JAVA_TYPE_RE = re.compile(
    r'^(\s*)(int|long|double|float|boolean|String|char|byte|short)\s+(\w+\s*=.*)',
    re.IGNORECASE,
)

_PY_TYPOS = {
    "pint": "print", "pritn": "print", "prnt": "print",
    "printf": "print",    # C function used in Python by mistake
    "println": "print",   # Java function used in Python by mistake
    "retrun": "return", "reutrn": "return", "retun": "return",
    "improt": "import", "imoprt": "import",
    "clss": "class",  "calss": "class",
    "dfe": "def",     "deff": "def",
    "ture": "True",   "flase": "False", "noen": "None",
    "lne": "len",     "lenn": "len",
    "ragne": "range", "raange": "range",
    "whlie": "while", "whil": "while",
}


def _fix_python(code: str, errors: list, warns: list) -> tuple[str, list[str]]:
    lines   = _lines(code)
    changes = []
    all_errors = list(errors)  # may grow after iterative re-analysis

    # ── Iterative fix: re-analyze after each fix to catch cascading errors ────
    # Run up to 10 passes to handle multiple errors on different lines
    from modules.static_analyzer import analyze as _analyze
    max_passes = 10
    seen_errors = set()

    for _ in range(max_passes):
        current_code = _join(lines)
        static       = _analyze(current_code, "snippet.py")
        current_errs = static.get("errors", [])
        current_warns = static.get("warnings", [])

        # Collect new error signatures
        new_errors = [
            e for e in current_errs
            if (e.get("line"), e.get("type"), e.get("message")) not in seen_errors
        ]
        new_warns = [
            w for w in current_warns
            if (w.get("line"), w.get("message")) not in seen_errors
        ]
        if not new_errors and not new_warns:
            break

        for e in new_errors:
            seen_errors.add((e.get("line"), e.get("type"), e.get("message")))

        lines, pass_changes = _apply_python_fixes(lines, new_errors, new_warns)
        changes.extend(pass_changes)

        if not pass_changes:
            break   # nothing changed this pass — stop

    return _join(lines), changes


def _apply_python_fixes(lines: list, errors: list, warns: list) -> tuple[list, list[str]]:
    """Apply one pass of Python fixes. Returns (new_lines, changes)."""
    changes = []

    for err in errors:
        etype  = err.get("type", "")
        msg    = err.get("message", "")
        lineno = err.get("line")

        # ── Java-style type declarations ──────────────────────────────────────
        if etype == "SyntaxError" and lineno:
            if ("outside" in msg and 1 <= lineno <= len(lines)
                    and re.match(r'^\s*(return|break|continue)\b', lines[lineno-1])):
                lines[lineno-1] = "# FIX: removed stray statement: " + \
                    lines[lineno-1].strip()
                changes.append(f"- Line {lineno}: commented out stray "
                               f"return/break/continue outside its block")
                continue
            if ("expected an indented block" in msg or "indent" in msg.lower()) and 1<=lineno<=len(lines) and lines[lineno-1].strip() and not lines[lineno-1].startswith((' ','\t')):
                lines[lineno-1]='    '+lines[lineno-1]; changes.append(f"- Line {lineno}: indented block body"); continue
            new_lines, ch = _fix_line(lines, lineno,
                                      lambda ln: _JAVA_TYPE_RE.sub(r'\1\3', ln))
            if ch:
                lines = new_lines
                changes.append(f"- {ch} — removed Java-style type keyword")
                continue

            # Missing colon
            def _add_colon(ln):
                stripped = ln.rstrip()
                kw_pat = re.compile(
                    r'^(\s*(?:def|class|if|elif|else|for|while|with|try|except|finally)\b.*[^:{\s])$'
                )
                if kw_pat.match(stripped) and not stripped.endswith(":"):
                    return stripped + ":"
                return ln
            new_lines, ch = _fix_line(lines, lineno, _add_colon)
            if ch:
                lines = new_lines
                changes.append(f"- {ch} — added missing colon")
                continue

            # Unbalanced parens on this line
            def _balance_parens(ln):
                diff = ln.count("(") - ln.count(")")
                if diff > 0:
                    return ln.rstrip() + (")" * diff)
                return ln
            new_lines, ch = _fix_line(lines, lineno, _balance_parens)
            if ch:
                lines = new_lines
                changes.append(f"- {ch} — added missing closing parenthesis")

        # ── Spelling typos ────────────────────────────────────────────────────
        elif etype == "SpellingError":
            for typo, correct in _PY_TYPOS.items():
                if typo in msg:
                    if lineno:
                        def _fix_typo(ln, t=typo, c=correct):
                            return re.sub(r'\b' + re.escape(t) + r'\b', c, ln)
                        new_lines, ch = _fix_line(lines, lineno, _fix_typo)
                        if ch:
                            lines = new_lines
                            changes.append(f"- {ch} — fixed typo `{typo}` → `{correct}`")
                    break

        # ── Infinite loop ─────────────────────────────────────────────────────
        elif etype == "Infinite Loop" and lineno:
            if "while True" in msg and 1 <= lineno <= len(lines):
                indent = re.match(r'^(\s*)', lines[lineno-1]).group(1)
                body_indent = indent + "    "
                insert_at = lineno
                while insert_at < len(lines):
                    l = lines[insert_at]
                    if l.strip() and not l.startswith(body_indent):
                        break
                    insert_at += 1
                lines = lines[:insert_at] + \
                    [f"{body_indent}break  # FIX: exit infinite loop"] + \
                    lines[insert_at:]
                changes.append(f"- Line {lineno}: added `break` inside while True loop")
                continue
            m = re.search(r"\['(\w+)'\]", msg)
            if m:
                var      = m.group(1)
                loop_idx = lineno - 1
                if loop_idx < len(lines):
                    indent      = re.match(r'^(\s*)', lines[loop_idx]).group(1)
                    body_indent = indent + "    "
                    insert_at   = loop_idx + 1
                    while insert_at < len(lines):
                        l = lines[insert_at]
                        if l.strip() and not l.startswith(body_indent):
                            break
                        insert_at += 1
                    lines = lines[:insert_at] + [f"{body_indent}{var} += 1"] + lines[insert_at:]
                    changes.append(f"- Line {lineno}: added `{var} += 1` inside while loop")

        # ── ZeroDivisionError ─────────────────────────────────────────────────
        elif etype == "ZeroDivisionError" and lineno:
            def _wrap_zero_div(ln):
                # No trailing comment: it would comment out the rest of
                # the line (e.g. the closing paren in print(10/0)).
                return re.sub(r'(//|/|%)\s*\(?\s*0(?:\.0*)?\s*\)?(?![\d.])',
                              r'\1 1', ln)
            new_lines, ch = _fix_line(lines, lineno, _wrap_zero_div)
            if ch:
                lines = new_lines
                changes.append(f"- {ch} — replaced literal division by zero")
            elif re.search(r"division by '(\w+)'", msg):
                var=re.search(r"division by '(\w+)'",msg).group(1)
                def _guard(ln,v=var): return re.sub(r'([\w\)\]]+)\s*(//|/|%)\s*'+v+r'\b', r'(\1 \2 '+v+r' if '+v+r' != 0 else 0)', ln)
                lines,ch=_fix_line(lines,lineno,_guard)
                if ch: changes.append(f"- {ch} — guarded division by `{var}`")
            else:
                # Call-site: func(..., 0) where a parameter is the divisor.
                # Add a guard inside the function definition.
                m = re.search(r"Function '(\w+)' is called with", msg)
                if m and not any("FIX: guard against division by zero" in l for l in lines):
                    fname = m.group(1)
                    for i, ln in enumerate(lines):
                        dm = re.match(rf'^(\s*)def\s+{fname}\s*\(([^)]*)\)\s*:', ln)
                        if dm:
                            params = [x.strip().split('=')[0].strip() for x in dm.group(2).split(',') if x.strip()]
                            if len(params) >= 2:
                                divisor = params[-1]
                                indent = dm.group(1) + "    "
                                guard = [f"{indent}if {divisor} == 0:  # FIX: guard against division by zero",
                                         f"{indent}    return None"]
                                lines = lines[:i+1] + guard + lines[i+1:]
                                changes.append(f"- Line {i+1}: added zero-division guard for `{divisor}` in `{fname}`")
                            break

        elif etype=="IndexError" and lineno:
            m=re.search(r"(?:list|sequence).*length (\d+), index (-?\d+)",msg)
            mname=re.search(r"list '(\w+)'",msg)
            if m:
                ln=int(m.group(1))
                if mname:
                    name=mname.group(1)
                    def _idx(line,n=name,l=ln): return re.sub(r'\b'+n+r'\[-?\d+\]', f"{n}[{l-1}]",line)
                else:
                    def _idx(line,l=ln): return re.sub(r'(\]|\'[^\']*\'|\"[^\"]*\")\[-?\d+\]', rf'\g<1>[{l-1}]',line)
                lines,ch=_fix_line(lines,lineno,_idx)
                if ch: changes.append(f"- {ch} — clamped index to last element")
        elif etype=="KeyError" and lineno:
            m=re.search(r"key '([^']+)'",msg)
            if m:
                def _get(line,k=m.group(1)):
                    return re.sub(r"(\w+)\[\s*'" + re.escape(k) + r"'\s*\]",
                                  rf"\1.get('{k}')", line)
                lines,ch=_fix_line(lines,lineno,_get)
                if ch: changes.append(f"- {ch} — used .get() for missing key")
        elif etype=="NameError" and lineno:
            m=re.search(r"name '(\w+)' is not defined",msg)
            if m:
                # Insert before the use site (covers use-before-assign,
                # where a later assignment exists but comes too late).
                indent=re.match(r'^(\s*)',lines[lineno-1]).group(1) \
                    if 1<=lineno<=len(lines) else ''
                lines=lines[:lineno-1]+[f"{indent}{m.group(1)} = None  # FIX: was undefined, set a real value"]+lines[lineno-1:]
                changes.append(f"- Line {lineno}: defined `{m.group(1)} = None` before use (was undefined)")
        elif etype=="SyntaxError" and lineno and ("expected an indented block" in msg or "indent" in msg.lower()):
            if 1<=lineno<=len(lines) and lines[lineno-1].strip() and not lines[lineno-1].startswith((' ','\t')):
                lines[lineno-1]='    '+lines[lineno-1]; changes.append(f"- Line {lineno}: indented block body")
    # ── Unused imports ────────────────────────────────────────────────────────
    unused_lines = set()
    for w in warns:
        if "unused import" in w.get("message", "").lower() and w.get("line"):
            unused_lines.add(w["line"])
    if unused_lines:
        new_lines = []
        for i, ln in enumerate(lines, 1):
            if i in unused_lines:
                changes.append(f"- Line {i}: removed unused import: `{ln.strip()}`")
            else:
                new_lines.append(ln)
        lines = new_lines

    return lines, changes


# ─────────────────────────────────────────────────────────────────────────────
# C / C++ FIXER
# ─────────────────────────────────────────────────────────────────────────────

_C_HEADERS = {
    "studio.h": "stdio.h", "sdtio.h": "stdio.h",
    "stirng.h": "string.h", "mth.h": "math.h", "amth.h": "math.h",
}

_C_TYPOS = {
    "namespacce": "namespace", "namesapce": "namespace",
    "inlcude": "include",      "incldue": "include",
    "reutrn": "return",        "retrun": "return",
    "cotu": "cout",            "cuot": "cout",
    "endll": "endl",  "ednl": "endl",
}


def _fix_c(code: str, errors: list, warns: list) -> tuple[str, list[str]]:
    lines   = _lines(code)
    changes = []

    for err in errors:
        etype  = err.get("type", "")
        msg    = err.get("message", "")
        lineno = err.get("line")

        # ── Missing & in scanf ────────────────────────────────────────────────
        if etype == "ArgumentError" and "missing `&`" in msg.lower() and lineno:
            # Extract variable name from message: "... `a` should be `&a`"
            m = re.search(r'`(\w+)` should be `&(\w+)`', msg)
            if m:
                var = m.group(1)
                def _add_ampersand(ln, v=var):
                    # Replace scanf(..., varname) with scanf(..., &varname)
                    return re.sub(
                        r'(\bscanf\s*\([^)]*,\s*)(\b' + re.escape(v) + r'\b)',
                        lambda x: x.group(1) + '&' + x.group(2),
                        ln
                    )
                lines, ch = _fix_line(lines, lineno, _add_ampersand)
                if ch:
                    changes.append(f"- {ch} — added missing `&` for scanf address-of operator")

        # ── printf without format string ──────────────────────────────────────
        elif etype == "ArgumentError" and "printf called without a format string" in msg.lower() and lineno:
            def _fix_printf(ln):
                # printf(expr) → printf("%d\n", expr), anywhere on the line
                return re.sub(r'\bprintf\s*\(\s*([A-Za-z_]\w*)\s*\)',
                              r'printf("%d\\n", \1)', ln)
            lines, ch = _fix_line(lines, lineno, _fix_printf)
            if ch:
                changes.append(f"- {ch} — added `\"%d\\n\"` format string to printf")

        # ── Invalid format specifier ──────────────────────────────────────────
        elif etype == "FormatError" and lineno:
            m = re.search(r'invalid format specifier `(%[\w.]*)`', msg, re.IGNORECASE)
            if m:
                bad_spec = m.group(1)
                def _fix_format(ln, bs=bad_spec):
                    # Replace bad specifier with %d as a safe default
                    return ln.replace(bs, "%d", 1)
                lines, ch = _fix_line(lines, lineno, _fix_format)
                if ch:
                    changes.append(f"- {ch} — replaced invalid format specifier `{bad_spec}` with `%d`")

        # ── Missing semicolons ────────────────────────────────────────────────
        elif etype == "SyntaxError" and "missing semicolon" in msg.lower() and lineno:
            def _add_semi(ln):
                stripped = ln.rstrip()
                if not stripped.endswith((";", "{", "}", ",")):
                    return stripped + ";"
                return ln
            def _inline_semi(ln):
                return re.sub(r'(\b(?:int|float|double|char|long|short|unsigned)\s+\w+\s*=\s*[^;{}]+?)\s+(?=(?:printf|scanf|return|std::|cout)\b)', r'\1; ', ln)
            lines, ch = _fix_line(lines, lineno, _inline_semi)
            if not ch:
                lines, ch = _fix_line(lines, lineno, _add_semi)
            if ch:
                changes.append(f"- {ch} — added missing semicolon")        # ── Header typos ──────────────────────────────────────────────────────
        elif etype == "SpellingError" and lineno:
            for wrong, correct in _C_HEADERS.items():
                if wrong in msg:
                    def _fix_header(ln, w=wrong, c=correct):
                        return ln.replace(w, c)
                    lines, ch = _fix_line(lines, lineno, _fix_header)
                    if ch:
                        changes.append(f"- {ch} — fixed header typo `{wrong}` → `{correct}`")
                    break
            else:
                for wrong, correct in _C_TYPOS.items():
                    if wrong in msg:
                        def _fix_typo(ln, w=wrong, c=correct):
                            return ln.replace(w, c)
                        if lineno:
                            lines, ch = _fix_line(lines, lineno, _fix_typo)
                        else:
                            new = [ln.replace(wrong, correct) for ln in lines]
                            ch  = f"Fixed typo `{wrong}` → `{correct}`" if new != lines else None
                            lines = new
                        if ch:
                            changes.append(f"- {ch}")
                        break

        # ── Undefined variable (digit-suffix typo, e.g. b1 → b) ──────────────
        elif etype == "UndefinedVariable" and lineno:
            m = re.search(r'`(\w+)` .* did you mean `(\w+)`', msg)
            if m:
                wrong, correct = m.group(1), m.group(2)
                def _fix_var(ln, w=wrong, c=correct):
                    return re.sub(r'\b' + re.escape(w) + r'\b', c, ln)
                lines, ch = _fix_line(lines, lineno, _fix_var)
                if ch:
                    changes.append(f"- {ch} — renamed `{wrong}` → `{correct}` (digit-suffix typo)")
            else:
                m2=re.search(r'`(\w+)`',msg)
                if m2 and not any(f"int {m2.group(1)}" in l for l in lines):
                    for i,l in enumerate(lines):
                        if 'main' in l and '{' in l:
                            lines[i]=l.replace('{',f'{{ int {m2.group(1)} = 0; /* FIX: was undefined */',1); break
                    else: lines=[f"int {m2.group(1)} = 0; /* FIX: was undefined */"]+lines
                    changes.append(f"- Declared `int {m2.group(1)} = 0;` (was undefined)")

        elif etype=="ZeroDivisionError" and lineno:
            m=re.search(r'divisor `(\w+)`',msg)
            if m:
                var=m.group(1)
                def _dz(ln,v=var):
                    if v=='0': return re.sub(r'/\s*0\b','/ 1 /* FIX: was division by 0 */',ln)
                    return re.sub(r'([\w\)]+)\s*/\s*'+v+r'\b', r'('+v+r' == 0 ? 0 : \1 / '+v+r')',ln)
                lines,ch=_fix_line(lines,lineno,_dz)
                if ch: changes.append(f"- {ch} — guarded division by zero")
        elif etype=="UndefinedVariable" and lineno and 'did you mean' not in msg:
            m=re.search(r'`(\w+)`',msg)
            if m and not any(f"int {m.group(1)}" in l for l in lines):
                # declare inside main if present else top after includes
                for i,l in enumerate(lines):
                    if 'main' in l and '{' in l:
                        lines[i]=l.replace('{',f'{{ int {m.group(1)} = 0; /* FIX: was undefined */',1); break
                else: lines=[f"int {m.group(1)} = 0; /* FIX: was undefined */"]+lines
                changes.append(f"- Declared `int {m.group(1)} = 0;` (was undefined)")
        # ── Repeated-char typo (e.g. mainnnnn → main) ────────────────────────
        elif etype == "SpellingError" and "should be" in msg and lineno:
            m = re.search(r'`(\w+)` should be `(\w+)`', msg)
            if m:
                wrong, correct = m.group(1), m.group(2)
                def _fix_rep(ln, w=wrong, c=correct):
                    return re.sub(r'\b' + re.escape(w) + r'\b', c, ln)
                lines, ch = _fix_line(lines, lineno, _fix_rep)
                if ch:
                    changes.append(f"- {ch} — fixed `{wrong}` → `{correct}`")

        elif etype == "TypeMismatch" and lineno:
            m = re.search(r'`(\w+) (\w+)`', msg)
            if m:
                typ, name = m.groups()
                default = {'char': "'\\0'", 'float': '0.0f',
                           'double': '0.0', 'bool': 'false'}.get(typ, '0')
                def _tm(ln, t=typ, n=name, d=default):
                    return re.sub(rf'\b{t}\s+{n}\s*=\s*("[^"]*"|\d+(?:\.\d+)?|true|false)\s*;',
                                  f'{t} {n} = {d}; /* FIX: type mismatch */', ln)
                lines, ch = _fix_line(lines, lineno, _tm)
                if ch:
                    changes.append(f"- {ch} — fixed type mismatch")
        elif etype == "IndexError" and lineno:
            m = re.search(r'`(\w+)` has length (\d+), index (-?\d+)', msg)
            if m:
                name, length = m.group(1), int(m.group(2))
                def _clamp(ln, n=name, l=length):
                    # clamp uses, not the declaration int x[2]
                    return re.sub(rf'(?<!int )(?<!\w){n}\s*\[\s*-?\d+\s*\](?!\s*=)',
                                  f'{n}[{l-1}]', ln)
                lines, ch = _fix_line(lines, lineno, _clamp)
                if ch:
                    changes.append(f"- {ch} — clamped index to {length-1}")
        elif etype == "MissingStd" and lineno:
            def _std(ln):
                return re.sub(r'(?<![\w:])cout\s*<<', 'std::cout<<', ln)
            lines, ch = _fix_line(lines, lineno, _std)
            if ch:
                changes.append(f"- {ch} — added `std::`")
        # ── Unbalanced braces / parens ────────────────────────────────────────
        elif etype == "SyntaxError" and "mismatched" in msg.lower():
            joined = _join(lines)
            pairs = {"{": "}", "(": ")", "[": "]"}
            closers = {v: k for k, v in pairs.items()}
            stack, unmatched = [], []
            for pos, ch in enumerate(joined):
                if ch in pairs:
                    stack.append(ch)
                elif ch in closers:
                    if stack and stack[-1] == closers[ch]:
                        stack.pop()
                    else:
                        unmatched.append(pos)
            if unmatched:
                joined = "".join(c for i, c in enumerate(joined)
                                 if i not in set(unmatched))
                changes.append(f"- Removed {len(unmatched)} extra closing delimiter(s)")
            if stack:
                suffix = "".join(pairs[ch] for ch in reversed(stack))
                joined = joined.rstrip() + suffix
                changes.append(f"- Added missing closing `{suffix}`")
            lines = _lines(joined)

    return _join(lines), changes


# ─────────────────────────────────────────────────────────────────────────────
# JAVA FIXER
# ─────────────────────────────────────────────────────────────────────────────

_JAVA_TYPOS = {
    "Sytem": "System", "Sytsem": "System",
    "pubic": "public",  "publc": "public",
    "statc": "static",  "viod": "void",    "voud": "void",
    "Stirng": "String", "Strign": "String",
    "pritnln": "println", "prtinln": "println",
}


def _fix_java(code: str, errors: list, warns: list) -> tuple[str, list[str]]:
    changes = []

    for err in errors:
        etype = err.get("type", "")
        msg = err.get("message", "")
        lineno = err.get("line")

        # ── Missing semicolon (inline, before }, or juxtaposed) ──────────
        if etype == "SyntaxError" and "semicolon" in msg.lower():
            snippet_m = re.search(r'`(.*)`', msg, re.DOTALL)
            inserted = False
            if snippet_m:
                snippet = snippet_m.group(1)
                search_from = 0
                while True:
                    idx = code.find(snippet, search_from)
                    if idx == -1:
                        break
                    end = idx + len(snippet)
                    following = code[end:end + 30].lstrip()
                    if not following.startswith(";"):
                        code = code[:end] + ";" + code[end:]
                        changes.append(
                            f"- Line {lineno}: added missing semicolon after "
                            f"`{snippet.strip()[:80]}`")
                        inserted = True
                        break
                    search_from = end
            if not inserted and lineno:
                lines = _lines(code)
                if 1 <= lineno <= len(lines):
                    line = lines[lineno - 1]
                    brace = line.find("}")
                    if brace != -1 and not line[:brace].rstrip().endswith((";", "{")):
                        lines[lineno - 1] = (line[:brace].rstrip() + "; "
                                             + line[brace:])
                        code = _join(lines)
                        changes.append(f"- Line {lineno}: added missing semicolon")
                    elif line.strip() and not line.rstrip().endswith((";", "{", "}")):
                        lines[lineno - 1] = line.rstrip() + ";"
                        code = _join(lines)
                        changes.append(f"- Line {lineno}: added missing semicolon")

        # ── Division / modulo by zero ─────────────────────────────────────
        elif etype in ("ArithmeticException", "ZeroDivisionError"):
            var_m = re.search(r'variable `([A-Za-z_$][\w$]*)`', msg)
            if var_m:
                var = var_m.group(1)
                # Compound: x /= b;  →  x = (b == 0 ? x : x / b);
                def _compound(m):
                    target, op = m.group(1), m.group(2)[0]
                    return f"{target} = ({var} == 0 ? {target} : {target} {op} {var});"
                code, n = re.subn(
                    rf'\b([A-Za-z_$][\w$.]*)\s*(/=|%=)\s*\(?\s*{re.escape(var)}\b\s*\)?\s*;',
                    _compound, code)
                if n:
                    changes.append(
                        f"- Line {lineno}: guarded compound division by `{var}` "
                        f"against zero")
                # Binary: a / b  →  (b == 0 ? 0 : a / b)
                def _guard(m):
                    left, op = m.group(1), m.group(2)
                    return f"({var} == 0 ? 0 : {left} {op} {var})"
                pattern = re.compile(
                    r'([A-Za-z_$][\w$.]*(?:\s*\([^()]*\))?|\d+(?:\.\d+)?|\([^()]*\))'
                    r'\s*(/|%)\s*(?:\(\s*' + re.escape(var) + r'\s*\)|'
                    + re.escape(var) + r'\b)')
                guarded = 0
                out = []
                last = 0
                for m in pattern.finditer(code):
                    before = code[max(0, m.start() - 60):m.start()]
                    if re.search(rf'\b{re.escape(var)}\s*==\s*0\s*\?[^:]*:$',
                                 before.rstrip()) or \
                       re.search(rf'\b{re.escape(var)}\s*==\s*0\s*\?', before):
                        continue  # already guarded
                    out.append(code[last:m.start()])
                    out.append(_guard(m))
                    last = m.end()
                    guarded += 1
                if guarded:
                    out.append(code[last:])
                    code = "".join(out)
                    changes.append(
                        f"- Line {lineno}: added zero-division guard "
                        f"`{var} == 0 ? 0 : ...`")
                elif not n:
                    # Fallback: change the zero assignment itself.
                    code, n2 = re.subn(
                        rf'\b({re.escape(var)}\s*=\s*)0+(?![\d.])',
                        r'\g<1>1 /* FIX: was 0, division by zero */',
                        code, count=1)
                    if n2:
                        changes.append(
                            f"- Line {lineno}: changed `{var} = 0` to "
                            f"`{var} = 1` (was used as a divisor)")
            else:
                # Literal divisor: a / 0 → a / 1, a %= 0 → a %= 1
                code, n = re.subn(
                    r'(/=|%=|/(?![/=])|%(?!=))(\s*\(?\s*)0+(?![\d.])',
                    r'\g<1>\g<2>1 /* FIX: was division by 0 */', code)
                if n:
                    changes.append(
                        f"- Line {lineno}: replaced literal division by zero "
                        f"with division by 1")

        elif etype=="UndefinedVariable":
            m=re.search(r'`(\w+)`',msg)
            if m and f"int {m.group(1)}" not in code:
                if 'System.out.print' in code and \
                        code.find(m.group(1)) > code.find('System.out.print'):
                    code=code.replace('System.out.print',f'int {m.group(1)} = 0; System.out.print',1)
                else:
                    # Declare just before the statement that uses it.
                    code=re.sub(r'(\b(?:int|long|double|float|boolean|String|char|var)\s+\w+\s*=)',
                                f'int {m.group(1)} = 0; ' + r'\1', code, count=1)
                changes.append(f"- Declared `int {m.group(1)} = 0;` (was undefined)")
        elif etype=="UndefinedMethod":
            m=re.search(r'`(\w+)`',msg)
            if m and f"void {m.group(1)}" not in code:
                code=re.sub(r'(class\s+\w+\s*\{)',
                            r'\1 static void ' + m.group(1) +
                            r'() { /* FIX: was undefined */ }', code, count=1)
                changes.append(f"- Added stub method `{m.group(1)}()` (was undefined)")
        elif etype=="TypeMismatch":
            m=re.search(r'`(\w+) (\w+)`',msg)
            if m:
                typ,name=m.groups()
                default={'String':'""','boolean':'false','char':"'\\0'",
                         'double':'0.0','float':'0.0f'}.get(typ,'0')
                code,n=re.subn(rf'\b{typ}\s+{name}\s*=\s*("[^"]*"|\d+(?:\.\d+)?|true|false)\s*;',
                               f'{typ} {name} = {default}; /* FIX: type mismatch */',
                               code, count=1)
                if n: changes.append(f"- Line {lineno}: fixed type mismatch for `{name}`")
        elif etype=="IndexError":
            m=re.search(r'`(\w+)` has length (\d+), index (-?\d+)',msg)
            if m:
                name,length=m.group(1),int(m.group(2))
                code,n=re.subn(rf'\b{name}\s*\[\s*-?\d+\s*\]',
                               f'{name}[{length-1}]', code, count=1)
                if n: changes.append(f"- Line {lineno}: clamped `{name}` index to {length-1}")
        # ── Spelling typos ────────────────────────────────────────────────
        elif etype == "SpellingError":
            m = re.search(r'`([^`]+)` should be `([^`]+)`', msg)
            if m:
                wrong, correct = m.group(1), m.group(2)
                if wrong.strip() and wrong.strip() != correct.strip():
                    code, n = re.subn(r'\b' + re.escape(wrong.strip()) + r'\b',
                                      correct.strip(), code)
                    if n:
                        changes.append(
                            f"- Line {lineno}: fixed typo `{wrong.strip()}` "
                            f"→ `{correct.strip()}`")

        # ── Unbalanced delimiters: append missing closers ─────────────────
        elif etype == "SyntaxError" and "mismatched" in msg.lower():
            try:
                from modules.static_analyzer import _strip_java_comments_strings
                stripped = _strip_java_comments_strings(code)
            except Exception:
                stripped = code
            pairs = {"{": "}", "(": ")", "[": "]"}
            closers = {v: k for k, v in pairs.items()}
            stack = []
            unmatched = []
            for pos, ch in enumerate(stripped):
                if ch in pairs:
                    stack.append(ch)
                elif ch in closers:
                    if stack and stack[-1] == closers[ch]:
                        stack.pop()
                    else:
                        unmatched.append(pos)
            if unmatched:
                # stripped preserves length/positions of the original.
                code = "".join(c for i, c in enumerate(code)
                               if i not in set(unmatched))
                changes.append(f"- Removed {len(unmatched)} extra closing "
                               f"delimiter(s)")
            if stack:
                suffix = "".join(pairs[ch] for ch in reversed(stack))
                code = code.rstrip() + "\n" + suffix + "\n"
                changes.append(f"- Added missing closing `{suffix}`")

    return code, changes



# ─────────────────────────────────────────────────────────────────────────────
# JAVASCRIPT / TYPESCRIPT FIXER
# ─────────────────────────────────────────────────────────────────────────────

_JS_TYPOS = {
    "cosnt": "const", "conts": "const",
    "fucntion": "function", "funciton": "function",
    "reutrn": "return",     "retrun": "return",
    "consoel": "console",   "consol": "console",
    "lenght": "length",     "lentgh": "length",
}


def _fix_js(code: str, errors: list, warns: list) -> tuple[str, list[str]]:
    lines   = _lines(code)
    changes = []

    for err in errors:
        etype  = err.get("type", "")
        msg    = err.get("message", "")
        lineno = err.get("line")

        if etype == "SpellingError" and lineno:
            m = re.search(r'`(\w+)` should be `(\w+)`', msg)
            if m:
                wrong, correct = m.group(1), m.group(2)
                def _fix(ln, w=wrong, c=correct):
                    return re.sub(r'\b' + re.escape(w) + r'\b', c, ln)
                lines, ch = _fix_line(lines, lineno, _fix)
                if ch:
                    changes.append(f"- {ch} — fixed typo `{wrong}` → `{correct}`")

        elif etype == "SyntaxError" and ("brace" in msg.lower()
                                         or "bracket" in msg.lower()
                                         or "parenthes" in msg.lower()):
            joined = _join(lines)
            pairs = {"{": "}", "(": ")", "[": "]"}
            closers = {v: k for k, v in pairs.items()}
            stack, unmatched = [], []
            for pos, ch in enumerate(joined):
                if ch in pairs:
                    stack.append(ch)
                elif ch in closers:
                    if stack and stack[-1] == closers[ch]:
                        stack.pop()
                    else:
                        unmatched.append(pos)
            if unmatched:
                joined = "".join(c for i, c in enumerate(joined)
                                 if i not in set(unmatched))
                changes.append(f"- Removed {len(unmatched)} extra closing delimiter(s)")
            if stack:
                suffix = "".join(pairs[ch] for ch in reversed(stack))
                joined = joined.rstrip() + suffix
                changes.append(f"- Added missing closing `{suffix}`")
            lines = _lines(joined)
        elif etype == "ConstReassign" and lineno:
            m = re.search(r'`(\w+)`', msg)
            if m:
                def _let(ln, n=m.group(1)):
                    return re.sub(r'\bconst(\s+' + re.escape(n) + r'\b)',
                                  r'let\1', ln, count=1)
                # const declaration may be on an earlier line than the error
                for i in range(len(lines)):
                    new = _let(lines[i])
                    if new != lines[i]:
                        lines[i] = new
                        changes.append(f"- Line {i+1}: changed `const {m.group(1)}` to `let` (it is reassigned)")
                        break

        elif etype=="UndefinedVariable" and lineno:
            m=re.search(r'`(\w+)`',msg)
            if m and not any(f"let {m.group(1)}" in l for l in lines):
                lines=[f"let {m.group(1)} = null; // FIX: was undefined"]+lines
                changes.append(f"- Defined `let {m.group(1)} = null;` (was undefined)")
        elif etype=="TypeError" and lineno:
            def _typefix(ln):
                # Array element: number[] = ['x'] -> [0]
                m=re.search(r":\s*(number|string|boolean)\[\]\s*=\s*\[([^\]]*)\]",ln)
                if m:
                    typ=m.group(1); repl={'number':'0','string':"''",'boolean':'false'}[typ]
                    elems=[repl if (e.strip()[:1] in '\'"') != (typ=='string')
                           and e.strip() not in ('true','false') or
                           (e.strip() in ('true','false')) != (typ=='boolean')
                           else e.strip() for e in m.group(2).split(',')]
                    # simpler: replace every literal with the default
                    elems=[repl for e in m.group(2).split(',') if e.strip()]
                    return ln[:m.start()]+f": {typ}[] = [{', '.join(elems)}]"+ln[m.end():]
                # Function argument: add('x',2) -> add(0,2)
                m=re.search(r"parameter of type '(number|string|boolean)'",msg)
                if m and '(' in ln:
                    typ=m.group(1); repl={'number':'0','string':"''",'boolean':'false'}[typ]
                    return re.sub(r"('[^']*'|\"[^\"]*\"|\btrue\b|\bfalse\b)",
                                  repl, ln, count=1)
                m=re.search(r":\s*(number|string|boolean)\s*=\s*('[^']*'|\"[^\"]*\"|\d+(?:\.\d+)?|true|false)",ln)
                if not m: return ln
                typ=m.group(1); repl={'number':'0','string':"''",'boolean':'false'}[typ]
                return ln[:m.start()]+f": {typ} = {repl}"+ln[m.end():]+" // FIX: type mismatch"
            lines,ch=_fix_line(lines,lineno,_typefix)
            if ch: changes.append(f"- {ch} — fixed type mismatch")
        elif etype == "SyntaxError" and "parenthes" in msg.lower():
            diff = code.count("(") - code.count(")")
            if diff > 0:
                for i in range(len(lines)-1, -1, -1):
                    if lines[i].strip():
                        lines[i] = lines[i].rstrip() + (")" * diff)
                        changes.append(f"- Added {diff} missing closing parenthesis")
                        break

    return _join(lines), changes
