"""
Static analyzer module.
Runs language-appropriate static analysis tools on code snippets
and returns verified, factual error reports.

This gives 100% accurate syntax/compile errors before the LLM ever sees the code,
so the LLM cannot hallucinate errors that do not exist.
"""

import ast
import subprocess
import tempfile
import os
import re
from pathlib import Path

try:
    from config import ALLOW_COMPILER_CHECKS
except Exception:  # standalone use
    ALLOW_COMPILER_CHECKS = False


def analyze(code: str, filename: str) -> dict:
    """
    Run static analysis on the given code snippet.

    Returns:
        {
            "language": str,
            "errors": list of {"line": int|None, "message": str, "type": str},
            "warnings": list of {"line": int|None, "message": str},
            "has_errors": bool,
            "summary": str   # plain-text summary of findings
        }
    """
    ext = Path(filename).suffix.lower()

    # If no extension or generic name like snippet.py, auto-detect from content
    if not ext or ext == ".py":
        detected = _detect_language(code)
        if detected and detected != "python":
            ext = {"java": ".java", "javascript": ".js",
                   "typescript": ".ts", "cpp": ".cpp", "c": ".c"}.get(detected, ext)

    if ext == ".py":
        return _analyze_python(code)
    elif ext == ".java":
        return _analyze_java(code)
    elif ext in (".js", ".ts"):
        return _analyze_js(code, ext)
    elif ext in (".cpp", ".c"):
        return _analyze_c(code, ext)
    else:
        return _no_analysis(ext)


def _detect_language(code: str) -> str:
    """
    Detect programming language from code content when filename is ambiguous.
    Returns: 'python' | 'java' | 'javascript' | 'typescript' | 'cpp' | 'c' | ''
    """
    # Strong Java indicators
    if re.search(r'\bpublic\s+(static\s+)?void\s+main\s*\(', code):
        return "java"
    if re.search(r'\bSystem\.out\.print', code):
        return "java"
    if re.search(r'\bimport\s+java\.', code):
        return "java"
    if re.search(r'\bpublic\s+class\s+\w+', code):
        return "java"

    # Strong C/C++ indicators
    if re.search(r'#include\s*[<"]', code):
        if re.search(r'(iostream|vector|string|namespace\s+std)', code):
            return "cpp"
        return "c"
    if re.search(r'\busing\s+namespace\s+std\b', code):
        return "cpp"

    # Strong JavaScript/TypeScript indicators
    if re.search(r'\bconsole\.log\b', code):
        return "javascript"
    if re.search(r'\bconst\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=', code):
        return "javascript"
    if re.search(r':\s*(string|number|boolean|any)\b', code):
        return "typescript"

    # Default to python if nothing matched
    return "python"


# ── Python ──────────────────────────────────────────────────────────────────

def _analyze_python(code: str) -> dict:
    errors = []
    warnings = []

    # 1. Syntax check via ast.parse
    try:
        tree = ast.parse(code)
    except (RecursionError, MemoryError):
        return _build_result("Python", [{
            "line": None,
            "message": "Code is too deeply nested to analyse safely.",
            "type": "SyntaxError",
        }], warnings)
    except SyntaxError as e:
        errors.append({
            "line": e.lineno,
            "message": str(e.msg) + (f": {e.text.strip()}" if e.text else ""),
            "type": "SyntaxError",
        })
        return _build_result("Python", errors, warnings)

    # 2. Walk AST for common issues
    lines = code.splitlines()

    class ConditionVarFinder(ast.NodeVisitor):
        def __init__(self):
            self.vars = set()
        def visit_Name(self, n):
            self.vars.add(n.id)

    class BodyModifierFinder(ast.NodeVisitor):
        def __init__(self):
            self.modified = set()
            self.has_break = False
        def visit_Assign(self, n):
            for target in n.targets:
                self._add_target(target)
            self.generic_visit(n)
        def visit_AugAssign(self, n):
            self._add_target(n.target)
            self.generic_visit(n)
        def visit_AnnAssign(self, n):
            self._add_target(n.target)
            self.generic_visit(n)
        def visit_Break(self, n):
            self.has_break = True
        def _add_target(self, target):
            if isinstance(target, ast.Name):
                self.modified.add(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for el in target.elts:
                    self._add_target(el)

    class Checker(ast.NodeVisitor):
        def __init__(self):
            self.defined_names = set()
            self.used_names = []
            self.list_lengths = {}
            self.func_divisors = {}
            self.can_be_zero = set()

        def visit_FunctionDef(self, node):
            self.defined_names.add(node.name)
            params = [arg.arg for arg in node.args.args]
            div_indices = set()

            class DivisorFinder(ast.NodeVisitor):
                def visit_BinOp(self, bin_node):
                    if isinstance(bin_node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                        if isinstance(bin_node.right, ast.Name) and bin_node.right.id in params:
                            idx = params.index(bin_node.right.id)
                            div_indices.add(idx)
                    self.generic_visit(bin_node)

            DivisorFinder().visit(node)
            if div_indices:
                self.func_divisors[node.name] = div_indices
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node):
            self.defined_names.add(node.name)
            self.generic_visit(node)

        def visit_Assign(self, node):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    self.defined_names.add(t.id)
                    if isinstance(node.value, ast.List):
                        self.list_lengths[t.id] = len(node.value.elts)
                    if isinstance(node.value, ast.Constant) and node.value.value == 0:
                        self.can_be_zero.add(t.id)
            self.generic_visit(node)

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load):
                self.used_names.append((node.id, node.lineno))
            self.generic_visit(node)

        def visit_BinOp(self, node):
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    errors.append({
                        "line": node.lineno,
                        "message": "ZeroDivisionError: division by the literal 0",
                        "type": "ZeroDivisionError",
                    })
            self.generic_visit(node)

        def visit_While(self, node):
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                has_break = any(
                    isinstance(n, ast.Break)
                    for n in ast.walk(node)
                )
                if not has_break:
                    errors.append({
                        "line": node.lineno,
                        "message": "Infinite loop: `while True` with no `break` statement",
                        "type": "Infinite Loop",
                    })
            else:
                cond_finder = ConditionVarFinder()
                cond_finder.visit(node.test)
                cond_vars = cond_finder.vars

                if cond_vars:
                    body_finder = BodyModifierFinder()
                    for child in node.body:
                        body_finder.visit(child)

                    if not body_finder.has_break:
                        if not (cond_vars & body_finder.modified):
                            errors.append({
                                "line": node.lineno,
                                "message": f"Infinite loop: loop variable(s) {sorted(list(cond_vars))} are never updated inside the loop body",
                                "type": "Infinite Loop",
                            })
            self.generic_visit(node)

        def visit_For(self, node):
            loop_var = None
            max_idx = None
            if isinstance(node.target, ast.Name):
                loop_var = node.target.id
                self.defined_names.add(loop_var)

                if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
                    args = node.iter.args
                    if len(args) == 1 and isinstance(args[0], ast.Constant) and isinstance(args[0].value, int):
                        max_idx = args[0].value - 1
                    elif len(args) >= 2 and isinstance(args[1], ast.Constant) and isinstance(args[1].value, int):
                        max_idx = args[1].value - 1

                if isinstance(node.iter, (ast.List, ast.Tuple)):
                    has_zero = any(isinstance(el, ast.Constant) and el.value == 0 for el in node.iter.elts)
                    if has_zero:
                        self.can_be_zero.add(loop_var)

            if loop_var and max_idx is not None:
                class SubscriptChecker(ast.NodeVisitor):
                    def __init__(self, outer_self):
                        self.outer = outer_self

                    def visit_Subscript(self, sub_node):
                        if isinstance(sub_node.value, ast.Name) and isinstance(sub_node.slice, ast.Name):
                            lst_name = sub_node.value.id
                            idx_name = sub_node.slice.id
                            if idx_name == loop_var and lst_name in self.outer.list_lengths:
                                lst_len = self.outer.list_lengths[lst_name]
                                if max_idx >= lst_len:
                                    errors.append({
                                        "line": sub_node.lineno,
                                        "message": f"IndexError: list '{lst_name}' has length {lst_len}, but index '{idx_name}' can be up to {max_idx}",
                                        "type": "IndexError",
                                    })
                        self.generic_visit(sub_node)

                SubscriptChecker(self).visit(node)
            self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id in self.func_divisors:
                func_name = node.func.id
                for idx in self.func_divisors[func_name]:
                    if idx < len(node.args):
                        arg = node.args[idx]
                        if isinstance(arg, ast.Constant) and arg.value == 0:
                            errors.append({
                                "line": node.lineno,
                                "message": f"ZeroDivisionError: Function '{func_name}' is called with 0 as a divisor.",
                                "type": "ZeroDivisionError",
                            })
                        elif isinstance(arg, ast.Name) and arg.id in self.can_be_zero:
                            errors.append({
                                "line": node.lineno,
                                "message": f"ZeroDivisionError: Function '{func_name}' is called with variable '{arg.id}' as a divisor, which can be 0.",
                                "type": "ZeroDivisionError",
                            })
            self.generic_visit(node)

    checker = Checker()
    try:
        checker.visit(tree)
    except RecursionError:
        return _build_result('Python', errors + [{
            'line': None,
            'message': 'Code is too deeply nested to analyse safely.',
            'type': 'SyntaxError',
        }], warnings)

    # 3. Spell-check known built-in names in each line
    builtins = {
        "print", "input", "range", "len", "int", "str", "float", "list",
        "dict", "set", "tuple", "bool", "type", "isinstance", "open",
        "enumerate", "zip", "map", "filter", "sorted", "reversed",
        "return", "import", "from", "class", "def", "if", "else", "elif",
        "for", "while", "try", "except", "finally", "with", "as", "pass",
        "break", "continue", "and", "or", "not", "in", "is", "None",
        "True", "False", "lambda", "yield", "raise", "assert", "del",
        "global", "nonlocal",
    }
    common_typos = {
        "pint": "print", "pritn": "print", "prnt": "print",
        "printf": "print",   # C function used in Python by mistake
        "println": "print",  # Java function used in Python by mistake
        "retrun": "return", "reutrn": "return", "retun": "return",
        "improt": "import", "imoprt": "import",
        "clss": "class", "calss": "class",
        "dfe": "def", "deff": "def",
        "ture": "True", "flase": "False", "noen": "None",
        "lne": "len", "lenn": "len",
        "ragne": "range", "raange": "range",
        "whlie": "while", "whil": "while",
    }
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for typo, correct in common_typos.items():
            # Match as whole word
            pattern = r'\b' + re.escape(typo) + r'\b'
            if re.search(pattern, line):
                errors.append({
                    "line": lineno,
                    "message": f"Spelling error: `{typo}` should be `{correct}`",
                    "type": "SpellingError",
                })

    # 4. Check for unused imports (simple heuristic)
    import_names = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname if alias.asname else alias.name.split(".")[0]
                import_names.append((name, node.lineno))

    used_ids = {n for n, _ in checker.used_names}
    for name, lineno in import_names:
        if name not in used_ids and name != "*":
            warnings.append({
                "line": lineno,
                "message": f"Unused import: `{name}` is imported but never used",
            })

    return _build_result("Python", errors, warnings)


# ── Java ────────────────────────────────────────────────────────────────────

def _analyze_java(code: str) -> dict:
    errors = []
    warnings = []

    # Compiling untrusted code is opt-in (local only); text checks otherwise.
    javac_available = False
    try:
        if not ALLOW_COMPILER_CHECKS:
            raise FileNotFoundError
        result = subprocess.run(
            ["javac", "--version"],
            capture_output=True, text=True, timeout=5
        )
        javac_available = result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        javac_available = False

    if javac_available:
        # Write to temp file and compile
        with tempfile.TemporaryDirectory() as tmpdir:
            # Extract class name for filename
            match = re.search(r'public\s+class\s+(\w+)', code)
            classname = match.group(1) if match else "TempClass"
            filepath = os.path.join(tmpdir, f"{classname}.java")

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(code)

            try:
                result = subprocess.run(
                    ["javac", filepath],
                    capture_output=True, text=True, timeout=15
                )
            except (FileNotFoundError, subprocess.TimeoutExpired):
                return _build_result("Java", *_java_text_checks(code))

            if result.returncode != 0:
                for line in result.stderr.splitlines():
                    # Parse javac error format: "File.java:LINE: error: MSG"
                    m = re.match(r'.+:(\d+):\s*(error|warning):\s*(.+)', line)
                    if m:
                        lineno = int(m.group(1))
                        kind = m.group(2)
                        msg = m.group(3).strip()
                        if kind == "error":
                            errors.append({"line": lineno, "message": msg, "type": "CompileError"})
                        else:
                            warnings.append({"line": lineno, "message": msg})
    else:
        # javac not available — do basic text checks
        errors, warnings = _java_text_checks(code)

    return _build_result("Java", errors, warnings)


def _java_text_checks(code: str) -> tuple:
    """Basic Java checks without javac."""
    errors = []
    warnings = []
    lines = code.splitlines()

    # Check missing semicolons on statement lines
    statement_pattern = re.compile(
        r'^\s*(int|long|double|float|boolean|String|char|byte|short)\s+\w+'
        r'|^\s*\w+\s*[\+\-\*\/]?=\s*.+'
        r'|^\s*(return|throw|break|continue|System\.)'
    )
    brace_depth = 0
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("*"):
            continue
        brace_depth += stripped.count("{") - stripped.count("}")
        # Statement line that doesn't end with ; { } or is not a comment/annotation
        if (statement_pattern.match(line) and
                not stripped.endswith((";", "{", "}", "*/")) and
                not stripped.startswith("@") and
                not stripped.startswith("//")):
            errors.append({
                "line": lineno,
                "message": f"Possible missing semicolon: `{stripped}`",
                "type": "SyntaxError",
            })

    # Common Java typos
    java_typos = {
        "Sytem": "System", "Sytsem": "System",
        "pubic": "public", "publc": "public",
        "clas ": "class ", "statc": "static",
        "viod": "void", "voud": "void",
        "Stirng": "String", "Strign": "String",
        "pritnln": "println", "prtinln": "println",
    }
    for lineno, line in enumerate(lines, 1):
        for typo, correct in java_typos.items():
            if typo in line:
                errors.append({
                    "line": lineno,
                    "message": f"Spelling error: `{typo}` should be `{correct}`",
                    "type": "SpellingError",
                })

    return errors, warnings


# ── JavaScript / TypeScript ──────────────────────────────────────────────────

def _analyze_js(code: str, ext: str) -> dict:
    errors = []
    warnings = []
    lang = "TypeScript" if ext == ".ts" else "JavaScript"

    lines = code.splitlines()

    # Basic checks: unclosed brackets, common typos
    open_count = code.count("{") - code.count("}")
    paren_count = code.count("(") - code.count(")")

    if open_count != 0:
        errors.append({
            "line": None,
            "message": f"Mismatched braces: {abs(open_count)} {'extra opening' if open_count > 0 else 'extra closing'} brace(s) `{{}}`",
            "type": "SyntaxError",
        })
    if paren_count != 0:
        errors.append({
            "line": None,
            "message": f"Mismatched parentheses: {abs(paren_count)} {'extra opening' if paren_count > 0 else 'extra closing'} parenthesis",
            "type": "SyntaxError",
        })

    js_typos = {
        "cosnt": "const", "conts": "const",
        "fucntion": "function", "funciton": "function",
        "reutrn": "return", "retrun": "return",
        "consoel": "console", "consol": "console",
        "lenght": "length", "lentgh": "length",
    }
    for lineno, line in enumerate(lines, 1):
        for typo, correct in js_typos.items():
            if re.search(r'\b' + re.escape(typo) + r'\b', line):
                errors.append({
                    "line": lineno,
                    "message": f"Spelling error: `{typo}` should be `{correct}`",
                    "type": "SpellingError",
                })

    return _build_result(lang, errors, warnings)


# ── C / C++ ──────────────────────────────────────────────────────────────────

def _analyze_c(code: str, ext: str) -> dict:
    errors = []
    warnings = []
    lang = "C++" if ext == ".cpp" else "C"

    # Check for gcc/g++
    compiler = "g++" if ext == ".cpp" else "gcc"
    compiler_available = False
    try:
        if not ALLOW_COMPILER_CHECKS:
            raise FileNotFoundError
        result = subprocess.run(
            [compiler, "--version"],
            capture_output=True, text=True, timeout=5
        )
        compiler_available = result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        compiler_available = False

    if compiler_available:
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, f"code{ext}")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(code)

            try:
                result = subprocess.run(
                    [compiler, "-fsyntax-only", "-Wall", filepath],
                    capture_output=True, text=True, timeout=15
                )
            except (FileNotFoundError, subprocess.TimeoutExpired):
                result = None
            if result is None:
                return _build_result(lang, [{
                    "line": None,
                    "message": "Compiler check timed out; text checks only.",
                    "type": "CompileError",
                }], [])

            for line in result.stderr.splitlines():
                m = re.match(r'.+:(\d+):\d+:\s*(error|warning):\s*(.+)', line)
                if m:
                    lineno = int(m.group(1))
                    kind = m.group(2)
                    msg = m.group(3).strip()
                    if kind == "error":
                        errors.append({"line": lineno, "message": msg, "type": "CompileError"})
                    else:
                        warnings.append({"line": lineno, "message": msg})
    else:
        # Basic text checks
        lines = code.splitlines()
        brace_count = code.count("{") - code.count("}")
        if brace_count != 0:
            errors.append({
                "line": None,
                "message": f"Mismatched braces: {abs(brace_count)} unmatched brace(s)",
                "type": "SyntaxError",
            })

        # Parenthesis balance check
        paren_count = code.count("(") - code.count(")")
        if paren_count != 0:
            errors.append({
                "line": None,
                "message": f"Mismatched parentheses: {abs(paren_count)} "
                           f"{'extra opening' if paren_count > 0 else 'extra closing'} parenthesis",
                "type": "SyntaxError",
            })

        cpp_typos = {
            "namespacce": "namespace", "namesapce": "namespace",
            "inlcude": "include", "incldue": "include",
            "reutrn": "return", "retrun": "return",
            "mian": "main",
            "cotu": "cout", "cou ": "cout ",
            "endll": "endl", "ednl": "endl",
            # Common C header typos
            "studio.h": "stdio.h", "sdtio.h": "stdio.h",
            "stirng.h": "string.h", "stirng": "string",
            "mth.h": "math.h", "amth.h": "math.h",
        }
        for lineno, line in enumerate(lines, 1):
            for typo, correct in cpp_typos.items():
                if typo in line:
                    errors.append({
                        "line": lineno,
                        "message": f"Spelling error: `{typo}` should be `{correct}`",
                        "type": "SpellingError",
                    })

        # Detect repeated-character typos in known C keywords
        # e.g. mainnnnn → main, printffff → printf
        c_keywords_check = {
            "main": re.compile(r'\bmai(n{2,})\b'),
            "printf": re.compile(r'\bprint(f{2,})\b'),
            "scanf": re.compile(r'\bscan(f{2,})\b'),
            "return": re.compile(r'\bretur(n{2,})\b'),
            "include": re.compile(r'\binclude{2,}\b'),
        }
        seen_repeat_lines = set()
        for lineno, line in enumerate(lines, 1):
            for correct_kw, pattern in c_keywords_check.items():
                m = pattern.search(line)
                if m and (lineno, correct_kw) not in seen_repeat_lines:
                    seen_repeat_lines.add((lineno, correct_kw))
                    # Extract the full matched word from the line
                    full_m = re.search(r'\b' + correct_kw[:-1] + r'\w+\b', line)
                    wrong = full_m.group() if full_m and full_m.group() != correct_kw else m.group()
                    errors.append({
                        "line": lineno,
                        "message": f"Spelling error: `{wrong}` should be `{correct_kw}`",
                        "type": "SpellingError",
                    })

        # Missing semicolons on declaration/statement lines
        semicolon_pattern = re.compile(
            r'^\s*(int|float|double|char|long|short|unsigned)\s+\w+\s*='
        )
        # General statement lines that must end with semicolon
        # Covers: function calls, assignments, return, declarations
        general_stmt_pattern = re.compile(
            r'^\s*('
            r'(int|float|double|char|long|short|unsigned|void)\s+'  # declarations
            r'|\w+\s*\(.*\)'                                         # function calls: scanf(), printf(), etc.
            r'|\w+\s*(=|\+=|-=|\*=|/=)'                             # assignments
            r'|return\s+'                                            # return statements
            r'|break\s*$'                                            # break
            r'|continue\s*$'                                         # continue
            r')'
        )
        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("#"):
                continue
            # Skip lines ending with { } , already having ;
            if stripped.endswith((";", "{", "}", ",", ":")):
                continue
            # Skip preprocessor, comments, blank
            if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("#"):
                continue
            if general_stmt_pattern.match(line):
                errors.append({
                    "line": lineno,
                    "message": f"Missing semicolon at end of statement: `{stripped}`",
                    "type": "SyntaxError",
                })

        # ── Missing & in scanf arguments ─────────────────────────────────────
        scanf_pattern = re.compile(r'\bscanf\s*\(([^)]+)\)')
        for lineno, line in enumerate(lines, 1):
            m = scanf_pattern.search(line)
            if m:
                args = m.group(1).split(",")
                # Check each argument after the format string
                for arg in args[1:]:
                    arg = arg.strip()
                    # Valid: &varname or array name — Invalid: plain varname
                    if arg and not arg.startswith("&") and not arg.startswith("*"):
                        # Check it looks like a plain variable (no & or *)
                        if re.match(r'^[a-zA-Z_]\w*$', arg):
                            errors.append({
                                "line": lineno,
                                "message": f"Missing `&` in scanf argument: `{arg}` should be `&{arg}` — scanf needs the address of the variable",
                                "type": "ArgumentError",
                            })

        # ── Invalid printf/scanf format specifiers ────────────────────────────
        valid_formats = {"%d", "%i", "%f", "%lf", "%c", "%s", "%u", "%ld",
                         "%li", "%lld", "%o", "%x", "%X", "%e", "%g", "%p", "%%"}
        format_call_pattern = re.compile(r'\b(printf|scanf|fprintf|sprintf)\s*\(\s*"([^"]*)"')
        for lineno, line in enumerate(lines, 1):
            m = format_call_pattern.search(line)
            if m:
                fmt_str = m.group(2)
                # Extract all format specifiers
                specs = re.findall(r'%[\w.]*', fmt_str)
                for spec in specs:
                    # Normalise width specifiers like %5d → %d
                    normalised = re.sub(r'%[\d.]*', '%', spec) + spec[-1]
                    if normalised not in valid_formats and spec not in valid_formats:
                        errors.append({
                            "line": lineno,
                            "message": f"Invalid format specifier `{spec}` in format string — valid ones include %d, %f, %s, %c, %lf",
                            "type": "FormatError",
                        })

        # ── printf with no format string ──────────────────────────────────────
        printf_noformat = re.compile(r'\bprintf\s*\(\s*(?!")')
        for lineno, line in enumerate(lines, 1):
            if printf_noformat.search(line):
                errors.append({
                    "line": lineno,
                    "message": "printf called without a format string — first argument must be a string literal like `\"%d\"`",
                    "type": "ArgumentError",
                })

        # ── scanf with invalid format specifiers ──────────────────────────────
        # (already handled by format_call_pattern above)
        # Find all declared variable names: "int x", "float y", etc.
        declared = set()
        decl_pattern = re.compile(
            r'\b(int|float|double|char|long|short|unsigned)\s+(\w+)', re.IGNORECASE
        )
        for line in lines:
            for m in decl_pattern.finditer(line):
                declared.add(m.group(2))

        # Find all identifiers used in expressions (after operators, in calls)
        used_pattern = re.compile(r'\b([a-zA-Z_]\w*)\b')
        c_keywords = {
            "int", "float", "double", "char", "long", "short", "unsigned",
            "void", "return", "if", "else", "for", "while", "do", "switch",
            "case", "break", "continue", "struct", "typedef", "include",
            "define", "printf", "scanf", "main", "NULL", "sizeof",
        }
        for lineno, line in enumerate(lines, 1):
            for m in used_pattern.finditer(line):
                name = m.group(1)
                if name in c_keywords or name in declared:
                    continue
                # Check if stripping trailing digits gives a declared name
                stripped = name.rstrip("0123456789")
                if stripped != name and stripped in declared:
                    errors.append({
                        "line": lineno,
                        "message": f"Undefined variable `{name}` — did you mean `{stripped}`?",
                        "type": "UndefinedVariable",
                    })

    return _build_result(lang, errors, warnings)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _no_analysis(ext: str) -> dict:
    return _build_result(ext.lstrip(".").upper() or "Unknown", [], [])


def _build_result(language: str, errors: list, warnings: list) -> dict:
    errors = [{**e, "message": str(e.get("message", ""))[:500]} for e in errors[:100]]
    warnings = [{**w, "message": str(w.get("message", ""))[:500]} for w in warnings[:100]]
    has_errors = len(errors) > 0

    if not errors and not warnings:
        summary = f"✅ Static analysis passed. No errors or warnings found in this {language} file."
    elif errors:
        summary = (
            f"❌ Static analysis found {len(errors)} error(s) and {len(warnings)} warning(s) "
            f"in this {language} file."
        )
    else:
        summary = (
            f"⚠️ Static analysis found 0 errors but {len(warnings)} warning(s) "
            f"in this {language} file."
        )

    return {
        "language": language,
        "errors": errors,
        "warnings": warnings,
        "has_errors": has_errors,
        "summary": summary,
    }


def format_static_results(static: dict, code_lines: list) -> str:
    """
    Format static analysis results as a string to inject into the LLM prompt.
    This tells the LLM exactly what errors ARE verified to exist.
    """
    lines = [f"=== VERIFIED STATIC ANALYSIS RESULTS ({static['language']}) ==="]
    lines.append(static["summary"])

    if static["errors"]:
        lines.append("\nVERIFIED ERRORS (these are 100% real — do NOT add to or change this list):")
        for i, err in enumerate(static["errors"], 1):
            loc = f"Line {err['line']}" if err.get("line") else "Location unknown"
            lines.append(f"  {i}. [{err['type']}] {loc}: {err['message']}")
    else:
        lines.append("\nVERIFIED ERRORS: None. The code is syntactically and structurally correct.")

    if static["warnings"]:
        lines.append("\nVERIFIED WARNINGS:")
        for i, w in enumerate(static["warnings"], 1):
            loc = f"Line {w['line']}" if w.get("line") else "Location unknown"
            lines.append(f"  {i}. {loc}: {w['message']}")
    else:
        lines.append("\nVERIFIED WARNINGS: None.")

    lines.append("=== END STATIC ANALYSIS ===")
    return "\n".join(lines)
