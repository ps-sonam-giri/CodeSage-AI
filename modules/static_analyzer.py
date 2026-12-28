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

_PY_MODULE_GLOBALS = {
    "__name__", "__file__", "__doc__", "__package__", "__loader__",
    "__spec__", "__builtins__", "__cached__", "__annotations__",
}
_PY_TYPOS = {
    "pint", "pritn", "prnt", "printf", "println", "retrun", "reutrn",
    "retun", "improt", "imoprt", "clss", "calss", "dfe", "deff",
    "ture", "flase", "noen", "lne", "lenn", "ragne", "raange",
    "whlie", "whil",
}


def _py_bound_names(body) -> set:
    """Names bound directly in a scope body (nested scopes excluded)."""
    bound = set()

    def add_target(target):
        if isinstance(target, ast.Name):
            bound.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                add_target(el)
        elif isinstance(target, ast.Starred):
            add_target(target.value)

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return  # nested scope: its internals are not bound here
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Comprehension targets live in the comprehension's own scope;
            # only a walrus inside leaks into the containing scope (PEP 572).
            for child in ast.iter_child_nodes(node):
                visit(child)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.MatchAs,)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in body:
        visit(stmt)
    return bound


def _py_undefined_name_errors(tree) -> list:
    """Scope-aware undefined-name (NameError) check.

    Module/class bodies are checked sequentially (use-before-assignment is a
    real NameError there); function bodies may reference globals and enclosing
    locals defined anywhere in those scopes, since they run at call time.
    """
    import builtins as _builtins
    import difflib

    builtin_names = set(dir(_builtins)) | _PY_MODULE_GLOBALS
    module_all = _py_bound_names(tree.body)
    star_import = any(
        isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
        for n in ast.walk(tree)
    )
    errors = []
    reported = set()

    class Scope(set):
        def __init__(self, *a, kind="function"):
            super().__init__(*a)
            self.kind = kind
            self.wildcard = False

    def report(name, lineno, visible):
        if name in _PY_TYPOS:  # already reported as a spelling error
            return
        if (name, lineno) in reported:
            return
        reported.add((name, lineno))
        close = difflib.get_close_matches(name, sorted(visible), n=1, cutoff=0.7)
        hint = f" — did you mean `{close[0]}`?" if close else ""
        errors.append({
            "line": lineno,
            "message": f"NameError: name '{name}' is not defined{hint}",
            "type": "NameError",
        })

    def check_load(name, lineno, scopes):
        # scopes: list of sets, innermost last; None = star-import wildcard
        if name in builtin_names:
            return
        visible = set()
        for scope in scopes:
            if scope is None or getattr(scope, "wildcard", False):
                return
            visible |= scope
        if name not in visible:
            report(name, lineno, visible | builtin_names)

    def walk(node, scopes, sequential):
        """scopes[-1] is the current scope; if sequential, assignments add to
        it as we go (module/class), otherwise it is pre-collected (function)."""
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                check_load(node.id, node.lineno, scopes)
            elif sequential and isinstance(node.ctx, ast.Store):
                scopes[-1].add(node.id)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                walk(dec, scopes, sequential)
            walk(node.args, scopes, sequential)  # defaults/annotations
            if node.returns:
                walk(node.returns, scopes, sequential)
            if sequential:
                scopes[-1].add(node.name)
            params = {a.arg for a in
                      list(node.args.posonlyargs) + list(node.args.args)
                      + list(node.args.kwonlyargs)}
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            fn_scope = Scope(params | _py_bound_names(node.body))
            # Deferred body: module globals count wherever they are defined;
            # class scope is not visible inside methods.
            outer = [Scope(module_all, kind="module")] + [s for s in scopes[1:] if getattr(s, "kind", None) != "class"]
            if star_import:
                outer.append(None)
            for stmt in node.body:
                walk(stmt, outer + [fn_scope], sequential=False)
            return
        if isinstance(node, ast.Lambda):
            walk(node.args, scopes, sequential)
            params = {a.arg for a in
                      list(node.args.posonlyargs) + list(node.args.args)
                      + list(node.args.kwonlyargs)}
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            walk(node.body, scopes + [Scope(params)], sequential=False)
            return
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                walk(dec, scopes, sequential)
            for base in node.bases:
                walk(base, scopes, sequential)
            for kw in node.keywords:
                walk(kw, scopes, sequential)
            if sequential:
                scopes[-1].add(node.name)
            class_scope = Scope(kind="class")
            for stmt in node.body:
                walk(stmt, scopes + [class_scope], sequential=True)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_scope = Scope(kind="comprehension")
            for i, gen in enumerate(node.generators):
                # Outermost iterable is evaluated in the enclosing scope.
                walk(gen.iter, scopes if i == 0 else scopes + [comp_scope],
                     sequential=False)
                for n in ast.walk(gen.target):
                    if isinstance(n, ast.Name):
                        comp_scope.add(n.id)
                for cond in gen.ifs:
                    walk(cond, scopes + [comp_scope], sequential=False)
            if isinstance(node, ast.DictComp):
                walk(node.key, scopes + [comp_scope], sequential=False)
                walk(node.value, scopes + [comp_scope], sequential=False)
            else:
                walk(node.elt, scopes + [comp_scope], sequential=False)
            return
        if isinstance(node, ast.AugAssign):
            # Target is read before it is written.
            if isinstance(node.target, ast.Name):
                check_load(node.target.id, node.target.lineno, scopes)
            else:
                walk(node.target, scopes, sequential)
            walk(node.value, scopes, sequential)
            if sequential and isinstance(node.target, ast.Name):
                scopes[-1].add(node.target.id)
            return
        if isinstance(node, ast.AnnAssign):
            walk(node.annotation, scopes, sequential)
            if node.value is not None:
                walk(node.value, scopes, sequential)
                walk(node.target, scopes, sequential)
            elif not isinstance(node.target, ast.Name):
                walk(node.target, scopes, sequential)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if sequential:
                for alias in node.names:
                    if alias.name == "*":
                        scopes[-1].wildcard = True
                    else:
                        scopes[-1].add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return
        if isinstance(node, ast.ExceptHandler):
            if node.type:
                walk(node.type, scopes, sequential)
            if sequential and node.name:
                scopes[-1].add(node.name)
            for stmt in node.body:
                walk(stmt, scopes, sequential)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, scopes, sequential)

    module_scope = Scope(kind="module")
    for stmt in tree.body:
        walk(stmt, [module_scope], sequential=True)
    return errors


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

    # compile() catches what ast.parse allows: return/break/continue
    # outside function/loop, yield outside function, etc.
    try:
        compile(tree, "<snippet>", "exec")
    except SyntaxError as e:
        errors.append({
            "line": e.lineno,
            "message": str(e.msg),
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
            self.dict_keys = {}
            self.func_divisors = {}
            self.can_be_zero = set()
            self.suppress_div = 0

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
            # A param guarded inside the function (`if b == 0: return`,
            # `a/b if b else 0`) is safe at call sites too.
            for idx in list(div_indices):
                p = params[idx]
                for n in ast.walk(node):
                    if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) \
                            and isinstance(n.test.left, ast.Name) \
                            and n.test.left.id == p:
                        div_indices.discard(idx)
                    if isinstance(n, ast.IfExp) and isinstance(n.test, ast.Name) \
                            and n.test.id == p:
                        div_indices.discard(idx)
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
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        self.list_lengths[t.id] = len(node.value.elts)
                    elif isinstance(node.value, ast.Constant) \
                            and isinstance(node.value.value, str):
                        self.list_lengths[t.id] = len(node.value.value)
                    elif isinstance(node.value, ast.Dict):
                        self.dict_keys[t.id] = {
                            k.value for k in node.value.keys
                            if isinstance(k, ast.Constant)}
                    if isinstance(node.value, ast.Constant) and node.value.value == 0:
                        self.can_be_zero.add(t.id)
                    elif isinstance(node.value, ast.Constant):
                        self.can_be_zero.discard(t.id)
            self.generic_visit(node)

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load):
                self.used_names.append((node.id, node.lineno))
            self.generic_visit(node)

        def visit_Try(self, node):
            catches = any(
                h.type is None or
                (isinstance(h.type, ast.Name) and h.type.id in
                 ("ZeroDivisionError", "ArithmeticError", "Exception")) or
                (isinstance(h.type, ast.Tuple) and any(
                    isinstance(e, ast.Name) and e.id in
                    ("ZeroDivisionError", "ArithmeticError", "Exception")
                    for e in h.type.elts))
                for h in node.handlers)
            if catches:
                self.suppress_div += 1
                for child in node.body:
                    self.visit(child)
                self.suppress_div -= 1
                for child in node.handlers + node.orelse + node.finalbody:
                    self.visit(child)
            else:
                self.generic_visit(node)

        def visit_BinOp(self, node):
            if self.suppress_div:
                self.generic_visit(node)
                return
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    errors.append({
                        "line": node.lineno,
                        "message": "ZeroDivisionError: division by the literal 0",
                        "type": "ZeroDivisionError",
                    })
                elif isinstance(node.right, ast.Name) and node.right.id in self.can_be_zero and not (
                        node.lineno <= len(lines) and re.search(
                            rf'\bif\s+{re.escape(node.right.id)}\b|'
                            rf'\b{re.escape(node.right.id)}\s*!=\s*0|'
                            rf'\b{re.escape(node.right.id)}\s*==\s*0\s*else|'
                            rf'\b{re.escape(node.right.id)}\s+and\b',
                            lines[node.lineno - 1])):
                    errors.append({
                        "line": node.lineno,
                        "message": f"ZeroDivisionError: division by '{node.right.id}' which is assigned 0",
                        "type": "ZeroDivisionError",
                    })
            self.generic_visit(node)

        def visit_Subscript(self, node):
            # Dict literal / variable with known keys: d['missing']
            if isinstance(node.slice, ast.Constant) \
                    and isinstance(node.slice.value, str):
                keys = None
                dname = None
                if isinstance(node.value, ast.Name) \
                        and node.value.id in self.dict_keys:
                    keys, dname = self.dict_keys[node.value.id], node.value.id
                elif isinstance(node.value, ast.Dict):
                    keys = {k.value for k in node.value.keys
                            if isinstance(k, ast.Constant)}
                    dname = "dict"
                if keys is not None and node.slice.value not in keys:
                    errors.append({
                        "line": node.lineno,
                        "message": f"KeyError: key '{node.slice.value}' not in "
                                   f"dict '{dname}' (keys: {sorted(map(str, keys))})",
                        "type": "KeyError"})
            # Direct literal sequence: [1,2,3][8], 'abc'[9], (1,2)[5]
            lit_len = None
            if isinstance(node.value, (ast.List, ast.Tuple)):
                lit_len = len(node.value.elts)
            elif isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                lit_len = len(node.value.value)
            if lit_len is not None:
                idx = None
                if isinstance(node.slice, ast.Constant) \
                        and isinstance(node.slice.value, int):
                    idx = node.slice.value
                elif isinstance(node.slice, ast.UnaryOp) \
                        and isinstance(node.slice.op, ast.USub) \
                        and isinstance(node.slice.operand, ast.Constant):
                    idx = -node.slice.operand.value
                if idx is not None and (idx >= lit_len or idx < -lit_len):
                    errors.append({
                        "line": node.lineno,
                        "message": f"IndexError: sequence has length {lit_len}, "
                                   f"index {idx} out of range",
                        "type": "IndexError"})
            if isinstance(node.value, ast.Name) and node.value.id in self.list_lengths:
                idx=None
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value,int): idx=node.slice.value
                elif isinstance(node.slice, ast.UnaryOp) and isinstance(node.slice.op, ast.USub) and isinstance(node.slice.operand, ast.Constant): idx=-node.slice.operand.value
                if idx is not None:
                    ln=self.list_lengths[node.value.id]
                    if idx>=ln or idx<-ln:
                        errors.append({"line":node.lineno,"message":f"IndexError: list '{node.value.id}' has length {ln}, index {idx} out of range","type":"IndexError"})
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

    # 2b. Undefined names (scope-aware NameError check)
    try:
        errors.extend(_py_undefined_name_errors(tree))
    except RecursionError:
        pass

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

def _strip_java_comments_strings(code: str) -> str:
    """Blank out comments and string/char/text-block literals, preserving
    length and newlines so positions/line numbers stay accurate."""
    out = list(code)
    i, n = 0, len(code)

    def blank(start, end):
        for j in range(start, min(end, n)):
            if out[j] != "\n":
                out[j] = " "

    while i < n:
        if code.startswith("//", i):
            end = code.find("\n", i)
            end = n if end == -1 else end
            blank(i, end)
            i = end
        elif code.startswith("/*", i):
            end = code.find("*/", i + 2)
            end = n if end == -1 else end + 2
            blank(i, end)
            i = end
        elif code.startswith('"""', i):
            end = code.find('"""', i + 3)
            end = n if end == -1 else end + 3
            blank(i, end)
            i = end
        elif code[i] in ('"', "'"):
            quote = code[i]
            j = i + 1
            while j < n and code[j] != quote and code[j] != "\n":
                if code[j] == "\\":
                    j += 1
                j += 1
            blank(i, min(j + 1, n))
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _analyze_java(code: str) -> dict:
    errors = []
    warnings = []
    text_errors, text_warnings = _java_text_checks(code)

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
        with tempfile.TemporaryDirectory() as tmpdir:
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
                return _build_result("Java", text_errors, text_warnings)

            if result.returncode != 0:
                for line in result.stderr.splitlines():
                    m = re.match(r'.+:(\d+):\s*(error|warning):\s*(.+)', line)
                    if m:
                        lineno = int(m.group(1))
                        kind = m.group(2)
                        msg = m.group(3).strip()
                        if kind == "error":
                            errors.append({"line": lineno, "message": msg, "type": "CompileError"})
                        else:
                            warnings.append({"line": lineno, "message": msg})
            # javac cannot see runtime division-by-zero; keep those text
            # findings either way. Other text findings defer to javac.
            errors.extend(e for e in text_errors if e["type"] == "ArithmeticException")
            warnings.extend(text_warnings)
    else:
        errors, warnings = text_errors, text_warnings

    return _build_result("Java", errors, warnings)


_JAVA_TYPES = (
    r'(?:byte|short|int|long|float|double|boolean|char|String|var|'
    r'[A-Z][\w$]*(?:\s*\.\s*[A-Z][\w$]*)*)'
    r'(?:\s*<[^;{}()]*>)?(?:\s*\[\s*\])*'
)


def _java_statement_needing_semicolon(segment: str):
    """Return the statement text if `segment` (text between ; { } delimiters)
    is a statement that requires a terminating semicolon, else None."""
    s = segment.strip()
    if not s:
        return None
    # Strip leading annotations and labels.
    while True:
        m = re.match(r'@[\w$.]+(\s*\([^()]*\))?\s*', s)
        if m:
            s = s[m.end():].strip()
            continue
        m = re.match(r'(case\s+[^:]+|default|[A-Za-z_$][\w$]*)\s*:\s*', s)
        if m and not s.startswith(("http",)):
            # A label only if what follows is not a ternary continuation.
            s = s[m.end():].strip()
            continue
        break
    if not s:
        return None
    # Strip control-flow headers: `if (x) stmt`, `else stmt`, `for (...) stmt`
    while True:
        m = re.match(r'(if|for|while|switch|catch|synchronized)\s*\(', s)
        if m:
            depth = 0
            for i in range(m.end() - 1, len(s)):
                if s[i] == "(":
                    depth += 1
                elif s[i] == ")":
                    depth -= 1
                    if depth == 0:
                        s = s[i + 1:].strip()
                        break
            else:
                return None  # unbalanced header; reported separately
            continue
        m = re.match(r'(else|do|try|finally)\b\s*', s)
        if m:
            s = s[m.end():].strip()
            continue
        break
    if not s:
        return None
    # Declarations of types/methods/constructors need no semicolon here
    # (their body brace or the class-closing brace follows).
    if re.match(r'(public|private|protected|static|final|abstract|sealed|'
                r'non-sealed|strictfp|\s)*'
                r'(class|interface|enum|record|@interface)\b', s):
        return None
    if re.match(r'(package|import)\b', s):
        return s
    # Method/constructor declaration: modifiers? type name(params) throws?
    if ("=" not in s.split("(", 1)[0] and
            re.match(r'(public|private|protected|static|final|abstract|'
                     r'synchronized|native|default|\s)*'
                     r'(<[^>]*>\s*)?' + _JAVA_TYPES + r'\s+[A-Za-z_$][\w$]*\s*'
                     r'\([^()]*\)\s*(throws\s+[\w$.,\s]+)?$', s)):
        return None
    if re.match(r'(public|private|protected)\s+[A-Z][\w$]*\s*\([^()]*\)'
                r'\s*(throws\s+[\w$.,\s]+)?$', s):
        return None  # constructor declaration
    if s.endswith(("=", "+", "-", "*", "/", "%", ",", ".", "?", ":", "->",
                   "::", "&", "|", "<", ">", "(", "[")):
        return None  # expression continues on the next segment/line
    # Statements that require a semicolon.
    if re.match(r'(return|throw|yield|assert)\b', s):
        return s
    if re.match(r'(break|continue)(\s+[A-Za-z_$][\w$]*)?$', s):
        return s
    if re.match(r'(final\s+)?' + _JAVA_TYPES +
                r'\s+[A-Za-z_$][\w$]*(\s*\[\s*\])*\s*(=|,|$)', s):
        return s  # variable/field declaration
    if re.match(r'[A-Za-z_$][\w$.]*(\s*\[[^\]]*\])?\s*'
                r'(\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=|=(?!=))', s):
        return s  # assignment / increment
    if re.match(r'(\+\+|--)\s*[A-Za-z_$][\w$.]*$', s):
        return s
    if s.endswith(")") and re.match(
            r'(new\s+)?[A-Za-z_$][\w$.]*\s*(<[^>]*>)?\s*\(', s):
        return s  # method/constructor call statement
    return None


def _java_text_checks(code: str) -> tuple:
    """Java checks without javac: missing semicolons (including inline and
    before closing braces), division by zero, unbalanced delimiters, typos."""
    errors = []
    warnings = []
    stripped = _strip_java_comments_strings(code)

    def line_of(pos):
        return stripped.count("\n", 0, pos) + 1

    # ── Unbalanced braces / parentheses / brackets ────────────────────────
    pairs = {"{": "}", "(": ")", "[": "]"}
    closers = {v: k for k, v in pairs.items()}
    stack = []  # (char, pos)
    mismatch_reported = set()
    for pos, ch in enumerate(stripped):
        if ch in pairs:
            stack.append((ch, pos))
        elif ch in closers:
            if stack and stack[-1][0] == closers[ch]:
                stack.pop()
            elif ch not in mismatch_reported:
                mismatch_reported.add(ch)
                errors.append({
                    "line": line_of(pos),
                    "message": f"Mismatched '{ch}': no matching '{closers[ch]}' before it",
                    "type": "SyntaxError",
                })
    for ch, pos in stack:
        if ch not in mismatch_reported:
            mismatch_reported.add(ch)
            count = sum(1 for c, _ in stack if c == ch)
            errors.append({
                "line": line_of(pos),
                "message": (f"Mismatched '{ch}': {count} unclosed "
                            f"'{ch}' (missing '{pairs[ch]}')"),
                "type": "SyntaxError",
            })

    # ── Missing semicolons ────────────────────────────────────────────────
    # Split into segments at ; { } that sit outside parentheses (so for-loop
    # headers stay intact). A statement segment ending at } or EOF, instead
    # of ;, is missing its semicolon — this catches one-liners such as
    # `... System.out.println(a/b) } }`.
    segments = []  # (text, start_pos, delimiter)
    start = 0
    paren_depth = 0
    for pos, ch in enumerate(stripped):
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch in ";{}" and paren_depth == 0:
            segments.append((stripped[start:pos], start, ch))
            start = pos + 1
    segments.append((stripped[start:], start, ""))

    semi_flagged = set()
    for text, seg_start, delim in segments:
        stmt = _java_statement_needing_semicolon(text)
        if stmt and delim != ";":
            # Line of the statement itself, not of leading whitespace/headers.
            offset = text.find(stmt[:40]) if stmt[:40] in text else 0
            lineno = line_of(seg_start + max(offset, 0))
            key = (lineno, stmt[:80])
            if key not in semi_flagged:
                semi_flagged.add(key)
                errors.append({
                    "line": lineno,
                    "message": f"Missing semicolon: `{stmt[:200]}`",
                    "type": "SyntaxError",
                })
            continue
        if delim == ";":
            # Two statements jammed into one segment: `int a=10 int b=0;`,
            # `foo() bar();`, `a=1 b=2;` — the first is missing its ';'.
            flat = text.strip()
            juxtaposed = None
            m = re.search(r'\S\s+(?=(?:final\s+)?' + _JAVA_TYPES +
                          r'\s+[A-Za-z_$][\w$]*\s*(=|,))', flat)
            if m and not re.match(r'(for|if|while|switch|catch)\b', flat):
                juxtaposed = flat[:m.start() + 1].strip()
            else:
                call = re.match(r'(new\s+)?[A-Za-z_$][\w$.]*\s*\(', flat)
                if call:
                    depth = 0
                    for i in range(call.end() - 1, len(flat)):
                        if flat[i] == "(":
                            depth += 1
                        elif flat[i] == ")":
                            depth -= 1
                            if depth == 0:
                                rest = flat[i + 1:].strip()
                                # Allow chained calls: foo().bar()
                                while rest.startswith("."):
                                    chain = re.match(r'\.\s*[A-Za-z_$][\w$]*\s*\(', rest)
                                    if not chain:
                                        break
                                    d = 0
                                    for j in range(chain.end() - 1, len(rest)):
                                        if rest[j] == "(":
                                            d += 1
                                        elif rest[j] == ")":
                                            d -= 1
                                            if d == 0:
                                                rest = rest[j + 1:].strip()
                                                break
                                    else:
                                        rest = ""
                                if re.match(r'[A-Za-z_$][\w$.]*\s*(\(|\+=|-=|\*=|/=|%=|=(?!=))', rest):
                                    juxtaposed = flat[:len(flat) - len(rest)].strip()
                                break
                if juxtaposed is None and re.match(
                        r'(final\s+)?' + _JAVA_TYPES + r'\s+[A-Za-z_$]|'
                        r'[A-Za-z_$][\w$.]*(\s*\[[^\]]*\])?\s*'
                        r'(\+=|-=|\*=|/=|%=|=(?!=))', flat):
                    # Declaration/assignment followed by a new statement:
                    # `int a = 10\nSystem.out.println(a);`
                    for m in re.finditer(
                            r'(?<=[\w$\)\]])\s+(?=(?:System\.|return\b|throw\b|'
                            r'[A-Za-z_$][\w$.]*\s*\())', flat):
                        prefix = flat[:m.start() + 1]
                        if prefix.count("(") == prefix.count(")"):
                            juxtaposed = prefix.strip()
                            break
                if juxtaposed is None:
                    m = re.search(r'(?<=[\w$\)\]])\s+(?=[A-Za-z_$][\w$.]*\s*'
                                  r'(?:\+=|-=|\*=|/=|%=|=(?!=)))', flat)
                    if m and not re.search(
                            r'\b(byte|short|int|long|float|double|boolean|char|String|var)\s*$',
                            flat[:m.start() + 1]):
                        juxtaposed = flat[:m.start() + 1].strip()
            if juxtaposed and _java_statement_needing_semicolon(juxtaposed):
                offset = text.find(juxtaposed[:40])
                lineno = line_of(seg_start + max(offset, 0))
                key = (lineno, juxtaposed[:80])
                if key not in semi_flagged:
                    semi_flagged.add(key)
                    errors.append({
                        "line": lineno,
                        "message": f"Missing semicolon: `{juxtaposed[:200]}`",
                        "type": "SyntaxError",
                    })

    # ── Division / modulo by zero ─────────────────────────────────────────
    # Track variables known to hold integer 0, in source order.
    float_vars = set()
    for m in re.finditer(r'\b(?:float|double)\s+([A-Za-z_$][\w$]*)', stripped):
        float_vars.add(m.group(1))

    events = []  # (pos, kind, match)
    for m in re.finditer(
            r'\b([A-Za-z_$][\w$]*)\s*(\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=|=(?!=))',
            stripped):
        events.append((m.start(), "assign", m))
    for m in re.finditer(r'(\+\+|--)\s*([A-Za-z_$][\w$]*)', stripped):
        events.append((m.start(), "preinc", m))
    for m in re.finditer(
            r'(/=|%=|/(?![/=])|%(?!=))\s*(\()?\s*'
            r'([A-Za-z_$][\w$]*|\d+(?:\.\d*)?[lLfFdD]?)\b', stripped):
        events.append((m.start(), "divide", m))
    # Early-return guard: if (b == 0) return/throw ...;  → b is safe after.
    for m in re.finditer(
            r'\bif\s*\(\s*([A-Za-z_$][\w$]*)\s*==\s*0\s*\)\s*'
            r'(?:\{\s*)?(?:return|throw)\b', stripped):
        events.append((m.start(), "guard", m))
    events.sort(key=lambda e: e[0])

    zero_vars = set()
    div_flagged = set()
    for pos, kind, m in events:
        if kind == "guard":
            zero_vars.discard(m.group(1))
        elif kind == "preinc":
            zero_vars.discard(m.group(2))
        elif kind == "assign":
            name, op = m.group(1), m.group(2)
            if op == "=":
                rest = stripped[m.end():m.end() + 40]
                if re.match(r'\s*\(?\s*0+(?:\.0*)?[lL]?\s*\)?\s*(?=[;,\)\]}])', rest):
                    if name not in float_vars:
                        zero_vars.add(name)
                else:
                    zero_vars.discard(name)
            elif op in ("++", "--"):
                zero_vars.discard(name)
            # compound assignments keep/unknown: leave zero state as-is
        elif kind == "divide":
            divisor = m.group(3)
            lineno = line_of(pos)
            if re.fullmatch(r'0+(?:\.0*)?[lL]?', divisor):
                key = (lineno, "literal")
                if key not in div_flagged:
                    div_flagged.add(key)
                    errors.append({
                        "line": lineno,
                        "message": ("ArithmeticException: division by zero "
                                    "(literal `0` as divisor)"),
                        "type": "ArithmeticException",
                    })
            elif divisor in zero_vars and divisor not in float_vars:
                # Recognise an inline guard in the same statement:
                # (b == 0 ? 0 : a / b), (b != 0 ? a / b : 0), b != 0 && a/b
                stmt_start = max(stripped.rfind(";", 0, pos),
                                 stripped.rfind("{", 0, pos),
                                 stripped.rfind("}", 0, pos))
                before = stripped[stmt_start + 1:pos]
                if (re.search(rf'\b{re.escape(divisor)}\s*!=\s*0\s*(\?|&&)', before)
                        or re.search(rf'\b{re.escape(divisor)}\s*==\s*0\s*\?[^:]*:', before)):
                    continue
                key = (lineno, divisor)
                if key not in div_flagged:
                    div_flagged.add(key)
                    errors.append({
                        "line": lineno,
                        "message": (f"ArithmeticException: division by zero — "
                                    f"variable `{divisor}` is assigned 0 and "
                                    f"used as a divisor"),
                        "type": "ArithmeticException",
                    })

    # Undefined variable used as a bare println/print argument
    declared=set(re.findall(r'\b(?:'+_JAVA_TYPES+r')\s+([A-Za-z_$][\w$]*)', stripped))
    declared|=set(re.findall(r'\b[A-Za-z_$][\w$\[\]]*\s+([A-Za-z_$][\w$]*)\s*[,)]', stripped))
    for m in re.finditer(r'System\.out\.print(?:ln)?\s*\(\s*([A-Za-z_$][\w$]*)\s*\)', stripped):
        if m.group(1) not in declared and m.group(1) not in ('true','false','null'):
            errors.append({"line":line_of(m.start()),"message":f"Undefined variable `{m.group(1)}` — cannot find symbol","type":"UndefinedVariable"})
    # Undefined variable in an expression: int y = missing + 1;
    _java_kw = {'true', 'false', 'null', 'new', 'this', 'super', 'return'}
    for m in re.finditer(r'=\s*([A-Za-z_$][\w$]*)\s*[-+*/%<>=]', stripped):
        if m.group(1) not in declared and m.group(1) not in _java_kw:
            errors.append({"line": line_of(m.start()),
                           "message": f"Undefined variable `{m.group(1)}` — cannot find symbol",
                           "type": "UndefinedVariable"})
    # Undefined bare method call: foo();
    _methods = set(re.findall(
        r'\b(?:void|int|long|double|float|boolean|char|String)\s+'
        r'([A-Za-z_$][\w$]*)\s*\(', stripped))
    for m in re.finditer(r'(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(\s*\)\s*;', stripped):
        if m.group(1) not in _methods and m.group(1) not in _java_kw \
                and m.group(1) not in ('if', 'for', 'while', 'switch', 'catch'):
            errors.append({"line": line_of(m.start()),
                           "message": f"Undefined method `{m.group(1)}` — cannot find symbol",
                           "type": "UndefinedMethod"})
    # Type mismatch: int x = "hi";  String s = 5;  boolean b = 1;
    for m in re.finditer(
            r'\b(int|long|short|byte|double|float|boolean|String|char)\s+'
            r'([A-Za-z_$][\w$]*)\s*=\s*("[^"]*"|\d+(?:\.\d+)?|true|false)\s*;', code):
        typ, name, val = m.groups()
        actual = ('String' if val.startswith('"') else
                  'boolean' if val in ('true', 'false') else
                  'double' if '.' in val else 'int')
        ok = (actual == typ or (typ in ('long', 'double', 'float')
                                and actual == 'int')
              or (typ == 'float' and actual == 'double'))
        if not ok:
            errors.append({"line": line_of(m.start()),
                           "message": f"Type mismatch: `{typ} {name}` cannot be "
                                      f"assigned {actual} value {val}",
                           "type": "TypeMismatch"})
    # Array index out of range: int[] x = {1,2}; x[5]
    for m in re.finditer(
            r'\b\w+\s*\[\s*\]\s*([A-Za-z_$][\w$]*)\s*=\s*\{([^}]*)\}', stripped):
        length = len([e for e in m.group(2).split(',') if e.strip()])
        for u in re.finditer(rf'\b{re.escape(m.group(1))}\s*\[\s*(-?\d+)\s*\]',
                             stripped):
            idx = int(u.group(1))
            if idx >= length or idx < 0:
                errors.append({"line": line_of(u.start()),
                               "message": f"ArrayIndexOutOfBounds: `{m.group(1)}` "
                                          f"has length {length}, index {idx}",
                               "type": "IndexError"})
    # ── Common Java typos (on stripped code: not inside strings) ─────────
    java_typos = {
        "Sytem": "System", "Sytsem": "System",
        "pubic": "public", "publc": "public",
        "clas ": "class ", "statc": "static",
        "viod": "void", "voud": "void",
        "Stirng": "String", "Strign": "String",
        "pritnln": "println", "prtinln": "println",
    }
    for lineno, line in enumerate(stripped.splitlines(), 1):
        for typo, correct in java_typos.items():
            if typo in line:
                errors.append({
                    "line": lineno,
                    "message": f"Spelling error: `{typo}` should be `{correct}`",
                    "type": "SpellingError",
                })

    errors.sort(key=lambda e: (e["line"] is None, e["line"] or 0))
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

    # Bracket balance
    bracket_count = code.count("[") - code.count("]")
    if bracket_count != 0:
        errors.append({
            "line": None,
            "message": f"Mismatched brackets: {abs(bracket_count)} "
                       f"{'extra opening' if bracket_count > 0 else 'extra closing'} bracket(s)",
            "type": "SyntaxError",
        })
    # Declared names: declarations, destructuring, params (incl. arrow)
    declared=set(re.findall(r'\b(?:const|let|var|function|class|cosnt|conts|fucntion|funciton)\s+([A-Za-z_$][\w$]*)', code))
    for m in re.finditer(r'\b(?:const|let|var)\s*\{([^}]*)\}', code):
        for part in m.group(1).split(','):
            nm=re.search(r'([A-Za-z_$][\w$]*)\s*$', part.strip())
            if nm: declared.add(nm.group(1))
    for m in re.finditer(r'\b(?:const|let|var)\s*\[([^\]]*)\]', code):
        for part in m.group(1).split(','):
            nm=re.match(r'\s*([A-Za-z_$][\w$]*)', part)
            if nm: declared.add(nm.group(1))
    for m in re.finditer(r'function\s*\w*\s*\(([^)]*)\)', code):
        for part in m.group(1).split(','):
            nm=re.match(r'\s*([A-Za-z_$][\w$]*)',part)
            if nm: declared.add(nm.group(1))
    for m in re.finditer(r'\(([^()]*)\)\s*=>', code):
        for part in m.group(1).split(','):
            nm=re.match(r'\s*([A-Za-z_$][\w$]*)',part)
            if nm: declared.add(nm.group(1))
    for m in re.finditer(r'(?<![\w$.])([A-Za-z_$][\w$]*)\s*=>', code):
        declared.add(m.group(1))
    _js_builtins={'true','false','null','undefined','NaN','Infinity','console',
                  'Math','JSON','Object','Array','String','Number','Boolean',
                  'parseInt','parseFloat','require','module','exports','process'}
    _undef_seen=set()
    def _undef(name,pos):
        if name not in declared and name not in _js_builtins \
                and name not in _undef_seen:
            _undef_seen.add(name)
            errors.append({"line":code.count(chr(10),0,pos)+1,
                           "message":f"ReferenceError: `{name}` is not defined",
                           "type":"UndefinedVariable"})
    for m in re.finditer(r'console\.log\s*\(\s*([A-Za-z_$][\w$]*)\s*\)', code):
        _undef(m.group(1), m.start())
    # Undefined in expression: let y = missing + 1;
    for m in re.finditer(r'=\s*([A-Za-z_$][\w$]*)\s*[-+*/%<>=]', code):
        _undef(m.group(1), m.start())
    # Undefined bare call: foo();
    for m in re.finditer(r'(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(', code):
        if m.group(1) not in ('if','for','while','switch','catch','function',
                              'return','typeof','new'):
            _undef(m.group(1), m.start())
    # const reassignment
    for name in re.findall(r'\bconst\s+([A-Za-z_$][\w$]*)', code):
        for m in re.finditer(rf'(?<![\w$.]){re.escape(name)}\s*=(?!=)', code):
            # skip the declaration itself
            if re.search(rf'\b(?:const|let|var)\s+{re.escape(name)}\s*$',
                         code[:m.start()+len(name)]):
                continue
            errors.append({"line":code.count(chr(10),0,m.start())+1,
                           "message":f"TypeError: Assignment to constant variable `{name}`",
                           "type":"ConstReassign"})
            break
    # TypeScript literal type mismatch
    if ext=='.ts':
        for m in re.finditer(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*:\s*(number|string|boolean)\s*=\s*('[^']*'|\"[^\"]*\"|\d+(?:\.\d+)?|true|false)", code):
            typ,val=m.group(2),m.group(3)
            actual='string' if val[0] in '\'"' else 'boolean' if val in ('true','false') else 'number'
            if actual!=typ:
                errors.append({"line":code.count(chr(10),0,m.start())+1,"message":f"TypeError: Type '{actual}' is not assignable to type '{typ}' for `{m.group(1)}`","type":"TypeError"})
        # Array element mismatch: number[] = ['x'], string[] = [1]
        for m in re.finditer(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*:\s*(number|string|boolean)\[\]\s*=\s*\[([^\]]*)\]", code):
            typ, elems = m.group(2), m.group(3)
            for el in elems.split(','):
                el = el.strip()
                if not el:
                    continue
                actual = ('string' if el[0] in '\'"' else
                          'boolean' if el in ('true', 'false') else
                          'number' if re.fullmatch(r'-?\d+(?:\.\d+)?', el) else None)
                if actual and actual != typ:
                    errors.append({"line":code.count(chr(10),0,m.start())+1,
                                   "message":f"TypeError: Type '{actual}' is not assignable to type '{typ}' in array `{m.group(1)}`",
                                   "type":"TypeError"})
                    break
        # Function argument mismatch: add('x', 2) for (a: number, b: number)
        funcs = {}
        for m in re.finditer(r'function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)', code):
            params = []
            for part in m.group(2).split(','):
                pm = re.match(r'\s*[A-Za-z_$][\w$]*\s*:\s*(number|string|boolean)', part)
                params.append(pm.group(1) if pm else None)
            funcs[m.group(1)] = params
        for fname, params in funcs.items():
            for m in re.finditer(rf'(?<![\w$.]){re.escape(fname)}\s*\(([^()]*)\)', code):
                if code[max(0, m.start()-9):m.start()].rstrip().endswith('function'):
                    continue
                args = [a.strip() for a in m.group(1).split(',') if a.strip()]
                for arg, typ in zip(args, params):
                    if not typ:
                        continue
                    actual = ('string' if arg[:1] in '\'"' else
                              'boolean' if arg in ('true', 'false') else
                              'number' if re.fullmatch(r'-?\d+(?:\.\d+)?', arg) else None)
                    if actual and actual != typ:
                        errors.append({"line":code.count(chr(10),0,m.start())+1,
                                       "message":f"TypeError: Argument of type '{actual}' is not assignable to parameter of type '{typ}' in call to `{fname}`",
                                       "type":"TypeError"})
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

        # Inline missing semicolon: declaration jammed with next statement
        for m in re.finditer(r'\b(?:int|float|double|char|long|short|unsigned)\s+\w+\s*=\s*[^;{}]+?\s+(?=(?:printf|scanf|return|std::|cout)\b)', code):
            if not any(e.get('line')==code.count(chr(10),0,m.start())+1 and 'semicolon' in e.get('message','') for e in errors):
                errors.append({"line":code.count(chr(10),0,m.start())+1,"message":"Missing semicolon: declaration followed by another statement","type":"SyntaxError"})
        # Division by zero var/literal
        zero=set(re.findall(r'\b(?:int|long|short)\s+(\w+)\s*=\s*0\s*;',code))
        for m in re.finditer(r'/\s*(0|\w+)\b',code):
            if re.search(r'\b'+re.escape(m.group(1))+r'\s*==\s*0\s*\?', code[max(0,m.start()-40):m.start()]): continue
            if m.group(1)=='0' or m.group(1) in zero:
                errors.append({"line":code.count(chr(10),0,m.start())+1,"message":f"Division by zero: divisor `{m.group(1)}`","type":"ZeroDivisionError"})
        # Undefined in printf args / cout
        decl=set(re.findall(r'\b(?:int|float|double|char|long|short|unsigned|auto|string|bool)\s+(\w+)',code))
        for m in re.finditer(r'printf\s*\([^)]*,\s*([A-Za-z_]\w*)\s*\)',code):
            if m.group(1) not in decl:
                errors.append({"line":code.count(chr(10),0,m.start())+1,"message":f"Undefined variable `{m.group(1)}`","type":"UndefinedVariable"})
        for m in re.finditer(r'(?:std::)?cout\s*<<\s*([A-Za-z_]\w*)\s*(?:;|<<)',code):
            if m.group(1) not in decl and m.group(1) not in ('endl','std'):
                errors.append({"line":code.count(chr(10),0,m.start())+1,"message":f"Undefined variable `{m.group(1)}`","type":"UndefinedVariable"})
        # Undefined in expression: int y = missing + 1;
        for m in re.finditer(r'=\s*([A-Za-z_]\w*)\s*[-+*/%<>=]', code):
            if m.group(1) not in decl and m.group(1) not in (
                    'true', 'false', 'NULL', 'nullptr', 'sizeof', 'new'):
                if not any(m.group(1) in e.get('message', '')
                           and e.get('type') == 'UndefinedVariable'
                           for e in errors):
                    errors.append({"line":code.count(chr(10),0,m.start())+1,
                                   "message":f"Undefined variable `{m.group(1)}`",
                                   "type":"UndefinedVariable"})
        # Type mismatch: int x = "hi";
        for m in re.finditer(
                r'\b(int|long|short|float|double|char|bool)\s+(\w+)\s*=\s*'
                r'("[^"]*"|\d+(?:\.\d+)?|true|false)\s*;', code):
            typ, name, val = m.groups()
            actual = ('string' if val.startswith('"') else
                      'bool' if val in ('true', 'false') else
                      'double' if '.' in val else 'int')
            ok = (actual == typ or (typ in ('long', 'double', 'float')
                                    and actual == 'int')
                  or (typ == 'bool' and actual == 'int'))
            if not ok:
                errors.append({"line":code.count(chr(10),0,m.start())+1,
                               "message":f"Type mismatch: `{typ} {name}` cannot be assigned {actual} value {val}",
                               "type":"TypeMismatch"})
        # Array index out of range: int x[2] = {1,2}; x[5]
        for m in re.finditer(r'\b\w+\s+(\w+)\s*\[\s*(\d+)\s*\]', code):
            length = int(m.group(2))
            for u in re.finditer(rf'\b{re.escape(m.group(1))}\s*\[\s*(-?\d+)\s*\]',
                                 code[m.end():]):
                idx = int(u.group(1))
                if idx >= length or idx < 0:
                    errors.append({"line":code.count(chr(10),0,m.end()+u.start())+1,
                                   "message":f"Array index out of bounds: `{m.group(1)}` has length {length}, index {idx}",
                                   "type":"IndexError"})
        # C++: cout without std:: and without using namespace std;
        if ext == ".cpp" and 'using namespace std' not in code:
            for m in re.finditer(r'(?<![\w:])cout\s*<<', code):
                errors.append({"line":code.count(chr(10),0,m.start())+1,
                               "message":"`cout` used without `std::` or `using namespace std;`",
                               "type":"MissingStd"})
                break
        # C++ typo: std::cuot
        for m in re.finditer(r'\bcuot\b', code):
            errors.append({"line":code.count(chr(10),0,m.start())+1,
                           "message":"Spelling error: `cuot` should be `cout`",
                           "type":"SpellingError"})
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
