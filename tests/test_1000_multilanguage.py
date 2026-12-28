"""1000 systematic analyzer+fixer cases (6 languages) + 60 tab cases.

Run as tests:  pytest tests/test_1000_multilanguage.py
Run as runner: python tests/test_1000_multilanguage.py [out_dir]
  writes test_results_1000.csv / .jsonl with every case's input, expected,
  actual errors, fixed code, pass/fail and failure reason.

Languages: Python 200, Java 200, JavaScript 150, TypeScript 150, C 150, C++ 150.
Tabs (extra): Review 20, Fixer 20, Ask 20.
"""
import csv
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modules.static_analyzer import analyze
from modules.code_fixer import fix_code


def build_cases():
    cases = []

    def add(lang, cat, fn, code, expect):
        cases.append({
            "id": f"{lang}-{len([c for c in cases if c['language'] == lang]) + 1:03d}",
            "language": lang, "tab": "analyzer+fixer", "category": cat,
            "filename": fn, "code": code, "expected": expect,
        })

    # ── Python: 20 categories x 10 ──────────────────────────────────────
    for i in range(10):
        v = f"v{i}"
        add('Python', 'clean-arith', 'a.py', f"{v}={i + 1}\nprint({v}*{i + 2})", 'clean')
        add('Python', 'clean-function', 'a.py',
            f"def f{i}(x):\n    return x+{i}\nprint(f{i}({i}))", 'clean')
        add('Python', 'clean-comprehension-lambda', 'a.py',
            f"print([x+{i} for x in range(3)])\ng=lambda x: x*{i + 1}\nprint(g(2))", 'clean')
        add('Python', 'clean-guarded-division', 'a.py',
            f"b{i}=0\nprint({i + 10}/b{i} if b{i} else 0)", 'clean')
        add('Python', 'clean-try-except-division', 'a.py',
            f"try:\n    print({i + 10}/0)\nexcept ZeroDivisionError:\n    print('caught')", 'clean')
        add('Python', 'clean-reassigned-nonzero', 'a.py',
            f"b{i}=0\nb{i}={i + 2}\nprint({i + 10}/b{i})", 'clean')
        add('Python', 'clean-index-and-slice', 'a.py',
            f"items{i}=[1,2,3]\nprint(items{i}[-1], items{i}[5:9], 'abc'[1])", 'clean')
        kw = [f"def f{i}(x)", f"if {i}>=0", f"for x in range({i + 1})",
              f"while {i}<0", f"class C{i}"][i % 5]
        body = "    return x" if kw.startswith('def') else "    print(1)"
        add('Python', 'missing-colon', 'a.py', f"{kw}\n{body}", 'error')
        add('Python', 'undefined-name', 'a.py', f"print(undefined_{i})", 'error')
        add('Python', 'use-before-assign', 'a.py', f"print(x{i})\nx{i}={i}", 'error')
        op = ['/', '//', '%'][i % 3]
        add('Python', 'division-literal-zero', 'a.py', f"print({i + 10}{op}0)", 'error')
        add('Python', 'division-zero-variable', 'a.py',
            f"b{i}=0\nprint({i + 10}{op}b{i})", 'error')
        add('Python', 'division-call-site-zero', 'a.py',
            f"def div{i}(a,b):\n    return a/b\nprint(div{i}({i + 10},0))", 'error')
        idx_code = [f"items{i}=[1,2,3]\nprint(items{i}[{i + 5}])",
                    f"s{i}='abc'\nprint(s{i}[{i + 5}])",
                    f"t{i}=(1,2)\nprint(t{i}[{i + 5}])",
                    f"print([1,2,3][{i + 5}])"][i % 4]
        add('Python', 'index-out-of-range', 'a.py', idx_code, 'error')
        add('Python', 'unclosed-paren', 'a.py', f"print(({i}+2)", 'error')
        add('Python', 'builtin-typo', 'a.py', f"pritn({i})", 'error')
        add('Python', 'indent-error', 'a.py', f"def f{i}():\nreturn {i}", 'error')
        loop = (f"while True:\n    print({i})" if i % 2 == 0
                else f"x{i}=0\nwhile x{i}<3:\n    print(x{i})")
        add('Python', 'infinite-loop', 'a.py', loop, 'error')
        add('Python', 'return-break-outside', 'a.py',
            f"return {i}" if i % 2 == 0 else "break", 'error')
        add('Python', 'dict-missing-key', 'a.py',
            f"d{i}={{'a':{i}}}\nprint(d{i}['missing{i}'])", 'error')

    # ── Java: 20 x 10 ───────────────────────────────────────────────────
    J = "public class Main { public static void main(String[] args) { %s } }"
    for i in range(10):
        add('Java', 'clean-basic', 'Main.java',
            J % f"int a{i}={i}; System.out.println(a{i});", 'clean')
        add('Java', 'clean-for-loop', 'Main.java',
            J % f"for(int i=0;i<{i + 1};i++){{ System.out.println(i); }}", 'clean')
        add('Java', 'clean-string-semicolon-comment', 'Main.java',
            J % f'String s{i}="x;y"; // int b=0; x/b\nSystem.out.println(s{i});', 'clean')
        add('Java', 'clean-guarded-ternary', 'Main.java',
            J % f"int b{i}=0; System.out.println(b{i}==0?0:{i + 10}/b{i});", 'clean')
        add('Java', 'clean-reassigned-nonzero', 'Main.java',
            J % f"int b{i}=0; b{i}={i + 2}; System.out.println({i + 10}/b{i});", 'clean')
        add('Java', 'clean-array-index', 'Main.java',
            J % f"int[] x{i}={{1,2,3}}; System.out.println(x{i}[1]);", 'clean')
        add('Java', 'missing-semicolon-println', 'Main.java',
            J % f"int a{i}={i}; System.out.println(a{i})", 'error')
        add('Java', 'missing-semicolon-declaration', 'Main.java',
            J % f"int a{i}={i} System.out.println(a{i});", 'error')
        add('Java', 'missing-semicolon-return', 'Main.java',
            f"public class Main {{ static int f{i}(){{ return {i} }} "
            f"public static void main(String[] args){{ System.out.println(f{i}()); }} }}", 'error')
        add('Java', 'division-literal-zero', 'Main.java',
            J % f"System.out.println({i + 10}/0);", 'error')
        add('Java', 'division-zero-variable', 'Main.java',
            J % f"int b{i}=0; System.out.println({i + 10}/b{i});", 'error')
        add('Java', 'modulo-zero-variable', 'Main.java',
            J % f"int b{i}=0; System.out.println({i + 10}%b{i});", 'error')
        add('Java', 'undefined-println', 'Main.java',
            J % f"System.out.println(missing{i});", 'error')
        add('Java', 'undefined-expression', 'Main.java',
            J % f"int y{i}=missing{i}+1; System.out.println(y{i});", 'error')
        add('Java', 'undefined-method', 'Main.java',
            J % f"foo{i}();", 'error')
        typo = [f"Sytem.out.println({i});",
                f"Stirng s{i}=\"x\"; System.out.println(s{i});"][i % 2]
        add('Java', 'typo', 'Main.java', J % typo, 'error')
        add('Java', 'missing-brace', 'Main.java',
            f"public class Main {{ public static void main(String[] args) "
            f"{{ System.out.println({i}); }}", 'error')
        add('Java', 'extra-brace', 'Main.java',
            J % f"System.out.println({i});" + "}", 'error')
        add('Java', 'type-mismatch', 'Main.java',
            J % f'int x{i}="hi{i}"; System.out.println(x{i});', 'error')
        add('Java', 'array-index-out-of-range', 'Main.java',
            J % f"int[] x{i}={{1,2}}; System.out.println(x{i}[{i + 5}]);", 'error')

    # ── JavaScript: 15 x 10 ─────────────────────────────────────────────
    for i in range(10):
        add('JavaScript', 'clean-basic', 'a.js',
            f"const x{i}={i}; console.log(x{i});", 'clean')
        add('JavaScript', 'clean-arrow-template', 'a.js',
            f"const f{i}=x=>x+{i}; console.log(`v=${{f{i}(1)}}`);", 'clean')
        add('JavaScript', 'clean-destructure-optional', 'a.js',
            f"const {{a{i}}}= {{a{i}:{i}}}; const o{i}={{}}; "
            f"console.log(a{i}, o{i}?.x);", 'clean')
        add('JavaScript', 'clean-division-by-zero-infinity', 'a.js',
            f"console.log({i + 10}/0);", 'clean')  # JS: Infinity, not an error
        add('JavaScript', 'undefined-console', 'a.js',
            f"console.log(missing{i});", 'error')
        add('JavaScript', 'undefined-expression', 'a.js',
            f"let y{i}=missing{i}+1; console.log(y{i});", 'error')
        add('JavaScript', 'undefined-call', 'a.js', f"foo{i}();", 'error')
        typo = [f"consol.log({i});", f"cosnt x{i}={i}; console.log(x{i});",
                f"fucntion f{i}(){{ return {i}; }} console.log(f{i}());"][i % 3]
        add('JavaScript', 'typo', 'a.js', typo, 'error')
        add('JavaScript', 'missing-brace', 'a.js',
            f"function f{i}(){{ return {i};", 'error')
        add('JavaScript', 'extra-brace', 'a.js', f"const x{i}={i};}}", 'error')
        add('JavaScript', 'missing-paren', 'a.js', f"console.log({i};", 'error')
        add('JavaScript', 'extra-paren', 'a.js', f"console.log({i}));", 'error')
        add('JavaScript', 'const-reassign', 'a.js',
            f"const x{i}={i}; x{i}={i + 1}; console.log(x{i});", 'error')
        add('JavaScript', 'bracket-mismatch', 'a.js',
            f"const a{i}=[1,2,3; console.log(a{i});", 'error')
        add('JavaScript', 'clean-array-object', 'a.js',
            f"const a{i}=[1,2]; const o{i}={{n:{i}}}; "
            f"console.log(a{i}.length, o{i}.n);", 'clean')

    # ── TypeScript: 15 x 10 ─────────────────────────────────────────────
    for i in range(10):
        add('TypeScript', 'clean-typed', 'a.ts',
            f"const x{i}: number = {i}; console.log(x{i});", 'clean')
        add('TypeScript', 'clean-interface', 'a.ts',
            f"interface U{i}{{name:string}} const u{i}:U{i}={{name:'x{i}'}}; "
            f"console.log(u{i}.name);", 'clean')
        add('TypeScript', 'clean-union-any', 'a.ts',
            f"let x{i}: number|string = 'hi{i}'; let y{i}: any = {i}; "
            f"console.log(x{i}, y{i});", 'clean')
        add('TypeScript', 'clean-typed-function', 'a.ts',
            f"function add{i}(a:number,b:number):number{{return a+b;}} "
            f"console.log(add{i}({i},2));", 'clean')
        add('TypeScript', 'mismatch-number-string', 'a.ts',
            f"const x{i}: number = 'hi{i}'; console.log(x{i});", 'error')
        add('TypeScript', 'mismatch-string-number', 'a.ts',
            f"let s{i}: string = {i}; console.log(s{i});", 'error')
        add('TypeScript', 'mismatch-boolean', 'a.ts',
            f"let b{i}: boolean = {'1' if i % 2 else repr('yes')}; console.log(b{i});",
            'error')
        arr = (f"let a{i}: number[] = ['x{i}']; console.log(a{i});" if i % 2 == 0
               else f"let a{i}: string[] = [{i}]; console.log(a{i});")
        add('TypeScript', 'mismatch-array-element', 'a.ts', arr, 'error')
        add('TypeScript', 'undefined-console', 'a.ts',
            f"console.log(missing{i});", 'error')
        add('TypeScript', 'typo', 'a.ts', f"consol.log({i});", 'error')
        add('TypeScript', 'missing-brace', 'a.ts',
            f"function f{i}():number{{ return {i};", 'error')
        add('TypeScript', 'extra-brace', 'a.ts',
            f"const x{i}: number = {i};}}", 'error')
        add('TypeScript', 'function-arg-mismatch', 'a.ts',
            f"function add{i}(a:number,b:number){{return a+b;}} "
            f"console.log(add{i}('x{i}',2));", 'error')
        add('TypeScript', 'const-reassign', 'a.ts',
            f"const x{i}: number = {i}; x{i} = {i + 1}; console.log(x{i});", 'error')
        add('TypeScript', 'clean-array-typed', 'a.ts',
            f"let a{i}: number[] = [1,{i}]; console.log(a{i}[0]);", 'clean')

    # ── C: 15 x 10 ──────────────────────────────────────────────────────
    for i in range(10):
        add('C', 'clean-basic', 'a.c',
            f'#include <stdio.h>\nint main(){{int a{i}={i}; printf("%d",a{i}); return 0;}}',
            'clean')
        add('C', 'clean-for-loop', 'a.c',
            f'#include <stdio.h>\nint main(){{for(int i=0;i<{i + 1};i++)'
            f'{{printf("%d",i);}} return 0;}}', 'clean')
        add('C', 'missing-semicolon-inline', 'a.c',
            f'#include <stdio.h>\nint main(){{int a{i}={i} printf("%d",a{i}); return 0;}}',
            'error')
        add('C', 'missing-semicolon-line-end', 'a.c',
            f'#include <stdio.h>\nint main(){{\nint a{i}={i}\nprintf("%d",a{i});\nreturn 0;\n}}',
            'error')
        add('C', 'division-literal-zero', 'a.c',
            f'#include <stdio.h>\nint main(){{printf("%d",{i + 10}/0); return 0;}}', 'error')
        add('C', 'division-zero-variable', 'a.c',
            f'#include <stdio.h>\nint main(){{int b{i}=0; printf("%d",{i + 10}/b{i}); return 0;}}',
            'error')
        add('C', 'undefined-printf-arg', 'a.c',
            f'#include <stdio.h>\nint main(){{printf("%d",missing{i}); return 0;}}', 'error')
        add('C', 'undefined-expression', 'a.c',
            f'#include <stdio.h>\nint main(){{int y{i}=missing{i}+1; printf("%d",y{i}); return 0;}}',
            'error')
        add('C', 'header-typo', 'a.c',
            f'#include <studio.h>\nint main(){{return {i};}}', 'error')
        add('C', 'scanf-missing-ampersand', 'a.c',
            f'#include <stdio.h>\nint main(){{int a{i}; scanf("%d",a{i}); return 0;}}',
            'error')
        add('C', 'missing-brace', 'a.c',
            f'#include <stdio.h>\nint main(){{printf("{i}"); return 0;', 'error')
        add('C', 'extra-brace', 'a.c',
            f'#include <stdio.h>\nint main(){{return {i};}}}}', 'error')
        add('C', 'array-index-out-of-range', 'a.c',
            f'#include <stdio.h>\nint main(){{int x{i}[2]={{1,2}}; '
            f'printf("%d",x{i}[{i + 5}]); return 0;}}', 'error')
        add('C', 'type-mismatch', 'a.c',
            f'#include <stdio.h>\nint main(){{int x{i}="hi{i}"; printf("%d",x{i}); return 0;}}',
            'error')
        add('C', 'printf-no-format', 'a.c',
            f'#include <stdio.h>\nint main(){{int a{i}={i}; printf(a{i}); return 0;}}',
            'error')

    # ── C++: 15 x 10 ────────────────────────────────────────────────────
    for i in range(10):
        add('C++', 'clean-basic', 'a.cpp',
            f'#include <iostream>\nint main(){{int a{i}={i}; std::cout<<a{i}; return 0;}}',
            'clean')
        add('C++', 'clean-vector', 'a.cpp',
            f'#include <vector>\n#include <iostream>\nint main()'
            f'{{std::vector<int> v{i}={{1,{i}}}; std::cout<<v{i}[0]; return 0;}}', 'clean')
        add('C++', 'clean-using-namespace', 'a.cpp',
            f'#include <iostream>\nusing namespace std;\nint main()'
            f'{{cout<<{i}; return 0;}}', 'clean')
        add('C++', 'missing-semicolon-inline', 'a.cpp',
            f'#include <iostream>\nint main(){{int a{i}={i} std::cout<<a{i}; return 0;}}',
            'error')
        add('C++', 'division-literal-zero', 'a.cpp',
            f'#include <iostream>\nint main(){{std::cout<<{i + 10}/0; return 0;}}', 'error')
        add('C++', 'division-zero-variable', 'a.cpp',
            f'#include <iostream>\nint main(){{int b{i}=0; std::cout<<{i + 10}/b{i}; return 0;}}',
            'error')
        add('C++', 'undefined-cout', 'a.cpp',
            f'#include <iostream>\nint main(){{std::cout<<missing{i}; return 0;}}', 'error')
        add('C++', 'undefined-expression', 'a.cpp',
            f'#include <iostream>\nint main(){{int y{i}=missing{i}+1; std::cout<<y{i}; return 0;}}',
            'error')
        add('C++', 'typo-cout', 'a.cpp',
            f'#include <iostream>\nint main(){{std::cuot<<{i}; return 0;}}', 'error')
        add('C++', 'missing-brace', 'a.cpp',
            f'#include <iostream>\nint main(){{std::cout<<{i}; return 0;', 'error')
        add('C++', 'extra-brace', 'a.cpp',
            f'#include <iostream>\nint main(){{return {i};}}}}', 'error')
        add('C++', 'array-index-out-of-range', 'a.cpp',
            f'#include <iostream>\nint main(){{int x{i}[2]={{1,2}}; '
            f'std::cout<<x{i}[{i + 5}]; return 0;}}', 'error')
        add('C++', 'type-mismatch', 'a.cpp',
            f'#include <iostream>\nint main(){{int x{i}="hi{i}"; std::cout<<x{i}; return 0;}}',
            'error')
        add('C++', 'cout-missing-std', 'a.cpp',
            f'#include <iostream>\nint main(){{cout<<{i}; return 0;}}', 'error')
        add('C++', 'clean-for-loop', 'a.cpp',
            f'#include <iostream>\nint main(){{for(int i=0;i<{i + 1};i++)'
            f'{{std::cout<<i;}} return 0;}}', 'clean')
    return cases


def run_language_cases(cases=None):
    rows = []
    for c in (cases if cases is not None else build_cases()):
        st = analyze(c['code'], c['filename'])
        errors = st.get('errors', [])
        has = bool(errors)
        fixed, changes = ('', [])
        recheck = []
        if has:
            fixed, changes = fix_code(c['code'], c['filename'], st)
            recheck = analyze(fixed, c['filename']).get('errors', [])
        reasons = []
        if has != (c['expected'] == 'error'):
            reasons.append(
                f"expected {c['expected']}, analyzer "
                f"{'found errors' if has else 'found none'}")
        if has and recheck:
            reasons.append("fixed code still has errors on re-analysis")
        rows.append({**c,
                     'input_code': c['code'],
                     'actual_errors': errors,
                     'fixed_code': fixed,
                     'changes': changes,
                     'fixer_recheck_errors': recheck,
                     'pass_fail': 'FAIL' if reasons else 'PASS',
                     'failure_reason': '; '.join(reasons)})
    return rows


def run_tab_cases():
    """60 tab cases: Review 20, Fixer 20, Ask 20. Needs langchain-core."""
    os.environ.pop('GEMINI_API_KEY', None)
    os.environ.pop('GOOGLE_API_KEY', None)
    from modules import reviewer, rag
    from langchain_core.documents import Document
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    rows = []

    def add(tab, cat, code, expected, fn, check):
        row = {'id': f"{tab}-{len([r for r in rows if r['tab'] == tab]) + 1:02d}",
               'language': fn, 'tab': tab, 'category': cat, 'filename': fn,
               'code': code, 'input_code': code, 'expected': expected,
               'actual_errors': [], 'fixed_code': '', 'changes': [],
               'fixer_recheck_errors': []}
        try:
            ok, detail = check()
            row['fixed_code'] = detail
            row['pass_fail'] = 'PASS' if ok else 'FAIL'
            row['failure_reason'] = '' if ok else f"check failed: {expected}"
        except Exception as e:  # noqa: BLE001 - recorded per case
            row['pass_fail'] = 'FAIL'
            row['failure_reason'] = f"{type(e).__name__}: {e}"
        rows.append(row)

    samples = [
        ('a.py', "def add(a,b):\n    return a/b\nprint(add(1,0))", 'ZeroDivisionError'),
        ('a.py', "x=1\nprint(x)", 'No errors found'),
        ('Main.java', "public class Main{public static void main(String[] a)"
                      "{System.out.println(1)}}", 'Missing semicolon'),
        ('a.js', "console.log(missing);", 'not defined'),
        ('a.ts', "const x: number = 'hi';", 'not assignable'),
        ('a.c', '#include <stdio.h>\nint main(){int a=1 printf("%d",a);return 0;}',
         'Missing semicolon'),
        ('a.cpp', '#include <iostream>\nint main(){std::cout<<missing;return 0;}',
         'Undefined'),
        ('a.py', "pritn(1)", 'Spelling'),
        ('Main.java', "public class Main{public static void main(String[] a)"
                      "{int b=0;System.out.println(10/b);}}", 'division by zero'),
        ('a.js', "const x=1;console.log(x);", 'No errors found'),
    ]
    # Review tab: 10 no-key + 5 mocked-lying-LLM + 5 limits/clean
    for fn, code, needle in samples:
        add('Review', 'no-key-static', code, f'result contains {needle!r}', fn,
            lambda fn=fn, code=code, needle=needle: (
                needle in reviewer.review_code(None, code, fn)['result'],
                reviewer.review_code(None, code, fn)['result']))
    orig = rag.get_llm
    for fn, code, needle in samples[:5]:
        def lying(fn=fn, code=code, needle=needle):
            rag.get_llm = lambda max_output_tokens=512: FakeListChatModel(
                responses=["## Language & Purpose\nFine.\n\n## Errors Found\n"
                           "No errors found.\n\n## Rating\nGreat."])
            # reviewer imported get_llm by name; patch there too
            reviewer.get_llm = rag.get_llm
            try:
                r = reviewer.review_code(None, code, fn)['result']
                return (needle in r, r)
            finally:
                rag.get_llm = orig
                reviewer.get_llm = orig
        add('Review', 'mocked-llm-static-wins', code,
            f'static {needle!r} overrides LLM', fn, lying)
    for i in range(5):
        add('Review', 'oversize-rejected', 'x' * 70000, 'ValueError raised', 'a.py',
            lambda: _raises(lambda: reviewer.review_code(None, 'x' * 70000, 'a.py')))
    # Fixer tab: 10 samples + 5 clean-no-fix + 5 issue-too-long
    for fn, code, needle in samples:
        def fixcheck(fn=fn, code=code):
            r = reviewer.fix_code(None, code, 'fix it', fn)['result']
            return ('Fixed Code' in r, r)
        add('Fixer', 'generate-fix', code, 'result has Fixed Code section', fn, fixcheck)
    for i in range(5):
        add('Fixer', 'clean-python-no-fix', f"x={i}\nprint(x)",
            'No fix needed', 'a.py',
            lambda i=i: ('No fix needed' in
                         reviewer.fix_code(None, f"x={i}\nprint(x)", '', 'a.py')['result'],
                         reviewer.fix_code(None, f"x={i}\nprint(x)", '', 'a.py')['result']))
    for i in range(5):
        add('Fixer', 'issue-too-long', 'x=1', 'ValueError raised', 'a.py',
            lambda: _raises(lambda: reviewer.fix_code(None, 'x=1', 'y' * 5000, 'a.py')))
    # Ask tab: 5 no-retriever + 5 sources-fallback + 5 mocked + 5 oversize
    class Ret:
        def invoke(self, q):
            return [Document(page_content="def add(a,b): return a/b")]
    for i in range(5):
        add('Ask', 'no-retriever-no-llm', f'what does add do {i}?',
            'No LLM message', 'question',
            lambda i=i: ('No LLM' in reviewer.ask_about_code(
                None, f'what does add do {i}?')['result'],
                reviewer.ask_about_code(None, f'what does add do {i}?')['result']))
    for i in range(5):
        def src(i=i):
            r = reviewer.ask_about_code(Ret(), f'what does add do {i}?')
            return (len(r['source_documents']) == 1, r['result'])
        add('Ask', 'fallback-with-sources', f'what does add do {i}?',
            '1 source returned', 'question', src)
    for i in range(5):
        def mocked(i=i):
            rag.get_llm = lambda max_output_tokens=512: FakeListChatModel(
                responses=["add divides a by b."])
            try:
                r = reviewer.ask_about_code(Ret(), f'what does add do {i}?')
                return ('divides' in r['result'] and len(r['source_documents']) == 1,
                        r['result'])
            finally:
                rag.get_llm = orig
        add('Ask', 'mocked-llm-with-sources', f'what does add do {i}?',
            'answer + 1 source', 'question', mocked)
    for i in range(5):
        add('Ask', 'question-too-long', 'q' * 3000, 'ValueError raised', 'question',
            lambda: _raises(lambda: reviewer.ask_about_code(None, 'q' * 3000)))
    return rows


def _raises(fn):
    try:
        fn()
        return (False, 'no exception raised')
    except ValueError as e:
        return (True, f'ValueError: {e}')


def write_outputs(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'test_results_1000.csv')
    jsonl_path = os.path.join(out_dir, 'test_results_1000.jsonl')
    fields = ['id', 'language', 'tab', 'category', 'filename', 'input_code',
              'expected', 'actual_errors', 'fixed_code', 'changes',
              'fixer_recheck_errors', 'pass_fail', 'failure_reason']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(r[k], ensure_ascii=False)
                            if isinstance(r[k], (list, dict)) else r[k])
                        for k in fields})
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + '\n')
    return csv_path, jsonl_path


class Test1000(unittest.TestCase):
    def test_1000_language_cases(self):
        cases = build_cases()
        self.assertEqual(len(cases), 1000)
        rows = run_language_cases(cases)
        failures = [r for r in rows if r['pass_fail'] == 'FAIL']
        self.assertEqual(
            [(r['id'], r['category'], r['failure_reason']) for r in failures], [])

    def test_tab_cases(self):
        try:
            rows = run_tab_cases()
        except ImportError as e:
            self.skipTest(f'langchain unavailable: {e}')
        self.assertEqual(len(rows), 60)
        failures = [r for r in rows if r['pass_fail'] == 'FAIL']
        self.assertEqual(
            [(r['id'], r['category'], r['failure_reason']) for r in failures], [])


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    all_rows = run_language_cases()
    try:
        all_rows += run_tab_cases()
    except ImportError as e:
        print(f'tab cases skipped: {e}')
    csv_p, jsonl_p = write_outputs(all_rows, out)
    from collections import Counter
    print(f"total={len(all_rows)} "
          f"pass={sum(r['pass_fail'] == 'PASS' for r in all_rows)} "
          f"fail={sum(r['pass_fail'] == 'FAIL' for r in all_rows)}")
    for key in sorted({(r['language'], r['tab']) for r in all_rows}):
        sub = [r for r in all_rows if (r['language'], r['tab']) == key]
        print(key, len(sub), Counter(r['pass_fail'] for r in sub))
    for r in all_rows:
        if r['pass_fail'] == 'FAIL':
            print('FAIL', r['id'], r['category'], r['failure_reason'],
                  '| input:', r['input_code'][:100].replace('\n', '\\n'))
    print(csv_p, jsonl_p)
