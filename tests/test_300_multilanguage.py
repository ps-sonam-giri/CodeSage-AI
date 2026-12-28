"""300 systematic analyzer+fixer cases across supported languages + tab tests.
Supported: Python, Java, JavaScript, TypeScript, C, C++ (no Go/Rust analyzer).
"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modules.static_analyzer import analyze
from modules.code_fixer import fix_code

def build_cases():
    cases=[]
    def add(lang,fn,code,expect): cases.append((lang,fn,code,expect))
    for i in range(10):
        add('Python','a.py',f"x={i}\nprint(x+{i})",'clean')
        add('Python','a.py',f"def f{i}(x)\n    return x+{i}",'error')
        add('Python','a.py',f"print(undefined_{i})",'error')
        add('Python','a.py',f"a={i+1}\nb=0\nprint(a/b)",'error')
        add('Python','a.py',f"items=[1,2,3]\nprint(items[{i+5}])",'error')
        add('Python','a.py',f"if {i}>0:\nprint('hi')",'error')
    for i in range(10):
        add('Java','Main.java',f"public class Main {{ public static void main(String[] args) {{ int a={i}; System.out.println(a); }} }}",'clean')
        add('Java','Main.java',f"public class Main {{ public static void main(String[] args) {{ int a={i}; System.out.println(a) }} }}",'error')
        add('Java','Main.java',f"public class Main {{ public static void main(String[] args) {{ int b=0; System.out.println({i+1}/b); }} }}",'error')
        add('Java','Main.java',f"public class Main {{ public static void main(String[] args) {{ System.out.println(missing{i}); }} }}",'error')
        add('Java','Main.java',f"public class Main {{ public static void main(String[] args) {{ int a={i}; System.out.println(a); }}",'error')
        add('Java','Main.java',f"pubic class Main {{ public static void main(String[] args) {{ System.out.println({i}); }} }}",'error')
    for i in range(10):
        add('JavaScript','a.js',f"const x={i}; console.log(x);",'clean')
        add('JavaScript','a.js',f"const x={i}; console.log(y{i});",'error')
        add('JavaScript','a.js',f"function f{i}( {{ return {i}; }}",'error')
        add('JavaScript','a.js',f"const x={i}; if (x>0) {{ console.log(x);",'error')
        add('JavaScript','a.js',f"consol.log({i});",'error')
    for i in range(10):
        add('TypeScript','a.ts',f"const x: number = {i}; console.log(x);",'clean')
        add('TypeScript','a.ts',f"const x: number = 'hi{i}'; console.log(x);",'error')
        add('TypeScript','a.ts',f"let name: string = {i};",'error')
        add('TypeScript','a.ts',f"function add(a: number, b: number): number {{ return a+b; }} console.log(add({i},2));",'clean')
    for i in range(9):
        add('C','a.c',f'#include <stdio.h>\nint main(){{int a={i}; printf("%d",a); return 0;}}','clean')
        add('C','a.c',f'#include <stdio.h>\nint main(){{int a={i} printf("%d",a); return 0;}}','error')
        add('C','a.c',f'#include <stdio.h>\nint main(){{printf("%d",missing{i}); return 0;}}','error')
        add('C','a.c',f"#include <studio.h>\nint main(){{return {i};}}",'error')
        add('C','a.c',f'#include <stdio.h>\nint main(){{int b=0; printf("%d",{i+1}/b); return 0;}}','error')
    for i in range(9):
        add('C++','a.cpp',f"#include <iostream>\nint main(){{int a={i}; std::cout<<a; return 0;}}",'clean')
        add('C++','a.cpp',f"#include <iostream>\nint main(){{int a={i} std::cout<<a; return 0;}}",'error')
        add('C++','a.cpp',f"#include <iostream>\nint main(){{std::cout<<missing{i}; return 0;}}",'error')
        add('C++','a.cpp',f"#include <iostream>\nint main(){{int b=0; std::cout<<{i+1}/b; return 0;}}",'error')
        add('C++','a.cpp',f"#include <iostream>\nint main(){{int a={i}; std::cout<<a; return 0;",'error')
    return cases

class Test300(unittest.TestCase):
    def test_300_cases_and_fixer_recheck(self):
        cases=build_cases(); self.assertEqual(len(cases),300)
        failures=[]
        for lang,fn,code,expect in cases:
            st=analyze(code,fn); has=bool(st.get('errors'))
            if has!=(expect=='error'): failures.append((lang,expect,code,st.get('errors'))); continue
            if has:
                fixed,_=fix_code(code,fn,st)
                if analyze(fixed,fn).get('errors'): failures.append((lang,'fixer-recheck',code,fixed))
        self.assertEqual(failures,[])

class TestTabs(unittest.TestCase):
    def setUp(self):
        os.environ.pop('GEMINI_API_KEY',None); os.environ.pop('GOOGLE_API_KEY',None)
        try:
            from modules import reviewer, rag
        except Exception as e:
            self.skipTest(f"langchain unavailable: {e}")
        self.reviewer, self.rag = reviewer, rag
    def test_review_and_fix_tabs_no_key(self):
        r=self.reviewer.review_code(None,"def add(a,b):\n return a/b\nprint(add(1,0))","snippet.py")
        self.assertIn('ZeroDivisionError',r['result'])
        r=self.reviewer.fix_code(None,"x=1\nprint(x)","","snippet.py")
        self.assertIn('No fix needed',r['result'])
        r=self.reviewer.fix_code(None,"const x: number = 'hi';","type","a.ts")
        self.assertIn('number = 0',r['result'])
    def test_ask_tab_fallback_and_mocked(self):
        from langchain_core.documents import Document
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        class Ret:
            def invoke(self,q): return [Document(page_content="def add(a,b): return a/b")]
        r=self.reviewer.ask_about_code(Ret(),"what does add do?")
        self.assertIn('No LLM',r['result']); self.assertEqual(len(r['source_documents']),1)
        orig=self.rag.get_llm
        self.rag.get_llm=lambda max_output_tokens=512: FakeListChatModel(responses=["add divides a by b."])
        try:
            r=self.reviewer.ask_about_code(Ret(),"what does add do?")
            self.assertIn('divides',r['result'])
        finally:
            self.rag.get_llm=orig

if __name__=='__main__': unittest.main()
