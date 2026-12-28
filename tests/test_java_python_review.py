"""Java/Python static review quality tests. No network, no API key.

Run: python -m unittest tests.test_java_python_review -v
"""

import os
import unittest

os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("GOOGLE_API_KEY", None)
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:9"  # unreachable

import config  # noqa: E402

config._provider_cache = "none"

from modules.code_fixer import fix_code  # noqa: E402
from modules.static_analyzer import analyze  # noqa: E402

JAVA_ONELINER = (
    "public class Main { public static void main(String[] args) "
    "{ int a=10; int b=0; System.out.println(a/b) } }"
)


def types(result):
    return [e["type"] for e in result["errors"]]


class JavaReviewTests(unittest.TestCase):
    def test_oneliner_missing_semicolon_and_division_by_zero(self):
        result = analyze(JAVA_ONELINER, "Main.java")
        self.assertIn("SyntaxError", types(result))
        self.assertIn("ArithmeticException", types(result))
        messages = " ".join(e["message"] for e in result["errors"])
        self.assertIn("Missing semicolon", messages)
        self.assertIn("`b`", messages)

    def test_oneliner_detected_even_with_python_filename(self):
        result = analyze(JAVA_ONELINER, "snippet.py")
        self.assertEqual(result["language"], "Java")
        self.assertIn("ArithmeticException", types(result))

    def test_fix_oneliner_rechecks_clean(self):
        static = analyze(JAVA_ONELINER, "Main.java")
        fixed, changes = fix_code(JAVA_ONELINER, "Main.java", static)
        self.assertIn("System.out.println((b == 0 ? 0 : a / b));", fixed)
        self.assertTrue(changes)
        self.assertEqual(analyze(fixed, "Main.java")["errors"], [])

    def test_fix_java_despite_python_filename(self):
        static = analyze(JAVA_ONELINER, "snippet.py")
        fixed, _ = fix_code(JAVA_ONELINER, "snippet.py", static)
        self.assertIn("b == 0 ? 0 : a / b", fixed)

    def test_missing_semicolon_multiline_and_literal_div_zero(self):
        code = (
            "public class Main {\n"
            " public static void main(String[] args) {\n"
            "  int a = 10\n"
            "  System.out.println(a / 0);\n"
            " }\n}"
        )
        result = analyze(code, "Main.java")
        self.assertIn("SyntaxError", types(result))
        self.assertIn("ArithmeticException", types(result))
        fixed, _ = fix_code(code, "Main.java", result)
        self.assertIn("int a = 10;", fixed)
        self.assertEqual(analyze(fixed, "Main.java")["errors"], [])

    def test_juxtaposed_declarations_and_compound_division(self):
        code = ("public class Main { public static void main(String[] args) "
                "{ int a=10 int b=0; a /= b; } }")
        result = analyze(code, "Main.java")
        self.assertIn("SyntaxError", types(result))
        self.assertIn("ArithmeticException", types(result))
        fixed, _ = fix_code(code, "Main.java", result)
        self.assertIn("int a=10;", fixed)
        self.assertIn("a = (b == 0 ? a : a / b);", fixed)
        self.assertEqual(analyze(fixed, "Main.java")["errors"], [])

    def test_unbalanced_braces_detected_and_fixed(self):
        code = ("public class Main { public static void main(String[] args) "
                "{ System.out.println(1); }")
        result = analyze(code, "Main.java")
        self.assertTrue(any("Mismatched" in e["message"]
                            for e in result["errors"]))
        fixed, _ = fix_code(code, "Main.java", result)
        self.assertEqual(analyze(fixed, "Main.java")["errors"], [])

    def test_clean_java_has_no_errors(self):
        for code in [
            "public class M { public static void main(String[] a) "
            "{ int x = 10; int y = 2; System.out.println(x / y); } }",
            "public class M { public static void main(String[] a) "
            "{ for (int i = 0; i < 3; i++) { System.out.println(i); } } }",
            "public class M { static int add(int a, int b) { return a + b; } "
            "public static void main(String[] a) "
            "{ System.out.println(add(1, 2)); } }",
            # Floating-point division by zero is Infinity, not an exception.
            "public class M { public static void main(String[] a) "
            "{ double b = 0.0; System.out.println(10 / b); } }",
            # Already-guarded division.
            "public class M { public static void main(String[] a) "
            "{ int b = 0; System.out.println(b == 0 ? 0 : 10 / b); } }",
            # Reassigned away from zero before use.
            "public class M { public static void main(String[] a) "
            "{ int b = 0; b = 5; System.out.println(10 / b); } }",
        ]:
            self.assertEqual(analyze(code, "M.java")["errors"], [], code)


class PythonReviewTests(unittest.TestCase):
    def test_undefined_variable(self):
        result = analyze("x = 1\nprint(y)", "snippet.py")
        self.assertIn("NameError", types(result))
        err = [e for e in result["errors"] if e["type"] == "NameError"][0]
        self.assertEqual(err["line"], 2)
        self.assertIn("'y'", err["message"])

    def test_use_before_assignment_at_module_level(self):
        result = analyze("print(x)\nx = 1", "snippet.py")
        self.assertIn("NameError", types(result))

    def test_undefined_inside_function(self):
        result = analyze("def f(a):\n    return a + missing\n", "snippet.py")
        self.assertIn("NameError", types(result))

    def test_no_false_positives(self):
        for code in [
            "x = 1\nprint(x)",
            "import os\nprint(os.getcwd())",
            "from os import getcwd\nprint(getcwd())",
            "from os import *\nprint(getcwd())",
            "def f(a):\n    return a + z\nz = 3\nprint(f(1))",
            "def outer():\n    v = 1\n    def inner():\n        return v\n"
            "    return inner()\nprint(outer())",
            "print([i * i for i in range(3)])",
            "class A:\n    x = 1\n    y = x + 1\nprint(A.y)",
            "for i in range(3):\n    print(i)",
            "try:\n    x = int('1')\nexcept ValueError as e:\n    print(e)",
        ]:
            result = analyze(code, "snippet.py")
            self.assertNotIn("NameError", types(result), code)


if __name__ == "__main__":
    unittest.main()
