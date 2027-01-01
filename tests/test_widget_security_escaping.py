"""Exercise the real enterprise widget HTML builder with an isolated key validator."""
import ast
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Response:
    def __init__(self, content, status_code=200):
        self.content = content
        self.status_code = status_code


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


def render_widget(record, key="synthetic-test-key", backend_url="https://api.example.invalid"):
    tree = ast.parse((ROOT / "main.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "widget_embed")
    fn.decorator_list = []
    scope = {"_validate_api_key": lambda key: record, "HTMLResponse": Response, "BASE_URL": backend_url}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "main.py", "exec"), scope)
    return scope["widget_embed"](key)


class WidgetEscapingTest(unittest.TestCase):
    def test_normal_brand_and_script_configuration(self):
        response = render_widget({"company_name": "A & B School", "brand_color": "#1A2B3C"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("A &amp; B School — Video Verification", response.content)
        self.assertIn("background: #1A2B3C", response.content)
        self.assertIn('var API_KEY      = "synthetic-test-key";', response.content)
        self.assertIn('var BACKEND      = "https://api.example.invalid";', response.content)
        self.assertIn('id="fileInput"', response.content)
        self.assertIn('id="tabUrl"', response.content)

    def test_unsafe_branding_remains_text_and_invalid_color_falls_back(self):
        response = render_widget({"company_name": '<synthetic-test-tag>School</synthetic-test-tag>',
                                  "brand_color": "#123; invalid"})
        parser = PageParser()
        parser.feed(response.content)
        self.assertNotIn("synthetic-test-tag", parser.tags)
        self.assertIn("&lt;synthetic-test-tag&gt;School", response.content)
        self.assertIn("background: #f59e0b", response.content)
        self.assertNotIn("#123; invalid", response.content)

    def test_script_values_round_trip_without_new_script_elements(self):
        key = "test'</script><synthetic-test-tag>&\""
        backend = "https://api.example.invalid/&</script>"
        response = render_widget({"company_name": "Test"}, key, backend)
        parser = PageParser()
        parser.feed(response.content)
        self.assertEqual(parser.tags.count("script"), 1)
        self.assertNotIn("synthetic-test-tag", parser.tags)
        for name, expected in [("API_KEY", key), ("BACKEND", backend)]:
            value = re.search(r"var " + name + r"\s*=\s*(.*?);\n", response.content).group(1)
            self.assertEqual(json.loads(value), expected)
            self.assertNotIn("<", value)

    def test_invalid_key_stays_unauthorized(self):
        self.assertEqual(render_widget(None).status_code, 401)


if __name__ == "__main__":
    unittest.main()
