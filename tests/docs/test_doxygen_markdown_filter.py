"""Run the Markdown input filter against a small source tree."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


FILTER = Path(__file__).resolve().parents[2] / "scripts" / "doxygen-markdown-filter.py"


class DoxygenMarkdownFilter(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "scripts" / FILTER.name
        self.script.parent.mkdir()
        shutil.copyfile(FILTER, self.script)

    def render(self, name, text):
        page = self.root / name
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text)
        return subprocess.check_output([sys.executable, self.script, page], text=True)

    def test_section_names_are_local_to_the_target_page(self):
        other = self.render("a/topic.md", "# Topic\n\n## Open Questions\n")
        page = self.render(
            "b/topic.md",
            "# Topic\n\n## Open Questions\n\n## Open Questions\n\n"
            "[first](#open-questions) [second](#open-questions-1)\n"
            "[another\n  page](../a/topic.md#open-questions)\n"
            "[whole page](../a/topic.md) [title](#topic)\n",
        )
        headings = re.compile(r"## Open Questions \{#([^}]+)\}")
        self.assertEqual(len(headings.findall(page)), 2)
        first, second = headings.findall(page)
        target, = headings.findall(other)
        self.assertEqual(len({first, second, target}), 3)
        self.assertIn(f"[first](#{first}) [second](#{second})", page)
        self.assertIn(f"[another page](#{target})", page)
        self.assertIn("[whole page](../a/topic.md)", page)
        self.assertTrue(page.startswith("# Topic\n"))
        title, = re.findall(r'<a id="([^"]+)"></a>', page)
        self.assertIn(f"[title](#{title})", page)

    def test_directory_index_and_heading_punctuation(self):
        index = self.render("guide/README.md", "# Guide\n\n## 2. Using `reshape_view`!\n")
        labels = re.findall(r"\{#([^}]+)\}", index)
        self.assertEqual(len(labels), 1)
        label = labels[0]
        links = self.render(
            "home.md",
            "[guide](guide/) [section](guide/#2-using-reshape_view) "
            "[same](guide/README.md#2-using-reshape_view)\n",
        )
        self.assertEqual(links, f"[guide](guide/README.md) [section](#{label}) [same](#{label})\n")

    def test_examples_and_external_links_are_unchanged(self):
        text = (
            "````md\n```\n## Sample\n[example](#sample)\n````\n"
            "~~~\n## Sample\n[example](#sample)\n~~~\n"
            "[external](https://example.org/guide.md#sample)\n"
            "[source](code.cpp#L2) [empty]()\n"
        )
        self.assertEqual(self.render("example.md", text), text)
