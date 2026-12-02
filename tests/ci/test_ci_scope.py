"""Exercise CI change detection with real Git revisions."""

from pathlib import Path, PurePosixPath
import runpy
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/classify-change.py"


class CiScope(unittest.TestCase):
    def test_path_policy(self):
        allowed = runpy.run_path(str(SCRIPT))["documentation_path"]
        for path in ("AGENTS.md", "notes.tex", "docs/getting_started.md", "docs/latex/paper.pdf", "docs/branding/logo.png"):
            with self.subTest(path=path):
                self.assertTrue(allowed(PurePosixPath(path)))
        for path in (".github/guide.md", "src/README.md", "examples/demo.tex", "tests/README.md",
                     "scripts/guide.md", "cmake/README.md", "docs/CMakeLists.txt", "docs/tool.py", "unknown/data"):
            with self.subTest(path=path):
                self.assertFalse(allowed(PurePosixPath(path)))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI test", "-c", "user.email=ci@example.invalid",
             "-c", "commit.gpgSign=false", *args], cwd=self.root, text=True,
        ).strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def check_scope(self, base, expected):
        result = subprocess.run(
            [sys.executable, SCRIPT, base, "HEAD"], cwd=self.root, text=True, capture_output=True, check=True,
        )
        self.assertEqual(result.stdout.strip(), expected, result.stderr)

    def test_entire_pr_diff_and_both_sides_of_a_rename(self):
        (self.root / "code.cpp").write_text("int i;\n")
        self.commit()
        self.git("branch", "pr")
        (self.root / "base-only.cpp").write_text("int j;\n")
        base = self.commit()
        self.git("switch", "-q", "pr")
        self.check_scope(base, "full")  # Empty PR.
        (self.root / "guide\nwith spaces.md").write_text("guide")
        self.commit()
        self.check_scope(base, "docs-only")  # Base-only changes are outside the PR.
        self.git("mv", "code.cpp", "moved.md")
        self.commit()
        self.check_scope(base, "full")  # A removed code path still counts.
        (self.root / "another.md").write_text("docs-only follow-up")
        self.commit()
        self.check_scope(base, "full")  # The earlier code change still counts.

    def test_readme_prose_and_compiled_examples(self):
        readme = self.root / "README.md"
        original = "".join(
            f"<!-- tested-snippet: {name} -->\n```cpp\nint i;\n```\n"
            for name in ("product-step", "product-step-calls")
        )
        readme.write_text(original)
        base = self.commit()
        readme.write_text("New introduction.\n" + original)
        self.commit()
        self.check_scope(base, "docs-only")
        readme.write_text(original.replace("```cpp", "```cpp\n// new code"))
        self.commit()
        self.check_scope(base, "full")
        readme.write_text("Missing the marked examples.\n")
        self.commit()
        self.check_scope(base, "full")

    def test_missing_revision_uses_full_ci(self):
        (self.root / "notes.md").write_text("guide")
        self.commit()
        self.check_scope("missing-revision", "full")
