"""Exercise CI change detection with real Git revisions."""

from pathlib import Path, PurePosixPath
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/classify-change.py"


class CiScope(unittest.TestCase):
    def test_path_policy(self):
        allowed = runpy.run_path(str(SCRIPT))["documentation_path"]
        for path in ("AGENTS.md", "notes.tex", "docs/getting_started.md", "docs/latex/paper.pdf", "docs/branding/logo.png",
                     ".github/guide.md", "src/README.md", "src/uni20/symmetry/README.md", "examples/models/README.md",
                     "tests/README.md", "scripts/guide.md", "cmake/README.md"):
            with self.subTest(path=path):
                self.assertTrue(allowed(PurePosixPath(path)))
        for path in ("examples/demo.tex", "src/figure.pdf", "examples/plot.png", "docs/CMakeLists.txt", "docs/tool.py",
                     "unknown/data"):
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

    def classify(self, base, head="HEAD", *options, repo=None, script=SCRIPT):
        return subprocess.run(
            [sys.executable, script, "--repo", repo or self.root, *options, base, head],
            text=True, capture_output=True,
        )

    def check_scope(self, base, expected):
        result = self.classify(base)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, expected + "\n")

    def test_entire_pr_diff_and_both_sides_of_a_rename(self):
        (self.root / "code.cpp").write_text("int i;\n")
        self.commit()
        self.git("branch", "pr")
        (self.root / "base-only.cpp").write_text("int j;\n")
        base = self.commit()
        self.git("switch", "-q", "pr")
        base = self.git("merge-base", base, "HEAD")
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

    def test_deleted_code_and_explanation(self):
        (self.root / "code.cpp").write_text("int i;")
        base = self.commit()
        (self.root / "code.cpp").unlink()
        self.commit()
        result = self.classify(base, "HEAD", "--explain")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "full\n", "code.cpp\n"))

    def test_gitlink_with_a_documentation_name(self):
        (self.root / "notes.md").write_text("guide")
        original = self.commit()
        self.git("update-index", "--add", "--cacheinfo", f"160000,{original},library.md")
        self.git("commit", "-qm", "add gitlink")
        link = self.git("rev-parse", "HEAD")
        self.git("update-index", "--cacheinfo", f"160000,{link},library.md")
        self.git("commit", "-qm", "update gitlink")
        for base, head in ((original, link), (link, "HEAD"), ("HEAD", original)):
            with self.subTest(base=base, head=head):
                result = self.classify(base, head, "--explain")
                self.assertEqual((result.returncode, result.stdout, result.stderr),
                                 (0, "full\n", "library.md\n"))

    def test_standalone_script_against_a_bare_repository(self):
        (self.root / "notes.md").write_text("before")
        base = self.commit()
        (self.root / "notes.md").write_text("after")
        head = self.commit()
        with tempfile.TemporaryDirectory() as directory:
            extracted = Path(directory) / "classifier.py"
            shutil.copyfile(SCRIPT, extracted)
            bare = Path(directory) / "bare.git"
            self.git("clone", "-q", "--bare", ".", str(bare))
            result = self.classify(base, head, repo=bare, script=extracted)
            self.assertEqual((result.returncode, result.stdout), (0, "docs-only\n"), result.stderr)

    def test_missing_revision_is_an_error(self):
        (self.root / "notes.md").write_text("guide")
        self.commit()
        result = self.classify("missing-revision")
        self.assertEqual(result.returncode, 2)
        self.assertNotEqual(result.stdout, "docs-only\n")
