"""Dispatch eligibility belongs on the type probe."""

from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check-kernel-constraints.py"
checker = runpy.run_path(str(SCRIPT))


def findings(source):
    return list(checker["violations"](source, checker["BUILTINS"] | {"Mode"}))


class KernelConstraints(unittest.TestCase):
    def test_type_parameters_and_requires_clauses(self):
        for head in ("template <Scalar S>", "template <uni20::RankedMdspecLike<2>... M>",
                     "template <class T> requires Readable<T>",
                     "template <class T> requires requires(T t) { { t.data() }; }"):
            with self.subTest(head=head):
                self.assertEqual(findings(head + "\nKernelAttempt try_kernel(Backend, Op, T&);"), [2])
        self.assertEqual(findings("template<class T>\nauto try_kernel(B, T) -> KernelAttempt\n  requires Good<T>;"), [2])
        self.assertEqual(findings("KernelAttempt try_kernel(B, std::integral auto x);"), [1])

    def test_prepared_execution_preserves_the_type_gate(self):
        for declaration in ("typename A::result_type prepare_kernel(A, B, Op, T&);",
                            "auto prepare_kernel(A, B, Op, T&) -> typename A::result_type;"):
            with self.subTest(declaration=declaration):
                self.assertEqual(findings("template <class A, Scalar T>\n" + declaration), [2])
                self.assertFalse(findings("template <class A, class T>\n" + declaration))

    def test_ordinary_parameters_and_value_dependent_body(self):
        self.assertFalse(findings("""
template <std::size_t N, Mode mode, class T, T value, class... Args>
KernelAttempt try_kernel(B, Op<N, mode>, T, Args...) {
    if constexpr (requires { value.size(); }) return decline();
}
"""))

    def test_annotation_requires_a_reason_and_applies_to_one_declaration(self):
        decl = "template <Scalar T>\nKernelAttempt try_kernel(B, Op, T);\n"
        reason = "// Overload resolution: selects the packed provider\n/// \\brief Apply.\n"
        self.assertEqual(findings(reason + decl + decl), [6])
        self.assertEqual(findings("// Overload resolution:   \n" + decl), [3])
        self.assertEqual(findings("// Overload resolution: selects a different helper\nvoid helper();\n" + decl), [4])

    def test_cli_checks_all_tracked_sources_from_any_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            outside = Path(directory)
            root = outside / "repo"
            scripts = root / "scripts"
            scripts.mkdir(parents=True)
            checker_path = scripts / SCRIPT.name
            shutil.copyfile(SCRIPT, checker_path)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / "types.hpp").write_text("enum class Mode { packed };\n")
            header = root / "kernel.cuh"
            header.write_text("template <Mode M> KernelAttempt try_kernel(B, Op<M>);\n")
            (root / "scratch.hpp").write_text("template <Scalar T> KernelAttempt try_kernel(B, T);")
            subprocess.run(["git", "add", "types.hpp", header.name], cwd=root, check=True)
            subprocess.run([sys.executable, checker_path], cwd=root, check=True)
            header.write_text("template <Mode M, std::integral T>\nKernelAttempt try_kernel(B, Op<M>, T);")
            for cwd in (root, scripts, outside):
                with self.subTest(cwd=cwd):
                    result = subprocess.run([sys.executable, checker_path], cwd=cwd, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("kernel.cuh:2:", result.stdout)

    def test_helper_probe_calls_and_comments(self):
        self.assertFalse(findings("""
template <Scalar T> requires Good<T> KernelAttempt try_gemm(B, T);
template <Scalar T> consteval auto kernel_accepts_types(B b, Op, T t) {
    return requires { try_gemm(b, t); };
}
/// KernelAttempt try_kernel(B, Bad auto);
auto label = "KernelAttempt try_kernel(B, Bad auto);";
template <class T> KernelAttempt try_kernel(B b, T t) { return try_gemm(b, t); }
"""))


if __name__ == "__main__":
    unittest.main()
