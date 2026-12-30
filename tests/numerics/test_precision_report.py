"""An incomplete numerical run must never look like complete passing coverage."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

spec = importlib.util.spec_from_file_location(
    "precision_report", Path(__file__).resolve().parents[2] / "scripts/report-numerical-precision.py")
reporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporter)


class PrecisionReportTest(unittest.TestCase):
    def setUp(self):
        self.root = ET.Element("testsuites")
        self.registry = self.add_test("NumericalCoverage", "RegisteredProbesMatchDeclaredMatrix")
        properties = ET.SubElement(self.registry, "properties")
        ET.SubElement(properties, "property", name="precision_matrix_v1", value=(
            "NumericalScalar.Probe\tRealFloat64\tscalar\tready\t\n"
            "NumericalScalar.Probe\tRealMp128\tscalar\tunsupported\tnot implemented\n"))
        self.probe = self.add_test("NumericalScalar/RealFloat64", "Probe")

    def add_test(self, suite, name):
        return ET.SubElement(self.root, "testcase", classname=suite, name=name, status="run", result="completed")

    def render(self, *others):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i, root in enumerate((self.root, *others)):
                xml = Path(directory) / f"results-{i}.xml"
                ET.ElementTree(root).write(xml)
                paths.append(xml)
            return reporter.report(*paths)

    def krylov(self, registry="KrylovCoverage", suite="Gmres"):
        root = ET.Element("testsuites")
        coverage = ET.SubElement(root, "testcase", classname=registry, name="RegisteredProbesMatchDeclaredMatrix",
                                 status="run", result="completed")
        properties = ET.SubElement(coverage, "properties")
        ET.SubElement(properties, "property", name="precision_matrix_v1", value="".join(
            f"{suite}.{name}\tRealFloat64\tKrylovCases::Fixed\tready\t\n"
            f"{suite}.{name}\tRealMp128\tKrylovCases::Fixed\tunsupported\tfixed precision required\n"
            for name in ("First", "Second")))
        for name in ("First", "Second"):
            ET.SubElement(root, "testcase", classname=f"{suite}/RealFloat64", name=name,
                          status="run", result="completed")
        ET.SubElement(root, "testcase", classname="Unrelated/0", name="Ordinary", status="run", result="completed")
        return root

    def test_multiple_matrices_group_by_domain_after_checking_results(self):
        text, failed = self.render(self.krylov(), self.krylov("DmrgCoverage", "DmrgLanczosTest"))
        self.assertFalse(failed)
        self.assertIn("5 passed, 5 unsupported", text)
        self.assertIn("KrylovCases::Fixed (4 tests) | RealMp128 | Krylov | unsupported | fixed precision required", text)

    def test_krylov_result_cannot_replace_a_missing_peer(self):
        root = self.krylov()
        root.find("testcase[@name='First']").set("name", "Unknown")
        text, failed = self.render(root)
        self.assertTrue(failed)
        self.assertIn("Gmres.First | RealFloat64 | KrylovCases::Fixed | not_run", text)
        self.assertIn("Gmres.Unknown | RealFloat64 | unknown | unexpected_test", text)

    def test_partial_krylov_run_is_visible(self):
        root = self.krylov()
        ET.SubElement(root.find("testcase[@name='First']"), "failure", message="precision lost")
        text, failed = self.render(root)
        self.assertTrue(failed)
        self.assertIn("Gmres.First | RealFloat64 | KrylovCases::Fixed | failed | precision lost", text)

    def test_each_xml_requires_its_manifest(self):
        with self.assertRaisesRegex(ValueError, "missing coverage registry"):
            self.render(ET.Element("testsuites"))

    def test_duplicate_xml_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "duplicate probe across XML"):
            self.render(self.root)

    def test_exclusions_are_reported_separately(self):
        text, failed = self.render()
        self.assertFalse(failed)
        self.assertIn("1 passed, 1 unsupported", text)
        self.assertIn("not implemented", text)

    def test_missing_expected_result_fails(self):
        self.root.remove(self.probe)
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("expected probe missing from XML", text)

    def test_unexecuted_result_fails(self):
        self.probe.set("status", "notrun")
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("registered probe was not executed", text)

    def test_skipping_expected_probe_fails(self):
        ET.SubElement(self.probe, "skipped", message="unsupported: accidentally lost support")
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("unexpected_skip", text)

    def test_failure_is_preserved(self):
        ET.SubElement(self.probe, "failure", message="lost precision")
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("lost precision", text)

    def test_excluded_probe_cannot_count_as_a_pass(self):
        self.add_test("NumericalScalar/RealMp128", "Probe")
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("probe registered despite declared unsupported coverage", text)

    def test_undeclared_probe_fails(self):
        self.add_test("NumericalScalar/RealFloat64", "UnknownProbe")
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("probe absent from coverage declaration", text)

    def test_missing_manifest_is_an_error(self):
        self.root.remove(self.registry)
        with self.assertRaisesRegex(ValueError, "missing coverage registry"):
            self.render()

    def test_registry_failure_is_preserved(self):
        ET.SubElement(self.registry, "failure", message="expected registration missing")
        text, failed = self.render()
        self.assertTrue(failed)
        self.assertIn("expected registration missing", text)


if __name__ == "__main__":
    unittest.main()
