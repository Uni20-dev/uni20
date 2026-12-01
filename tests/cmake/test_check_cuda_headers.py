"""Regression tests for the evidence consumed by the CUDA header audit."""

import json
import tempfile
import unittest
from pathlib import Path

from check_cuda_headers import host_targets, make_deps


class HeaderAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.build = Path(temp.name)

    def test_exact_configuration_including_unnamed_build(self):
        reply = self.build / ".cmake/api/v1/reply"
        with self.assertRaisesRegex(ValueError, "no CMake File API index"):
            host_targets(self.build, "")
        reply.mkdir(parents=True)
        index = reply / "index-latest.json"
        index.touch()
        with self.assertRaisesRegex(ValueError, "invalid CMake File API reply.*index-latest"):
            host_targets(self.build, "")
        index.write_text(json.dumps({"objects": [{"kind": "codemodel", "version": {"major": 2},
                                                  "jsonFile": "model.json"}]}))
        (reply / "model.json").write_text(json.dumps({"configurations": [{"name": "", "targets": []}]}))
        self.assertEqual(host_targets(self.build, ""), {})
        with self.assertRaisesRegex(ValueError, "configuration 'Release' missing"):
            host_targets(self.build, "Release")

    def test_absolute_and_relative_make_outputs(self):
        obj = "host object.o"
        (self.build / obj).touch()
        depfile = self.build / (obj + ".d")
        for output in (obj, str(self.build / obj)):
            with self.subTest(output=output):
                escaped = output.replace(" ", r"\ ")
                depfile.write_text(escaped + ":\tmain.cpp \\\n  include/a\\ b.hpp\n")
                self.assertEqual(list(make_deps(self.build, [obj])), [(obj, "main.cpp"), (obj, "include/a b.hpp")])

    def test_invalid_make_records_identify_the_depfile(self):
        obj = "host.o"
        (self.build / obj).touch()
        depfile = self.build / (obj + ".d")
        with self.assertRaisesRegex(FileNotFoundError, r"host\.o\.d"):
            list(make_deps(self.build, [obj]))
        for rule in ("", "broken", "host.o:", "host.o: 'unterminated", "other.o: main.cpp"):
            with self.subTest(rule=rule):
                depfile.write_text(rule)
                with self.assertRaisesRegex(ValueError, r"host\.o\.d"):
                    list(make_deps(self.build, [obj]))


if __name__ == "__main__":
    unittest.main()
