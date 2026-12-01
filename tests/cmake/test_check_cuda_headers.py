"""Regression tests for the evidence consumed by the CUDA header audit."""

import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from check_cuda_headers import host_targets, make_deps, toolkit_header_predicate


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

    def test_shared_system_include_classifies_by_package(self):
        physical = self.build / "sysroot"
        physical.mkdir()
        sysroot = self.build / "linked-sysroot"
        sysroot.symlink_to(physical, target_is_directory=True)
        root = sysroot / "usr/include"
        root.mkdir(parents=True)
        database = sysroot / "var/lib/dpkg/status"
        database.parent.mkdir(parents=True)
        database.touch()
        alias = self.build / "toolkit-include"
        alias.symlink_to(root)
        listing = """libc6-dev:amd64: /usr/include/stdio.h
linux-libc-dev:amd64: /usr/include/linux/cuda.h
nvidia-cuda-dev: /usr/include/cuda_runtime_api.h
nvidia-cuda-dev: /usr/include/vector_types.h
solver-devel: /usr/include/cusolverDn.h
solver-devel: /usr/include/solver_helper.h
libthrust-dev: /usr/include/thrust/version.h
libcu++-dev: /usr/include/cuda/std/span
"""
        with patch("check_cuda_headers.subprocess.run", return_value=CompletedProcess([], 0, listing)) as query:
            in_toolkit = toolkit_header_predicate(self.build, [str(alias)])
            query.assert_called_once_with(
                ["dpkg-query", f"--admindir={database.parent.resolve()}", "-S", "/usr/include/*"],
                capture_output=True, text=True)
        for name in ("stdio.h", "linux/cuda.h"):
            self.assertFalse(in_toolkit(str(root / name)))
        for name in ("cuda_runtime_api.h", "vector_types.h", "cusolverDn.h", "solver_helper.h",
                     "thrust/version.h", "cuda/std/span"):
            with self.subTest(name=name):
                self.assertTrue(in_toolkit(str(alias / name)))
        with self.assertRaisesRegex(ValueError, "unknown package ownership.*unmanaged.h"):
            in_toolkit(str(root / "unmanaged.h"))
        with patch("check_cuda_headers.subprocess.run", return_value=CompletedProcess([], 0, "")):
            with self.assertRaisesRegex(ValueError, "cannot establish ownership of cuda_runtime_api.h"):
                toolkit_header_predicate(self.build, [str(root)])

    def test_dedicated_toolkit_checks_every_header_without_package_metadata(self):
        root = self.build / "cuda-13.5/include"
        root.mkdir(parents=True)
        in_toolkit = toolkit_header_predicate(self.build, [str(root)])
        self.assertTrue(in_toolkit(str(root / "unfamiliar.h")))
        self.assertFalse(in_toolkit("/usr/include/stdio.h"))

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
