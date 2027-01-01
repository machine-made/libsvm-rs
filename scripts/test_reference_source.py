#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Check that only the unchanged original LIBSVM passes the proof of its source."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "reference_source.py"
LOCK_CHECK = ROOT / "scripts" / "check_libsvm_reference_lock.sh"
LOCK = ROOT / "reference" / "libsvm_upstream_lock.json"
RECORD = ROOT / "reference" / "libsvm_upstream_objects.json"
VENDOR = ROOT / "vendor" / "libsvm"
PRODUCTS = ("libsvm.so.4", "svm.o", "svm-predict", "svm-scale", "svm-train")


class ReferenceSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "source"
        self.target = self.root / "target"
        self.record = self.root / "record.json"
        self.lock = self.root / "lock.json"
        shutil.copytree(VENDOR, self.source, ignore=shutil.ignore_patterns(*PRODUCTS))
        shutil.copy(RECORD, self.record)
        shutil.copy(LOCK, self.lock)

    def run_script(
        self, command: str, *paths: Path
    ) -> subprocess.CompletedProcess[str]:
        files = ["--lock", str(self.lock), "--record", str(self.record)]
        return subprocess.run(
            [sys.executable, str(SCRIPT), *files, command, *map(str, paths)],
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_red(self, message: str) -> None:
        """Both commands fail, and `copy` leaves nothing to build."""
        for paths in (("check", self.source), ("copy", self.source, self.target)):
            command, *rest = paths
            done = self.run_script(str(command), *map(Path, rest))
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertIn(message, done.stderr)
        self.assertFalse(self.target.exists())

    def change_object(self, kind: str, change: Callable[[bytes], bytes]) -> str:
        """Change the first object of a kind in the record and return its name."""
        stored = json.loads(self.record.read_text())
        for name, text in stored.items():
            content = base64.b64decode(text)
            if content.startswith(b"tree ") == (kind == "commit"):
                changed = change(content)
                self.assertNotEqual(changed, content)
                stored[name] = base64.b64encode(changed).decode()
                self.record.write_text(json.dumps(stored))
                return name
        self.fail(f"the record has no {kind}")

    def test_original_passes_and_the_copy_holds_the_same_bytes(self) -> None:
        self.target.mkdir()
        (self.target / "left-over.h").write_text("old")
        done = self.run_script("copy", self.source, self.target)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("21 files equal LIBSVM commit", done.stdout)
        copied = {
            path.relative_to(self.target): path.read_bytes()
            for path in self.target.rglob("*")
            if path.is_file()
        }
        original = {
            path.relative_to(self.source): path.read_bytes()
            for path in self.source.rglob("*")
            if path.is_file()
        }
        self.assertEqual(copied, original)

    def test_build_products_pass_but_are_not_copied(self) -> None:
        for name in PRODUCTS:
            (self.source / name).write_bytes(b"old")
        done = self.run_script("copy", self.source, self.target)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse(any((self.target / name).exists() for name in PRODUCTS))

    def test_each_changed_file_is_refused(self) -> None:
        paths = [path for path in self.source.rglob("*") if path.is_file()]
        self.assertEqual(len(paths), 21)
        for path in paths:
            with self.subTest(path=path.name):
                content = path.read_bytes()
                path.write_bytes(content + b" ")
                relative = path.relative_to(self.source).as_posix()
                self.assert_red(f"changed: {relative}\n")
                path.write_bytes(content)

    def test_missing_file_is_refused(self) -> None:
        for name in ("svm.h", "Makefile", "tools/grid.py"):
            with self.subTest(name=name):
                content = (self.source / name).read_bytes()
                (self.source / name).unlink()
                self.assert_red(f"missing: {name}\n")
                (self.source / name).write_bytes(content)

    def test_extra_file_is_refused(self) -> None:
        # The original has svm.def, but vendor/libsvm does not.
        for name in ("math.h", "tools/extra.py", "svm.def"):
            with self.subTest(name=name):
                (self.source / name).write_text("extra")
                self.assert_red(f"not in the original: {name}\n")
                (self.source / name).unlink()

    def test_link_is_refused(self) -> None:
        (self.source / "svm.h").unlink()
        (self.source / "svm.h").symlink_to(VENDOR / "svm.h")
        self.assert_red("not a regular file: svm.h\n")

    def test_altered_commit_record_is_refused(self) -> None:
        name = self.change_object("commit", lambda content: content + b"\n")
        self.assert_red(f"the record of commit {name} was changed")

    def test_altered_file_list_is_refused(self) -> None:
        # The list and the file agree with each other, but not with the commit.
        name = self.change_object(
            "tree", lambda content: content.replace(b"svm.cpp\0", b"svm.cpq\0")
        )
        (self.source / "svm.cpp").rename(self.source / "svm.cpq")
        self.assert_red(f"the record of tree {name} was changed")

    def test_missing_and_extra_records_are_refused(self) -> None:
        stored = json.loads(self.record.read_text())
        name = next(reversed(stored))
        self.record.write_text(
            json.dumps({key: text for key, text in stored.items() if key != name})
        )
        self.assert_red(f"the record has no tree {name}")
        self.record.write_text(json.dumps({**stored, "0" * 40: ""}))
        self.assert_red("not in the commit: ['" + "0" * 40)

    def test_other_commit_in_the_lock_is_refused(self) -> None:
        lock = json.loads(self.lock.read_text())
        lock["upstream_commit"] = "1" * 40
        self.lock.write_text(json.dumps(lock))
        self.assert_red("the record has no commit " + "1" * 40)

    def test_lock_check_fails_without_the_original_repository(self) -> None:
        url = json.loads(LOCK.read_text())["upstream_url"]
        empty = self.root / "empty.git"
        subprocess.run(["git", "init", "-q", "--bare", str(empty)], check=True)
        # Git reads these paths instead of the address: no repository, then no tag.
        for path in (self.root / "nothing.git", empty):
            with self.subTest(path=path.name):
                done = subprocess.run(
                    ["bash", str(LOCK_CHECK)],
                    env={
                        **os.environ,
                        "GIT_CONFIG_COUNT": "1",
                        "GIT_CONFIG_KEY_0": f"url.{path}.insteadOf",
                        "GIT_CONFIG_VALUE_0": url,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(done.returncode, 0)
                self.assertNotIn("lock OK", done.stdout)


if __name__ == "__main__":
    unittest.main()
