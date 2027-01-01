#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Prove that vendor/libsvm holds the unchanged files of the locked LIBSVM commit.

Git names a commit by the hash of its record. The record names the list of files,
and the list names each file by the hash of its content. The record and the lists
are in reference/libsvm_upstream_objects.json. This script computes every hash
again, from the commit in reference/libsvm_upstream_lock.json down to each file.
It needs no network and no copy of the original repository.

    python3 scripts/reference_source.py check vendor/libsvm
    python3 scripts/reference_source.py copy vendor/libsvm NEW_DIR
    python3 scripts/reference_source.py record CLONE

`copy` writes the content that it proved to NEW_DIR, which it replaces. `record`
is for an update of LIBSVM: clone the original by hand, change the lock file, copy
the files to vendor/libsvm, and then store the record of the locked commit.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "reference" / "libsvm_upstream_lock.json"
RECORD = ROOT / "reference" / "libsvm_upstream_objects.json"

# These parts of the original are not in vendor/libsvm, and nothing here reads them.
NOT_VENDORED = frozenset(
    {
        ".github",
        "Makefile.win",
        "java",
        "matlab",
        "svm-toy",
        "svm.def",
        "tools/README",
        "tools/subset.py",
        "windows",
    }
)
# `make` and `make lib` write these next to the sources. `copy` never copies them.
BUILD_PRODUCTS = frozenset(
    {"libsvm.so.4", "svm.o", "svm-predict", "svm-scale", "svm-train"}
)


class SourceError(Exception):
    """The files are not proven to be those of the locked commit."""


def object_id(kind: str, content: bytes) -> str:
    """Return the name that git gives to an object."""
    header = f"{kind} {len(content)}\0".encode()
    return hashlib.sha1(header + content, usedforsecurity=False).hexdigest()


def locked_commit(lock: Path) -> str:
    """Return the commit of the lock file."""
    return json.loads(lock.read_text(encoding="utf-8"))["upstream_commit"]


def tree_entries(content: bytes) -> list[tuple[str, bool, str]]:
    """Return name, whether it is a folder, and object name of each entry of a list."""
    entries = []
    while content:
        head, _, rest = content.partition(b"\0")
        mode, _, name = head.partition(b" ")
        entries.append((name.decode(), mode == b"40000", rest[:20].hex()))
        content = rest[20:]
    return entries


def expected_files(commit: str, objects: dict[str, bytes]) -> dict[str, str]:
    """Follow the record from the commit to the object name of each vendored file."""
    unused = dict(objects)

    def take(kind: str, name: str) -> bytes:
        content = unused.pop(name, None)
        if content is None:
            raise SourceError(f"the record has no {kind} {name}")
        if object_id(kind, content) != name:
            raise SourceError(f"the record of {kind} {name} was changed")
        return content

    files: dict[str, str] = {}
    left_out = set(NOT_VENDORED)

    def walk(tree: str, folder: str) -> None:
        for name, is_folder, object_name in tree_entries(take("tree", tree)):
            path = folder + name
            if path in left_out:
                left_out.remove(path)
            elif is_folder:
                walk(object_name, f"{path}/")
            else:
                files[path] = object_name

    first_line = take("commit", commit).split(b"\n", 1)[0].decode()
    walk(first_line.removeprefix("tree "), "")
    if unused or left_out:
        raise SourceError(f"not in the commit: {sorted([*unused, *left_out])}")
    return files


def present_files(source: Path) -> set[str]:
    """Return every path below a folder that is not a folder itself."""
    if not source.is_dir():
        raise SourceError(f"{source} is not a folder")
    paths = set()
    for folder, folders, names in os.walk(source):
        links = [name for name in folders if (Path(folder) / name).is_symlink()]
        for name in [*names, *links]:
            paths.add((Path(folder) / name).relative_to(source).as_posix())
    return paths


def proven_files(source: Path, lock: Path, record: Path) -> dict[str, bytes]:
    """Return the content of each file, or raise when any file differs from the commit."""
    stored = json.loads(record.read_text(encoding="utf-8"))
    objects = {name: base64.b64decode(text) for name, text in stored.items()}
    expected = expected_files(locked_commit(lock), objects)
    present = present_files(source) - BUILD_PRODUCTS
    problems = [f"missing: {path}" for path in sorted(expected.keys() - present)]
    problems += [
        f"not in the original: {path}" for path in sorted(present - expected.keys())
    ]
    contents = {}
    for path in sorted(expected.keys() & present):
        if not stat.S_ISREG((source / path).lstat().st_mode):
            problems.append(f"not a regular file: {path}")
            continue
        contents[path] = (source / path).read_bytes()
        if object_id("blob", contents[path]) != expected[path]:
            problems.append(f"changed: {path}")
    if problems:
        raise SourceError(
            f"{source} is not the locked LIBSVM\n  " + "\n  ".join(problems)
        )
    return contents


def copy(source: Path, target: Path, lock: Path, record: Path) -> int:
    """Write the proven content to a new folder in place of the old one."""
    contents = proven_files(source, lock, record)
    if target.is_symlink():
        raise SourceError(f"{target} is a link")
    if target.exists():
        shutil.rmtree(target)
    for path, content in contents.items():
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        (target / path).write_bytes(content)
    return len(contents)


def record_objects(clone: Path, lock: Path, record: Path) -> int:
    """Store the commit and the lists of the vendored folders from a clone of the original."""
    objects: dict[str, bytes] = {}

    def add(kind: str, name: str) -> bytes:
        command = ["git", "-C", str(clone), "cat-file", kind, name]
        objects[name] = subprocess.run(command, check=True, capture_output=True).stdout
        return objects[name]

    def walk(tree: str, folder: str) -> None:
        for name, is_folder, object_name in tree_entries(add("tree", tree)):
            if is_folder and folder + name not in NOT_VENDORED:
                walk(object_name, f"{folder}{name}/")

    commit = locked_commit(lock)
    first_line = add("commit", commit).split(b"\n", 1)[0].decode()
    walk(first_line.removeprefix("tree "), "")
    expected_files(commit, objects)
    stored = {
        name: base64.b64encode(content).decode() for name, content in objects.items()
    }
    record.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    return len(stored)


def main() -> int:
    """Run one command and return nonzero when the proof fails."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--record", type=Path, default=RECORD)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check").add_argument("source", type=Path)
    copy_parser = commands.add_parser("copy")
    copy_parser.add_argument("source", type=Path)
    copy_parser.add_argument("target", type=Path)
    commands.add_parser("record").add_argument("clone", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "record":
            count = record_objects(args.clone, args.lock, args.record)
            print(f"stored {count} objects in {args.record}")
            return 0
        if args.command == "copy":
            count = copy(args.source, args.target, args.lock, args.record)
        else:
            count = len(proven_files(args.source, args.lock, args.record))
    except SourceError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"{args.source}: {count} files equal LIBSVM commit {locked_commit(args.lock)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
