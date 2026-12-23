"""Test the rules of check_rules.py on small source trees."""

import tempfile
import unittest
from pathlib import Path

from check_rules import check


def problems(code: str) -> list[str]:
    """Check a crate with one source file."""
    with tempfile.TemporaryDirectory() as name:
        source = Path(name) / "src/part.rs"
        source.parent.mkdir()
        source.write_text(code, encoding="utf-8")
        return check(Path(name))


class PrintRule(unittest.TestCase):
    def test_each_bracket_is_found(self) -> None:
        for code in ('println!("x");', 'println!["x"];', 'println!{"x"}', "dbg! (x);"):
            with self.subTest(code):
                self.assertEqual(problems(code), ["src/part.rs: library must not print"])

    def test_other_text_is_allowed(self) -> None:
        for code in ('// println!("x")', 'let x = "println!(1)";', "writeln!(out)?;"):
            with self.subTest(code):
                self.assertEqual(problems(code), [])


if __name__ == "__main__":
    unittest.main()
