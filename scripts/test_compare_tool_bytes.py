# SPDX-License-Identifier: BSD-3-Clause
"""Check that the comparison of tool outputs rewrites only the known differences."""

import unittest

from compare_tool_bytes import without_known_differences


class KnownDifferenceTests(unittest.TestCase):
    """Each known difference changes its own lines and nothing else."""

    def test_highest_density_mark_is_rewritten_and_counted(self) -> None:
        text = (
            b"label normal outlier\n1 0 1\n1 0 1\n1 0.9 0.1\n-1 0 1\n-1 0.001 0.999\n"
        )
        expected = b"label normal outlier\n1 0.999 0.001\n1 0.999 0.001\n1 0.9 0.1\n-1 0 1\n-1 0.001 0.999\n"
        self.assertEqual(without_known_differences(text), (expected, 2))

    def test_other_files_keep_the_same_line(self) -> None:
        for text in (
            b"labels 1 -1\n1 0 1\n",
            b"1 0 1\n",
            b"svm_type one_class\nSV\n1 0 1\n",
        ):
            self.assertEqual(without_known_differences(text), (text, 0))

    def test_correlation_of_constant_values_is_zero(self) -> None:
        text = b"Squared correlation coefficient = -nan (regression)\n"
        expected = b"Squared correlation coefficient = 0 (regression)\n"
        self.assertEqual(without_known_differences(text), (expected, 0))


if __name__ == "__main__":
    unittest.main()
