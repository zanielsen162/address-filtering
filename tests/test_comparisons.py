"""Numerical regressions for the CLI and the two-method comparison report."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analysis import compare_distances
from dim_red_methods import pca
from similarity_functions import cosine_similarity


# The covariance matrices are diagonal with opposite principal-axis order.
A = np.array([[4, 2], [0, 2], [2, 3], [2, 1]], dtype=float)
B = np.array([[3, 2], [1, 2], [2, 4], [2, 0]], dtype=float)


def write_matrix(path, values):
    np.savetxt(path, values, delimiter=",", header="feature_1,feature_2", comments="")
    return path


def fixed_basis(matrix):
    """A deterministic comparison reducer whose basis never changes."""
    return np.ones(2), np.eye(2)


class ComparisonRegressionTests(unittest.TestCase):
    def test_cli_compares_the_two_requested_matrices(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            a_path = write_matrix(directory / "a.csv", A)
            b_path = write_matrix(directory / "b.csv", B)
            weights_path = directory / "weights.npy"
            np.save(weights_path, np.array([0.5, 0.5]))

            # The existing Eros normalization yields 0.5 for identical bases
            # and 0 for corresponding principal axes that are orthogonal.
            for other_path, expected in ((a_path, 0.5), (b_path, 0.0)):
                with self.subTest(other=other_path.name):
                    result = subprocess.run(
                        [sys.executable, str(REPO_ROOT / "scripts" / "filtering.py"),
                         "--eros-dist", str(a_path), str(other_path),
                         str(weights_path), "cosine", "pca"],
                        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    match = re.search(r"Eros distance:\s*(\S+)", result.stdout)
                    self.assertIsNotNone(match, result.stdout)
                    self.assertAlmostEqual(float(match.group(1)), expected)

    def test_second_reducer_controls_within_and_cross_group_results(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            group = directory / "group"
            comparison = directory / "comparison"
            group.mkdir()
            comparison.mkdir()
            write_matrix(group / "a.csv", A)
            write_matrix(group / "b.csv", B)
            write_matrix(comparison / "scaled_a.csv", 2 * A)

            output = io.StringIO()
            with redirect_stdout(output):
                compare_distances(group, comparison, cosine_similarity, fixed_basis, pca)

        report = output.getvalue()
        statistics = [
            (float(mean), float(std))
            for mean, std in re.findall(
                r"Mean difference in (?:same|different) class:\s*([^,]+)"
                r", Standard deviation:\s*(\S+)", report,
            )
        ]
        # Fixed bases always match. PCA gives within-group scores [0, 0]
        # and cross-group scores [0.5, 0], independently of file order.
        expected = [(0.5, 0.0), (0.5, 0.0), (0.0, 0.0), (0.25, np.sqrt(0.125))]
        self.assertEqual(len(statistics), len(expected), report)
        for index, (actual, wanted) in enumerate(zip(statistics, expected)):
            with self.subTest(summary=index):
                self.assertAlmostEqual(actual[0], wanted[0])
                self.assertAlmostEqual(actual[1], wanted[1])


if __name__ == "__main__":
    unittest.main()
