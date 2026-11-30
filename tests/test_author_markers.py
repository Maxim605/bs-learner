"""Тесты извлечения межгрупповых маркеров с тремя MLM (A/B/control)."""
import unittest

from author_markers import (
    benjamini_hochberg,
    build_stem_matrix,
    calibrate_d_threshold,
    compute_markers,
)


def record(author, group, word="дом", a=0.0, b=0.0, c=0.0, repeats=1):
    return {
        "author_id": str(author),
        "group": group,
        "kind": "test",
        "text": word,
        "words": [{
            "text": word, "is_word": True, "n_sub": 1,
            "lp": {"female": a, "male": b, "control": c},
        } for _ in range(repeats)],
    }


def by_stem(rows):
    return {row["stem"]: row for row in rows}


class MarkerTests(unittest.TestCase):
    def test_specialised_advantage_gives_female_marker(self):
        rows = []
        for i in range(1, 13):
            group = "female" if i <= 6 else "male"
            rows.append(record(i, group, a=-1.0 if group == "female" else -4.0,
                               b=-4.0 if group == "female" else -1.0, c=-3.0))
        matrix = build_stem_matrix(rows, "female", "male")
        markers = compute_markers(matrix, "female", "male", n_perm=200, seed=1)
        item = by_stem(markers)["дом"]
        self.assertGreater(item["G_female"], 0)
        self.assertGreater(item["G_male"], 0)
        self.assertGreater(item["D"], 2.0)
        self.assertEqual(item["side"], "female")
        self.assertLess(item["p_perm"], 0.1)

    def test_equal_boost_in_all_models_is_not_a_marker(self):
        rows = [
            record(1, "female", a=-1.0, b=-1.0, c=-1.0),
            record(2, "female", a=-1.1, b=-1.1, c=-1.1),
            record(3, "male", a=-1.2, b=-1.2, c=-1.2),
            record(4, "male", a=-1.3, b=-1.3, c=-1.3),
        ]
        matrix = build_stem_matrix(rows, "female", "male")
        markers = compute_markers(matrix, "female", "male", n_perm=40, seed=1)
        self.assertEqual(by_stem(markers)["дом"]["side"], "")

    def test_counts_authors_not_repetitions(self):
        rows = [record(1, "female", repeats=20), record(2, "male", repeats=1)]
        matrix = build_stem_matrix(rows, "female", "male")
        markers = compute_markers(matrix, "female", "male", min_authors=1, n_perm=20)
        item = by_stem(markers)["дом"]
        self.assertEqual(item["n_authors"], 2)
        self.assertEqual(item["n_tokens"], 21)

    def test_permutation_is_deterministic_and_respects_effect(self):
        rows = []
        for i in range(1, 13):
            group = "female" if i <= 6 else "male"
            rows.append(record(i, group, a=-1.0 if group == "female" else -4.0,
                               b=-4.0 if group == "female" else -1.0, c=-3.0))
        matrix = build_stem_matrix(rows, "female", "male")
        first = compute_markers(matrix, "female", "male", n_perm=60, seed=7)
        second = compute_markers(matrix, "female", "male", n_perm=60, seed=7)
        self.assertEqual(first, second)
        self.assertLess(by_stem(first)["дом"]["p_perm"], 0.05)

    def test_calibration_threshold_comes_from_validation_null(self):
        validation = [record(i, "female" if i <= 5 else "male", a=-2.0, b=-2.0, c=-2.0)
                      for i in range(1, 11)]
        null_matrix = build_stem_matrix(validation, "female", "male")
        threshold = calibrate_d_threshold(null_matrix, "female", "male", alpha=0.2,
                                          n_perm=60, seed=3)
        self.assertGreater(threshold, 0.0)
        test_rows = [record(i, "female" if i <= 5 else "male",
                            a=-1.0 if i <= 5 else -4.0,
                            b=-4.0 if i <= 5 else -1.0, c=-3.0)
                     for i in range(1, 11)]
        test_matrix = build_stem_matrix(test_rows, "female", "male")
        found = compute_markers(test_matrix, "female", "male", d_thr=threshold,
                                n_perm=60, seed=3)
        self.assertEqual(by_stem(found)["дом"]["side"], "female")

    def test_benjamini_hochberg(self):
        adjusted = benjamini_hochberg([0.001, 0.02, 0.04, 0.6])
        self.assertAlmostEqual(adjusted[0], 0.004)
        self.assertAlmostEqual(adjusted[1], 0.04)
        self.assertAlmostEqual(adjusted[2], 0.0533333, places=5)
        self.assertAlmostEqual(adjusted[3], 0.6)


if __name__ == "__main__":
    unittest.main()
