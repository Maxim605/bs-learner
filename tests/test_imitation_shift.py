"""Проверки парной валидации сдвига при имитации (TDD: тесты перед кодом)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from imitation_shift import paired_report, score_text_shift  # noqa: E402


def _word(delta, base=-3.0, with_poles=("female", "male"), is_word=True, text="слово"):
    """Слово с log P: разница первых двух полюсов равна delta."""
    poles = tuple(with_poles)
    lp = {pole: base for pole in poles}
    if poles:
        lp[poles[0]] += delta
    word = {"text": text, "lp": lp}
    if is_word is not None:
        word["is_word"] = is_word
    return word


def _record(author, kind, deltas, group=None, poles=("female", "male")):
    return {
        "author_id": str(author),
        "group": group or kind,
        "kind": kind,
        "text": " ".join(f"слово{index}" for index in range(len(deltas))),
        "words": [
            _word(delta, with_poles=poles, text=f"слово{index}")
            for index, delta in enumerate(deltas)
        ],
    }


def _pair(author, natural_delta, imitation_delta, kind="as_female", count=12,
          poles=("female", "male")):
    return [
        _record(author, "natural", [natural_delta] * count, poles=poles),
        _record(author, kind, [imitation_delta] * count, poles=poles),
    ]


def _assert_almost(test, actual, expected):
    """score_text_shift возвращает float | None: сначала проверяем не-None."""
    test.assertIsNotNone(actual)
    test.assertAlmostEqual(actual, expected)


class ScoreTextShiftTests(unittest.TestCase):
    def test_shift_is_mean_of_pole_differences(self):
        record = _record("a", "natural", [2.0, 4.0])
        _assert_almost(self, score_text_shift(record, "female", "male"), 3.0)

    def test_shift_skips_words_missing_one_pole(self):
        words = [_word(10.0), _word(-4.0, with_poles=("male",)), _word(2.0)]
        record = {"author_id": "a", "kind": "natural", "words": words}
        _assert_almost(self, score_text_shift(record, "female", "male"), 6.0)

    def test_shift_ignores_non_words_by_flag(self):
        words = [_word(9.0), _word(100.0, is_word=False), _word(7.0)]
        record = {"author_id": "a", "kind": "natural", "words": words}
        _assert_almost(self, score_text_shift(record, "female", "male"), 8.0)

    def test_shift_uses_regex_when_is_word_absent(self):
        words = [
            _word(6.0, is_word=None, text="дом"),
            _word(100.0, is_word=None, text="..."),
            _word(4.0, is_word=None, text="мир"),
        ]
        record = {"author_id": "a", "kind": "natural", "words": words}
        _assert_almost(self, score_text_shift(record, "female", "male"), 5.0)

    def test_shift_skips_empty_and_short_records(self):
        self.assertIsNone(score_text_shift({"words": []}, "female", "male"))
        record = _record("a", "natural", [1.0, 3.0])
        _assert_almost(self, score_text_shift(record, "female", "male", min_words=2), 2.0)
        self.assertIsNone(score_text_shift(record, "female", "male", min_words=3))


class PairedReportTests(unittest.TestCase):
    def test_report_pairs_only_authors_with_natural_and_imitation(self):
        records = (
            _pair("a1", 0.0, 2.0)
            + [_record("a2", "natural", [0.0] * 12)]
            + [_record("a3", "as_female", [2.0] * 12)]
        )
        report = paired_report(records, "female", "male", ["as_female"])
        self.assertEqual(report["n_authors"], 1)
        self.assertAlmostEqual(report["mean_delta"], 2.0)

    def test_report_orients_each_kind_toward_its_pole(self):
        records = _pair("a1", 0.0, 2.0, "as_female") + _pair("a2", 0.0, -2.0, "as_male")
        report = paired_report(records, "female", "male", ["as_female", "as_male"])
        self.assertEqual(report["n_authors"], 2)
        self.assertAlmostEqual(report["mean_delta"], 2.0)
        self.assertAlmostEqual(report["fraction_expected_sign"], 1.0)

    def test_report_age_kinds_follow_young_old_poles(self):
        poles = ("young", "old")
        records = (
            _pair("a1", 0.0, 1.5, "younger", poles=poles)
            + _pair("a2", 0.0, -2.5, "older", poles=poles)
        )
        report = paired_report(records, "young", "old", ["younger", "older"])
        self.assertAlmostEqual(report["mean_delta"], 2.0)
        self.assertAlmostEqual(report["median_delta"], 2.0)

    def test_sign_test_two_sided_known_values(self):
        records = []
        for author in range(4):
            delta = 1.0 if author < 3 else -1.0
            records += _pair(author, 0.0, delta)
        report = paired_report(records, "female", "male", ["as_female"])
        self.assertAlmostEqual(report["fraction_expected_sign"], 0.75)
        self.assertAlmostEqual(report["sign_test_p"], 0.625)

    def test_sign_test_all_positive_five_authors(self):
        records = []
        for author in range(5):
            records += _pair(author, 0.0, 1.0)
        report = paired_report(records, "female", "male", ["as_female"])
        self.assertAlmostEqual(report["sign_test_p"], 0.0625)

    def test_permutation_p_is_deterministic_and_small_for_strong_effect(self):
        records = []
        for author in range(6):
            records += _pair(author, 0.0, 1.0)
        first = paired_report(records, "female", "male", ["as_female"], seed=11)
        second = paired_report(records, "female", "male", ["as_female"], seed=11)
        self.assertEqual(first["permutation_p"], second["permutation_p"])
        self.assertLess(first["permutation_p"], 0.05)

    def test_report_skips_short_records(self):
        records = _pair("a1", 0.0, 3.0, count=4) + _pair("a2", 0.0, 3.0, count=12)
        report = paired_report(records, "female", "male", ["as_female"])
        self.assertEqual(report["n_authors"], 1)
        self.assertAlmostEqual(report["mean_delta"], 3.0)

    def test_control_shift_is_weaker_than_imitation(self):
        records = []
        for author in range(5):
            records += _pair(author, 0.0, 1.0)
            records.append(_record(author, "style_only", [0.01] * 12))
        report = paired_report(
            records, "female", "male", ["as_female"], control_kind="style_only"
        )
        self.assertTrue(report["control_shift_weaker"])
        self.assertAlmostEqual(report["control"]["mean_delta"], 0.01)
        self.assertEqual(report["control"]["n_authors"], 5)
        self.assertAlmostEqual(report["control"]["sign_test_p"], 0.0625)

    def test_control_without_effect_is_not_weaker(self):
        records = []
        for author in range(5):
            records += _pair(author, 0.0, 0.0)
            records.append(_record(author, "style_only", [0.0] * 12))
        report = paired_report(
            records, "female", "male", ["as_female"], control_kind="style_only"
        )
        self.assertFalse(report["control_shift_weaker"])


class CliTests(unittest.TestCase):
    def _run_cli(self, trait, records):
        with tempfile.TemporaryDirectory() as tmp:
            scored = Path(tmp) / "scored.jsonl"
            out = Path(tmp) / "report.json"
            scored.write_text(
                "\n".join(json.dumps(record, ensure_ascii=False) for record in records),
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, str(ROOT / "imitation_shift.py"),
                 "--scored", str(scored), "--trait", trait, "--out", str(out)],
                check=True, capture_output=True, text=True,
            )
            return json.loads(out.read_text(encoding="utf-8"))

    def test_cli_gender_uses_female_male_and_style_control(self):
        records = []
        for author in range(3):
            records += _pair(author, 0.0, 1.0, "as_female")
            records.append(_record(author, "style_only", [0.0] * 12))
        report = self._run_cli("gender", records)
        self.assertEqual(report["pole_a"], "female")
        self.assertEqual(report["pole_b"], "male")
        self.assertEqual(report["n_authors"], 3)
        self.assertAlmostEqual(report["mean_delta"], 1.0)
        self.assertEqual(report["control"]["n_authors"], 3)

    def test_cli_age_uses_young_old_kinds(self):
        poles = ("young", "old")
        records = (
            _pair("a1", 0.0, 1.0, "younger", poles=poles)
            + _pair("a2", 0.0, -1.0, "older", poles=poles)
        )
        report = self._run_cli("age", records)
        self.assertEqual(report["pole_a"], "young")
        self.assertEqual(report["pole_b"], "old")
        self.assertAlmostEqual(report["mean_delta"], 1.0)
        self.assertIsNone(report["control"])


if __name__ == "__main__":
    unittest.main()
