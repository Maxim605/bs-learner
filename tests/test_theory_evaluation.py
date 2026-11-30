"""Проверки теоретической валидации маркеров (Newman 2008, Pennebaker & Stone 2003).

Тесты написаны до реализации: сначала падают на отсутствующих модулях.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lexicon import stem_ru  # noqa: E402
from evaluate_theory import (  # noqa: E402
    benjamini_hochberg,
    evaluate_categories,
    evaluate_rows,
    expected_categories,
    fisher_exact,
    frequency_decile,
    length_bucket,
    match_control,
)
from theory_lexicons import CATEGORIES, category_of  # noqa: E402


# Нейтральные конкретные существительные: их нет ни в одном словаре возрастных категорий.
NEUTRAL = [
    "шнурок", "карандаш", "скрепка", "линейка", "стакан", "полка", "папка", "кнопка",
    "кабель", "батарейка", "маркер", "диван", "лампа", "ковер", "чехол", "провода",
    "розетка", "бумага", "тетрадь", "портфель", "рюкзак", "кошелек", "часы", "зеркало",
    "подушка", "одеяло", "простыня", "скатерть", "фартук", "кастрюля",
]

# Слова, которые должны попасть в категорию позитивных эмоций.
POSITIVE = [
    "радость", "счастье", "рад", "веселый", "прекрасно", "люблю", "нравится",
    "восторг", "улыбка", "добрый", "надежда", "удовольствие",
]


def _background():
    return {stem_ru(word): 1 + (i % 7) for i, word in enumerate(NEUTRAL)}


class CategoryLexiconTests(unittest.TestCase):
    def test_categories_cover_both_sources(self):
        self.assertEqual(set(CATEGORIES), {"gender", "age"})
        for name in ("social_words", "psychological_processes", "pronouns",
                     "objects_impersonal", "function_words"):
            self.assertIn(name, CATEGORIES["gender"])
            self.assertTrue(CATEGORIES["gender"][name])
        for name in ("first_person_singular", "positive_emotion", "negative_emotion",
                     "past_tense", "future_tense", "insight", "exclusive"):
            self.assertIn(name, CATEGORIES["age"])
            self.assertTrue(CATEGORIES["age"][name])

    def test_category_lookup_accepts_stems_of_inflected_forms(self):
        for word in ("я", "меня", "мне", "мы", "она"):
            self.assertIn("pronouns", category_of(stem_ru(word)), word)
        for word in ("радость", "счастливый", "люблю", "прекрасно"):
            self.assertIn("positive_emotion", category_of(stem_ru(word), trait="age"), word)

    def test_trait_filter_and_unknown_stem(self):
        self.assertEqual(category_of(stem_ru("радость"), trait="age"), {"positive_emotion"})
        self.assertNotIn("positive_emotion", category_of(stem_ru("радость"), trait="gender"))
        self.assertEqual(category_of(stem_ru("шнурок"), trait="age"), set())
        self.assertTrue(category_of(stem_ru("шнурок")) <= set())


class MatchingTests(unittest.TestCase):
    def test_length_bucket_groups_adjacent_lengths(self):
        self.assertEqual(length_bucket("abc"), length_bucket("abcd"))
        self.assertNotEqual(length_bucket("abc"), length_bucket("abcde"))

    def test_frequency_decile_uses_background_counts(self):
        bg = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
        self.assertEqual(frequency_decile(1, bg), frequency_decile(bg["a"], bg))
        self.assertLess(frequency_decile(1, bg), frequency_decile(5, bg))
        self.assertEqual(frequency_decile(99, bg), 9)

    def test_matched_control_keeps_bucket_and_decile(self):
        bg = _background()
        markers = list(bg)[:20]
        counts = {stem: bg[stem] for stem in markers}
        control = match_control(markers, bg, marker_counts=counts, seed=7)
        self.assertEqual(len(control), len(markers))
        for marker, ctrl in zip(markers, control):
            self.assertEqual(length_bucket(marker), length_bucket(ctrl), (marker, ctrl))
            self.assertEqual(
                frequency_decile(bg[marker], bg), frequency_decile(bg[ctrl], bg),
                (marker, ctrl),
            )

    def test_match_control_deterministic_and_empty(self):
        bg = _background()
        self.assertEqual(
            match_control(list(bg)[:5], bg, seed=3),
            match_control(list(bg)[:5], bg, seed=3),
        )
        self.assertEqual(match_control(list(bg)[:5], {}, seed=3), [])


class StatsTests(unittest.TestCase):
    def test_fisher_exact_known_tables(self):
        # Двусторонний тест: 2/C(20,10) — таблицы с 10 и 0 в первой строке.
        self.assertAlmostEqual(fisher_exact(10, 0, 0, 10), 2 / 184756, delta=1e-9)
        # Точные дроби для таблицы [[8, 2], [1, 9]]: 23/4199.
        self.assertAlmostEqual(fisher_exact(8, 2, 1, 9), 23 / 4199, places=10)
        self.assertEqual(fisher_exact(1, 1, 1, 1), 1.0)
        self.assertEqual(fisher_exact(0, 0, 0, 0), 1.0)

    def test_benjamini_hochberg_known_values(self):
        self.assertEqual(benjamini_hochberg([]), [])
        q = benjamini_hochberg([0.01, 0.02, 0.03, 0.5])
        for got, want in zip(q, [0.04, 0.04, 0.04, 0.5]):
            self.assertAlmostEqual(got, want, places=10)
        self.assertEqual(benjamini_hochberg([1.0, 1.0]), [1.0, 1.0])


class EvaluationTests(unittest.TestCase):
    def test_expected_categories_from_trait_and_side(self):
        self.assertIn("social_words", expected_categories("gender", "female"))
        self.assertIn("objects_impersonal", expected_categories("gender", "male"))
        self.assertIn("positive_emotion", expected_categories("age", "old"))
        # Любая сторона принимается: неизвестная метка даёт все категории черты.
        self.assertEqual(expected_categories("age", "other"), set(CATEGORIES["age"]))

    def test_enriched_markers_are_flagged(self):
        bg = _background()
        markers = [stem_ru(w) for w in POSITIVE] + [stem_ru(w) for w in NEUTRAL[:8]]
        control = match_control(markers, bg, seed=11)
        report = evaluate_categories(markers, control, trait="age")
        positive = report["categories"]["positive_emotion"]
        self.assertGreater(positive["observed"], positive["expected"])
        self.assertLess(positive["p"], 0.05)
        self.assertLess(positive["q"], 0.05)
        self.assertTrue(positive["enriched"])
        self.assertIn("наводящий", report["note"])

    def test_random_markers_are_not_enriched(self):
        bg = _background()
        markers = [stem_ru(w) for w in NEUTRAL[:20]]
        control = match_control(markers, bg, seed=12)
        report = evaluate_categories(markers, control, trait="age")
        self.assertEqual(report["n_markers"], 20)
        self.assertEqual(report["n_control"], 20)
        self.assertFalse(any(c["enriched"] for c in report["categories"].values()))

    def test_empty_inputs_are_graceful(self):
        bg = _background()
        report = evaluate_categories([], [], trait="age")
        self.assertEqual(report["n_markers"], 0)
        for cat in report["categories"].values():
            self.assertEqual(cat["p"], 1.0)
            self.assertEqual(cat["q"], 1.0)
            self.assertFalse(cat["enriched"])
        rows = evaluate_rows([], background=bg, trait="gender", side="female")
        self.assertEqual(rows["n_markers"], 0)

    def test_evaluate_rows_accepts_arbitrary_side_label(self):
        bg = _background()
        rows = [
            {"stem": stem_ru(w), "side": "women", "n_tokens": 2}
            for w in NEUTRAL[:6]
        ] + [
            {"stem": stem_ru(w), "side": "men", "n_tokens": 2}
            for w in NEUTRAL[6:12]
        ]
        report = evaluate_rows(rows, background=bg, trait="gender", side="women", seed=4)
        self.assertEqual(report["side"], "women")
        self.assertEqual(report["n_markers"], 6)
        self.assertIn("social_words", report["expected_categories"])


class CliTests(unittest.TestCase):
    def test_cli_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            markers = tmp / "markers.csv"
            with markers.open("w", encoding="utf-8-sig", newline="") as f:
                wr = csv.writer(f, delimiter=";")
                wr.writerow(["stem", "side", "n_tokens"])
                for word in POSITIVE[:6]:
                    wr.writerow([stem_ru(word), "old", 3])
            background = tmp / "bg.json"
            background.write_text(
                json.dumps(_background(), ensure_ascii=False), encoding="utf-8"
            )
            out = tmp / "report.json"
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "evaluate_theory.py"),
                 "--markers", str(markers), "--background", str(background),
                 "--trait", "age", "--side", "old", "--out", str(out)],
                cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                errors="replace", env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["side"], "old")
            self.assertEqual(report["n_markers"], 6)
            self.assertIn("categories", report)
            self.assertIn("наводящий", report["note"])


if __name__ == "__main__":
    unittest.main()
