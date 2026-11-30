import unittest

import prepare_author_profiling as pap
from prepare_author_profiling import build_age, build_age_imitation, build_gender_imitation


def row(author, age, group, gender, text, **labels):
    base = {
        "id": f"{author}-{text[:12]}",
        "author_id": author,
        "age": age,
        "age_group": group,
        "gender": gender,
        "text": text,
        "no_imitation": "with_any_imitation",
        "age_imitation": "None",
        "gender_imitation": "None",
        "style_imitation": "None",
    }
    base.update(labels)
    return base


TEXT = "обычный русский текст достаточной длины " * 4


class AuthorPoleTests(unittest.TestCase):
    def test_age_poles_drop_minors_imitation_and_middle(self):
        rows = [
            row(1, 17, "0-19", "male", TEXT, no_imitation="no_any_imitation"),
            row(2, 25, "20-29", "female", TEXT + " молодой", no_imitation="no_any_imitation"),
            row(3, 45, "40-49", "male", TEXT + " старший", no_imitation="no_any_imitation"),
            row(4, 35, "30-39", "female", TEXT + " средний", no_imitation="no_any_imitation"),
            row(5, 22, "20-29", "male", TEXT + " имитация", age_imitation="younger"),
        ]
        groups = build_age(rows, seed=1)
        self.assertEqual(len(groups["young"]), 1)
        self.assertEqual(len(groups["old"]), 1)
        self.assertEqual(len(groups["control"]), 1)
        self.assertTrue(groups["young"][0]["author_id"] == "2")
        self.assertNotIn("имитация", groups["young"][0]["text"])

    def test_age_imitation_keeps_the_same_authors(self):
        rows = []
        for author, age in ((1, 30), (2, 16)):
            for label, extra in (
                ("younger", " младше"),
                ("older", " старше"),
                ("no_age_imitation", " обычно"),
            ):
                rows.append(row(
                    author, age, "30-39", "female", TEXT + extra,
                    age_imitation=label, no_imitation="with_any_imitation" if label != "no_age_imitation" else "no_any_imitation",
                ))
        groups = build_age_imitation(rows, seed=1)
        authors = [{r["author_id"] for r in items} for items in groups.values()]
        self.assertEqual(authors[0], {"1"})
        self.assertEqual(len({frozenset(a) for a in authors}), 1)
        self.assertEqual({len(items) for items in groups.values()}, {1})

    def test_gender_control_is_natural_not_style_imitation(self):
        rows = []
        for author, gender, other in ((1, "male", "female"), (2, "female", "male")):
            rows.append(row(
                author, 28, "20-29", gender, TEXT + f" имитирует {other} {author}",
                gender_imitation="with_gender_imitation", style_imitation="no_style_imitation",
                no_imitation="with_any_imitation",
            ))
            rows.append(row(
                author, 28, "20-29", gender, TEXT + f" свой стиль {author}",
                gender_imitation="no_gender_imitation", style_imitation="no_style_imitation",
                no_imitation="no_any_imitation",
            ))
            rows.append(row(
                author, 28, "20-29", gender, TEXT + f" чужой стиль {author}",
                gender_imitation="no_gender_imitation", style_imitation="with_style_imitation",
                no_imitation="with_any_imitation",
            ))
        groups = build_gender_imitation(rows, seed=1)
        self.assertEqual({r["gender"] for r in groups["as_female"]}, {"male"})
        self.assertEqual({r["gender"] for r in groups["as_male"]}, {"female"})
        self.assertTrue(all("чужой стиль" not in r["text"] for r in groups["natural"]))
        self.assertEqual(len(groups["as_female"]), len(groups["as_male"]))
        self.assertEqual(len(groups["natural"]), len(groups["as_female"]))


def natural_row(author, age, gender, marker, **labels):
    """Строка естественного текста с уникальной меткой."""
    labels.setdefault("no_imitation", "no_any_imitation")
    group = f"{age // 10 * 10}-{age // 10 * 10 + 9}"
    return row(author, age, group, gender, TEXT + f" {marker}", **labels)


class DemographicPoleTests(unittest.TestCase):
    def test_gender_excludes_imitation_minors_and_unknown_gender(self):
        rows = [
            natural_row(1, 26, "female", "естественная-одна"),
            natural_row(2, 28, "male", "естественный-два"),
            natural_row(3, 26, "male", "мужчина-имитация", no_imitation="with_any_imitation"),
            natural_row(4, 17, "female", "несовершеннолетняя"),
            natural_row(5, 30, "other", "другой-пол"),
        ]
        groups = pap.build_gender(rows, seed=1)
        all_rows = [r for items in groups.values() for r in items]
        self.assertTrue(all_rows)
        self.assertTrue(all(
            r["no_imitation"] == "no_any_imitation"
            and r["age"] >= 18
            and r["gender"] in ("male", "female")
            for r in all_rows
        ))
        self.assertFalse(any("имитация" in r["text"] for r in all_rows))
        self.assertEqual({r["gender"] for r in groups["female"]}, {"female"})
        self.assertEqual({r["gender"] for r in groups["male"]}, {"male"})

    def test_gender_balances_author_counts_not_only_text_counts(self):
        rows = []
        for author in (1, 10):
            for i in range(6):
                rows.append(natural_row(author, 25, "male", f"мужчина-{author}-{i}"))
        for author in (2, 3, 4):
            rows.append(natural_row(author, 26, "female", f"женщина-{author}"))
        groups = pap.build_gender(rows, seed=3)
        female_authors = {r["author_id"] for r in groups["female"]}
        male_authors = {r["author_id"] for r in groups["male"]}
        self.assertEqual(len(female_authors), 2)
        self.assertEqual(male_authors, {"1", "10"})
        self.assertEqual(len(groups["female"]), 2)
        self.assertEqual(len(groups["male"]), 12)
        # Балансировка — по авторам, а не по числу текстов: у обоих мужчин по 6 текстов
        # с каждым, а у женщин по одному; выборка пяти авторов (а не четырёх или шести).
        self.assertLessEqual(len(female_authors), 2)

    def test_gender_matches_ages_and_control_mixes_genders(self):
        rows = []
        for author, age in ((1, 22), (2, 24), (3, 26)):
            rows.append(natural_row(author, age, "female", f"женщина-{author}"))
        for author, age in ((4, 21), (5, 23), (6, 25), (7, 60)):
            rows.append(natural_row(author, age, "male", f"мужчина-{author}"))
        groups = pap.build_gender(rows, seed=5)
        male_authors = {r["author_id"] for r in groups["male"]}
        self.assertNotIn("7", male_authors)
        female_age = sum(r["age"] for r in groups["female"]) / len(groups["female"])
        male_age = sum(r["age"] for r in groups["male"]) / len(groups["male"])
        self.assertLessEqual(abs(female_age - male_age), 5)
        self.assertEqual(len(groups["control"]), len(groups["female"]))
        self.assertEqual({r["gender"] for r in groups["control"]}, {"female", "male"})

    def test_new_builders_are_registered(self):
        self.assertIn("gender", pap.SCENARIOS)
        self.assertIs(pap.BUILDERS["gender"], pap.build_gender)
        self.assertIn("gender", pap.CONTROL_NOTE)
        self.assertIs(pap.BUILDERS["age_extreme"], pap.build_age_extreme)
        self.assertIn("age_extreme", pap.CONTROL_NOTE)

    def test_age_cutoffs_use_authors_not_texts_and_are_deterministic(self):
        rows = []
        for author, age in enumerate(range(20, 30), start=1):
            rows.append(natural_row(author, age, "female" if author % 2 else "male", f"автор-{author}"))
        for i in range(30):
            rows.append(natural_row(99, 25, "female", f"дубль-текста-{i}"))
        first = pap.age_cutoffs(rows)
        self.assertEqual(first, pap.age_cutoffs(list(reversed(rows))))
        self.assertGreater(first["low"], 20)
        self.assertLess(first["high"], 30)
        self.assertLess(first["low"], first["high"])
        self.assertEqual(pap.age_cutoffs([]), {"low": None, "high": None})

    def test_age_extreme_applies_fixed_cutoffs_and_drops_imitation(self):
        cutoffs = {"low": 22, "high": 27}
        rows = [
            natural_row(1, 20, "male", "young-1"),
            natural_row(2, 21, "female", "young-2"),
            natural_row(3, 25, "female", "middle"),
            natural_row(4, 29, "female", "old-1"),
            natural_row(5, 28, "male", "old-2"),
            natural_row(6, 24, "male", "middle-2"),
            natural_row(7, 17, "female", "minor"),
            natural_row(8, 20, "male", "young-imitation", no_imitation="with_any_imitation"),
            natural_row(9, 29, "female", "old-imitation", no_imitation="with_any_imitation"),
        ]
        groups = pap.build_age_extreme(rows, seed=7, cutoffs=cutoffs)
        self.assertEqual({r["author_id"] for r in groups["young"]}, {"1", "2"})
        self.assertEqual({r["author_id"] for r in groups["old"]}, {"4", "5"})
        all_rows = [r for items in groups.values() for r in items]
        self.assertTrue(all(
            r["no_imitation"] == "no_any_imitation" and r["age"] >= 18 for r in all_rows
        ))
        self.assertEqual(len(groups["young"]), len(groups["old"]))
        self.assertEqual(len(groups["control"]), len(groups["young"]))
        self.assertTrue({r["author_id"] for r in groups["control"]} & {"1", "2"})
        self.assertTrue({r["author_id"] for r in groups["control"]} & {"4", "5"})
        self.assertEqual({r["gender"] for r in groups["young"]}, {"male", "female"})
        self.assertEqual({r["gender"] for r in groups["old"]}, {"male", "female"})

    def test_age_extreme_accepts_cutoffs_from_train_split(self):
        train = [
            natural_row(author, age, "female" if author % 2 else "male", f"тренировка-{author}")
            for author, age in enumerate(range(20, 30), start=1)
        ]
        cutoffs = pap.age_cutoffs(train)
        rows = [
            natural_row(1, 20, "male", "юный"),
            natural_row(2, 29, "female", "старший"),
            natural_row(3, 25, "female", "середина"),
        ]
        groups = pap.build_age_extreme(rows, seed=11, cutoffs=cutoffs)
        self.assertEqual({r["author_id"] for r in groups["young"]}, {"1"})
        self.assertEqual({r["author_id"] for r in groups["old"]}, {"2"})


if __name__ == "__main__":
    unittest.main()
