import unittest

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


if __name__ == "__main__":
    unittest.main()
