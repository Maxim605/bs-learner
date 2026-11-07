"""Правила markup_v2: шапка, контраст, падежи, род автора, расшифровка аббревиатуры."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from essay_text import body_spans, body_text  # noqa: E402
import markup_v2 as m  # noqa: E402

HEAD = "Выполнила: ученица 11 класса\nМОУ Песковской СОШ\nИванова Анна Петровна\nЭссе\n«Почему я хочу стать инженером КБМ?»\n"


class HeaderTests(unittest.TestCase):
    def test_header_and_section_titles_are_cut(self):
        text = HEAD + "Я люблю технику.\nЛичные качества\nЯ упорная и внимательная.\nИванова А. П."
        body = body_text(text)
        self.assertEqual(body, "Я люблю технику.\nЯ упорная и внимательная.")

    def test_title_prefix_on_first_line(self):
        text = "Петров И.И., 11А, МБОУ СОШ №15\nПочему я хочу стать инженером КБМ? Недавно я решил подумать."
        (a, b), = body_spans(text)
        self.assertEqual(text[a:b], "Недавно я решил подумать.")

    def test_wrapped_line_is_kept(self):
        text = "Я выбрал профессию, в которой условия труда и возможности, которые\nпредоставляет завод, важны."
        self.assertEqual(len(body_spans(text)), 2)


class RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = m.NLP()

    def test_contrast_span(self):
        text = "Инженер — это не просто специалист, это хранитель знаний и создатель систем."
        c, = m.contrast_candidates(text)
        self.assertEqual(text[c["start"]:c["end"]], "не просто специалист, это хранитель знаний")

    def test_preposition_case(self):
        text = "Я пришёл к уникальной школой и работал на компьютера."
        toks, _ = self.nlp.parse(text)
        quotes = {text[c["start"]:c["end"]] for c in m.red_grammar_candidates(toks, self.nlp)}
        self.assertIn("к уникальной школой", quotes)
        self.assertIn("на компьютера", quotes)

    def test_correct_text_has_no_grammar_cards(self):
        text = "Я пришёл к уникальной школе и работал на компьютере с листа бумаги."
        toks, _ = self.nlp.parse(text)
        self.assertEqual(m.red_grammar_candidates(toks, self.nlp), [])

    def test_author_gender_mismatch(self):
        text = "Александрова М.И., 11Б, МОУ СОШ\nВ школе я получил первый опыт. Я решила стать инженером."
        toks, _ = self.nlp.parse(text)
        gender = m.gender_of_author(text, self.nlp)
        self.assertEqual(gender, "femn")
        quotes = [text[c["start"]:c["end"]] for c in m.red_gender_candidates(toks, gender)]
        self.assertEqual(quotes, ["я получил"])

    def test_abbreviation_expansion_differs_from_corpus(self):
        main = "Я хочу работать в Конструкторском бюро машиностроения."
        essays = {str(i): main for i in range(3)}
        odd = "Желание стать инженером в области колёсных боевых машин (КБМ) давно."
        essays["x"] = odd
        c, = m.red_abbr_candidates("x", odd, essays, ["КБМ"])
        self.assertEqual(odd[c["start"]:c["end"]], "колёсных боевых машин (КБМ)")

    def test_first_person_experience_is_blue(self):
        text = "В школе я участвовал в кружке по робототехнике, собирал модели и делал чертежи."
        toks, _ = self.nlp.parse(text)
        quotes = [text[c["start"]:c["end"]] for c in m.blue_candidates(toks)]
        self.assertTrue(any("участвовал в кружке" in q and "делал чертежи" in q for q in quotes), quotes)

    def test_select_respects_quota_and_merges_same_color(self):
        cands = [m.cand("violet", "цель", i * 10, i * 10 + 5, 1.0, "") for i in range(10)]
        cands.append(m.cand("violet", "ценность", 0, 4, 2.0, ""))
        chosen = m.select(cands, body_chars=1800)
        self.assertEqual(len(chosen), m.QUOTA["violet"])
        self.assertEqual(chosen[0]["code"], "ценность")
        self.assertIn("цель", chosen[0]["extra"])


if __name__ == "__main__":
    unittest.main()
