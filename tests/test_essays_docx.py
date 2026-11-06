"""Цветная выгрузка эссе: позиции карточек становятся подсветкой в docx."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from essays_to_docx import clip_spans, convert, paint  # noqa: E402


class PaintTests(unittest.TestCase):
    def test_overlap_keeps_higher_score(self):
        spans = [
            {"start": 0, "end": 10, "color": "жёлтый", "score": 1, "code": "а"},
            {"start": 6, "end": 10, "color": "красный", "score": 3, "code": "б"},
        ]
        pieces = paint("альфа бета", spans)
        self.assertEqual(pieces[0][0], "альфа ")
        self.assertEqual(pieces[0][1]["color"], "жёлтый")
        self.assertEqual(pieces[1][0], "бета")
        self.assertEqual(pieces[1][1]["color"], "красный")

    def test_clip_is_local_to_line(self):
        spans = [{"start": 4, "end": 8, "color": "синий", "score": 1, "code": ""}]
        clipped = clip_spans(spans, 2, 10)
        self.assertEqual((clipped[0]["start"], clipped[0]["end"]), (2, 6))


class DocxTests(unittest.TestCase):
    def test_highlight_follows_card_color(self):
        from docx import Document
        from docx.enum.text import WD_COLOR_INDEX

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            essays = root / "essays.jsonl"
            cards = root / "cards.csv"
            out = root / "out.docx"
            essays.write_text(
                json.dumps({"id": "1", "text": "хранитель знаний\nи руки"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with cards.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["ID_фрагмента", "позиция", "цитата", "цвет", "код", "причина", "score"],
                    delimiter=";",
                )
                writer.writeheader()
                writer.writerow({
                    "ID_фрагмента": "1#1",
                    "позиция": "0-9",
                    "цитата": "хранитель",
                    "цвет": "yellow",
                    "код": "метафора",
                    "причина": "",
                    "score": "2.5",
                })
                writer.writerow({
                    "ID_фрагмента": "1#2",
                    "позиция": "19-23",
                    "цитата": "руки",
                    "цвет": "blue",
                    "код": "действие",
                    "причина": "",
                    "score": "1",
                })
            convert(essays, cards, out)
            document = Document(out)
            runs = [run for paragraph in document.paragraphs for run in paragraph.runs]
            marked = {run.text: run.font.highlight_color for run in runs if run.font.highlight_color}
            self.assertEqual(marked["хранитель"], WD_COLOR_INDEX.YELLOW)
            self.assertEqual(marked["руки"], WD_COLOR_INDEX.TURQUOISE)
            self.assertIn("метафора", document.tables[0].rows[1].cells[2].text)


if __name__ == "__main__":
    unittest.main()
