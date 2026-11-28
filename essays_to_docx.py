"""Эссе с карточками кодов -> docx, фрагменты покрашены по колонке «цвет».

Берёт data/essays.jsonl и cards.csv (разделитель «;», как у scoring.py).
Позиция «31-41» — полуинтервал [start, end) в тексте эссе.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

COLORS = {
    "yellow": "жёлтый",
    "violet": "фиолетовый",
    "purple": "фиолетовый",
    "blue": "синий",
    "red": "красный",
    "жёлтый": "жёлтый",
    "желтый": "жёлтый",
    "фиолетовый": "фиолетовый",
    "синий": "синий",
    "красный": "красный",
}

HIGHLIGHT = {
    "жёлтый": "YELLOW",
    "фиолетовый": "VIOLET",
    "синий": "TURQUOISE",
    "красный": "RED",
}


def read_essays(path):
    rows = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_cards(path):
    spans = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            essay_id, _, span = _card_span(row)
            if span is None:
                continue
            spans.setdefault(essay_id, []).append(span)
    return spans


def _card_span(row):
    raw_id = (row.get("ID_фрагмента") or row.get("id") or "").strip()
    essay_id = raw_id.split("#", 1)[0]
    position = (row.get("позиция") or "").strip()
    parts = position.split("-", 1)
    if len(parts) != 2:
        return essay_id, raw_id, None
    try:
        start, end = int(parts[0]), int(parts[1])
    except ValueError:
        return essay_id, raw_id, None
    if end <= start:
        return essay_id, raw_id, None
    color = canonical_color(row.get("цвет") or "")
    try:
        score = float(row.get("score") or 0)
    except ValueError:
        score = 0.0
    return essay_id, raw_id, {
        "start": start,
        "end": end,
        "color": color,
        "code": (row.get("код") or "").strip(),
        "reason": (row.get("причина") or "").strip(),
        "quote": row.get("цитата") or "",
        "score": score,
        "card_id": raw_id,
    }


def canonical_color(name):
    key = (name or "").strip().lower()
    return COLORS.get(key, key or "жёлтый")


def paint(text, spans):
    """Режет текст на куски. На пересечении остаётся спан с большим score."""
    cuts = {0, len(text)}
    usable = []
    for span in spans:
        start = max(0, span["start"])
        end = min(len(text), span["end"])
        if end <= start:
            continue
        item = dict(span)
        item["start"] = start
        item["end"] = end
        usable.append(item)
        cuts.add(start)
        cuts.add(end)
    points = sorted(cuts)
    pieces = []
    for left, right in zip(points, points[1:]):
        if left == right:
            continue
        covering = [span for span in usable if span["start"] <= left and right <= span["end"]]
        chosen = max(covering, key=lambda span: (span["score"], span["end"] - span["start"])) if covering else None
        pieces.append((text[left:right], chosen))
    return pieces


def lines_of(text):
    offset = 0
    parts = text.split("\n")
    for index, part in enumerate(parts):
        yield offset, offset + len(part), part
        offset += len(part) + (0 if index == len(parts) - 1 else 1)


def clip_spans(spans, start, end):
    clipped = []
    for span in spans:
        left = max(span["start"], start)
        right = min(span["end"], end)
        if right <= left:
            continue
        item = dict(span)
        item["start"] = left - start
        item["end"] = right - start
        clipped.append(item)
    return clipped


def _shade_run(run, color):
    """Заливка фона run'а: рисуется везде, в отличие от w:highlight cyan/darkMagenta."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    hex_color = f"{color[0]:02X}{color[1]:02X}{color[2]:02X}"
    properties = run._r.get_or_add_rPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), hex_color)
    shading.set(qn("w:val"), "clear")
    properties.append(shading)


def build_document(essays, cards_by_id):
    from docx import Document
    from docx.enum.text import WD_COLOR_INDEX
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    highlight = {name: getattr(WD_COLOR_INDEX, value) for name, value in HIGHLIGHT.items()}
    swatch = {
        "жёлтый": RGBColor(0xFF, 0xF2, 0x99),
        "синий": RGBColor(0x99, 0xE6, 0xE6),
        "фиолетовый": RGBColor(0xE0, 0xC0, 0xF0),
        "красный": RGBColor(0xFF, 0x99, 0x99),
    }
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    title = document.add_heading("Эссе с кодами", level=0)
    title.runs[0].font.color.rgb = RGBColor(0, 0, 0)
    legend = document.add_paragraph()
    legend.add_run("Цвет фрагмента — колонка «цвет» карточки. ")
    for label in ("жёлтый", "синий", "фиолетовый", "красный"):
        run = legend.add_run(label)
        run.font.highlight_color = highlight[label]
        _shade_run(run, swatch[label])
        legend.add_run("  ")

    used = set()
    for essay in essays:
        essay_id = str(essay.get("id", ""))
        text = essay.get("text") or ""
        spans = cards_by_id.get(essay_id, [])
        used.add(essay_id)
        heading = document.add_heading(f"Эссе {essay_id}", level=1)
        heading.runs[0].font.color.rgb = RGBColor(0, 0, 0)
        heading.runs[0].font.size = Pt(14)
        for line_start, line_end, line in lines_of(text):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_after = Pt(6)
            local = clip_spans(spans, line_start, line_end)
            for chunk, span in paint(line, local):
                run = paragraph.add_run(chunk)
                run.font.name = "Times New Roman"
                run.font.size = Pt(12)
                if span is not None and chunk.strip():
                    run.font.highlight_color = highlight.get(span["color"], WD_COLOR_INDEX.YELLOW)
                    _shade_run(run, swatch.get(span["color"], swatch["жёлтый"]))
        if spans:
            table = document.add_table(rows=1, cols=3)
            table.style = "Table Grid"
            for cell, name in zip(table.rows[0].cells, ("Фрагмент", "Цвет", "Код")):
                cell.text = name
            for span in sorted(spans, key=lambda item: (item["start"], -item["score"])):
                row = table.add_row().cells
                quote = text[span["start"]:span["end"]] if span["end"] <= len(text) else span["quote"]
                row[0].text = quote.replace("\n", " ")
                shade = swatch.get(span["color"])
                row[1].text = span["color"]
                if shade is not None:
                    _shade(row[1], shade)
                row[2].text = span["code"]
            document.add_paragraph()

    missing = sorted(set(cards_by_id) - used)
    if missing:
        print(f"карточки без эссе: {', '.join(missing)}", file=sys.stderr)
    return document


def _shade(cell, color):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    hex_color = f"{color[0]:02X}{color[1]:02X}{color[2]:02X}"
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), hex_color)
    shading.set(qn("w:val"), "clear")
    properties.append(shading)


def convert(essays_path, cards_path, out_path):
    essays = read_essays(essays_path)
    cards = read_cards(cards_path)
    document = build_document(essays, cards)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)
    marked = sum(1 for essay in essays if cards.get(str(essay.get("id", ""))))
    print(f"эссе={len(essays)} с кодами={marked} -> {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Эссе с кодами в docx с цветной разметкой")
    parser.add_argument("--essays", default="data/essays.jsonl")
    parser.add_argument("--cards", default="data/cards.csv")
    parser.add_argument("--out", default="data/essays_marked.docx")
    args = parser.parse_args()
    try:
        import docx  # noqa: F401
    except ImportError:
        raise SystemExit("нужен пакет python-docx: pip install python-docx")
    convert(args.essays, args.cards, args.out)


if __name__ == "__main__":
    main()
