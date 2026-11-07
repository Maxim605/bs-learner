"""Шапка, заголовки и тело эссе. Позиции символов исходного текста не меняются.

Служебная строка — автор, школа, класс, слово «Эссе», тема задания, заголовок
раздела и подпись в конце. В них нет высказывания автора, поэтому разметка
и обучение их не видят.
"""
import re

HEADER_WORDS = re.compile(
    r"выполнил|ученик|ученица|\bкласс|\bсош\b|\bмоу\b|\bмбоу\b|\bлице[йя]|гимнази|школ[аы]\s*№|"
    r"^\s*\d{1,2}\s*[«\"]?[а-яa-z]?[»\"]?\s*$",
    re.IGNORECASE)
INITIALS = re.compile(r"[А-ЯЁ][а-яё]+[\s.,]+[А-ЯЁ]\.\s?[А-ЯЁ]\.?")
FULL_NAME = re.compile(r"^[«\"]?[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+(вич|вна|чна|ична)\b")
TITLE = re.compile(
    r"^\s*(эссе\b|[«\"“]?\s*почему я хочу|[«\"“]?\s*инженеры будущего|профессия инженера\s*$)",
    re.IGNORECASE)
TITLE_PREFIX = re.compile(
    r"^\s*(?:[«\"“][^»\"”]{5,120}[»\"”]|почему я хочу[^?]{5,80}\?)\s*",
    re.IGNORECASE)
SIGNATURE = re.compile(r"сколько символов|включая пробелы", re.IGNORECASE)
END_PUNCT = re.compile(r"[.!?…:;»\"”)]\s*$")


def _lines(text):
    pos = 0
    for line in text.split("\n"):
        yield pos, pos + len(line), line
        pos += len(line) + 1


def is_header_line(line):
    s = line.strip()
    if not s:
        return True
    if len(s) > 140:
        return False
    m = TITLE_PREFIX.match(s)
    if m and len(s[m.end():].split()) >= 3:
        return False
    return bool(HEADER_WORDS.search(s) or INITIALS.search(s) or FULL_NAME.search(s)
                or TITLE.search(s) or SIGNATURE.search(s))


def body_spans(text):
    """Полуинтервалы [start, end) с текстом автора, без шапки, заголовков и подписи."""
    lines = list(_lines(text))
    n = len(lines)
    keep = [True] * n
    i = 0
    while i < n and i < 7 and is_header_line(lines[i][2]):
        keep[i] = False
        i += 1
    j = n - 1
    while j > i and n - j <= 3 and is_header_line(lines[j][2]):
        keep[j] = False
        j -= 1
    for k in range(n):
        s = lines[k][2].strip()
        if not keep[k] or not s:
            keep[k] = False
            continue
        nxt = lines[k + 1][2].lstrip() if k + 1 < n else ""
        continues = bool(nxt) and nxt[0].islower()
        if len(s) < 80 and not END_PUNCT.search(s) and not continues:
            keep[k] = False
    spans = []
    for k, (a, b, line) in enumerate(lines):
        if not keep[k]:
            continue
        m = TITLE_PREFIX.match(line)
        if m and k <= 3 and m.end() < len(line):
            a += m.end()
        spans.append((a, b))
    return spans


def in_body(spans, start, end):
    return any(a <= start and end <= b for a, b in spans)


def body_text(text):
    """Тело для обучения: строки автора через перенос, служебные строки выкинуты."""
    return "\n".join(text[a:b] for a, b in body_spans(text))


def header_text(text):
    spans = body_spans(text)
    out, pos = [], 0
    for a, b in spans:
        out.append(text[pos:a])
        pos = b
    out.append(text[pos:])
    return "\n".join(x for x in out if x.strip())
