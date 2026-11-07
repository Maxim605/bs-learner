"""Разметка эссе по четырём цветам методики: синтаксис, морфология и MLM.

scoring.py красил отдельные слова, которые доменная модель знает лучше базовой,
то есть лексику темы («КБМ», «инженером»). Здесь единица — фраза, а цвет даёт
правило, которое отвечает на вопрос методики (п. 4.2):

  жёлтый   — контраст «не просто…, а…», образ в кавычках, образ: частое слово,
             которое доменная модель в этом контексте не ждёт;
  фиолетовый — ценностная лексика, ценностные формулы, перечень качеств;
  синий    — действие или опыт от первого лица;
  красный  — опечатка, рассогласование, предлог с чужим падежом, род глагола
             не совпадает с автором, расшифровка аббревиатуры расходится с
             остальными эссе, категоричность.

Шапку, заголовки и подпись разметка не видит (essay_text.py). Слова, которые
есть в половине эссе и больше, жёлтыми не становятся: это групповая норма задания.

    python markup_v2.py --essays data/essays.jsonl --oof models/mlm_essay_oof --out_dir data/markup_v2
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict

import pymorphy3
import torch
from natasha import Doc, MorphVocab, NewsEmbedding, NewsMorphTagger, NewsNERTagger, NewsSyntaxParser, Segmenter

from essay_text import body_spans, header_text
from lexicon import DEFAULT_IGNORE, IgnoreList, is_function_word
from scoring import EXPERT_FIELDS, DomainDiffScorer

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

ALPHA = re.compile(r"[А-Яа-яЁё]")
CONTENT_POS = {"NOUN", "ADJ", "VERB"}
CASE_NORM = {"gen2": "gent", "loc2": "loct", "acc2": "accs"}

CASE_NAMES = {"nomn": "именительный", "gent": "родительный", "datv": "дательный",
              "accs": "винительный", "ablt": "творительный", "loct": "предложный"}

PREP_CASES = {
    "к": {"datv"}, "ко": {"datv"}, "по": {"datv", "loct", "accs"},
    "на": {"accs", "loct"}, "в": {"accs", "loct"}, "во": {"accs", "loct"},
    "о": {"loct", "accs"}, "об": {"loct", "accs"}, "обо": {"loct", "accs"}, "при": {"loct"},
    "с": {"ablt", "gent", "accs"}, "со": {"ablt", "gent", "accs"},
    "перед": {"ablt"}, "над": {"ablt"}, "под": {"ablt", "accs"}, "за": {"ablt", "accs"},
    "между": {"ablt", "gent"},
    "для": {"gent"}, "без": {"gent"}, "из": {"gent"}, "от": {"gent"}, "до": {"gent"},
    "у": {"gent"}, "около": {"gent"}, "после": {"gent"}, "вокруг": {"gent"},
    "через": {"accs"}, "про": {"accs"}, "сквозь": {"accs"},
}

CONTRAST_OPEN = re.compile(r"\b[Нн]е\s+(?:просто|только|столько|лишь)\b|\b[Нн]е\s+как\b")
CONTRAST_TURN = re.compile(r"(?:,|\s—|\s–)\s*(?:а\s+скорее|а\s+как|а|но\s+и|но|это)\b|\s+(?:но\s+и|а)\s+")
QUOTE = re.compile(r"[«\"“]([^«»\"“”]{2,60})[»\"”]")
CATEGORICAL = [
    (re.compile(r"\bне\s+терп\w*", re.I), 2.0),
    (re.compile(r"\bцена\s+ошибки", re.I), 2.0),
    (re.compile(r"\bнесоизмеримо", re.I), 2.0),
    (re.compile(r"\bлюбой\s+ценой|\bлюбую\s+угрозу|\bне\s+имеет\s+аналогов", re.I), 1.8),
    (re.compile(r"\bидеальн\w+|\bбезупречн\w+|\bабсолютн\w+", re.I), 1.6),
    (re.compile(r"\b(?:никогда|всегда)\s+(?:\w+\s+){0,2}?(?:долж\w+|нужно|надо|буд\w+)\b", re.I), 1.0),
]

VALUE_LEMMAS = {
    "служение", "служить", "отечество", "родина", "польза", "долг", "честность", "честный",
    "гордиться", "гордость", "смысл", "призвание", "патриотизм", "достоинство",
}
VALUE_FORMULAS = [
    re.compile(p, re.I) for p in (
        r"\bсвязать\s+(?:свою\s+)?(?:жизнь|судьбу|карьеру)",
        r"\bпосвятить\s+себя",
        r"\b(?:внести|вносить|внёс|сделать)\s+(?:свой\s+|реальный\s+|весомый\s+)?вклад",
        r"\b(?:быть|стать|становиться)\s+частью\s+\w+(?:\s+\w+)?",
        r"\bпреодолевать\s+трудности|\bпреодолеть\s+трудности",
        r"\bприложить\s+(?:все\s+)?(?:свои\s+)?(?:усилия|силы)",
        r"\bхочу\s+быть\s+частью\s+\w+\s+\w+",
        r"\bна\s+переднем\s+крае",
    )
]
QUALITY_LEMMAS = {
    "упорство", "ответственность", "настойчивость", "терпение", "умение", "внимание",
    "внимательность", "усидчивость", "целеустремлённость", "целеустремленность", "дисциплина",
    "дисциплинированность", "трудолюбие", "любознательность", "аккуратность", "честность",
    "стрессоустойчивость", "склад", "самоотдача", "организованность", "креативность",
    "пунктуальность", "инициативность", "любовь", "интерес", "готовность", "способность",
}
ASPIRE_LEMMAS = {"хотеть", "стремиться", "мечтать", "планировать", "готовый", "надеяться"}
TASK_LEMMAS = {"инженер", "кбм", "конструктор", "предприятие", "бюро", "инженер-конструктор", "профессия"}

EXP_VERBS = {
    "участвовать", "собирать", "разбирать", "мастерить", "изучать", "заниматься", "посещать",
    "побывать", "делать", "создавать", "строить", "чертить", "программировать", "моделировать",
    "конструировать", "обучаться", "учиться", "работать", "выступать", "победить", "ходить",
    "ездить", "собрать", "разобрать", "сделать", "создать", "написать", "спроектировать",
    "напечатать", "паять", "увлекаться", "посетить", "пройти", "освоить", "осваивать",
    "разбираться", "ремонтировать", "чинить", "проектировать", "печатать", "читать", "узнать",
    "решать", "готовиться", "тренироваться",
}
NON_EXP_VERBS = {
    "хотеть", "стремиться", "мечтать", "планировать", "считать", "думать", "понимать", "понять",
    "знать", "верить", "видеть", "ценить", "осознавать", "осознать", "быть", "являться", "решить",
    "задуматься", "мочь", "уметь", "надеяться", "убедиться", "выбрать", "выбирать", "хотеться",
    "казаться", "звать", "уверить", "обладать", "стать", "становиться", "смочь",
    "начать", "начинать", "продолжать", "стараться",
}
EVENT_NOUNS = {"опыт", "экскурсия", "кружок", "олимпиада", "конкурс", "практика", "секция", "соревнование"}


# --- разбор -------------------------------------------------------------------

class NLP:
    def __init__(self):
        emb = NewsEmbedding()
        self.seg = Segmenter()
        self.tagger = NewsMorphTagger(emb)
        self.syntax = NewsSyntaxParser(emb)
        self.ner = NewsNERTagger(emb)
        self.vocab = MorphVocab()
        self.morph = pymorphy3.MorphAnalyzer()

    def parse(self, text):
        toks, sents = [], []
        for a, b in body_spans(text):
            doc = Doc(text[a:b])
            doc.segment(self.seg)
            doc.tag_morph(self.tagger)
            doc.parse_syntax(self.syntax)
            doc.tag_ner(self.ner)
            ents = [(a + sp.start, a + sp.stop, sp.type) for sp in doc.spans]
            for s in doc.sents:
                base, ids = len(toks), {}
                for t in s.tokens:
                    t.lemmatize(self.vocab)
                    ids[t.id] = len(toks)
                    start, end = a + t.start, a + t.stop
                    ent = next((ty for es, ee, ty in ents if es <= start and end <= ee), None)
                    toks.append({
                        "text": t.text, "start": start, "end": end,
                        "lemma": (t.lemma or t.text).lower().replace("ё", "е"),
                        "pos": t.pos, "feats": t.feats or {}, "head_id": t.head_id,
                        "rel": t.rel, "sent": len(sents), "ent": ent,
                    })
                for k in range(base, len(toks)):
                    toks[k]["head"] = ids.get(toks[k].pop("head_id"))
                sents.append((base, len(toks)))
        for t in toks:
            self._fix_verb(t)
        for k, t in enumerate(toks):
            t["i"], t["kids"] = k, []
        for t in toks:
            if t["head"] is not None:
                toks[t["head"]]["kids"].append(t["i"])
        return toks, sents

    def _fix_verb(self, t):
        """Теггер иногда делает личный глагол существительным («разбирался»)."""
        if t["pos"] == "VERB" or not ALPHA.search(t["text"]):
            return
        ps = [p for p in self.morph.parse(t["text"].lower()) if p.score > 0.01]
        if not ps or not all(p.tag.POS == "VERB" for p in ps):
            return
        tag = ps[0].tag
        feats = {"VerbForm": "Fin", "Mood": "Ind"}
        if tag.tense:
            feats["Tense"] = {"past": "Past", "pres": "Pres", "futr": "Fut"}[tag.tense]
        if tag.number:
            feats["Number"] = "Sing" if tag.number == "sing" else "Plur"
        if tag.gender:
            feats["Gender"] = {"masc": "Masc", "femn": "Fem", "neut": "Neut"}.get(tag.gender)
        if tag.person:
            feats["Person"] = tag.person[0]
        t["pos"], t["feats"] = "VERB", feats
        t["lemma"] = ps[0].normal_form.replace("ё", "е")

    def parses(self, word):
        return self.morph.parse(word)

    def known(self, word):
        return self.morph.word_is_known(word.lower())


def kids(toks, i, rels=None):
    return [k for k in toks[i]["kids"] if rels is None or toks[k]["rel"] in rels]


def span_of(toks, idxs):
    idxs = sorted(idxs)
    return toks[idxs[0]]["start"], toks[idxs[-1]]["end"]


def contiguous(toks, idxs, cap):
    """Непрерывный кусок одного предложения без краевой пунктуации."""
    idxs = sorted(set(idxs))
    lo, hi = idxs[0], idxs[-1]
    sent = toks[lo]["sent"]
    hi = max(k for k in range(lo, hi + 1) if toks[k]["sent"] == sent)
    while hi > lo and toks[hi]["pos"] == "PUNCT":
        hi -= 1
    while lo < hi and toks[lo]["pos"] == "PUNCT":
        lo += 1
    if hi - lo + 1 > cap:
        hi = lo + cap - 1
        while hi > lo and toks[hi]["pos"] in {"PUNCT", "ADP", "CCONJ"}:
            hi -= 1
    return list(range(lo, hi + 1))


def subtree(toks, i, skip=("punct", "advcl", "ccomp", "acl:relcl", "parataxis", "mark", "nsubj", "conj", "cc")):
    out, stack, seen = [], [i], {i}
    while stack:
        k = stack.pop()
        out.append(k)
        for c in toks[k]["kids"]:
            if toks[c]["rel"] not in skip and c not in seen and toks[c]["sent"] == toks[i]["sent"]:
                seen.add(c)
                stack.append(c)
    return out


def noun_phrase(toks, i):
    """Ядро с определениями, родительным дополнением и предлогом."""
    t = toks[i]
    core = i
    if t["pos"] == "ADJ" and t["head"] is not None and toks[t["head"]]["pos"] in {"NOUN", "PROPN"}:
        core = t["head"]
    members = {i, core}
    for k in kids(toks, core, {"amod", "det", "nummod", "flat", "flat:name"}):
        members.add(k)
    for k in kids(toks, core, {"nmod", "iobj", "obl"}):
        if toks[k]["pos"] in {"NOUN", "PROPN"} and 0 < k - core <= 3:
            members.add(k)
            members.update(kids(toks, k, {"amod", "case"}))
    if toks[core]["pos"] == "VERB":
        for k in kids(toks, core, {"obj", "iobj", "obl"}):
            if abs(k - core) <= 3:
                members.add(k)
                members.update(kids(toks, k, {"amod", "case", "det"}))
    else:
        members.update(kids(toks, core, {"case"}))
        h = toks[core]["head"]
        if toks[core]["rel"] == "nmod" and h is not None and toks[h]["pos"] == "NOUN" and abs(h - core) <= 2:
            members.add(h)
            members.update(kids(toks, h, {"amod"}))
        if toks[core]["rel"] in {"obj"} and h is not None and toks[h]["pos"] == "VERB" and abs(h - core) <= 2:
            members.add(h)
            for k in kids(toks, h, {"iobj", "obl"}):
                if 0 < k - core <= 2:
                    members.add(k)
                    members.update(kids(toks, k, {"amod", "det"}))
    return contiguous(toks, members, cap=6)


# --- кандидаты ----------------------------------------------------------------

def cand(color, code, start, end, score, reason, kind="", interp="", alt="", question=""):
    return {"color": color, "code": code, "start": start, "end": end, "score": score,
            "reason": reason, "type": kind, "interp": interp, "alt": alt, "question": question}


def body_iter(text):
    for a, b in body_spans(text):
        yield a, text[a:b]


def contrast_candidates(text):
    out = []
    for a, line in body_iter(text):
        for m in CONTRAST_OPEN.finditer(line):
            rest = line[m.end():]
            stop = re.search(r"[.!?;:]", rest)
            limit = stop.start() if stop else len(rest)
            turn = CONTRAST_TURN.search(rest[:limit])
            if turn:
                tail = rest[turn.end():limit]
                words = list(re.finditer(r"[\w\-«»\"]+", tail))
                end_off = turn.end()
                for n, w in enumerate(words[:6]):
                    gap = tail[(words[n - 1].end() if n else 0):w.start()]
                    if n and ("," in gap or "—" in gap):
                        break
                    if n >= 2 and w.group().lower() == "и":
                        break
                    end_off = turn.end() + w.end()
                left = rest[:turn.start()].strip(" ,—")
                right = rest[turn.end():end_off].strip()
            else:
                dash = re.search(r"\s[—–]\s|,", rest[:limit])
                end_off = dash.start() if dash else limit
                left, right = rest[:end_off].strip(), ""
            s, e = a + m.start(), a + m.end() + end_off
            q = f"Что для вас отличает «{right}» от «{left}»?" if right else \
                f"Чем, по-вашему, на самом деле является «{left}»?"
            out.append(cand(
                "yellow", "контраст", s, e, 3.0, "конструкция «не просто…, а…»",
                interp="Автор отталкивается от обычного понимания и называет своё",
                alt="стиль задания или шаблон сочинения, а не личная позиция", question=q))
    return out


def quote_candidates(text, toks):
    out = []
    for a, line in body_iter(text):
        for m in QUOTE.finditer(line):
            inner = m.group(1).strip()
            words = inner.split()
            if not 1 <= len(words) <= 5 or not inner[:1].islower():
                continue
            s, e = a + m.start(), a + m.end()
            if any(t["ent"] and s <= t["start"] < e for t in toks):
                continue
            out.append(cand(
                "yellow", "образ в кавычках", s, e, 2.5, "автор сам выделил выражение кавычками",
                interp="Автор отмечает выражение как особое, переносное или чужое",
                alt="цитата из материалов предприятия или задания",
                question=f"Что для вас значит «{inner}»?"))
    return out


def gender_of_author(text, nlp):
    head = header_text(text)
    low = head.lower() + " " + text[:400].lower()
    if re.search(r"выполнила|ученица|ученицы", low):
        return "femn"
    if re.search(r"выполнил\b|\bученик\b|\bученика\b", low):
        return "masc"
    m = re.search(r"[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+([А-ЯЁ][а-яё]+(?:вна|вич|чна|ична))", head)
    if m:
        return "femn" if m.group(1).endswith(("вна", "чна", "ична")) else "masc"
    names = re.findall(r"[А-ЯЁ][а-яё]{2,}", head)
    for w in names:
        if re.search(r"(ова|ева|ёва|ина|ская|цкая)$", w):
            return "femn"
        if re.search(r"(ов|ев|ёв|ин|ский|цкий)$", w):
            return "masc"
    for w in names:
        for p in nlp.parses(w):
            if "Name" in p.tag and "nomn" in p.tag and p.tag.gender in {"masc", "femn"}:
                return p.tag.gender
    return None


def _cases(nlp, word, pos=None):
    out = set()
    for p in nlp.parses(word):
        if pos and p.tag.POS not in pos:
            continue
        c = p.tag.case
        if c:
            out.add((CASE_NORM.get(c, c), p.tag.number, p.tag.gender))
    return out


def _agree(adj, noun):
    for ca, na, ga in adj:
        for cn, nn, gn in noun:
            if ca != cn or na != nn:
                continue
            if na == "plur" or ga is None or gn in {None, "ms-f"} or ga == gn:
                return True
    return False


def red_grammar_candidates(toks, nlp):
    out = []
    skip_feats = lambda t: t["ent"] or t["pos"] == "PROPN" or not ALPHA.search(t["text"]) or t["text"].isupper()
    for t in toks:
        h = t["head"]
        if h is None:
            continue
        hd = toks[h]
        if skip_feats(t) or skip_feats(hd) or not nlp.known(t["text"]) or not nlp.known(hd["text"]):
            continue
        between = all(toks[k]["pos"] in {"ADJ", "DET", "ADV"} for k in range(t["i"] + 1, h))
        follows_kak = t["i"] + 1 < len(toks) and toks[t["i"] + 1]["lemma"] == "как"
        if t["rel"] in {"amod", "det"} and t["pos"] in {"ADJ", "DET"} and hd["pos"] == "NOUN" \
                and 0 < h - t["i"] <= 2 and between and not follows_kak:
            adj = _cases(nlp, t["text"], {"ADJF", "PRTF", "NPRO"})
            noun = _cases(nlp, hd["text"], {"NOUN"})
            if adj and noun and not _agree(adj, noun):
                s, e = span_of(toks, [t["i"], h])
                out.append(cand(
                    "red", "рассогласование", s, e, 4.0,
                    f"«{t['text']}» и «{hd['text']}» не согласуются по роду, числу или падежу",
                    interp="Грамматический разрыв внутри словосочетания",
                    alt="опечатка, правка текста без вычитки, ошибка распознавания PDF",
                    question="Уточнить формулировку; сначала проверить редакторское объяснение"))
        if t["rel"] == "case" and t["pos"] == "ADP" and hd["pos"] in {"NOUN", "PRON"}:
            allowed = PREP_CASES.get(t["text"].lower())
            if not allowed or "Fixd" in str(nlp.parses(hd["text"])[0].tag):
                continue
            cases = {c for c, _, _ in _cases(nlp, hd["text"])}
            if cases and not cases & allowed:
                s, e = span_of(toks, range(t["i"], h + 1)) if h > t["i"] else span_of(toks, [t["i"]])
                out.append(cand(
                    "red", "предлог и падеж", s, e, 4.0,
                    f"после «{t['text']}» ожидается {' или '.join(CASE_NAMES.get(c, c) for c in sorted(allowed))} падеж, а «{hd['text']}» в другом падеже",
                    interp="Грамматический разрыв: предлог не управляет этой формой",
                    alt="опечатка или недоправленная фраза",
                    question="Уточнить формулировку; не оценивать как признак способностей"))
    return out


def red_gender_candidates(toks, gender):
    if gender is None:
        return []
    out = []
    for t in toks:
        if t["lemma"] != "я" or t["rel"] != "nsubj" or t["head"] is None:
            continue
        verbs = [t["head"]] + kids(toks, t["head"], {"conj"})
        for v in verbs:
            f = toks[v]["feats"]
            g = {"Masc": "masc", "Fem": "femn"}.get(f.get("Gender"))
            if f.get("Number") != "Sing" or g is None or g == gender:
                continue
            if toks[v]["pos"] == "VERB" and f.get("Tense") != "Past":
                continue
            if toks[v]["pos"] not in {"VERB", "ADJ"}:
                continue
            s, e = span_of(toks, [t["i"], v])
            who = "женского" if gender == "femn" else "мужского"
            out.append(cand(
                "red", "род автора", s, e, 4.0,
                f"по шапке автор {who} рода, а форма «{toks[v]['text']}» другого",
                interp="Несогласованность самопрезентации: форма глагола не совпадает с автором",
                alt="опечатка, текст по образцу, помощь при написании; не доказательство чужого авторства",
                question="Как шла работа над текстом: сами или по образцу?"))
    return out


def damerau(a, b):
    d = {(i, -1): i + 1 for i in range(-1, len(a) + 1)}
    for j in range(-1, len(b) + 1):
        d[(-1, j)] = j + 1
    for i in range(len(a)):
        for j in range(len(b)):
            cost = 0 if a[i] == b[j] else 1
            d[(i, j)] = min(d[(i - 1, j)] + 1, d[(i, j - 1)] + 1, d[(i - 1, j - 1)] + cost)
            if i and j and a[i] == b[j - 1] and a[i - 1] == b[j]:
                d[(i, j)] = min(d[(i, j)], d[(i - 2, j - 2)] + 1)
    return d[(len(a) - 1, len(b) - 1)]


def _compound(nlp, w):
    w = w.lower()
    for k in range(2, len(w) - 4):
        if nlp.known(w[k:]) and (k <= 6 or nlp.known(w[:k])):
            return True
    return False


class Suggester:
    """Исправление опечатки: MLM на месте слова, кандидат в расстоянии Дамерау-Левенштейна."""

    def __init__(self, scorer):
        self.tok = scorer.tok
        self.model = scorer.models["base"]
        self.device = scorer.device

    @torch.inference_mode()
    def suggest(self, text, start, end, k=400):
        left, right = text[max(0, start - 300):start], text[end:end + 300]
        enc = self.tok(left + self.tok.mask_token + right, return_tensors="pt", truncation=True, max_length=256)
        ids = enc["input_ids"][0].tolist()
        if self.tok.mask_token_id not in ids:
            return []
        pos = ids.index(self.tok.mask_token_id)
        logits = self.model(**{x: v.to(self.device) for x, v in enc.items()}).logits[0, pos]
        top = logits.topk(k).indices.tolist()
        return [w for w in self.tok.convert_ids_to_tokens(top) if w.isalpha() and not w.startswith("##")]


def red_spelling_candidates(text, toks, nlp, suggester, corpus_abbr):
    out = []
    for t in toks:
        w = t["text"]
        if not ALPHA.search(w) or len(w) < 3 or t["ent"] or re.search(r"[A-Za-z0-9\-]", w):
            continue
        if w.isupper():
            near = [a for a in corpus_abbr if a != w and len(a) == len(w) and damerau(a, w) == 1]
            if near and not nlp.known(w):
                out.append(cand(
                    "red", "опечатка", t["start"], t["end"], 5.0,
                    f"аббревиатура не встречается в других эссе; рядом «{near[0]}»",
                    interp="Опечатка в названии", alt="ошибка набора",
                    question="Проверить написание названия"))
            continue
        if w[0].isupper() and t["i"] and toks[t["i"] - 1]["sent"] == t["sent"]:
            continue
        if nlp.known(w) or _compound(nlp, w):
            continue
        low = w.lower()
        fixes = [s for s in suggester.suggest(text, t["start"], t["end"]) if damerau(s.lower(), low) <= (2 if len(low) < 9 else 3)]
        fix = fixes[0] if fixes else None
        out.append(cand(
            "red", "опечатка", t["start"], t["end"], 5.0 if fix else 3.5,
            f"слова нет в словаре{'; модель предлагает «' + fix + '»' if fix else ''}",
            interp="Вероятная опечатка" + (f" (ср. «{fix}»)" if fix else ""),
            alt="ошибка распознавания PDF или редкий термин",
            question="Проверить по исходному файлу; опечатка не оценивается как признак способностей"))
    return out


def expansions(text, abbr):
    """Слова перед «(ABBR)» или подряд идущие слова с теми же начальными буквами."""
    words = list(re.finditer(r"[А-Яа-яЁё]+", text))
    n = len(abbr)
    found = []
    for i in range(len(words) - n + 1):
        chunk = words[i:i + n]
        if all(c.group()[0].lower() == abbr[k].lower() for k, c in enumerate(chunk)) and \
                all(len(c.group()) > 2 for c in chunk):
            found.append((chunk[0].start(), chunk[-1].end(), tuple(c.group().lower()[:4] for c in chunk)))
    return found


def red_abbr_candidates(eid, text, essays, abbrs):
    out = []
    for abbr in abbrs:
        votes = Counter()
        for other_id, other in essays.items():
            for _, _, key in {e[2]: e for e in expansions(other, abbr)}.values():
                votes[key] += 1
        if not votes:
            continue
        main, n_main = votes.most_common(1)[0]
        if n_main < 3:
            continue
        for a, line in body_iter(text):
            for m in re.finditer(r"\(" + abbr + r"\)", line):
                before = line[:m.start()]
                exp = expansions(before[-80:], abbr)
                if not exp:
                    continue
                s, e, key = exp[-1]
                if key == main:
                    continue
                shift = a + len(before) - len(before[-80:])
                out.append(cand(
                    "red", "расшифровка расходится", shift + s, a + m.end(), 4.0,
                    f"в {n_main} эссе {abbr} расшифровано иначе",
                    interp="Несогласованность с предметом задания",
                    alt="автор знает другое значение аббревиатуры или ошибся",
                    question=f"Что вы знаете о {abbr} и его продукции?"))
    return out


def categorical_candidates(text):
    out = []
    for a, line in body_iter(text):
        for rx, score in CATEGORICAL:
            for m in rx.finditer(line):
                rest = line[m.end():]
                stop = re.search(r"[,.;:!?—–]|\s(?:а|но)\s", rest)
                end = m.end() + (stop.start() if stop else len(rest))
                words = line[m.start():end].split()
                if len(words) > 6:
                    end = m.start() + len(" ".join(words[:6]))
                out.append(cand(
                    "red", "категоричность", a + m.start(), a + end, score,
                    "категоричная формулировка",
                    interp="Сильное утверждение без оговорок; проверить, на чём оно основано",
                    alt="стиль жанра мотивационного эссе",
                    question="На каком собственном опыте основано это утверждение?"))
    return out


def violet_candidates(text, toks):
    out = []
    for t in toks:
        idiom = t["lemma"] == "польза" and t["i"] and toks[t["i"] - 1]["lemma"] == "в"
        if t["lemma"] in VALUE_LEMMAS and t["pos"] in {"NOUN", "VERB", "ADJ"} and not idiom:
            idxs = noun_phrase(toks, t["i"])
            s, e = span_of(toks, idxs)
            out.append(cand(
                "violet", "ценность", s, e, 2.2, f"ценностная лексика «{t['lemma']}»", kind="Убеждение / ценность",
                interp="Ценностное основание выбора", alt="лозунговая формула жанра",
                question="Как эта ценность проявлялась в ваших поступках?"))
        if t["lemma"] in QUALITY_LEMMAS and t["pos"] == "NOUN":
            conj = [k for k in kids(toks, t["i"], {"conj"}) if toks[k]["pos"] == "NOUN"]
            if len(conj) >= 1 and (len(conj) >= 2 or toks[conj[0]]["lemma"] in QUALITY_LEMMAS):
                idxs = subtree(toks, t["i"], skip=("punct", "advcl", "ccomp", "acl:relcl", "parataxis", "nsubj"))
                idxs = [k for k in idxs if not (toks[k]["rel"] == "conj" and toks[k]["pos"] == "VERB")]
                idxs = contiguous(toks, idxs, cap=18)
                s, e = span_of(toks, idxs)
                out.append(cand(
                    "violet", "перечень качеств", s, e, 2.0, "самохарактеристика списком качеств",
                    kind="Самохарактеристика",
                    interp="Заявленные качества без поведенческого подтверждения",
                    alt="перечень требований из описания профессии",
                    question="Приведите случай, когда проявилось одно из этих качеств"))
        if t["lemma"] in ASPIRE_LEMMAS:
            xs = kids(toks, t["i"], {"xcomp"})
            for x in xs:
                inner = subtree(toks, x)
                lemmas = {toks[k]["lemma"] for k in inner}
                if toks[x]["lemma"] in {"стать", "работать", "быть"} and lemmas & TASK_LEMMAS:
                    continue
                idxs = contiguous(toks, [t["i"]] + inner, cap=9)
                s, e = span_of(toks, idxs)
                out.append(cand(
                    "violet", "цель", s, e, 1.2, f"намерение «{t['text']}»", kind="Намерение",
                    interp="Цель или план, не свершившийся факт", alt="формула жанра",
                    question="Что вы уже делаете для этого?"))
    for a, line in body_iter(text):
        for rx in VALUE_FORMULAS:
            for m in rx.finditer(line):
                out.append(cand(
                    "violet", "ценностная формула", a + m.start(), a + m.end(), 1.8,
                    "устойчивая формула принадлежности или вклада", kind="Убеждение / ценность",
                    interp="Ценностная самопрезентация устойчивой формулой",
                    alt="шаблон мотивационного эссе",
                    question="Что конкретно вы под этим понимаете?"))
    return out


def blue_candidates(toks):
    out = []
    for t in toks:
        f = t["feats"]
        if t["pos"] != "VERB" or t["lemma"] in NON_EXP_VERBS:
            continue
        first = f.get("Person") == "1" and f.get("Number") == "Sing"
        subj = [k for k in kids(toks, t["i"], {"nsubj"})]
        if subj:
            first = toks[subj[0]]["lemma"] == "я"
        elif t["rel"] == "conj" and t["head"] is not None:
            hs = kids(toks, t["head"], {"nsubj"})
            first = first or bool(hs and toks[hs[0]]["lemma"] == "я")
        if t["lemma"] == "любить" and first:
            xs = kids(toks, t["i"], {"xcomp"})
            if xs:
                idxs = [t["i"]] + subj + sum((subtree(toks, x, skip=("punct", "advcl", "ccomp", "acl:relcl", "parataxis", "nsubj")) for x in xs), [])
                idxs = contiguous(toks, idxs, cap=18)
                s, e = span_of(toks, idxs)
                out.append(cand("blue", "занятие", s, e, 1.7, "привычное занятие от первого лица",
                                kind="Действие / личная практика", interp="Самоотчёт о любимом занятии",
                                alt="общая фраза без конкретного эпизода",
                                question="Что вы последнее сделали своими руками? Чем закончилось?"))
            continue
        if not first or f.get("VerbForm") != "Fin":
            continue
        past = f.get("Tense") == "Past"
        if not past and t["lemma"] not in EXP_VERBS:
            continue
        if t["rel"] == "conj" and t["head"] is not None and toks[t["head"]]["pos"] == "VERB" \
                and toks[t["head"]]["lemma"] not in NON_EXP_VERBS:
            continue
        idxs = [t["i"]] + subj + subtree(toks, t["i"])
        for c in kids(toks, t["i"], {"conj"}):
            if toks[c]["pos"] == "VERB" and toks[c]["lemma"] not in NON_EXP_VERBS:
                idxs += subtree(toks, c, skip=("punct", "advcl", "ccomp", "acl:relcl", "parataxis", "nsubj", "conj"))
                idxs += kids(toks, c, {"cc"})
        if len(idxs) < 2:
            continue
        idxs = contiguous(toks, idxs, cap=16)
        s, e = span_of(toks, idxs)
        score = 2.0 if (past and t["lemma"] in EXP_VERBS) else 1.6 if t["lemma"] in EXP_VERBS else 1.1
        out.append(cand("blue", "опыт" if past else "занятие", s, e, score,
                        "действие от первого лица" + (" в прошлом" if past else ""),
                        kind="Событие / опыт" if past else "Действие / личная практика",
                        interp="Названное действие: возможный источник мотивации",
                        alt="действие без результата или общее описание",
                        question="Когда это было, что именно вы делали и чем закончилось?"))
    for t in toks:
        h = t["head"]
        lived = h is not None and toks[h]["pos"] == "VERB" and toks[h]["feats"].get("Tense") == "Past" \
            and toks[h]["feats"].get("Person") != "3" and any(toks[k]["lemma"] == "я" for k in kids(toks, h, {"nsubj"}))
        if t["lemma"] in EVENT_NOUNS and t["pos"] == "NOUN" and lived:
            idxs = noun_phrase(toks, t["i"])
            idxs = contiguous(toks, idxs + [k for i in idxs for k in kids(toks, i, {"nmod", "amod", "case"})], cap=8)
            if len(idxs) < 2:
                continue
            s, e = span_of(toks, idxs)
            out.append(cand("blue", "событие", s, e, 1.3, f"упоминание опыта «{t['lemma']}»",
                            kind="Событие / опыт", interp="Названный эпизод или опыт",
                            alt="общее упоминание без участия автора",
                            question="Расскажите подробнее: что это было и какова ваша роль?"))
    return out


# --- образы: MLM ----------------------------------------------------------------

def mlm_words(scorer, text, names):
    words, rows = [], []
    for a, b in body_spans(text):
        part, part_rows = scorer._fragment(text[a:b], a)
        shift = len(words)
        words.extend(part)
        for ids, q in part_rows:
            rows.append((ids, [(k + shift, p, tg) for k, p, tg in q]))
    for name in names:
        acc = defaultdict(list)
        for key, lp, _ in scorer._run(scorer.models[name], rows):
            acc[key].append(lp)
        for key, v in acc.items():
            words[key]["lp"][name] = sum(v) / len(v)
    return words


def attach_lp(toks, words, names):
    j = 0
    for t in toks:
        vals = defaultdict(list)
        while j < len(words) and words[j]["end"] <= t["start"]:
            j += 1
        k = j
        while k < len(words) and words[k]["start"] < t["end"]:
            for n in names:
                if n in words[k]["lp"]:
                    vals[n].append(words[k]["lp"][n])
            k += 1
        t["lp"] = {n: sum(v) / len(v) for n, v in vals.items() if v}


def freq_of(word):
    if zipf_frequency is None:
        return None
    return zipf_frequency(word.lower(), "ru")


def image_features(essays_toks, df, n_essays, ignore, nlp, model_key):
    """Остаток log P после поправки на частотность слова в языке."""
    rows = []
    for eid, toks in essays_toks.items():
        for t in toks:
            if t["pos"] not in CONTENT_POS or t["ent"] or len(t["text"]) < 3 or not ALPHA.search(t["text"]):
                continue
            key = model_key(eid)
            if key not in t.get("lp", {}) or t["text"] in ignore or is_function_word(t["text"]):
                continue
            z = freq_of(t["text"])
            if z is None or z <= 0 or not nlp.known(t["text"]):
                continue
            rows.append((eid, t, z, t["lp"][key]))
    if len(rows) < 10:
        return {}
    xs, ys = [r[2] for r in rows], [r[3] for r in rows]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-9, sum((x - mx) ** 2 for x in xs))
    res = [y - (my + beta * (x - mx)) for x, y in zip(xs, ys)]
    med = statistics.median(res)
    mad = statistics.median(abs(r - med) for r in res) * 1.4826 or 1.0
    out = defaultdict(list)
    for (eid, t, z, _), r in zip(rows, res):
        surprise = (med - r) / mad
        common = df.get(t["lemma"], 0) / n_essays >= 0.5
        if z >= 3.0 and surprise >= 1.5 and not common and t["lemma"] not in TASK_LEMMAS:
            out[eid].append((t, surprise, z))
    return out


def image_candidates(toks, hits):
    out = []
    for t, surprise, z in hits:
        idxs = noun_phrase(toks, t["i"])
        if len(idxs) < 2 and t["pos"] != "NOUN":
            continue
        s, e = span_of(toks, idxs)
        phrase = " ".join(toks[k]["text"] for k in idxs)
        out.append(cand(
            "yellow", "образ", s, e, min(2.4, 1.0 + surprise / 2),
            f"частое слово «{t['text']}» (zipf {z:.1f}) неожиданно в этом контексте: {surprise:+.1f}",
            interp="Возможная метафора или нестандартное сочетание",
            alt="редкий для модели, но обычный для автора оборот",
            question=f"Что вы имели в виду под «{phrase}»?"))
    return out


# --- сборка карточек ----------------------------------------------------------

QUOTA = {"yellow": 6, "violet": 5, "blue": 4}
MAX_IMAGES = 3
ERROR_CODES = {"опечатка", "рассогласование", "предлог и падеж"}
RED_QUOTA = {"категоричность": 2}


def overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def iou(a, b):
    inter = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    return inter / ((a["end"] - a["start"]) + (b["end"] - b["start"]) - inter or 1)


def select(cands, body_chars):
    """Внутри цвета пересечения склеиваются в лучший; квота по цвету и длине эссе."""
    chosen = []
    by_color = defaultdict(list)
    for c in sorted(cands, key=lambda c: -c["score"]):
        by_color[c["color"]].append(c)
    for color, cs in by_color.items():
        kept, used = [], Counter()
        quota = QUOTA.get(color)
        if quota:
            quota = max(2, min(quota, round(quota * body_chars / 1800)))
        for c in cs:
            twin = next((k for k in kept if overlap(k, c)), None)
            if twin:
                if c["code"] not in twin["extra"] and c["code"] != twin["code"]:
                    twin["extra"].append(c["code"])
                continue
            if color == "red" and used[c["code"]] >= RED_QUOTA.get(c["code"], 99):
                continue
            if quota and len(kept) >= quota:
                continue
            c = dict(c, extra=[])
            kept.append(c)
            used[c["code"]] += 1
        chosen += kept
    final = []
    for c in sorted(chosen, key=lambda c: -c["score"]):
        twin = next((k for k in final if k["color"] != c["color"] and iou(k, c) >= 0.8), None)
        if twin:
            twin["extra"].append(f"{c['color']}: {c['code']}")
            continue
        final.append(c)
    return sorted(final, key=lambda c: c["start"])


def sentence_of(text, s, e):
    a = max(text.rfind(ch, 0, s) for ch in ".!?\n") + 1
    ends = [x for x in (text.find(ch, e) for ch in ".!?\n") if x >= 0]
    b = min(ends) + 1 if ends else len(text)
    return text[a:b].strip()


def to_cards(eid, text, chosen):
    cards = []
    for n, c in enumerate(chosen, 1):
        words = len(re.findall(r"\w+", text[c["start"]:c["end"]]))
        cards.append({
            "card_id": f"{eid}#{n}", "start": c["start"], "end": c["end"],
            "position": f"{c['start']}-{c['end']}", "quote": text[c["start"]:c["end"]],
            "context": sentence_of(text, c["start"], c["end"]),
            "level": "сочетание" if words > 1 else "слово",
            "color": c["color"], "code": c["code"], "reasons": [c["reason"]],
            "extra_codes": c["extra"], "score": round(c["score"], 3),
            "type": c["type"], "interp": c["interp"], "alt": c["alt"], "question": c["question"],
        })
    return cards


def write_cards_csv(items, path):
    cols = ["ID_фрагмента", "позиция", "цитата", "контекст", "уровень", "цвет",
            "код", "причина", "доп_коды", "score"] + EXPERT_FIELDS
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(cols)
        for it in items:
            for k in it["cards"]:
                wr.writerow([
                    k["card_id"], k["position"], k["quote"], k["context"], k["level"], k["color"],
                    k["code"], "; ".join(k["reasons"]), "; ".join(k["extra_codes"]), f"{k['score']:.2f}",
                    "", k["type"], k["interp"], k["alt"], "", k["question"],
                ])


def load_essays(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["id"])] = r["text"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essays", default="data/essays.jsonl")
    ap.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--oof", default="models/mlm_essay_oof", help="каталог train_domain_oof.py")
    ap.add_argument("--domain", help="одна доменная модель вместо фолдов")
    ap.add_argument("--images", action="store_true",
                    help="жёлтый «образ» по log P; на эталоне снижал точность жёлтого, поэтому выключен")
    ap.add_argument("--image_model", choices=("domain", "base"), default="domain")
    ap.add_argument("--no_mlm", action="store_true", help="только правила, без образов и подсказок опечаток")
    ap.add_argument("--out_dir", default="data/markup_v2")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--device", default="cpu",
                    help="xpu не подходит: батч подсчёта с паддингом роняет Level Zero на Arc 140T")
    ap.add_argument("--lp_cache", default="data/markup_v2_lp_cache.json",
                    help="log P слов по эссе и модели, чтобы не пересчитывать MLM при правке правил")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    essays = load_essays(args.essays)
    nlp = NLP()
    parsed = {eid: nlp.parse(text) for eid, text in essays.items()}
    print(f"разобрано эссе: {len(parsed)}", flush=True)

    df = Counter()
    for toks, _ in parsed.values():
        df.update({t["lemma"] for t in toks})
    abbrs = Counter()
    for eid, text in essays.items():
        abbrs.update(set(re.findall(r"\b[А-ЯЁ]{3,5}\b", " ".join(text[a:b] for a, b in body_spans(text)))))
    corpus_abbr = [a for a, n in abbrs.items() if n >= 3]
    ignore = IgnoreList(list(DEFAULT_IGNORE))

    scorer = suggester = None
    model_key = lambda eid: "domain"
    if not args.no_mlm:
        if args.image_model == "base" or not args.images:
            domains = {}
            model_key = lambda eid: "base"
        elif args.domain:
            domains = {"domain": args.domain}
        else:
            with open(os.path.join(args.oof, "folds.json"), encoding="utf-8") as f:
                folds = json.load(f)["folds"]
            domains = {f"fold{k}": os.path.join(args.oof, f"fold{k}") for k in sorted(set(folds.values()))}
            model_key = lambda eid: f"fold{folds[eid]}"
        scorer = DomainDiffScorer(args.base, domains, device=args.device, max_len=args.max_len, batch_size=32)
        suggester = Suggester(scorer)
        paths = dict(domains, base=args.base)
        cache = {}
        if args.lp_cache and os.path.exists(args.lp_cache):
            with open(args.lp_cache, encoding="utf-8") as f:
                cache = json.load(f)
        for n, (eid, text) in enumerate(essays.items(), 1):
            toks = parsed[eid][0]
            names = ["base"] + ([model_key(eid)] if model_key(eid) != "base" else [])
            keys = {nm: f"{eid}|{paths[nm]}|{args.max_len}" for nm in names}
            todo = [nm for nm in names if keys[nm] not in cache or len(cache[keys[nm]]) != len(toks)]
            if todo:
                attach_lp(toks, mlm_words(scorer, text, todo), todo)
                for nm in todo:
                    cache[keys[nm]] = [t["lp"].get(nm) for t in toks]
            for k, t in enumerate(toks):
                t["lp"] = {nm: cache[keys[nm]][k] for nm in names if cache[keys[nm]][k] is not None}
            if n % 5 == 0 or n == len(essays):
                print(f"MLM {n}/{len(essays)}", flush=True)
        if args.lp_cache:
            with open(args.lp_cache, "w", encoding="utf-8") as f:
                json.dump(cache, f)

    hits = {}
    if scorer is not None and args.images:
        hits = image_features({e: p[0] for e, p in parsed.items()}, df, len(essays), ignore, nlp, model_key)

    items = []
    for eid, text in essays.items():
        toks, _ = parsed[eid]
        cands = []
        cands += contrast_candidates(text)
        cands += quote_candidates(text, toks)
        cands += image_candidates(toks, hits.get(eid, []))
        cands += violet_candidates(text, toks)
        cands += blue_candidates(toks)
        cands += red_grammar_candidates(toks, nlp)
        cands += red_gender_candidates(toks, gender_of_author(text, nlp))
        if suggester is not None:
            cands += red_spelling_candidates(text, toks, nlp, suggester, corpus_abbr)
        cands += red_abbr_candidates(eid, text, essays, corpus_abbr)
        cands += categorical_candidates(text)
        errors = [c for c in cands if c["code"] in ERROR_CODES]
        images = sorted((c for c in cands if c["code"] == "образ" and not any(overlap(c, e) for e in errors)),
                        key=lambda c: -c["score"])[:MAX_IMAGES]
        cands = [c for c in cands if c["code"] != "образ"] + images
        body_chars = sum(b - a for a, b in body_spans(text))
        chosen = select(cands, body_chars)
        words = [{"text": t["text"], "start": t["start"], "end": t["end"],
                  "is_word": bool(ALPHA.search(t["text"]) or t["text"].isalnum())} for t in toks]
        items.append({"id": eid, "text": text, "words": words, "cards": to_cards(eid, text, chosen),
                      "n_candidates": len(cands)})

    with open(os.path.join(args.out_dir, "result.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    write_cards_csv(items, os.path.join(args.out_dir, "cards.csv"))
    by = Counter(c["color"] for it in items for c in it["cards"])
    print(f"эссе={len(items)} карточек={sum(by.values())} {dict(by)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
