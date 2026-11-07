"""Сравнение нескольких прогонов разметки на эталоне и на правках эксперта.

Эталон (data/gold_holdout.jsonl): по цветам, только эссе эталона. Строгое
совпадение — IoU >= 0.5 (как evaluate.py), мягкое — хотя бы общий символ;
в обоих случаях один спан эталона засчитывается одной карточке.
Правки (data/review_additions.jsonl): то, что эксперт дописал к старой
разметке. Считается доля правок, которую задела карточка любого цвета.

    python compare_markup.py --run old=data/result.jsonl --run v2=data/markup_v2/result.jsonl
"""
import argparse
import json
import re

from essay_text import body_spans, in_body
from evaluate import eval_pred, load_jsonl, prf

COLORS = ("yellow", "violet", "blue", "red")
TASK_WORD = re.compile(r"^(кбм|инженер\w*|почему|хочу|стать)$", re.I)


def overlap_match(cards, gold):
    pairs = []
    for ci, c in enumerate(cards):
        for gi, g in enumerate(gold):
            inter = min(c["end"], g["end"]) - max(c["start"], g["start"])
            if inter > 0:
                pairs.append((inter, ci, gi))
    pairs.sort(reverse=True)
    uc, ug = set(), set()
    for _, ci, gi in pairs:
        if ci not in uc and gi not in ug:
            uc.add(ci)
            ug.add(gi)
    return uc, ug


def gold_metrics(pred, gold):
    pred = {k: v for k, v in pred.items() if k in gold}
    out = {}
    for color in COLORS:
        res = eval_pred(pred, gold, color, 0.5)
        tp = fp = fn = 0
        for eid, rec in gold.items():
            g = [s for s in rec["spans"] if s["color"] == color]
            cards = [c for c in pred.get(eid, {}).get("cards", []) if c["color"] == color]
            uc, ug = overlap_match(cards, g)
            tp += len(ug)
            fp += len(cards) - len(uc)
            fn += len(g) - len(ug)
        out[color] = {"strict": res["спаны"], "loose": prf(tp, fp, fn), "words": res["слова"],
                      "P@5": res["P@5"], "n_gold": sum(1 for r in gold.values() for s in r["spans"] if s["color"] == color),
                      "n_cards": sum(1 for it in pred.values() for c in it.get("cards", []) if c["color"] == color)}
    return out


def additions_recall(pred, adds):
    hit = strict = total = 0
    for eid, rec in adds.items():
        cards = pred.get(eid, {}).get("cards", [])
        for s in rec["spans"]:
            total += 1
            ov = [c for c in cards if c["start"] < s["end"] and s["start"] < c["end"]]
            hit += bool(ov)
            for c in ov:
                inter = min(c["end"], s["end"]) - max(c["start"], s["start"])
                union = max(c["end"], s["end"]) - min(c["start"], s["start"])
                if inter / union >= 0.5:
                    strict += 1
                    break
    return hit, strict, total


def volume(pred):
    cards = header = task = 0
    colored = words = 0
    for it in pred.values():
        text = it["text"]
        body = body_spans(text)
        for c in it.get("cards", []):
            cards += 1
            if not in_body(body, c["start"], c["end"]):
                header += 1
            q = re.findall(r"\w+", text[c["start"]:c["end"]])
            if q and all(TASK_WORD.match(w) for w in q):
                task += 1
        for w in it.get("words", []):
            if not w.get("is_word", True) or not in_body(body, w["start"], w["end"]):
                continue
            words += 1
            colored += any(c["start"] < w["end"] and w["start"] < c["end"] for c in it.get("cards", []))
    return {"cards": cards, "per_essay": cards / max(1, len(pred)), "in_header": header,
            "task_words_only": task, "colored_share": colored / max(1, words)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="имя=result.jsonl")
    ap.add_argument("--gold", default="data/gold_holdout.jsonl")
    ap.add_argument("--additions", default="data/review_additions.jsonl")
    ap.add_argument("--json_out")
    args = ap.parse_args()
    gold = load_jsonl(args.gold)
    adds = load_jsonl(args.additions)
    report = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        pred = load_jsonl(path)
        report[name] = {"gold": gold_metrics(pred, gold), "additions": additions_recall(pred, adds),
                        "volume": volume(pred)}

    names = list(report)
    print("| Цвет | Метрика | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for color in COLORS:
        for key, label in (("strict", "спаны F1, IoU≥0.5"), ("loose", "спаны P / R, пересечение")):
            cells = []
            for n in names:
                p, r, f = report[n]["gold"][color][key]
                cells.append(f"{f:.2f}" if key == "strict" else f"{p:.2f} / {r:.2f}")
            print(f"| {color} | {label} | " + " | ".join(cells) + " |")
        print(f"| {color} | карточек / спанов эталона | " + " | ".join(
            f"{report[n]['gold'][color]['n_cards']} / {report[n]['gold'][color]['n_gold']}" for n in names) + " |")
    print("| все | правки эксперта задеты | " + " | ".join(
        f"{report[n]['additions'][0]} из {report[n]['additions'][2]}" for n in names) + " |")
    print("| все | правки эксперта, IoU≥0.5 | " + " | ".join(
        f"{report[n]['additions'][1]} из {report[n]['additions'][2]}" for n in names) + " |")
    for key, label in (("cards", "карточек всего"), ("in_header", "карточек в шапке"),
                       ("task_words_only", "карточек только на словах темы"),
                       ("colored_share", "доля окрашенных слов тела")):
        fmt = (lambda v: f"{v:.0%}") if key == "colored_share" else (lambda v: f"{v}")
        print(f"| все | {label} | " + " | ".join(fmt(report[n]["volume"][key]) for n in names) + " |")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
