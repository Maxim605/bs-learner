"""Сравнение предразметки с экспертной разметкой и согласие двух экспертов.

Единицы сравнения (их фиксируют до подсчёта, разд. 11 методики):
  * слово считается предсказанным, только если само прошло порог (pred_colors).
    Служебное слово внутри склеенной фразы предсказанием не является;
  * спан: карточка совпала, если IoU >= --iou. Один экспертский спан
    засчитывается не больше одной карточке;
  * P@k делится на k, а не на число найденных карточек.

Запуск:
    python evaluate.py --pred result.jsonl --gold expert1.jsonl --color yellow
    python evaluate.py --gold expert1.jsonl --gold2 expert2.jsonl --color yellow
"""
import argparse
import json


def load_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return {str(r["id"]): r for r in map(json.loads, (line for line in f if line.strip()))}


def spans_of(rec, color):
    return [s for s in rec.get("spans", []) if s.get("color") == color]


def hit(w, spans):
    return any(w["start"] < s["end"] and s["start"] < w["end"] for s in spans)


def iou(a, b):
    inter = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = (a["end"] - a["start"]) + (b["end"] - b["start"]) - inter
    return inter / union if union else 0.0


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def cohen_kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def match_spans(cards, gold, iou_thr):
    """Жадное паросочетание: один спан эксперта — не больше одной карточки."""
    pairs = []
    for ci, c in enumerate(cards):
        for gi, s in enumerate(gold):
            value = iou(c, s)
            if value >= iou_thr:
                pairs.append((value, -ci, ci, gi))
    pairs.sort(reverse=True)
    used_c, used_g = set(), set()
    for _, _, ci, gi in pairs:
        if ci in used_c or gi in used_g:
            continue
        used_c.add(ci)
        used_g.add(gi)
    return used_c, used_g


def word_predicted(w, cards, color):
    if "pred_colors" in w:
        return color in w["pred_colors"]
    return hit(w, cards)


def cards_as_pred(records, color):
    """Спаны второго эксперта в том же виде, что карточки scoring.py."""
    out = {}
    for eid, rec in records.items():
        cards = []
        for s in spans_of(rec, color):
            cards.append({"start": s["start"], "end": s["end"], "score": 1.0, "color": color})
        out[eid] = {"id": eid, "words": rec.get("words", []), "cards": cards}
    return out


def eval_pred(pred, gold, color, iou_thr):
    wtp = wfp = wfn = 0
    stp = sfp = sfn = 0
    scored_cards = []
    missing = 0
    seen = set()
    for eid, it in pred.items():
        seen.add(eid)
        g = spans_of(gold.get(eid, {}), color)
        cards = [c for c in it.get("cards", []) if c.get("color") == color]
        used_c, used_g = match_spans(cards, g, iou_thr)
        for w in it.get("words", []):
            if not w.get("is_word", True):
                continue
            y, p = hit(w, g), word_predicted(w, cards, color)
            wtp += y and p
            wfp += (not y) and p
            wfn += y and (not p)
        stp += len(used_c)
        sfp += len(cards) - len(used_c)
        sfn += len(g) - len(used_g)
        for i, c in enumerate(cards):
            scored_cards.append((c.get("score", 0.0), i in used_c))
    for eid, rec in gold.items():
        if eid in seen:
            continue
        missing += 1
        sfn += len(spans_of(rec, color))
    out = {"слова": prf(wtp, wfp, wfn), "спаны": prf(stp, sfp, sfn),
           "эссе_только_в_эталоне": missing}
    scored_cards.sort(key=lambda x: -x[0])
    for k in (5, 10, 20):
        top = scored_cards[:k]
        out[f"P@{k}"] = sum(h for _, h in top) / k
    return out


def kappa_experts(g1, g2, color, words_by_id):
    """Только эссе, которые разметили оба эксперта и для которых есть границы слов.

    Эссе из --pred, которого нет у обоих экспертов, каппу не разбавляет.
    """
    a, b = [], []
    ids = [i for i in words_by_id if i in g1 and i in g2]
    for eid in ids:
        s1, s2 = spans_of(g1.get(eid, {}), color), spans_of(g2.get(eid, {}), color)
        for w in words_by_id[eid].get("words", []):
            if w.get("is_word", True):
                a.append(int(hit(w, s1)))
                b.append(int(hit(w, s2)))
    return cohen_kappa(a, b), len(ids)


def _print_result(res, color, unit_prefix=""):
    for unit in ("слова", "спаны"):
        p, r, f = res[unit]
        print(f"{color} / {unit_prefix}{unit}: P={p:.3f} R={r:.3f} F1={f:.3f}")
    print("precision@k:", {k: round(v, 3) for k, v in res.items() if k.startswith("P@")})
    missing = res.get("эссе_только_в_эталоне", 0)
    if missing:
        print(f"эссе только в эталоне (их спаны учтены как пропуски): {missing}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--gold2")
    ap.add_argument("--color", default="yellow")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    gold = load_jsonl(args.gold)
    if args.pred:
        pred = load_jsonl(args.pred)
        res = eval_pred(pred, gold, args.color, args.iou)
        _print_result(res, args.color)
    elif args.gold2:
        second = load_jsonl(args.gold2)
        res = eval_pred(cards_as_pred(second, args.color), gold, args.color, args.iou)
        _print_result(res, args.color, unit_prefix="согласие спанов ")
        print("каппа по словам не посчитана: для неё нужен --pred с границами слов")
    if args.gold2 and args.pred:
        kappa, n = kappa_experts(gold, load_jsonl(args.gold2), args.color, load_jsonl(args.pred))
        print(f"{args.color}: kappa экспертов (по словам, эссе={n}) = {kappa:.3f}")


if __name__ == "__main__":
    main()
