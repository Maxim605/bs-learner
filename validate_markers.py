"""Проверка маркеров на отложенных авторах.

Частота считается по авторам, а не по повторам внутри одного текста.
Точный тест Фишера для таблицы «есть слово / нет слова» × «высокий / низкий».
Отдельно — простой счётчик: сколько маркеров высокого полюса встретилось
у автора минус сколько маркеров низкого. Его точность сравнивается с
ответом «всегда больший класс».

Один и тот же набор текстов нельзя использовать и для отбора маркеров,
и для этой проверки.
"""
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from math import comb

from lexicon import stem_ru
from prepare_traits import WORD_RE, read_bytes


def read_markers(path):
    text = read_bytes(path)
    sample = text[:2000]
    delim = ";" if sample.count(";") >= sample.count(",") else ","
    rows = []
    for row in csv.DictReader(text.splitlines(), delimiter=delim):
        for key in ("mean_z_high", "mean_z_low", "mean_delta", "mean_z_delta"):
            row[key] = float(row[key])
        row["n_authors"] = int(row["n_authors"])
        rows.append(row)
    return rows


def read_confirm(path):
    authors = defaultdict(lambda: {"group": None, "stems": Counter(), "n_words": 0})
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            slot = authors[str(rec["author_id"])]
            slot["group"] = rec["group"]
            words = WORD_RE.findall(rec["text"])
            slot["n_words"] += len(words)
            for word in words:
                slot["stems"][stem_ru(word)] += 1
    return authors


def fisher_exact(a, b, c, d):
    """Двусторонний точный тест Фишера для таблицы [[a, b], [c, d]]."""
    r1, r2 = a + b, c + d
    c1 = a + c
    n = r1 + r2
    if n == 0 or min(r1, r2, c1, n - c1) == 0:
        return 1.0

    def prob(k):
        if k < 0 or k > r1 or c1 - k < 0 or c1 - k > r2:
            return 0.0
        return comb(r1, k) * comb(r2, c1 - k) / comb(n, c1)

    lo, hi = max(0, c1 - r2), min(c1, r1)
    observed = prob(a)
    total = sum(prob(k) for k in range(lo, hi + 1) if prob(k) <= observed * (1 + 1e-9) + 1e-15)
    return min(1.0, total)


def _sets(rows, k):
    strict_high = [r for r in rows if r["side"] == "high"]
    strict_low = [r for r in rows if r["side"] == "low"]
    ranked = sorted(rows, key=lambda r: r["mean_z_delta"])
    top_high = [r for r in reversed(ranked) if r["mean_z_delta"] > 0][:k]
    top_low = [r for r in ranked if r["mean_z_delta"] < 0][:k]
    return {"strict": (strict_high, strict_low), "topk": (top_high, top_low)}


def _frequency(markers, authors, expected_side):
    high = [a for a in authors.values() if a["group"] == "high"]
    low = [a for a in authors.values() if a["group"] == "low"]
    out = []
    for row in markers:
        stem = row["stem"]
        hp = sum(stem in a["stems"] for a in high)
        lp = sum(stem in a["stems"] for a in low)
        table = (hp, len(high) - hp, lp, len(low) - lp)
        p = fisher_exact(*table) if high and low else 1.0
        rate_h = hp / len(high) if high else 0.0
        rate_l = lp / len(low) if low else 0.0
        same_direction = (expected_side == "high" and rate_h > rate_l) or (
            expected_side == "low" and rate_l > rate_h)
        out.append({
            "stem": stem, "side": expected_side, "high_present": hp, "low_present": lp,
            "rate_high": rate_h, "rate_low": rate_l, "p": p,
            "replicated": bool(same_direction and p < 0.05),
            "direction_ok": bool(same_direction),
        })
    return out


def _classifier(high_rows, low_rows, authors):
    high_stems = {r["stem"] for r in high_rows}
    low_stems = {r["stem"] for r in low_rows}
    scores = {"high": [], "low": []}
    correct = ties = 0
    for info in authors.values():
        if info["group"] not in scores:
            continue
        stems = set(info["stems"])
        score = len(stems & high_stems) - len(stems & low_stems)
        scores[info["group"]].append(score)
        if score == 0:
            ties += 1
            continue
        pred = "high" if score > 0 else "low"
        correct += pred == info["group"]
    n = len(scores["high"]) + len(scores["low"])
    n_high, n_low = len(scores["high"]), len(scores["low"])
    majority = max(n_high, n_low) / n if n else 0.0
    return {
        "n": n,
        "n_high": n_high,
        "n_low": n_low,
        "accuracy": correct / n if n else 0.0,
        "ties": ties,
        "majority_baseline": majority,
        "mean_score_high": statistics.fmean(scores["high"]) if scores["high"] else None,
        "mean_score_low": statistics.fmean(scores["low"]) if scores["low"] else None,
    }


def evaluate(rows, authors, k=25):
    n_tests = 0
    report = {}
    for name, (high_rows, low_rows) in _sets(rows, k).items():
        freq = _frequency(high_rows, authors, "high") + _frequency(low_rows, authors, "low")
        n_tests = max(n_tests, len(freq))
        report[name] = {
            "markers_high": len(high_rows),
            "markers_low": len(low_rows),
            "direction_ok": sum(r["direction_ok"] for r in freq),
            "replicated_p05": sum(r["replicated"] for r in freq),
            "checked": len(freq),
            "classifier": _classifier(high_rows, low_rows, authors),
            "words": freq,
        }
    report["note"] = (
        "Порог 0.05 без поправки на число сравнений. "
        "Совпавшее направление частоты ещё не означает черту личности: "
        "это проверка, не выучил ли сдвиг модели тему или случайное слово."
    )
    report["comparisons"] = n_tests
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markers", required=True)
    ap.add_argument("--confirm", required=True)
    ap.add_argument("--out", default="validation.json")
    ap.add_argument("--top_k", type=int, default=25)
    args = ap.parse_args()
    rows = read_markers(args.markers)
    authors = read_confirm(args.confirm)
    if not authors:
        print("отложенных авторов нет, частотную проверку пропустить")
        report = {"confirm_authors": 0, "note": "confirm пуст"}
    else:
        report = evaluate(rows, authors, args.top_k)
        report["confirm_authors"] = len(authors)
        for name in ("strict", "topk"):
            block = report[name]
            clf = block["classifier"]
            print(f"{name}: маркеров high/low={block['markers_high']}/{block['markers_low']}, "
                  f"направление {block['direction_ok']}/{block['checked']}, "
                  f"p<0.05 и то же направление {block['replicated_p05']}, "
                  f"точность счётчика {clf['accuracy']:.3f} против базы {clf['majority_baseline']:.3f}")
        print(report["note"])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
