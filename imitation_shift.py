"""Парная валидация сдвига log P при имитации стиля.

Каждая строка scored-jsonl — один сегмент текста::
    {"author_id": str, "group": str, "kind": "natural"/"as_female"/...,
     "text": str, "words": [{"text": str, "lp": {"female": float, ...}}, ...]}

Сдвиг текста — средняя разница log P двух полюсов по.content-словам.
Проверка парная: имитацию сравниваем с естественным текстом ТОГО ЖЕ
автора, поэтому различие между авторами в базовом уровне не мешает.
"""
import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict

_WORD_RE = re.compile(r"\w", re.UNICODE)

# Синонимы направлений: «younger» — это полюс «young», «as_male» — «male».
_KIND_ALIASES = {
    "younger": "young",
    "older": "old",
    "feminine": "female",
    "masculine": "male",
}

TRAITS = {
    "gender": {
        "pole_a": "female",
        "pole_b": "male",
        "imitation_kinds": ["as_female", "as_male"],
        "natural_kind": "natural",
        "control_kind": "style_only",
    },
    "age": {
        "pole_a": "young",
        "pole_b": "old",
        "imitation_kinds": ["younger", "older"],
        "natural_kind": "natural",
        "control_kind": None,
    },
}


def score_text_shift(record, pole_a, pole_b, min_words=1):
    """Среднее lp[pole_a] - lp[pole_b] по подходящим словам текста.

    Возвращает None, если подходящих слов меньше min_words (в том числе
    для пустой или очень короткой записи). Слова без обоих полюсов,
    пунктуация и не-слова пропускаются. Функция чистая: запись не меняется.
    """
    if not isinstance(record, dict):
        return None
    words = record.get("words") or []
    if not isinstance(words, (list, tuple)):
        return None
    values = []
    for word in words:
        if not isinstance(word, dict):
            continue
        if "is_word" in word:
            if not word["is_word"]:
                continue
        elif not _WORD_RE.search(str(word.get("text") or "")):
            continue
        lp = word.get("lp") or {}
        if pole_a not in lp or pole_b not in lp:
            continue
        try:
            a, b = float(lp[pole_a]), float(lp[pole_b])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        values.append(a - b)
    if len(values) < max(1, min_words):
        return None
    return math.fsum(values) / len(values)


def _expected_sign(kind, pole_a, pole_b):
    """+1, если имитация направлена к pole_a, -1 — если к pole_b."""
    name = str(kind).strip().lower()
    if name.startswith("as_"):
        name = name[3:]
    name = _KIND_ALIASES.get(name, name)
    if name == str(pole_a).lower():
        return 1
    if name == str(pole_b).lower():
        return -1
    # Неизвестный вид имитации считаем направленным к pole_a.
    return 1


def _sign_test_p(positive, negative):
    """Двусторонний точный биномиальный тест знаков при p = 0.5."""
    n = positive + negative
    if n == 0:
        return 1.0
    tail = min(positive, negative)
    p = 2.0 * math.fsum(math.comb(n, k) for k in range(tail + 1)) / (2 ** n)
    return min(1.0, p)


def _summarize(deltas, seed, n_permutations):
    values = [float(d) for d in deltas if d is not None and math.isfinite(d)]
    if not values:
        return {
            "mean": None, "median": None, "mean_abs": 0.0,
            "fraction": 0.0, "sign_test_p": 1.0, "permutation_p": 1.0,
        }
    mean = math.fsum(values) / len(values)
    positive = sum(1 for value in values if value > 0)
    negative = sum(1 for value in values if value < 0)
    # Знакоперестановка уровня автора: при нулевой гипотезе каждый
    # авторский дельта одинаково вероятно + или -.
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        total = math.fsum(value if rng.random() < 0.5 else -value for value in values)
        if abs(total / len(values)) >= abs(mean) - 1e-12:
            extreme += 1
    return {
        "mean": mean,
        "median": statistics.median(values),
        "mean_abs": math.fsum(abs(value) for value in values) / len(values),
        "fraction": positive / (positive + negative) if positive + negative else 0.0,
        "sign_test_p": _sign_test_p(positive, negative),
        "permutation_p": (extreme + 1) / (n_permutations + 1),
    }


def paired_report(records, pole_a, pole_b, imitation_kinds, natural_kind="natural",
                  control_kind=None, min_words=10, seed=7, n_permutations=2000):
    """Парный отчёт: сдвиг имитации относительно естественного текста автора.

    Дельта каждого автора = среднее по его текстам имитации знако-ориентированной
    разницы shift(имитация) - shift(естественный). Знак Orientруется так, чтобы
    сдвиг к pole_a был положительным и для «as_female», и для «as_male».
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for record in records or []:
        if not isinstance(record, dict):
            continue
        author = record.get("author_id")
        kind = record.get("kind")
        if author is None or kind is None:
            continue
        grouped[str(author)][kind].append(record)

    imitation_deltas = []
    control_deltas = []
    for author, kinds in grouped.items():
        natural = [
            shift for record in kinds.get(natural_kind, [])
            if (shift := score_text_shift(record, pole_a, pole_b, min_words)) is not None
        ]
        if not natural:
            continue
        baseline = math.fsum(natural) / len(natural)

        signed = []
        for kind in imitation_kinds:
            sign = _expected_sign(kind, pole_a, pole_b)
            for record in kinds.get(kind, []):
                shift = score_text_shift(record, pole_a, pole_b, min_words)
                if shift is not None:
                    signed.append(sign * (shift - baseline))
        if signed:
            imitation_deltas.append(math.fsum(signed) / len(signed))

        if control_kind is not None:
            control = [
                shift - baseline
                for record in kinds.get(control_kind, [])
                if (shift := score_text_shift(record, pole_a, pole_b, min_words)) is not None
            ]
            if control:
                control_deltas.append(math.fsum(control) / len(control))

    stats = _summarize(imitation_deltas, seed, n_permutations)
    report = {
        "pole_a": pole_a,
        "pole_b": pole_b,
        "imitation_kinds": list(imitation_kinds),
        "natural_kind": natural_kind,
        "min_words": min_words,
        "n_authors": len(imitation_deltas),
        "mean_delta": stats["mean"],
        "median_delta": stats["median"],
        "mean_abs_delta": stats["mean_abs"],
        "fraction_expected_sign": stats["fraction"],
        "sign_test_p": stats["sign_test_p"],
        "permutation_p": stats["permutation_p"],
        "control": None,
        "control_shift_weaker": None,
    }
    if control_kind is not None:
        control_stats = _summarize(control_deltas, seed, n_permutations)
        report["control"] = {
            "kind": control_kind,
            "n_authors": len(control_deltas),
            "mean_delta": control_stats["mean"],
            "median_delta": control_stats["median"],
            "mean_abs_delta": control_stats["mean_abs"],
            "fraction_positive": control_stats["fraction"],
            "sign_test_p": control_stats["sign_test_p"],
        }
        report["control_shift_weaker"] = (
            bool(stats["mean_abs"] > control_stats["mean_abs"])
            if imitation_deltas and control_deltas else None
        )
    return report


def read_jsonl(path):
    """Читает scored-jsonl, пропуская пустые строки."""
    records = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", required=True, help="scored jsonl: по строке на текст")
    parser.add_argument("--trait", required=True, choices=sorted(TRAITS))
    parser.add_argument("--out", required=True, help="куда записать report.json")
    args = parser.parse_args(argv)

    report = paired_report(read_jsonl(args.scored), **TRAITS[args.trait])
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        f"authors={report['n_authors']} mean_delta={report['mean_delta']} "
        f"sign_p={report['sign_test_p']} perm_p={report['permutation_p']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
