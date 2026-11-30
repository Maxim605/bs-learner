"""Наводящая теоретическая валидация межгрупповых маркеров.

Сравнивает частоту категорий LIWC-подобных словарей (см. ``theory_lexicons``)
в списке маркеров и в контрольном списке, подобранном по длине основы и
частоте в фоновом корпусе. Это не измерение пола, возраста или личности:
 реконструированные категории дают лишь наводящий сигнал.

Запуск из командной строки::

    python evaluate_theory.py --markers markers.csv --background bg.json \
        --trait age --side old --out report.json
"""
import argparse
import bisect
import csv
import json
import math
import random
from collections import defaultdict

from theory_lexicons import CATEGORIES, category_of

NOTE = (
    "Результат наводящий: категории реконструированы по описаниям LIWC, "
    "а не по валидизированной русской норме; это не измерение пола, возраста или личности."
)

# Ожидаемые направления для известных полюсов. Неизвестная метка означает,
# что проверяются все категории соответствующей черты.
_EXPECTED = {
    ("gender", "female"): {"social_words", "psychological_processes", "pronouns"},
    ("gender", "male"): {"objects_impersonal", "function_words"},
    ("age", "young"): {"first_person_singular", "negative_emotion", "future_tense"},
    ("age", "old"): {"positive_emotion", "past_tense", "insight"},
}
_EXPECTED_ALIASES = {
    "women": "female", "woman": "female", "girl": "female",
    "men": "male", "man": "male", "boy": "male",
    "younger": "young", "young_women": "young",
    "older": "old", "elder": "old",
}


def expected_categories(trait, side=None):
    """Категории, которые гипотетически связаны с полюсом ``side``."""
    available = set(CATEGORIES.get(trait, {}))
    if side is None:
        return available
    name = str(side).strip().lower()
    name = _EXPECTED_ALIASES.get(name, name)
    known = _EXPECTED.get((trait, name))
    if known is None:
        return set(available)
    return set(known) & available


def benjamini_hochberg(pvalues):
    """Поправка Бенджамини-Хохберга: список p -> список q той же длины."""
    values = list(pvalues)
    n = len(values)
    if n == 0:
        return []
    ranked = sorted(range(n), key=lambda i: values[i])
    adjusted = [0.0] * n
    previous = 1.0
    for rank in range(n, 0, -1):
        index = ranked[rank - 1]
        value = values[index] * n / rank
        previous = min(previous, value)
        adjusted[index] = min(1.0, previous)
    return adjusted


def fisher_exact(a, b, c, d):
    """Двусторонний точный тест Фишера для таблицы [[a, b], [c, d]]."""
    row1, row2 = a + b, c + d
    col1 = a + c
    total = row1 + row2
    if total == 0 or row1 == 0 or row2 == 0 or col1 == 0 or col1 == total:
        return 1.0
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    if lo > hi:
        return 1.0
    denominator = math.comb(total, row1)

    def weight(x):
        # Вероятность таблицы с a == x пропорциональна числу сочетаний.
        return math.comb(col1, x) * math.comb(total - col1, row1 - x)

    observed = weight(a)
    extreme = sum(weight(x) for x in range(lo, hi + 1) if weight(x) <= observed)
    return min(1.0, extreme / denominator)


def length_bucket(stem):
    """Группа по длине основы: соседние длины попадают в одну корзину."""
    size = len(str(stem))
    return 0 if size == 0 else (size - 1) // 2


def frequency_decile(count, background):
    """Дециль частоты основы в фоновом корпусе (0 -- самый редкий)."""
    if not background:
        return 0
    values = sorted(float(v) for v in background.values())
    rank = bisect.bisect_right(values, float(count))
    return max(0, min(9, (rank * 10 - 1) // len(values)))


def match_control(markers, background, marker_counts=None, seed=7):
    """Подбирает контроль по корзине длины и децилю частоты.

    ``marker_counts`` позволяет передать частоты самих маркеров, если они
    считаются по другой выборке; по умолчанию берутся из ``background``.
    """
    background = dict(background or {})
    if not background:
        return []
    pools = defaultdict(list)
    for stem in background:
        key = (length_bucket(stem), frequency_decile(background[stem], background))
        pools[key].append(stem)

    rng = random.Random(seed)
    used = set()
    control = []
    counts = marker_counts or {}
    for marker in markers:
        stem = str(marker)
        count = counts.get(stem, background.get(stem, 0))
        key = (length_bucket(stem), frequency_decile(count, background))
        candidates = [item for item in pools.get(key, []) if item not in used and item != stem]
        if not candidates:
            # В крошечном фоне пары «длина+дециль» может не найтись кроме
            # самой основы; тогда разрешаем её же как контроль, чтобы
            # сохранить точное совпадение корзин.
            candidates = [item for item in pools.get(key, []) if item not in used]
        if not candidates:
            candidates = [
                item for bucket, items in pools.items() if bucket[0] == key[0]
                for item in items if item not in used and item != stem
            ]
        if not candidates:
            candidates = [item for item in background if item not in used and item != stem]
        if not candidates:
            return []
        chosen = rng.choice(candidates)
        used.add(chosen)
        control.append(chosen)
    return control


def evaluate_categories(markers, control, trait, side=None, alpha=0.05):
    """Сравнивает частоты категорий в маркерах и в контрольном списке."""
    markers = list(markers or [])
    control = list(control or [])
    tests = []
    for category in CATEGORIES.get(trait, {}):
        observed = sum(1 for stem in markers if category in category_of(stem, trait=trait))
        control_hits = sum(1 for stem in control if category in category_of(stem, trait=trait))
        expected = (
            control_hits * len(markers) / len(control) if control else 0.0
        )
        p = fisher_exact(observed, len(markers) - observed,
                         control_hits, len(control) - control_hits)
        tests.append((category, observed, control_hits, expected, p))
    qvalues = benjamini_hochberg([item[4] for item in tests])
    categories = {}
    for (category, observed, control_hits, expected, p), q in zip(tests, qvalues):
        categories[category] = {
            "observed": observed,
            "control": control_hits,
            "expected": expected,
            "p": p,
            "q": q,
            "enriched": bool(observed > expected and p < alpha and q < alpha),
        }
    return {
        "trait": trait,
        "side": side,
        "n_markers": len(markers),
        "n_control": len(control),
        "expected_categories": sorted(expected_categories(trait, side)),
        "categories": categories,
        "note": NOTE,
    }


def evaluate_rows(rows, background, trait, side, seed=7, alpha=0.05):
    """Фильтрует строки маркеров по полюсу и строит отчёт с контролем."""
    selected = [
        row for row in (rows or [])
        if isinstance(row, dict) and str(row.get("side")) == str(side)
    ]
    markers = [str(row.get("stem")) for row in selected if row.get("stem")]
    counts = {}
    for row in selected:
        stem = str(row.get("stem"))
        if not stem:
            continue
        try:
            counts[stem] = float(row.get("n_tokens", background.get(stem, 0)))
        except (TypeError, ValueError):
            counts[stem] = float(background.get(stem, 0))
    control = match_control(markers, background, counts, seed=seed)
    report = evaluate_categories(markers, control, trait, side, alpha=alpha)
    report["n_tokens"] = math.fsum(counts.values())
    report["seed"] = seed
    return report


def read_markers(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter=";")]


def read_background(path):
    with open(path, encoding="utf-8-sig") as handle:
        return json.load(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markers", required=True, help="CSV со столбцами stem;side;n_tokens")
    parser.add_argument("--background", required=True, help="JSON с частотами основ")
    parser.add_argument("--trait", required=True, choices=sorted(CATEGORIES))
    parser.add_argument("--side", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)

    report = evaluate_rows(
        read_markers(args.markers), read_background(args.background),
        args.trait, args.side, seed=args.seed, alpha=args.alpha,
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    enriched = [name for name, item in report["categories"].items() if item["enriched"]]
    print(
        f"markers={report['n_markers']} control={report['n_control']} "
        f"enriched={','.join(enriched) or '-'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
