"""Три пилотных сценария sagteam/author_profiling.

Полюса и контроль для каждого сценария пишутся отдельными файлами,
по одному тексту на строку. Официальные train/valid/test не смешиваются:
авторы в них уже не пересекаются. Тестовый сплит в обучение не попадает.

Несовершеннолетние (age < 18) не входят ни в один полюс.
Возрастные полюса берутся только из текстов без имитации.
Имитация возраста сравнивает younger / older / естественный текст тех же авторов.
Гендерная имитация: мужчины, пишущие как женщины, против женщин, пишущих как мужчины;
контроль — их естественные тексты, без имитации стиля.

Дополнительно: естественные тексты мужчин против женщин (gender) и крайние
возрастные группы по квантилям обучающей выборки (age_extreme).
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from prepare_traits import clean_text, cyr_ratio, n_words

MIN_AGE = 18
MIN_WORDS = 20
SCENARIOS = ("age", "age_imitation", "gender_imitation", "gender")
# Предел разницы средних возрастов при подборе пар автор-автор.
MAX_MEAN_AGE_GAP = 6


def _label(row, key):
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    return value


def usable(row, min_age=MIN_AGE, min_words=MIN_WORDS):
    try:
        age = int(row.get("age"))
    except (TypeError, ValueError):
        return None
    if age < min_age:
        return None
    text = clean_text(row.get("text") or "")
    if n_words(text) < min_words or cyr_ratio(text) < 0.5:
        return None
    out = dict(row)
    out["age"] = age
    out["text"] = text
    out["author_id"] = str(row.get("author_id"))
    return out


def _load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _dedupe(rows):
    seen = set()
    out = []
    for row in rows:
        key = row["text"].casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _by_author(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["author_id"]].append(row)
    return grouped


def take_texts(rows, max_texts, seed):
    """Оставляет ровно max_texts, забирая авторов целиком, пока они влезают."""
    if max_texts is None or len(rows) <= max_texts:
        return list(rows)
    grouped = _by_author(rows)
    order = list(grouped)
    rng = random.Random(seed)
    rng.shuffle(order)
    kept = []
    for author in order:
        chunk = list(grouped[author])
        rng.shuffle(chunk)
        room = max_texts - len(kept)
        if room <= 0:
            break
        kept.extend(chunk[:room])
    return kept


def balance(groups, seed):
    target = min((len(rows) for rows in groups.values()), default=0)
    return {
        name: take_texts(rows, target, seed + index)
        for index, (name, rows) in enumerate(groups.items())
    }


def same_authors(groups):
    shared = None
    for rows in groups.values():
        authors = {row["author_id"] for row in rows}
        shared = authors if shared is None else shared & authors
    shared = shared or set()
    return {
        name: [row for row in rows if row["author_id"] in shared]
        for name, rows in groups.items()
    }


def _prepare_rows(rows):
    return _dedupe([item for row in rows if (item := usable(row))])


def _author_records(rows):
    """Сводит тексты автора: медианный возраст, пол и сами тексты."""
    records = {}
    for author, items in _by_author(rows).items():
        ages = sorted(item["age"] for item in items)
        gender = next(
            (item.get("gender") for item in items if item.get("gender") in ("male", "female")),
            None,
        )
        records[author] = {"age": ages[len(ages) // 2], "gender": gender, "rows": items}
    return records


def age_cutoffs(rows, low_q=0.10, high_q=0.90):
    """Границы крайних возрастов по уникальным авторам сплита, без веса текстов."""
    by_author = defaultdict(set)
    for row in rows:
        try:
            age = int(row.get("age"))
        except (TypeError, ValueError):
            continue
        if age >= MIN_AGE:
            by_author[str(row.get("author_id"))].add(age)
    ages = sorted(sorted(values)[len(values) // 2] for values in by_author.values())
    if not ages:
        return {"low": None, "high": None}

    def quantile(q):
        pos = (len(ages) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(ages) - 1)
        return round(ages[lo] + (ages[hi] - ages[lo]) * (pos - lo), 2)

    return {"low": quantile(low_q), "high": quantile(high_q)}


def _cutoff_pair(cutoffs):
    """Принимает {'low', 'high'}, синонимы young/old или пару значений."""
    if cutoffs is None:
        return None, None
    if isinstance(cutoffs, dict):
        return cutoffs.get("low", cutoffs.get("young")), cutoffs.get("high", cutoffs.get("old"))
    low, high = cutoffs
    return low, high


def _authors_by_gender(records, author_ids):
    grouped = {"female": [], "male": []}
    for author in author_ids:
        gender = records[author]["gender"]
        if gender in grouped:
            grouped[gender].append(author)
    return grouped


def _balanced_authors(grouped, seed, target=None):
    """Берёт авторов поровну по полу, насколько позволяют полюса."""
    rng = random.Random(seed)
    female = list(grouped["female"])
    male = list(grouped["male"])
    rng.shuffle(female)
    rng.shuffle(male)
    if target is None:
        target = 2 * min(len(female), len(male)) if female and male else len(female) + len(male)
    target = min(target, len(female) + len(male))
    if female and male:
        each = min(target // 2, len(female), len(male))
        chosen = female[:each] + male[:each]
        rest = target - len(chosen)
        if rest:
            pool = female if len(female) >= len(male) else male
            extra = [author for author in pool if author not in set(chosen)]
            chosen.extend(extra[:rest])
    else:
        chosen = (female or male)[:target]
    return chosen


def _age_matched_authors(female, male, target, seed):
    """Подбирает пары авторов по десятилетним корзинам возраста."""
    rng = random.Random(seed)
    bins = defaultdict(lambda: {"female": [], "male": []})
    for author, record in female.items():
        bins[record["age"] // 10]["female"].append(author)
    for author, record in male.items():
        bins[record["age"] // 10]["male"].append(author)
    chosen_f, chosen_m = [], []
    for key in sorted(bins):
        group_f = list(bins[key]["female"])
        group_m = list(bins[key]["male"])
        rng.shuffle(group_f)
        rng.shuffle(group_m)
        pairs = min(len(group_f), len(group_m))
        chosen_f.extend(group_f[:pairs])
        chosen_m.extend(group_m[:pairs])
    need = target - len(chosen_f)
    if need > 0:
        rest_f = [author for author in female if author not in set(chosen_f)]
        rest_m = [author for author in male if author not in set(chosen_m)]
        rng.shuffle(rest_f)
        rng.shuffle(rest_m)
        for author in rest_f:
            if need <= 0 or not rest_m:
                break
            other = min(
                rest_m,
                key=lambda candidate: (
                    abs(male[candidate]["age"] - female[author]["age"]),
                    rng.random(),
                ),
            )
            rest_m.remove(other)
            chosen_f.append(author)
            chosen_m.append(other)
            need -= 1

    def gap(ids_f, ids_m):
        mean_f = sum(female[a]["age"] for a in ids_f) / len(ids_f)
        mean_m = sum(male[a]["age"] for a in ids_m) / len(ids_m)
        return abs(mean_f - mean_m)

    # Если корзины не помогли, убираем пары, сильнее всего разводящие возрасты.
    while len(chosen_f) > 1 and gap(chosen_f, chosen_m) > MAX_MEAN_AGE_GAP:
        current = gap(chosen_f, chosen_m)
        best_gap, best_index = current, None
        for index in range(len(chosen_f)):
            sum_f = sum(female[a]["age"] for a in chosen_f) - female[chosen_f[index]]["age"]
            sum_m = sum(male[a]["age"] for a in chosen_m) - male[chosen_m[index]]["age"]
            candidate = abs(sum_f / (len(chosen_f) - 1) - sum_m / (len(chosen_m) - 1))
            if candidate < best_gap:
                best_gap, best_index = candidate, index
        if best_index is None:
            break
        del chosen_f[best_index]
        del chosen_m[best_index]
    return chosen_f, chosen_m


def _take_author_texts(records, author_ids, seed):
    """Берёт одинаковое число текстов у каждого автора, авторы остаются в выборке."""
    cap = min((len(records[a]["rows"]) for a in author_ids), default=0)
    rng = random.Random(seed)
    out = []
    for author in author_ids:
        chunk = list(records[author]["rows"])
        rng.shuffle(chunk)
        out.extend(chunk[:cap])
    return out


def _mixed_control(poles, seed, left, right):
    """Контроль: поровну текстов из двух полюсов, того же объёма."""
    target = min(len(poles[left]), len(poles[right]))
    half = target // 2
    return take_texts(poles[left], half, seed + 11) + take_texts(
        poles[right], target - half, seed + 12
    )


def build_gender(rows, seed):
    """Естественные тексты мужчин и женщин, равные по авторам и возрастам."""
    prepared = [
        row for row in _prepare_rows(rows)
        if _label(row, "no_imitation") == "no_any_imitation"
        and row.get("gender") in ("male", "female")
    ]
    records = _author_records(prepared)
    female = {a: rec for a, rec in records.items() if rec["gender"] == "female"}
    male = {a: rec for a, rec in records.items() if rec["gender"] == "male"}
    chosen_f, chosen_m = _age_matched_authors(female, male, min(len(female), len(male)), seed)
    poles = {
        "female": _take_author_texts(records, chosen_f, seed + 1),
        "male": _take_author_texts(records, chosen_m, seed + 2),
    }
    poles["control"] = _mixed_control(poles, seed, "female", "male")
    return poles


def build_age_extreme(rows, seed, cutoffs=None):
    """Крайние возрасты по фиксированным границам, сбалансированные по полу."""
    low, high = _cutoff_pair(cutoffs if cutoffs is not None else age_cutoffs(rows))
    prepared = [
        row for row in _prepare_rows(rows)
        if _label(row, "no_imitation") == "no_any_imitation"
        and row.get("gender") in ("male", "female")
    ]
    records = _author_records(prepared)
    groups = {"young": {}, "old": {}}
    for author, record in records.items():
        if low is not None and record["age"] <= low:
            groups["young"][author] = record
        if high is not None and record["age"] >= high:
            groups["old"][author] = record
    by_gender = {
        pole: _authors_by_gender(recs, list(recs)) for pole, recs in groups.items()
    }
    capacity = {
        pole: 2 * min(len(g["female"]), len(g["male"]))
        if g["female"] and g["male"] else len(g["female"]) + len(g["male"])
        for pole, g in by_gender.items()
    }
    target = min(capacity.values(), default=0)
    chosen = {
        pole: _balanced_authors(by_gender[pole], seed + index, target)
        for index, pole in enumerate(("young", "old"))
    }
    poles = {
        "young": _take_author_texts(records, chosen["young"], seed + 3),
        "old": _take_author_texts(records, chosen["old"], seed + 4),
    }
    poles["control"] = _mixed_control(poles, seed, "young", "old")
    return poles


def build_age(rows, seed):
    prepared = _prepare_rows(rows)
    young = [r for r in prepared if _label(r, "no_imitation") == "no_any_imitation" and r.get("age_group") == "20-29"]
    old = [r for r in prepared if _label(r, "no_imitation") == "no_any_imitation" and r.get("age_group") == "40-49"]
    poles = balance({"young": young, "old": old}, seed)
    half = len(poles["young"]) // 2
    control = take_texts(poles["young"], half, seed + 11) + take_texts(
        poles["old"], len(poles["young"]) - half, seed + 12
    )
    poles["control"] = control
    return poles


def build_age_imitation(rows, seed):
    prepared = _prepare_rows(rows)
    groups = {
        "younger": [r for r in prepared if _label(r, "age_imitation") == "younger"],
        "older": [r for r in prepared if _label(r, "age_imitation") == "older"],
        "natural": [r for r in prepared if _label(r, "age_imitation") == "no_age_imitation"],
    }
    return balance(same_authors(groups), seed)


def build_gender_imitation(rows, seed):
    prepared = _prepare_rows(rows)
    natural = [
        r for r in prepared
        if _label(r, "gender_imitation") == "no_gender_imitation"
        and _label(r, "style_imitation") == "no_style_imitation"
    ]
    natural_authors = {r["author_id"] for r in natural}
    poles = {
        "as_female": [
            r for r in prepared
            if r.get("gender") == "male" and _label(r, "gender_imitation") == "with_gender_imitation"
            and r["author_id"] in natural_authors
        ],
        "as_male": [
            r for r in prepared
            if r.get("gender") == "female" and _label(r, "gender_imitation") == "with_gender_imitation"
            and r["author_id"] in natural_authors
        ],
    }
    poles = balance(poles, seed)
    kept = {r["author_id"] for rows in poles.values() for r in rows}
    own = [r for r in natural if r["author_id"] in kept]
    target = min(len(poles["as_female"]), len(poles["as_male"]), len(own))
    per_gender = target // 2
    male = take_texts([r for r in own if r.get("gender") == "male"], per_gender, seed + 21)
    female = take_texts([r for r in own if r.get("gender") == "female"], target - len(male), seed + 22)
    poles["natural"] = male + female
    # Полюса уже равны между собой. Контроль может стать короче из-за пола,
    # тогда оба полюса укорачиваются до него.
    target = min(len(rows) for rows in poles.values())
    return {name: take_texts(rows, target, seed + 30 + index) for index, (name, rows) in enumerate(poles.items())}


BUILDERS = {
    "age": build_age,
    "age_imitation": build_age_imitation,
    "gender_imitation": build_gender_imitation,
    "gender": build_gender,
    "age_extreme": build_age_extreme,
}

CONTROL_NOTE = {
    "age": "смесь тех же естественных текстов 20–29 и 40–49, поровну; пересекается с полюсами",
    "age_imitation": "естественные тексты тех же авторов и того же задания",
    "gender_imitation": "естественные тексты тех же авторов, без имитации стиля",
    "gender": "смесь тех же естественных текстов мужчин и женщин, поровну; пересекается с полюсами",
    "age_extreme": "смесь текстов самых молодых и самых старших авторов, поровну; границы по обучающему сплиту",
}


def _summary(rows):
    return {
        "texts": len(rows),
        "authors": len({r["author_id"] for r in rows}),
        "words": sum(n_words(r["text"]) for r in rows),
        "ids": [r.get("id") for r in rows],
    }


def write_split(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(row["text"] for row in rows)
    (directory / "texts.txt").write_text(payload + ("\n" if rows else ""), encoding="utf-8")
    (directory / "meta.json").write_text(
        json.dumps(_summary(rows), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def prepare_corpus(input_dir, out_dir, seed=42):
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    report = {"seed": seed, "min_age": MIN_AGE, "scenarios": {}}
    cutoffs = None
    for split in ("train", "valid", "test"):
        path = input_dir / f"{split}.jsonl"
        if not path.exists():
            raise SystemExit(f"нет файла {path}")
        source = _load_jsonl(path)
        if split == "train":
            cutoffs = age_cutoffs(source)
        for scenario in SCENARIOS:
            if scenario == "age_extreme":
                groups = BUILDERS[scenario](source, seed, cutoffs)
            else:
                groups = BUILDERS[scenario](source, seed)
            for pole, rows in groups.items():
                write_split(rows, out_dir / scenario / pole / split)
            if scenario not in report["scenarios"]:
                report["scenarios"][scenario] = {"control": CONTROL_NOTE[scenario], "splits": {}}
            report["scenarios"][scenario]["splits"][split] = {
                pole: {key: value for key, value in _summary(rows).items() if key != "ids"}
                for pole, rows in groups.items()
            }
            print(
                f"{scenario}/{split}: "
                + ", ".join(f"{pole}={len(rows)}" for pole, rows in groups.items()),
                flush=True,
            )
    (out_dir / "prepare_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="data/author_profiling")
    ap.add_argument("--out_dir", default="data/author_profiling/prepared")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    prepare_corpus(args.input_dir, args.out_dir, args.seed)


if __name__ == "__main__":
    main()
