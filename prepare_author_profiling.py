"""Три пилотных сценария sagteam/author_profiling.

Полюса и контроль для каждого сценария пишутся отдельными файлами,
по одному тексту на строку. Официальные train/valid/test не смешиваются:
авторы в них уже не пересекаются. Тестовый сплит в обучение не попадает.

Несовершеннолетние (age < 18) не входят ни в один полюс.
Возрастные полюса берутся только из текстов без имитации.
Имитация возраста сравнивает younger / older / естественный текст тех же авторов.
Гендерная имитация: мужчины, пишущие как женщины, против женщин, пишущих как мужчины;
контроль — их естественные тексты, без имитации стиля.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from prepare_traits import clean_text, cyr_ratio, n_words

MIN_AGE = 18
MIN_WORDS = 20
SCENARIOS = ("age", "age_imitation", "gender_imitation")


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
}

CONTROL_NOTE = {
    "age": "смесь тех же естественных текстов 20–29 и 40–49, поровну; пересекается с полюсами",
    "age_imitation": "естественные тексты тех же авторов и того же задания",
    "gender_imitation": "естественные тексты тех же авторов, без имитации стиля",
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
    for split in ("train", "valid", "test"):
        path = input_dir / f"{split}.jsonl"
        if not path.exists():
            raise SystemExit(f"нет файла {path}")
        source = _load_jsonl(path)
        for scenario in SCENARIOS:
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
